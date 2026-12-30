"""Offline Pinocchio full-upper-body gravity and bounded control proposals.

This module has no robot transport. Candidate inertias and mount transforms are
historical, uncalibrated inputs. A successful numerical test is not calibration.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import tempfile
import threading
import xml.etree.ElementTree as ET
import numpy as np
from .model import _path, _origin, _joint_transform, _rpy, _tree, link_transforms
from .joints import UPPER_JOINTS


class GravityCandidate:
    """Initialized offline model with a serialized Pinocchio numeric path.

    Model/configuration attributes are read-only after construction; construct a
    new instance for a different model, payload or fixed station. Public method
    calls serialize access to the reused Pinocchio data and q buffer. Returned
    numeric lists are independent of those buffers. This is not a live worker,
    a freshness gate or a real-time scheduling guarantee.
    """

    def __init__(self, model):
        try:
            import pinocchio as pin
        except ImportError as exc:
            raise RuntimeError('Pinocchio requires the isolated .venv-dynamics environment') from exc
        self.pin=pin
        self.config=copy.deepcopy(model)
        self.config.update(base_link='AGV_link',joint_names=list(UPPER_JOINTS),
                           measured_required_joints=list(UPPER_JOINTS),observed_fixed_joint_names=[])
        model=self.config
        tree=ET.parse(_path(model,model['dynamics']['candidate_path'])).getroot()
        source_joints={j.get('name'):j for j in tree.findall('joint')}
        self._joint_names=tuple(UPPER_JOINTS)
        self._fixed_station=copy.deepcopy(model['fixed_joint_defaults'])
        self._position_limits={}
        for name,joint in source_joints.items():
            if joint.get('type') not in ('revolute','prismatic'):continue
            limit=joint.find('limit')
            if limit is None:continue
            lower,upper=float(limit.get('lower')),float(limit.get('upper'))
            if not math.isfinite(lower) or not math.isfinite(upper) or lower>upper:
                raise ValueError(f'Invalid dynamics position limits: {name}')
            self._position_limits[name]=(lower,upper)
        for name,value in self._fixed_station.items():
            if name in self._joint_names or name not in source_joints:
                raise ValueError(f'Invalid fixed station joint: {name}')
            self._finite_position(name,value)
            if name in self._position_limits:
                lower,upper=self._position_limits[name]
                if not lower-1e-7<=value<=upper+1e-7:
                    raise ValueError(f'Fixed station joint outside URDF limits: {name}')
        # The frozen URDF contract only checks limits of remaining moving joints.
        self._position_limits={n:v for n,v in self._position_limits.items() if n in self._joint_names}
        # Bring only non-inertial palm/TCP attachments into the physical source.
        planning=_tree(model)
        available={l.get('name') for l in tree.findall('link')}
        for j in planning.findall('joint'):
            child=j.find('child').get('link'); parent=j.find('parent').get('link')
            if child.endswith('_hand_palm_link') or child.endswith('_grasp_tcp') or child=='attached_payload':
                if child not in available:
                    if parent not in available: raise ValueError(f'Dynamics attachment parent absent: {parent}')
                    tree.append(copy.deepcopy(next(l for l in planning.findall('link') if l.get('name')==child)))
                    tree.append(copy.deepcopy(j));available.add(child)
        for j in tree.findall('joint'):
            if j.get('type')=='fixed' or j.get('name') in UPPER_JOINTS: continue
            name=j.get('name')
            if name not in model['fixed_joint_defaults']: raise ValueError(f'Unspecified dynamics fixed joint {name}')
            t=_joint_transform(j,model['fixed_joint_defaults'][name])
            for e in list(j):
                if e.tag not in ('parent','child'):j.remove(e)
            ET.SubElement(j,'origin',xyz=' '.join(map(str,t[:3,3])),rpy=' '.join(map(str,_rpy(t[:3,:3]))))
            j.set('type','fixed')
        self.tree=tree
        xml=ET.tostring(tree,encoding='unicode')
        self.model=pin.buildModelFromXML(xml)
        if self.model.nq!=16 or self.model.nv!=16: raise ValueError('Dynamics must have exactly 16 revolute coordinates')
        self.model.gravity.linear=np.array([0.,0.,-9.80665])
        self.data=self.model.createData()
        self.indices={n:self.model.joints[self.model.getJointId(n)].idx_q for n in UPPER_JOINTS}
        if len(set(self.indices.values()))!=16:raise ValueError('Pinocchio joint mapping mismatch')
        self._joint_indices=tuple((n,self.indices[n]) for n in self._joint_names)
        self._q_buffer=pin.neutral(self.model)
        self._data_lock=threading.Lock()
        self._temp=tempfile.TemporaryDirectory(prefix='g1-offline-dynamics-')
        path=Path(self._temp.name)/'candidate.urdf';path.write_text(xml)
        self.config['urdf_path']=str(path)

    @staticmethod
    def _finite_position(name,value):
        try:
            valid=isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value)
        except (TypeError,OverflowError):
            valid=False
        if not valid:raise ValueError(f'Invalid joint value: {name}')

    def _positions(self,positions):
        """Cached equivalent of the existing frozen-URDF input contract.

        Extra numeric keys remain accepted, but all their values are validated;
        do not silently select 16 values and drop malformed extra/station data.
        """
        if isinstance(positions,dict) and 'joint_positions' in positions:
            positions=positions['joint_positions']
        if not isinstance(positions,dict):
            try:
                if len(positions)!=len(self._joint_names):
                    raise ValueError('Active joint position count mismatch')
                positions=dict(zip(self._joint_names,positions))
            except TypeError as exc:
                raise ValueError('Joint positions must be a mapping or a 16-value sequence') from exc
        else:
            positions=dict(positions)
        missing=[n for n in self._joint_names if n not in positions]
        if missing:raise ValueError('Missing measured joint positions: '+', '.join(missing))
        for name,value in positions.items():self._finite_position(name,value)
        for name,configured in self._fixed_station.items():
            if name in positions and abs(positions[name]-configured)>1e-9:
                raise ValueError(f'Supplied station joint disagrees with explicit configuration: {name}')
        for name,(lower,upper) in self._position_limits.items():
            if not lower-1e-7<=positions[name]<=upper+1e-7:
                raise ValueError(f'Joint position outside URDF limits: {name}')
        return positions

    def _q(self, positions):
        values=self._positions(positions)
        q=np.empty(self.model.nq,dtype=float)
        for n,i in self._joint_indices:q[i]=values[n]
        return q

    def gravity_only(self,positions):
        """Return copied gravity torques in UPPER_JOINTS order, without file/FK work.

        Uses the initialized model's AGV-frame gravity and fixed station. The
        lock covers q assignment, Pinocchio computation and copying its reused
        output. No caller may mutate model/data/config while this instance is in
        use. Numerical output does not authorize execution or certify the model.
        """
        values=self._positions(positions)
        with self._data_lock:
            for name,index in self._joint_indices:self._q_buffer[index]=values[name]
            tau=self.pin.computeGeneralizedGravity(self.model,self.data,self._q_buffer)
            result=[float(tau[index]) for _,index in self._joint_indices]
        if not all(math.isfinite(value) for value in result):
            raise ValueError('Nonfinite gravity result')
        return result

    def potential_energy(self,positions):
        # Independent URDF FK + explicit sum m*g*h, not Pinocchio potential.
        transforms=link_transforms(self.config,positions)
        energy=0.
        for link in self.tree.findall('link'):
            inertial=link.find('inertial')
            if inertial is None:continue
            com=(transforms[link.get('name')]@_origin(inertial.find('origin')))[:3,3]
            energy+=float(inertial.find('mass').get('value'))*9.80665*com[2]
        return float(energy)

    def evaluate(self, positions):
        tau=self.gravity_only(positions)
        return {'backend':'Pinocchio','backend_version':self.pin.__version__,
                'joint_names':list(UPPER_JOINTS),'gravity_nm':tau,
                'potential_energy_j':self.potential_energy(positions),
                'gravity_m_s2':[0.,0.,-9.80665],'gravity_frame':'AGV_link',
                'fixed_station_joints':dict(self.config['fixed_joint_defaults']),
                'payload':copy.deepcopy(self.config.get('payload')), 'verified':False,'execution_allowed':False,
                'torque_compensation_enabled':False,
                'limitations':['Historical CAD inertias and fixed hand posture are not measured calibration.',
                    'Visual left STEP and inertia right-report-template use different child frames; mating centers agree numerically. Left physical COM/inertia and the copied right-report assumption remain unmeasured.',
                    'Mount inertia assumes source direct attachment; extra mounting hardware is not measured.',
                    'Lift is fixed at explicit station coordinates; no live lift dynamics or board timing validated.']}


def bounded_control_proposal(q_initial,q_target,tau_initial,tau_target,*,dt,progress,
                             torque_limit_nm=5.,torque_slew_nm_s=2.,q_step_limit_rad=.005):
    """One offline transition step. Initial support torque is retained at progress=0.

    Smoothstep gives a continuous q/tau introduction; both channels also have
    explicit per-step bounds. Callers must use the previous output as the next
    initial state. No output is an enabled controller command.

    Independent channel blending does not preserve total ideal PD+FF support.
    For offline fixed-gain support allocation use UpperSupportTransfer instead;
    neither helper is a live controller or an accuracy improvement by itself.
    """
    arrays=[np.asarray(x,dtype=float) for x in (q_initial,q_target,tau_initial,tau_target)]
    if any(x.ndim!=1 or not np.isfinite(x).all() for x in arrays) or not arrays[0].size or any(x.shape!=arrays[0].shape for x in arrays):
        raise ValueError('Control proposal vectors must be finite and equally sized')
    scalars=[dt,progress,torque_limit_nm,torque_slew_nm_s,q_step_limit_rad]
    if any(isinstance(x,bool) or not np.isfinite(x) for x in scalars) or dt<=0 or not 0<=progress<=1 or min(scalars[2:])<=0:
        raise ValueError('Invalid transition bounds')
    q0,qt,t0,tt=arrays
    if np.max(np.abs(t0))>torque_limit_nm: raise ValueError('Initial support torque already exceeds saturation; cannot make continuous introduction')
    alpha=progress*progress*(3.-2.*progress)
    q=q0+np.clip(alpha*(qt-q0),-q_step_limit_rad,q_step_limit_rad)
    target=np.clip(tt,-torque_limit_nm,torque_limit_nm)
    tau=t0+np.clip(alpha*(target-t0),-torque_slew_nm_s*dt,torque_slew_nm_s*dt)
    return {'q_reference':q.tolist(),'tau_reference_nm':tau.tolist(),'blend':float(alpha),
            'verified':False,'execution_allowed':False,'torque_compensation_enabled':False}


def residual_report(measured_effort_nm, gravity_report):
    observed=np.asarray(measured_effort_nm,dtype=float);predicted=np.asarray(gravity_report['gravity_nm'])
    if observed.shape!=predicted.shape or not np.isfinite(observed).all(): raise ValueError('Residual requires finite measured effort in exact report joint order')
    return {'joint_names':gravity_report['joint_names'],'effort_minus_gravity_nm':(observed-predicted).tolist(),
            'note':'Residual may include friction, motor bias, contact and dynamic torque; not automatically gravity correction.',
            'verified':False,'execution_allowed':False}


def main():
    import argparse
    from .model import load_model
    from .core import load_json,save_json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--payload',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    model=load_model(args.root,group='upper_body',payload=load_json(args.payload) if args.payload else None)
    state=load_json(args.state)
    if state.get('provenance')!='offline':raise ValueError('This candidate CLI accepts offline diagnostic snapshots only')
    report=GravityCandidate(model).evaluate(state['joint_positions'])
    if 'joint_effort_nm' in state:report['residual']=residual_report([state['joint_effort_nm'][n] for n in report['joint_names']],report)
    save_json(args.output,report)
    print(json.dumps({'output':str(args.output),'verified':False,'execution_allowed':False}))

if __name__=='__main__':main()
