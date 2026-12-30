#!/usr/bin/env python3
"""Export existing NumPy GravityModel and compare frozen 16-axis URDF to Pinocchio.

Run in .venv-dynamics. Sources are read only; output is a standalone file-only
Python 3.8 + NumPy diagnostic bundle, without any robot transport or deployment.
"""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from g1_move.model import load_model
from g1_move.dynamics import GravityCandidate
from g1_move.joints import UPPER_JOINTS

DEFAULT_SOURCE=(Path(__file__).resolve().parents[2]/'G1D_Grasp_Project/onboard/trajectory_bridge/g1_d_trajectory_bridge/gravity_shadow.py')


def export_bundle(root,output,recorded=None,source=DEFAULT_SOURCE):
    model=load_model(root,group='upper_body')
    candidate=GravityCandidate(model)
    # Never overwrite a previously reviewed diagnostic package.
    output.mkdir(parents=True,exist_ok=False)
    xml=ET.tostring(candidate.tree,encoding='unicode')
    tree=ET.fromstring(xml)
    # Fixed joints have no axis. Some source joints carry axis=0; drop that
    # unused tag for GravityModel's strict parser without changing kinematics.
    for joint in tree.findall('joint'):
        if joint.get('type')=='fixed':
            for axis in list(joint.findall('axis')): joint.remove(axis)
    xml=ET.tostring(tree,encoding='unicode')
    moving=[j for j in tree.findall('joint') if j.get('type')!='fixed']
    if set(j.get('name') for j in moving)!=set(UPPER_JOINTS) or any(j.get('type')!='revolute' for j in moving):
        raise ValueError('export must contain exactly 16 revolute joints and no active lift/wheel')
    (output/'upper16.urdf').write_text(xml)
    shutil.copy2(source,output/'gravity_shadow.py')
    shutil.copy2(ROOT/'tools/gravity_numpy_benchmark.py',output/'benchmark.py')
    spec=importlib.util.spec_from_file_location('exported_gravity_shadow',output/'gravity_shadow.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    reference=module.GravityModel(xml,'AGV_link',UPPER_JOINTS,{})
    base=json.loads((root/'config/offline_state.json').read_text())['joint_positions']
    raw=[('synthetic_reference',base,'synthetic',None)]
    if recorded:
        record=json.loads(recorded.read_text())
        q=record['input_joint_positions']
        raw.insert(0,('recorded_pose',q,'offline_calculation_on_recorded_real_robot_pose',str(recorded)))
    changes=[('left_arm_variation',{'left_shoulder_roll_joint':.35,'left_elbow_joint':1.1}),
             ('right_arm_variation',{'right_shoulder_roll_joint':-.35,'right_elbow_joint':1.1}),
             ('waist_variation',{'Yaw_Joint':.15,'torso_Joint':.08}),
             ('bilateral_waist_variation',{'Yaw_Joint':.3,'torso_Joint':-.08,'left_shoulder_pitch_joint':-.7,'right_shoulder_pitch_joint':-.7})]
    for name,change in changes:
        q=dict(base);q.update(change);raw.append((name,q,'synthetic',None))
    poses=[];energy_offsets=[]
    for name,q,provenance,path in raw:
        # Pinocchio wrapper also validates complete joint positions and URDF bounds.
        pin=candidate.evaluate(q)
        positions={n:q[n] for n in UPPER_JOINTS}
        other=reference.evaluate(positions,[0,0,-9.80665])
        tau=np.array([other['torque_nm'][n] for n in UPPER_JOINTS])
        error=float(np.max(np.abs(tau-np.array(pin['gravity_nm']))))
        if not np.isfinite(tau).all() or not np.isfinite(error) or error>1e-7:
            raise ValueError('NumPy/Pinocchio gravity disagreement at '+name)
        energy_offsets.append(pin['potential_energy_j']-other['potential_j'])
        poses.append({'pose_id':name,'joint_positions':positions,'provenance':provenance,'source_record':path,
                      'pinocchio_gravity_nm':pin['gravity_nm'],'numpy_gravity_nm':tau.tolist(),
                      'max_torque_difference_nm':error,'numeric_pass':True})
    if max(energy_offsets)-min(energy_offsets)>1e-6:
        raise ValueError('potential energy variations disagree')
    fixture={'schema_version':1,'joint_names':list(UPPER_JOINTS),'poses':poses,'verified':False,'execution_allowed':False,
             'fixed_station_positions':model['fixed_joint_defaults'],'gravity_frame':'AGV_link','gravity_m_s2':[0,0,-9.80665],
             'numeric_tolerance_nm':1e-7,'pinocchio_version':candidate.pin.__version__,
             'potential_energy_offset_j':energy_offsets[0],
             'potential_note':'NumPy may prune fixed branches; constant potential offsets do not affect gravity torques.',
             'potential_variation_difference_j':max(energy_offsets)-min(energy_offsets)}
    (output/'fixtures.json').write_text(json.dumps(fixture,indent=2,allow_nan=False)+'\n')
    manifest={'schema_version':1,'source_module':str(source),'module_copied_without_changes':True,
              'source_inertial_candidate':model['dynamics']['candidate_path'],'model_signature':model['model_signature'],
              'export_method':'GravityCandidate.tree; freeze noncontrolled lift/wheel joints at explicit station positions; omit unused axis tags on fixed joints',
              'numeric_comparison_pass':True,'pose_count':len(poses),'maximum_error_nm':max(p['max_torque_difference_nm'] for p in poses),
              'robot_transport_present':False,'deployment_performed':False,'verified':False,'execution_allowed':False,
              'limitations':pin['limitations']}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'README.txt').write_text('File-only diagnostic: no DDS, ROS, network, actuator writer or control entrypoint.\n'
        'Python 3.8 and NumPy only. Run from any directory:\n'
        'python3 benchmark.py --iterations 200 --warmup 20 --output timing.json\n'
        'Iterations are bounded to 1..2000, warmup 0..100. No loop runs indefinitely.\n'
        'Fixtures include synthetic poses and, if supplied, a recorded real-robot pose evaluated offline.\n'
        'Numerical agreement validates algorithm consistency, not physical mass/TCP calibration.\n'
        'Timing covers GravityModel.evaluate, including allocations; excludes sensing, scheduling, IPC and writing.\n'
        'Do not add this diagnostic to a real-time writer based on a standalone p95 result.\n'
        'Model verified=false, execution_allowed=false. Fixed lift coordinates are assumptions from station config.\n')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--recorded',type=Path);parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    args=parser.parse_args()
    print(json.dumps(export_bundle(args.root,args.output,args.recorded,args.source),indent=2))

if __name__=='__main__':main()
