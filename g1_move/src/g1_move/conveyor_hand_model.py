"""Original RH56H1 CAD with approximate offline left-finger articulation.

This preserves the supplied mesh in the open pose. Hinge axes/closure angles
are a visual approximation, not a manufacturer kinematic or contact model.
"""
from __future__ import annotations

import copy
import math
from numbers import Real
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .control_model import mujoco

SOURCE = '/home/user/Documents/RH56H1-Left-4.1.STEP'
# All coordinates below are metres in the unchanged original STEP frame.
# The two long fingers use actual CAD cylindrical hinge lines. The fused thumb
# CAD does not expose a movable chain; its base hinge is explicitly estimated.
JOINTS = (
    dict(name='index_proximal', parent=None, pivot=[.02578,-.16638,-.00527], axis=[.999390827,0.,-.034899497], solids=[8,17], closed=0.31851285404686475),
    dict(name='index_distal', parent='index_proximal', pivot=[.0258,-.16183,-.03240], axis=[.999390827,0.,-.034899497], solids=[14], closed=0.9448745883268763),
    dict(name='middle_proximal', parent=None, pivot=[.04457,-.16638,-.00592], axis=[1.,0.,0.], solids=[10,16], closed=0.195318604227427),
    dict(name='middle_distal', parent='middle_proximal', pivot=[.04457,-.16183,-.03304], axis=[1.,0.,0.], solids=[7], closed=1.0701414233246747),
    dict(name='thumb_flexion', parent=None, pivot=[.019,-.1325,.059], axis=[.8899,.4562,0.], solids=[5,6], closed=-0.05),
)
GRASP_CENTER_LOCAL = np.array([0.02740858647129991, -0.11300997052055234, -0.009511006050662199])
TIP_SITES = {
    'index': ('index_distal', [.0243,-.1625,-.067]),
    'middle': ('middle_distal', [.04457,-.1625,-.0695]),
    'thumb': ('thumb_flexion', [.001,-.084,.024]),
}
METADATA = dict(name='RH56H1 original CAD with approximate left-finger hinges',
    original_cad_preserved=True, kinematics_verified=False, contact_dynamics=False,
    source=SOURCE, joint_axes_basis='Index/middle: cylindrical axes extracted from source STEP; thumb: approximate base axis aligned to CAD transverse cylinders; closure angles fitted for visualisation only',
    physical_grasp_verified=False, offline_only=True,
    inertia_basis='Small numerical placeholders on moving visual bodies; not measured segment inertia',
    license='User-supplied CAD; no redistribution license found; local project use only',
    unused_fingers='Ring and little finger fixed in original CAD pose; right whole hand unchanged')


def _text(values):
    return ' '.join(format(float(v), '.12g') for v in values)


def augment_hand(xml, root):
    """Replace only left static geom with source CAD parts; preserve its mount."""
    root = Path(root)
    hand = xml.find(".//body[@name='left_rh56h1_visual']")
    asset = xml.find('asset')
    if hand is None or asset is None:
        raise ValueError('Expected existing left RH56H1 visual body and asset block')
    original = hand.findall('geom')
    if len(original) != 1 or original[0].get('mesh') != 'rh56h1_left' or hand.findall('body') or hand.findall('joint'):
        raise ValueError('Expected original unarticulated left RH56H1 CAD attachment')
    files = [root/'models/conveyor_rh56h1'/f'solid_{i:02d}.stl' for i in range(22)]
    if not all(p.is_file() for p in files):
        raise ValueError('Missing extracted RH56H1 source CAD parts')
    appearance = {key: original[0].get(key, default) for key,default in [('rgba','.65 .65 .68 1'),('group','1')]}
    hand.remove(original[0])
    bodies = {}; pivots = {}
    for spec in JOINTS:
        parent = hand if spec['parent'] is None else bodies[spec['parent']]
        parent_pivot = np.zeros(3) if spec['parent'] is None else pivots[spec['parent']]
        pivot = np.asarray(spec['pivot'])
        body = ET.SubElement(parent,'body',name='left_h1_'+spec['name']+'_body',pos=_text(pivot-parent_pivot))
        # Kinematic qpos updates only. Explicit placeholder inertia merely makes
        # the MJCF valid and is never advertised as physical hand dynamics.
        ET.SubElement(body,'inertial',pos='0 0 0',mass='.001',diaginertia='1e-7 1e-7 1e-7')
        ET.SubElement(body,'joint',name='left_h1_'+spec['name'],type='hinge',axis=_text(spec['axis']),
            range='-1.2 0' if spec['closed'] < 0 else '0 1.4',limited='true',damping='0')
        bodies[spec['name']]=body; pivots[spec['name']]=pivot
    assignments={i:spec['name'] for spec in JOINTS for i in spec['solids']}
    for i,path in enumerate(files):
        mesh_name=f'left_h1_cad_part_{i:02d}'
        ET.SubElement(asset,'mesh',name=mesh_name,file=str(path.resolve()),scale='.001 .001 .001')
        part=assignments.get(i); body=hand if part is None else bodies[part]
        pos=np.zeros(3) if part is None else -pivots[part]
        ET.SubElement(body,'geom',name=mesh_name,type='mesh',mesh=mesh_name,pos=_text(pos),
                      contype='0',conaffinity='0',density='0',**appearance)
    ET.SubElement(hand,'site',name='left_h1_grasp_center',pos=_text(GRASP_CENTER_LOCAL),size='.001',rgba='0 0 0 0',group='5')
    for name,(body_name,point) in TIP_SITES.items():
        ET.SubElement(bodies[body_name],'site',name='left_h1_'+name+'_tip',
            pos=_text(np.asarray(point)-pivots[body_name]),size='.001',rgba='0 0 0 0',group='5')


class ArticulatedH1Hand:
    """Write only the five left finger qpos; call mj_forward after apply."""
    def __init__(self, model):
        self.model=model
        self.metadata=copy.deepcopy(METADATA)
        self.joint_names=['left_h1_'+j['name'] for j in JOINTS]
        self._addresses=np.array([int(model.joint(n).qposadr[0]) for n in self.joint_names])
        self._closed=np.array([j['closed'] for j in JOINTS])
        self.geom_ids=[int(model.geom(f'left_h1_cad_part_{i:02d}').id) for i in range(22)]
        self.finger_geom_ids={name:[int(model.geom(f'left_h1_cad_part_{i:02d}').id)
            for j in JOINTS if j['name'].startswith(name+'_') for i in j['solids']]
            for name in ('index','middle','thumb')}
        self._center=int(model.site('left_h1_grasp_center').id)
        self._tips={name:int(model.site('left_h1_'+name+'_tip').id) for name in TIP_SITES}
        self.root_body_id=int(model.body('left_rh56h1_visual').id)

    def apply(self, data, close_fraction):
        if isinstance(close_fraction,bool) or not isinstance(close_fraction,Real) or not math.isfinite(close_fraction) or not 0. <= close_fraction <= 1.:
            raise ValueError('Expected finite hand closure fraction in [0, 1]')
        data.qpos[self._addresses]=self._closed*float(close_fraction)

    def grasp_center(self, data):
        """Fixed palm-relative capture reference, independent of finger fraction."""
        return data.site_xpos[self._center].copy()

    def fingertips(self, data):
        """Approximate distal pad landmarks in world coordinates, in metres."""
        return {name:data.site_xpos[site].copy() for name,site in self._tips.items()}

    def cube_geometry(self, data, cube_geom_id):
        """Offline geometric enclosure gate; no contact force is inferred.

        The caller must first synchronise the actual cube pose and mj_forward.
        Every source part participates in the penetration bound. The 5 mm
        proximity / 2 mm overlap limits are declared visual tolerances only.
        """
        result=dict(geometry_ready=False,finger_min_distances_m={},
            minimum_hand_cube_distance_m=None,part_distances_m=[],
            maximum_finger_gap_m=.005,maximum_geometry_overlap_m=.002,
            method='MuJoCo per-part CAD convex-hull distance',
            physical_grasp_verified=False,contact_dynamics=False)
        try:
            from numbers import Integral
            if isinstance(cube_geom_id,bool) or not isinstance(cube_geom_id,Integral) or not 0 <= cube_geom_id < self.model.ngeom:
                raise ValueError('Invalid target cube geometry ID')
            distances={}
            for geom in self.geom_ids:
                distance=float(mujoco.mj_geomDistance(self.model,data,geom,int(cube_geom_id),.5,None))
                if not math.isfinite(distance):
                    raise ValueError('Non-finite hand/cube distance')
                distances[geom]=distance
                result['part_distances_m'].append(dict(geom_id=geom,name=self.model.geom(geom).name,signed_distance_m=distance))
            result['minimum_hand_cube_distance_m']=min(distances.values())
            result['finger_min_distances_m']={name:min(distances[g] for g in geoms)
                                             for name,geoms in self.finger_geom_ids.items()}
            result['geometry_ready']=(result['minimum_hand_cube_distance_m'] >= -.002
                and all(value <= .005 for value in result['finger_min_distances_m'].values()))
        except Exception as exc:
            result['error']=type(exc).__name__+': '+str(exc)
        return result
