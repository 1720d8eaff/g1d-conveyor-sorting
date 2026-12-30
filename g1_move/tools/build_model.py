#!/usr/bin/env python3
"""Rebuild local G1-D resources from read-only source files.

No hardware calls. Generated resource flags remain false; existing station,
scene, model configuration and offline state are preserved.
"""
from __future__ import annotations
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from g1_move.model import _origin, _rotation_rpy, _rpy

SOURCE=Path(__file__).resolve().parents[2]/'G1D_Grasp_Project'
MESH_SOURCE=Path(__file__).resolve().parents[1]/'models/meshes'
CAD_SOURCE=Path(__file__).resolve().parents[2]/'Documents/MuJoCo/models'
ARM_SUFFIXES=['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']


def read_stl_vertices(path):
    data=Path(path).read_bytes()
    count=struct.unpack_from('<I',data,80)[0] if len(data)>=84 else -1
    if count>=0 and len(data)==84+count*50:
        dtype=np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('attr','<u2')])
        return np.frombuffer(data,dtype=dtype,offset=84,count=count)['vertices'].reshape(-1,3).astype(float)
    vertices=[]
    for line in data.decode().splitlines():
        tokens=line.strip().split()
        if tokens and tokens[0]=='vertex': vertices.append([float(x) for x in tokens[1:4]])
    if not vertices: raise ValueError(f'No vertices in STL: {path}')
    return np.array(vertices)


def box_spheres(center,size,spacing=.055,padding=.002):
    """Cover the COMPLETE box, not just sampled mesh vertices.

    Each rectangular grid cell is enclosed by a sphere at its center. Thus no
    point in the collision box can lie outside the union (roundoff aside).
    """
    center,size=np.array(center),np.array(size)
    counts=np.maximum(1,np.ceil(size/spacing).astype(int));cell=size/counts
    radius=float(np.linalg.norm(cell)/2+padding)
    return [{'center':(center-size/2+(np.array(index)+.5)*cell).tolist(),'radius':radius}
            for index in itertools.product(*[range(n) for n in counts])]


def primitive_box(collision,base):
    geometry=collision.find('geometry');t=_origin(collision.find('origin'))
    mesh=geometry.find('mesh')
    if mesh is not None:
        scale=np.array([float(x) for x in mesh.get('scale','1 1 1').split()])
        vertices=read_stl_vertices(base/mesh.get('filename'))*scale
        low,high=vertices.min(0),vertices.max(0)
        center=(low+high)/2;size=high-low
    elif geometry.find('box') is not None:
        center=np.zeros(3);size=np.array([float(x) for x in geometry.find('box').get('size').split()])
    elif geometry.find('cylinder') is not None:
        c=geometry.find('cylinder');center=np.zeros(3);size=np.array([2*float(c.get('radius'))]*2+[float(c.get('length'))])
    elif geometry.find('sphere') is not None:
        center=np.zeros(3);size=np.array([2*float(geometry.find('sphere').get('radius'))]*3)
    else: raise ValueError('Unsupported geometry')
    return {'center':(t[:3,:3]@center+t[:3,3]).tolist(),'size':size.tolist(),
            'rpy':[float(v) for v in (collision.find('origin').get('rpy','0 0 0') if collision.find('origin') is not None else '0 0 0').split()]}



def reset_model_verification(model):
    """Preserve user settings but invalidate calibration after regeneration."""
    for key in ('model_verified', 'tcp_verified', 'collision_verified'):
        model[key] = False
    dynamics = model.setdefault('dynamics', {})
    for key in ('model_verified', 'gravity_frame_verified', 'load_dynamics', 'torque_compensation_enabled'):
        dynamics[key] = False
    return model


def apply_mount_correction_to_resources(root):
    """Migrate just hand attachments/envelopes; never reset station or scene.

    The parent wrist frame and all measured joint values stay unchanged. A
    revision guard prevents applying the fixed mounting rotation twice.
    """
    from g1_move.hand_mount import load_mount_correction, correct_transform
    root=Path(root);modeldir=root/'models';config=load_mount_correction(root)
    provenance=json.loads((modeldir/'PROVENANCE.json').read_text())
    previous=provenance.get('hand_mount_correction')
    if previous:
        if previous['revision']==config['revision']:
            if previous.get('configuration') != config:
                raise ValueError('Hand mounting configuration changed without a new revision; use a new revision and rebuild from source')
            return {'changed':False,'revision':config['revision']}
        raise ValueError('Different prior hand correction; rebuild from original source instead of composing blindly')
    tree=ET.parse(modeldir/'g1_move.urdf')
    inertia=ET.parse(modeldir/'inertial_candidate.urdf')
    geometry=json.loads((modeldir/'collision_geometry.json').read_text())
    ip=json.loads((modeldir/'inertial_candidate_provenance.json').read_text())
    def write_origin(element,transform):
        element.set('xyz',' '.join(format(float(v),'.17g') for v in transform[:3,3]))
        element.set('rpy',' '.join(format(float(v),'.17g') for v in _rpy(transform[:3,:3])))
    for side in ('left','right'):
        name=side+'_rh56h1_collision_link';link=tree.find("link[@name='%s']"%name)
        origin=link.find('visual/origin');old=_origin(origin)
        corrected=correct_transform(old,config,side);write_origin(origin,corrected)
        vertices=read_stl_vertices(modeldir/'meshes'/('rh56h1_'+side+'.stl'))*.001
        transformed=vertices@corrected[:3,:3].T+corrected[:3,3]
        low,high=transformed.min(0)-.015,transformed.max(0)+.015
        center=(low+high)/2;size=high-low
        collision=link.find('collision');ct=np.eye(4);ct[:3,3]=center;write_origin(collision.find('origin'),ct)
        collision.find('geometry/box').set('size',' '.join(map(str,size)))
        geometry['links'][name]={'kind':'rh56h1_CAD_envelope','boxes':[{'center':center.tolist(),'size':size.tolist(),'rpy':[0.,0.,0.]}],
                                  'spheres':box_spheres(center,size)}
        palm=tree.find("joint[@name='%s_hand_palm_joint']/origin"%side)
        write_origin(palm,correct_transform(_origin(palm),config,side))
        mount=inertia.find("joint[@name='%s_rh56h1_mount_joint']/origin"%side)
        im=correct_transform(_origin(mount),config,side);write_origin(mount,im)
        hand=provenance['hands'][side]
        hand['visual_mount_before_clocking']=hand['visual_mount']
        hand['visual_mount']={'xyz':corrected[:3,3].tolist(),'rotation':corrected[:3,:3].tolist(),'rpy':_rpy(corrected[:3,:3])}
        hand['envelope_center_in_wrist_m']=center.tolist();hand['envelope_size_m']=size.tolist()
        hand['mount_orientation_status']='user_confirmed_visual_clocking; not external metrology calibration'
        load=ip['hands'][side]
        load['wrist_to_hand_before_clocking']=load['wrist_to_hand']
        load['wrist_to_hand']={'xyz_m':im[:3,3].tolist(),'rpy_rad':_rpy(im[:3,:3])}
        load['com_in_wrist_m_after_clocking']=(im[:3,:3]@np.array(load['com_in_hand_base_m'])+im[:3,3]).tolist()
    correction={'revision':config['revision'],'configuration':config,
                'basis':'User confirmed thumbs-forward visual candidate: left -90 deg, right +90 deg around wrist +X at mating disk.',
                'verified':False,'scope':'fixed installation correction only; joint readings/zero offsets and mass/inertia numbers unchanged'}
    provenance['hand_mount_correction']=correction;ip['hand_mount_correction']=correction
    ip['historical_coordinate_alignment_note']='Source coordinate_alignment describes pre-clocking assumption; current fixed mounts are in hands.wrist_to_hand and hand_mount_correction.'
    provenance['changes'].append('Applied user-confirmed wrist-disk clocking to hand visual, full-mesh envelope, palm/TCP chain and separate inertial mount; verification flags remain false.')
    provenance['collision_spheres']=sum(len(v['spheres']) for v in geometry['links'].values())
    geometry['hand_mount_revision']=config['revision']
    ET.indent(tree);tree.write(modeldir/'g1_move.urdf',encoding='unicode',xml_declaration=True)
    ET.indent(inertia);inertia.write(modeldir/'inertial_candidate.urdf',encoding='unicode',xml_declaration=True)
    for path,data in [('collision_geometry.json',geometry),('PROVENANCE.json',provenance),('inertial_candidate_provenance.json',ip)]:
        (modeldir/path).write_text(json.dumps(data,indent=2)+'\n')
    return {'changed':True,'revision':config['revision'],'collision_spheres':provenance['collision_spheres']}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();root=args.root.resolve();modeldir=root/'models';meshes=modeldir/'meshes'
    from g1_move.hand_mount import load_mount_correction
    mount_config=load_mount_correction(root)
    previous_path=modeldir/'PROVENANCE.json'
    if previous_path.exists():
        previous=json.loads(previous_path.read_text()).get('hand_mount_correction')
        if (previous and previous['revision']==mount_config['revision']
                and previous.get('configuration')!=mount_config):
            raise ValueError('Hand mounting configuration changed without a new revision; update the revision before rebuilding')
    meshes.mkdir(parents=True,exist_ok=True);(root/'config').mkdir(parents=True,exist_ok=True)
    source_urdf=SOURCE/'laptop/ros_packages/g1_d_description/g1_d_ros.urdf'
    shutil.copy2(source_urdf,modeldir/'source_g1_d_ros.urdf')
    tree=ET.parse(source_urdf).getroot();tree.set('name','g1_move_rh56h1_unverified')
    source_joint={j.get('name'):j for j in tree.findall('joint')}
    legacy={l.get('name') for l in tree.findall('link') if any(f'_hand_{finger}' in l.get('name') for finger in ('thumb','index','middle'))}
    legacy.add('left_rh56h1_collision_link')
    for child in list(tree):
        if child.tag=='mujoco' or (child.tag=='link' and child.get('name') in legacy) or (child.tag=='joint' and (child.find('parent').get('link') in legacy or child.find('child').get('link') in legacy)):
            tree.remove(child)
    # Preserve named palm frames and inherited TCP exactly; strip three-finger meshes and inertias.
    for side in ('left','right'):
        palm=tree.find(f"link[@name='{side}_hand_palm_link']")
        for c in list(palm): palm.remove(c)
    if tree.find("link[@name='right_grasp_tcp']") is None:
        ET.SubElement(tree,'link',name='right_grasp_tcp')
        tcp=ET.SubElement(tree,'joint',name='right_grasp_tcp_joint',type='fixed')
        ET.SubElement(tcp,'parent',link='right_hand_palm_link');ET.SubElement(tcp,'child',link='right_grasp_tcp')
        ET.SubElement(tcp,'origin',xyz='0.142 0.066 -0.026',rpy='0 0 0')
    copied=[]
    for mesh in tree.findall('.//mesh'):
        filename=Path(mesh.get('filename')).name
        shutil.copy2(MESH_SOURCE/filename,meshes/filename)
        mesh.set('filename','meshes/'+filename)
        if filename not in copied: copied.append(filename)
    # Source URDF omitted collision on the telescoping stages: restore full visual meshes as collision.
    for name in ('LZ_mt_Link','LZ_it_Link'):
        link=tree.find(f"link[@name='{name}']")
        if not link.findall('collision'):
            c=copy.deepcopy(link.find('visual'));c.tag='collision'
            for material in c.findall('material'): c.remove(material)
            link.append(c)
    # Use each side's actual supplied STEP-derived STL and its existing visual mount.
    # Unlike the load candidate, these STL roots have different origins on left/right.
    hand_params={
        'left':{'xyz':[.1448284,-.05033862,-.16058427], 'rotation':[[0,0,-1],[1,0,0],[0,-1,0]],'rpy':[-math.pi/2,0,math.pi/2]},
        'right':{'xyz':[.1448283988661,.05033862242980001,-.06058426996810002], 'rotation':[[0,0,-1],[-1,0,0],[0,1,0]],'rpy':[math.pi/2,0,-math.pi/2]}}
    hand_report={}
    for side,params in hand_params.items():
        file=f'rh56h1_{side}.stl';shutil.copy2(CAD_SOURCE/file,meshes/file);copied.append(file)
        vertices=read_stl_vertices(meshes/file)*.001
        rotation=np.array(params['rotation'],dtype=float)
        transformed=vertices@rotation.T+np.array(params['xyz'])
        low,high=transformed.min(0)-.015,transformed.max(0)+.015
        center=(low+high)/2;size=high-low
        # Envelope frame coincides with wrist frame; explicitly named as collision envelope.
        link=ET.SubElement(tree,'link',name=f'{side}_rh56h1_collision_link')
        visual=ET.SubElement(link,'visual');ET.SubElement(visual,'origin',xyz=' '.join(map(str,params['xyz'])),rpy=' '.join(map(str,params['rpy'])))
        ET.SubElement(ET.SubElement(visual,'geometry'),'mesh',filename='meshes/'+file,scale='.001 .001 .001')
        ET.SubElement(ET.SubElement(visual,'material',name=side+'_rh56h1'),'color',rgba='.65 .65 .68 1')
        collision=ET.SubElement(link,'collision');ET.SubElement(collision,'origin',xyz=' '.join(map(str,center)),rpy='0 0 0')
        ET.SubElement(ET.SubElement(collision,'geometry'),'box',size=' '.join(map(str,size)))
        joint=ET.SubElement(tree,'joint',name=f'{side}_rh56h1_collision_joint',type='fixed')
        ET.SubElement(joint,'parent',link=side+'_wrist_yaw_link');ET.SubElement(joint,'child',link=side+'_rh56h1_collision_link');ET.SubElement(joint,'origin',xyz='0 0 0',rpy='0 0 0')
        hand_report[side]={'stl_source':str(CAD_SOURCE/file),'visual_mount':params,'envelope_center_in_wrist_m':center.tolist(),'envelope_size_m':size.tolist(),'padding_per_side_m':.015,'scope':'Supplied fixed CAD posture plus 15 mm padding; not certified to cover arbitrary finger articulation.','verified':False}
    # Keep the numeric mass candidate separately; the planner does not load dynamics.
    shutil.copy2(SOURCE/'data/gravity_model/rh56h1_working_model_20261014/g1d_rh56h1.urdf',modeldir/'inertial_candidate.urdf')
    shutil.copy2(SOURCE/'config/rh56h1_load_model.json',modeldir/'inertial_candidate_provenance.json')
    shutil.copy2(SOURCE/'data/gravity_model/official_sources/LICENSE.unitree_ros',modeldir/'LICENSE.unitree_ros')
    shutil.copy2(SOURCE/'laptop/ros_packages/g1_d_description/package.xml',modeldir/'source_package.xml')
    ET.indent(tree);ET.ElementTree(tree).write(modeldir/'g1_move.urdf',encoding='unicode',xml_declaration=True)
    geometry={'schema_version':1,'method':'complete_mesh_AABB_cell_cover','cell_max_edge_m':.055,'sphere_padding_m':.002,'links':{},'self_collision_exclusions':[]}
    for link in tree.findall('link'):
        boxes=[primitive_box(c,modeldir) for c in link.findall('collision')]
        if not boxes: continue
        spheres=[]
        for box in boxes:
            # primitive_box center already includes origin, but cell orientations must rotate.
            rotation=_rotation_rpy(box['rpy'])
            for sphere in box_spheres([0,0,0],box['size']):
                sphere['center']=(rotation@np.array(sphere['center'])+np.array(box['center'])).tolist();spheres.append(sphere)
        geometry['links'][link.get('name')]={'kind':'rh56h1_CAD_envelope' if 'rh56h1' in link.get('name') else 'source_collision_bounds','boxes':boxes,'spheres':spheres}
    coll=set(geometry['links']);pairs={}
    for joint in tree.findall('joint'):
        a,b=joint.find('parent').get('link'),joint.find('child').get('link')
        if a in coll and b in coll: pairs[tuple(sorted([a,b]))]='direct parent/child joint or fixed attachment'
    # Telescopic stages overlap by construction at all permitted column extension values.
    for a,b in itertools.combinations(['LZ_ot_Link','LZ_mt_Link','LZ_it_Link','Pitching_Link'],2):
        pairs[tuple(sorted([a,b]))]='explicit telescopic column assembly; nested tubes and terminal bracket'
    # Torso shell encloses its own logo/head attachments; these are one rigid assembly.
    for a,b in itertools.combinations(['torso_link','logo_link','head_link'],2):
        pairs[tuple(sorted([a,b]))]='explicit rigid torso/logo/head assembly'
    # Narrow, explicitly reviewed model assumptions for interleaved wrist housings.
    # Do not copy the broad source ACM; these exact mechanical interfaces are recorded.
    for side in ('left','right'):
        for a,b in [('elbow_link','wrist_pitch_link'),('wrist_roll_link','wrist_yaw_link')]:
            pairs[tuple(sorted([side+'_'+a,side+'_'+b]))]='explicit compact wrist housing interface; exact source G1_D.srdf pair is Never; unverified conservative-envelope assumption'
        pairs[tuple(sorted([side+'_wrist_pitch_link',side+'_rh56h1_collision_link']))]='explicit distal wrist/flange interface: RH56H1 15 mm proximal envelope padding overlaps wrist pitch housing; unverified fixed-CAD-posture assumption'
    pairs[tuple(sorted(['LZ_it_Link','Yaw_Link']))]='explicit column terminal/tilt bracket interface via fixed Pitching_Link; unverified conservative-envelope assumption'
    geometry['self_collision_exclusions']=[{'links':list(pair),'reason':reason,'verified':False} for pair,reason in sorted(pairs.items())]
    (modeldir/'collision_geometry.json').write_text(json.dumps(geometry,indent=2)+'\n')
    left=[f'left_{s}_joint' for s in ARM_SUFFIXES];right=[f'right_{s}_joint' for s in ARM_SUFFIXES]
    station_defaults={'Left_Wheel_Joint':0.,'Right_Wheel_Joint':0.,'LZ_mt_Joint':.075,'LZ_it_Joint':.075}
    station={'schema_version':1,'station_id':'two_tables_column_150mm_candidate','station_verified':False,'column_raise_m':.15,
             'joint_positions':station_defaults,'measured_joints':[],
             'joint_provenance':{name:{'source':'explicit station assumption, not encoder feedback','verified':False,'unit':'m' if name.startswith('LZ_') else 'rad'} for name in station_defaults},
             'column_note':'Total 0.15 m extension divided equally across two prismatic stages (0.075 m each); confirm onsite. Wheels set to parked reference orientation, not measured.'}
    if not (root/'config/station.json').exists():
        (root/'config/station.json').write_text(json.dumps(station,indent=2)+'\n')
    limits={j:[float(source_joint[j].find('limit').get('lower')),float(source_joint[j].find('limit').get('upper'))] for j in left}
    model={'schema_version':1,'model_id':'g1d_rh56h1_left7_candidate_v1','urdf_path':'models/g1_move.urdf','collision_geometry_path':'models/collision_geometry.json','station_path':'config/station.json',
           'base_link':'torso_link','tool_link':'left_grasp_tcp','joint_names':left,'joint_limits':limits,
           'velocity_limits':{j:.25 for j in left},'urdf_velocity_limits':{j:float(source_joint[j].find('limit').get('velocity')) for j in left},
           'planning_acceleration_limit':.5,'planning_jerk_limit':2.,
           'default_joint_position':[-.45,.8,0.,.8,0.,0.,0.],
           'fixed_joint_defaults':station_defaults,'observed_fixed_joint_names':right+['Yaw_Joint','torso_Joint'],
           'measured_required_joints':left+right+['Yaw_Joint','torso_Joint'],
           'model_verified':False,'tcp_verified':False,'station_verified':False,'collision_verified':False,
           'tcp':{'parent':'left_hand_palm_link','xyz_m':[.142,-.066,.026],'rpy_rad':[0.,0.,0.],'status':'inherited_unverified'},
           'hand_geometry':'fixed supplied RH56H1 CAD posture plus 15 mm padding; onsite finger-posture envelope confirmation required',
           'dynamics':{'candidate_path':'models/inertial_candidate.urdf','model_verified':False,'gravity_frame_verified':False,'load_dynamics':False,'torque_compensation_enabled':False},
           'limits_note':'URDF position bounds preserved. 0.25 rad/s velocity, 0.5 rad/s^2 acceleration and 2 rad/s^3 jerk are conservative planning caps, not measured actuator guarantees.'}
    model_path = root/'config/model.json'
    if model_path.exists():
        model = json.loads(model_path.read_text())
    model['geometry_revision']=mount_config['revision']
    model['model_id']='g1d_rh56h1_left7_candidate_'+mount_config['revision']
    model_path.write_text(json.dumps(reset_model_verification(model),indent=2)+'\n')
    scene_source=SOURCE/'tracks/predecessor_anygrasp/runtime/config/active_geometry.json';old_scene=json.loads(scene_source.read_text())
    scene={'schema_version':1,'revision':1,'frame':'torso_link','onsite_verified':False,'source':str(scene_source),'boxes':[]}
    for key in ('work_table','support_table'):
        b=old_scene[key];yaw=b['yaw_rad'];scene['boxes'].append({'name':key,'position':b['center_xyz_m'],'size':b['size_xyz_m'],'quaternion_xyzw':[0.,0.,math.sin(yaw/2),math.cos(yaw/2)]})
    if not (root/'config/scene.json').exists():
        (root/'config/scene.json').write_text(json.dumps(scene,indent=2)+'\n')
    positions=dict(station_defaults);positions.update(zip(left,model['default_joint_position']));positions.update(zip(right,[-.45,-.8,0.,.8,0.,0.,0.]));positions.update({'Yaw_Joint':0.,'torso_Joint':0.})
    offline={'schema_version':1,'provenance':'offline','captured_at':'2026-10-19T00:00:00Z','joint_positions':positions,'measured_joints':[],
             'source':'Synthetic offline preview pose; arm and waist values are not robot measurements. Station joint defaults are explicit assumptions.'}
    if not (root/'config/offline_state.json').exists():
        (root/'config/offline_state.json').write_text(json.dumps(offline,indent=2)+'\n')
    provenance={'schema_version':1,'source_urdf':str(source_urdf),'mesh_source':str(MESH_SOURCE),'copied_mesh_files':copied,'hands':hand_report,
                'licenses':{'unitree_upstream':'Local evidence identifies BSD-3-Clause; preserved LICENSE.unitree_ros.','local_ros_wrapper':'Local package.xml declares Apache-2.0, copied as source_package.xml.','rh56h1_cad':'User-provided STEP-derived STL; redistribution permission not established. Local use only pending rights review.'},
                'changes':['Removed legacy three-finger links/visuals; kept palm/TCP frames unchanged.','Added both RH56H1 CAD visuals and padded AABB collision envelopes.','Restored collision meshes for LZ_mt_Link and LZ_it_Link.','Retained full robot link geometry; no torso/right-arm collision omission.','Mass candidate separate; not used by planner or torque control.'],
                'collision_links':len(geometry['links']),'collision_spheres':sum(len(v['spheres']) for v in geometry['links'].values()),'model_verified':False,'tcp_verified':False,'station_verified':False}
    (modeldir/'PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
    apply_mount_correction_to_resources(root)
    print(json.dumps({'urdf':str(modeldir/'g1_move.urdf'),'collision_links':provenance['collision_links'],'collision_spheres':provenance['collision_spheres'],'mesh_files':len(copied)},indent=2))

if __name__=='__main__':main()
