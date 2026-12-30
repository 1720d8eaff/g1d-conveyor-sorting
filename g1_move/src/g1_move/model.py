"""Portable URDF FK, geometry preview, and cuRobo 2 robot snapshots.

No ROS, torch, CUDA, or hardware access. All public poses use xyzw quaternions.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def _path(model, value):
    p = Path(value)
    return p if p.is_absolute() else Path(model['_project_root']) / p


def load_model(root=None, group='left_arm', payload=None):
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    model = json.loads((root / 'config/model.json').read_text())
    from .joints import GROUPS
    if group not in GROUPS: raise ValueError(f'Unknown planning group: {group}')
    tree = ET.parse(root / model['urdf_path'])
    movable = {j.get('name'):j for j in tree.findall('joint') if j.get('type') != 'fixed'}
    model['group'] = group
    initial_defaults=dict(zip(model['joint_names'],model['default_joint_position']))
    initial_defaults.update({n.replace('left_','right_'):v*(-1 if 'roll' in n else 1) for n,v in list(initial_defaults.items())})
    initial_defaults.update({'Yaw_Joint':0.,'torso_Joint':0.})
    model['joint_names'] = list(GROUPS[group])
    model['observed_fixed_joint_names'] = [n for n in model['measured_required_joints'] if n not in model['joint_names']]
    model['all_joint_limits'] = {n:[float(j.find('limit').get('lower')),float(j.find('limit').get('upper'))] for n,j in movable.items() if j.find('limit') is not None}
    model['joint_limits'] = {n:model['all_joint_limits'][n] for n in model['joint_names']}
    caps=json.loads((root/'config/teleop.json').read_text()) if (root/'config/teleop.json').exists() else {'arms':{'velocity_rad_s':.15},'waist':{'velocity_rad_s':.075}}
    arm_cap=float(caps['arms']['velocity_rad_s']);waist_cap=float(caps['waist']['velocity_rad_s'])
    if not (0<arm_cap<=.15 and 0<waist_cap<=.075): raise ValueError('Planning speed caps exceed authorized board limits')
    model['velocity_limits'] = {n:waist_cap if n in ('Yaw_Joint','torso_Joint') else arm_cap for n in model['joint_names']}
    model['urdf_velocity_limits'] = {n:float(movable[n].find('limit').get('velocity')) for n in model['joint_names']}
    defaults = initial_defaults
    model['default_joint_position'] = [defaults[n] for n in model['joint_names']]
    if group != 'left_arm':
        revision = model.get('geometry_revision', 'v1')
        model['model_id'] = 'g1d_rh56h1_' + group + '_candidate_' + revision
    if group in ('waist','upper_body'): model['base_link'] = 'AGV_link'
    model['tool_link'] = 'right_grasp_tcp' if group == 'right_arm' else 'left_grasp_tcp'
    if group == 'right_arm':
        tcp = next(j for j in tree.findall('joint') if j.find('child').get('link')=='right_grasp_tcp')
        model['tcp'] = {'parent':tcp.find('parent').get('link'),'xyz_m':_xyz(tcp.find('origin').get('xyz')).tolist(),'rpy_rad':_xyz(tcp.find('origin').get('rpy')).tolist(),'status':'mirrored_candidate_unverified'}
    model['payload'] = validate_payload(payload)
    geometry = json.loads((root / model['collision_geometry_path']).read_text())
    station = json.loads((root / model['station_path']).read_text())
    if set(station['joint_positions']) != set(model['fixed_joint_defaults']):
        raise ValueError('Station joint names do not match model station defaults')
    model['fixed_joint_defaults'] = dict(station['joint_positions'])
    model['station_verified'] = bool(model['station_verified'] and station['station_verified'])
    model['_project_root'] = str(root.resolve())
    refresh_model_signature(root,model)
    return model


def _xyz(text, default='0 0 0'):
    return np.asarray([float(v) for v in (text or default).split()],dtype=float)


def _rotation_rpy(rpy):
    r,p,y = rpy
    cr,sr,cp,sp,cy,sy = math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                     [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])


def _origin(element):
    t = np.eye(4)
    if element is not None:
        t[:3,3] = _xyz(element.get('xyz'))
        t[:3,:3] = _rotation_rpy(_xyz(element.get('rpy')))
    return t


def _joint_transform(joint, value):
    transform = _origin(joint.find('origin'))
    kind = joint.get('type')
    if kind == 'fixed': return transform
    axis_node = joint.find('axis')
    axis = _xyz(axis_node.get('xyz') if axis_node is not None else '1 0 0')
    axis /= np.linalg.norm(axis)
    delta = np.eye(4)
    if kind == 'prismatic': delta[:3,3] = axis * value
    elif kind in ('revolute','continuous'):
        x,y,z = axis
        skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        delta[:3,:3] = np.eye(3) + math.sin(value)*skew + (1-math.cos(value))*(skew@skew)
    else: raise ValueError(f'Unsupported joint type: {kind}')
    return transform @ delta


def quaternion_xyzw(rotation):
    """Stable matrix-to-quaternion conversion, including rotations near pi."""
    m = np.asarray(rotation,dtype=float)[:3,:3]
    trace = np.trace(m)
    if trace > 0:
        s = math.sqrt(trace + 1.) * 2
        q = [(m[2,1]-m[1,2])/s,(m[0,2]-m[2,0])/s,(m[1,0]-m[0,1])/s,s/4]
    else:
        i = int(np.argmax(np.diag(m))); j=(i+1)%3; k=(i+2)%3
        s = math.sqrt(max(0.,1.+m[i,i]-m[j,j]-m[k,k]))*2
        q = [0.,0.,0.,0.];q[i]=s/4;q[j]=(m[j,i]+m[i,j])/s;q[k]=(m[k,i]+m[i,k])/s;q[3]=(m[k,j]-m[j,k])/s
    q = np.asarray(q);q /= np.linalg.norm(q)
    if q[3] < 0: q = -q
    return q.tolist()


def _rpy(rotation):
    m=rotation
    return [math.atan2(m[2,1],m[2,2]), math.atan2(-m[2,0],math.hypot(m[0,0],m[1,0])),math.atan2(m[1,0],m[0,0])]


def _resolve_joints(model, joints, active_required=True):
    if isinstance(joints,dict) and 'joint_positions' in joints: joints=joints['joint_positions']
    values = dict(model['fixed_joint_defaults'])
    if not isinstance(joints,dict):
        if len(joints) != len(model['joint_names']): raise ValueError('Expected seven active joint positions' if len(model['joint_names'])==7 else 'Active joint position count mismatch')
        joints = dict(zip(model['joint_names'],joints))
    for name, configured in model['fixed_joint_defaults'].items():
        if name in joints and (not isinstance(joints[name], (int,float)) or abs(joints[name]-configured)>1e-9):
            raise ValueError(f'Supplied station joint disagrees with explicit configuration: {name}')
    values.update(joints)
    required = list(model['measured_required_joints']) if active_required else list(model['observed_fixed_joint_names'])
    missing=[name for name in required if name not in values]
    if missing: raise ValueError('Missing measured joint positions: '+', '.join(missing))
    for name,value in values.items():
        if not isinstance(value,(float,int)) or isinstance(value,bool) or not math.isfinite(value):
            raise ValueError(f'Invalid joint value: {name}')
    for joint in ET.parse(_path(model,model['urdf_path'])).findall('joint'):
        name = joint.get('name')
        if joint.get('type') in ('revolute','prismatic') and name in values:
            limit = joint.find('limit')
            if limit is not None and not float(limit.get('lower')) - 1e-7 <= values[name] <= float(limit.get('upper')) + 1e-7:
                raise ValueError(f'Joint position outside URDF limits: {name}')
    return values


def link_transforms(model, joints):
    values = _resolve_joints(model,joints)
    tree=_tree(model)
    graph={link.get('name'):[] for link in tree.findall('link')}
    for joint in tree.findall('joint'):
        parent,child=joint.find('parent').get('link'),joint.find('child').get('link')
        if joint.get('type')!='fixed' and joint.get('name') not in values:
            raise ValueError(f'Missing joint position: {joint.get("name")}')
        transform=_joint_transform(joint,values.get(joint.get('name'),0.))
        graph[parent].append((child,transform));graph[child].append((parent,np.linalg.inv(transform)))
    transforms={model['base_link']:np.eye(4)};queue=[model['base_link']]
    for parent in queue:
        for child,transform in graph[parent]:
            if child not in transforms:
                transforms[child]=transforms[parent]@transform;queue.append(child)
    if set(transforms)!=set(graph): raise ValueError('URDF contains a disconnected link')
    return transforms


def forward_kinematics(model, joints):
    # Left-arm-only requests are sufficient for torso-relative TCP FK. Other values
    # do not affect this chain; geometry/snapshot calls still require observed joints.
    if not isinstance(joints,dict):
        if len(joints) != len(model['joint_names']): raise ValueError('Expected seven active joint positions' if len(model['joint_names'])==7 else 'Active joint position count mismatch')
        joints=dict(zip(model['joint_names'],joints))
    if 'joint_positions' in joints: joints=joints['joint_positions']
    missing=[n for n in model['joint_names'] if n not in joints]
    if missing: raise ValueError('Missing active joint positions: '+', '.join(missing))
    filled={n:0. for n in model['observed_fixed_joint_names']};filled.update(joints)
    transform=link_transforms(model,filled)[model['tool_link']]
    return {'position':transform[:3,3].tolist(),'quaternion_xyzw':quaternion_xyzw(transform[:3,:3])}


def web_geometry(model, joints):
    transforms=link_transforms(model,joints)
    geometry=_geometry(model)
    tree=_tree(model)
    parent_map={j.find('child').get('link'):j.find('parent').get('link') for j in tree.findall('joint')}
    links=[{'name':name,'position':t[:3,3].tolist(),'quaternion_xyzw':quaternion_xyzw(t[:3,:3]),'parent':parent_map.get(name)} for name,t in transforms.items()]
    boxes=[];spheres=[]
    for link,data in geometry['links'].items():
        transform=transforms[link]
        color='#f3b65b' if 'rh56h1' in link else '#6aaad0' if link.startswith('left_') else '#98a7b2'
        for index,box in enumerate(data['boxes']):
            pose=transform@_origin(ET.Element('origin',xyz=' '.join(map(str,box['center'])),rpy=' '.join(map(str,box.get('rpy',[0,0,0])))))
            boxes.append({'name':f'{link}_{index}','link':link,'position':pose[:3,3].tolist(),'size':box['size'],'quaternion_xyzw':quaternion_xyzw(pose[:3,:3]),'color':color,'kind':data['kind']})
        for sphere in data['spheres']:
            spheres.append({'link':link,'position':(transform[:3,:3]@np.array(sphere['center'])+transform[:3,3]).tolist(),'radius':sphere['radius']})
    segments=[{'from':transforms[p][:3,3].tolist(),'to':transforms[c][:3,3].tolist(),'link':c} for c,p in parent_map.items()]
    return {'frame':model['base_link'],'tool':forward_kinematics(model,joints),'links':links,'boxes':boxes,'spheres':spheres,'segments':segments,'representation':'conservative_collision_envelopes','model_verified':model['model_verified']}


def build_curobo_config(model, fixed_joints, output_dir):
    """Emit cuRobo V2 config and full robot snapshot, rooted at torso_link.

    Right arm and waist MUST be supplied from the planning state. Lower ancestors
    are reversed after freezing, so they remain collision geometry in torso frame.
    The returned JSON file is also valid YAML and can be passed to RobotCfg.
    """
    values=_resolve_joints(model,fixed_joints,active_required=False)
    tree=_tree(model)
    graph={l.get('name'):[] for l in tree.findall('link')}
    for j in tree.findall('joint'):
        a,b=j.find('parent').get('link'),j.find('child').get('link')
        graph[a].append((b,j,False));graph[b].append((a,j,True))
    snapshot=ET.Element('robot',name='g1_move_snapshot')
    for l in tree.findall('link'): snapshot.append(copy.deepcopy(l))
    seen={model['base_link']};queue=[model['base_link']]
    for a in queue:
        for b,source,reverse in graph[a]:
            if b in seen: continue
            seen.add(b);queue.append(b);j=copy.deepcopy(source)
            j.find('parent').set('link',a);j.find('child').set('link',b)
            active=j.get('name') in model['joint_names']
            if active and reverse: raise ValueError('Active joint unexpectedly reversed')
            if not active:
                name=j.get('name')
                if j.get('type')!='fixed' and name not in values: raise ValueError(f'Missing fixed joint: {name}')
                t=_joint_transform(source,values.get(name,0.))
                if reverse: t=np.linalg.inv(t)
                for element in list(j):
                    if element.tag not in ('parent','child'): j.remove(element)
                ET.SubElement(j,'origin',xyz=' '.join(format(x,'.17g') for x in t[:3,3]),rpy=' '.join(format(x,'.17g') for x in _rpy(t[:3,:3])))
                j.set('type','fixed')
            else:
                # Planning speed caps are explicit operational limits, not 37 rad/s URDF motor maxima.
                j.find('limit').set('velocity',str(model['velocity_limits'][j.get('name')]))
            snapshot.append(j)
    # Absolute mesh paths are runtime-only; portable source URDF remains relative.
    for mesh in snapshot.findall('.//mesh'):
        p=Path(mesh.get('filename'))
        if not p.is_absolute(): mesh.set('filename',str((_path(model,model['urdf_path']).parent/p).resolve()))
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    urdf=output/'g1_move_snapshot.urdf';ET.indent(snapshot);ET.ElementTree(snapshot).write(urdf,encoding='unicode',xml_declaration=True)
    geometry=_geometry(model)
    names=list(geometry['links']);ignore={}
    for pair in geometry['self_collision_exclusions']:
        ignore.setdefault(pair['links'][0],[]).append(pair['links'][1])
    config={'robot_cfg':{'kinematics':{
        'format_version':2.,'urdf_path':str(urdf.resolve()),'asset_root_path':str(_path(model,model['urdf_path']).parent.resolve()),
        'base_link':model['base_link'],'tool_frames':[model['tool_link']],
        'collision_link_names':names,'collision_spheres':{n:geometry['links'][n]['spheres'] for n in names},
        'collision_sphere_buffer':0.,'self_collision_buffer':{n:0. for n in names},
        'self_collision_ignore':ignore,'mesh_link_names':[], 'lock_joints':{},
        'cspace':{'joint_names':model['joint_names'],'default_joint_position':model['default_joint_position'],
                  'null_space_weight':[1.]*len(model['joint_names']),'cspace_distance_weight':[1.]*len(model['joint_names']),
                  'max_acceleration':model['planning_acceleration_limit'],'max_jerk':model['planning_jerk_limit']}},'load_dynamics':False}}
    path=output/'robot_config.json';path.write_text(json.dumps(config,indent=2)+'\n')
    manifest={'model_id':model['model_id'],'model_signature':model.get('model_signature'),
              'fixed_joints':{k:values[k] for k in model['observed_fixed_joint_names']+list(model['fixed_joint_defaults'])},
              'source_model_verified':False,'tcp_verified':False,'load_dynamics':False,
              'snapshot_root':model['base_link'],'collision_links':len(names),'collision_spheres':sum(len(geometry['links'][n]['spheres']) for n in names)}
    (output/'snapshot_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return path


def collision_report(model, joints, scene=None):
    """Independent CPU sphere check for diagnostics, not an execution clearance.

    Exact Euclidean sphere/box signed separation is used for box obstacles. The
    spheres themselves are deliberately conservative box covers of source meshes.
    """
    import itertools
    geom=web_geometry(model,joints)
    raw=_geometry(model)
    exclusions={tuple(sorted(p['links'])) for p in raw['self_collision_exclusions']}
    groups={}
    for sphere in geom['spheres']: groups.setdefault(sphere['link'],[]).append(sphere)
    packed={name:(np.array([s['position'] for s in spheres]),np.array([s['radius'] for s in spheres])) for name,spheres in groups.items()}
    self_hits=[];world_hits=[]
    for a,b in itertools.combinations(packed,2):
        if tuple(sorted([a,b])) in exclusions: continue
        pa,ra=packed[a];pb,rb=packed[b]
        distance=np.linalg.norm(pa[:,None,:]-pb[None,:,:],axis=-1)-ra[:,None]-rb[None,:]
        gap=float(distance.min())
        if gap < 0: self_hits.append({'links':[a,b],'penetration_m':-gap})
    if scene is not None:
        if scene.get('frame')!=model['base_link']: raise ValueError('Scene frame mismatch')
        for box in scene.get('boxes',[]):
            x,y,z,w=box['quaternion_xyzw'];norm=math.sqrt(x*x+y*y+z*z+w*w)
            if not math.isfinite(norm) or norm<1e-9: raise ValueError('Invalid scene quaternion')
            x,y,z,w=x/norm,y/norm,z/norm,w/norm
            rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                               [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                               [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
            for name,(points,radius) in packed.items():
                local=(points-np.array(box['position']))@rotation
                delta=np.abs(local)-np.array(box['size'])/2
                signed=np.linalg.norm(np.maximum(delta,0),axis=-1)+np.minimum(np.max(delta,axis=-1),0)-radius
                gap=float(signed.min())
                if gap<0: world_hits.append({'link':name,'obstacle':box['name'],'penetration_m':-gap})
    return {'passed':not self_hits and not world_hits,'self_collisions':self_hits,'world_collisions':world_hits,
            'method':'CPU conservative sphere union; declared mechanical exclusions applied',
            'model_verified':False,'execution_clearance':False}


def validate_payload(payload):
    """An explicitly framed, rigid load; never infer live calibration from input flags."""
    if payload is None or payload == {}: return None
    from .core import vector, number
    if not isinstance(payload,dict): raise ValueError('payload must be an object')
    p=copy.deepcopy(payload)
    if p.get('attachment_link') not in ('left_grasp_tcp','right_grasp_tcp'):
        raise ValueError('payload attachment_link must name a grasp TCP')
    mass=number(p.get('mass_kg'),'mass_kg')
    if not 0 < mass <= 10: raise ValueError('payload mass must be in (0,10] kg')
    p['com_m']=vector(p.get('com_m'),3,'com_m')
    inertia=vector(p.get('inertia_kg_m2'),6,'inertia_kg_m2')
    xx,xy,xz,yy,yz,zz=inertia
    eig=np.linalg.eigvalsh([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])
    if eig.min()<=0 or eig.max()>sum(eig)-eig.max()+1e-10: raise ValueError('Invalid physical payload inertia')
    c=p.get('collision',{})
    center=vector(c.get('center_m'),3,'collision.center_m')
    size=vector(c.get('size_m'),3,'collision.size_m')
    if any(x<=0 or x>2 for x in size): raise ValueError('Invalid payload collision bounds')
    if any(abs(x-y)>z/2 for x,y,z in zip(p['com_m'],center,size)):
        raise ValueError('Payload COM outside declared collision bounds')
    p['collision']={'center_m':center,'size_m':size}
    p['verified']=False
    return p


def _tree(model):
    tree=ET.parse(_path(model,model['urdf_path'])).getroot()
    p=model.get('payload')
    if p and tree.find("link[@name='attached_payload']") is None:
        link=ET.SubElement(tree,'link',name='attached_payload')
        inertial=ET.SubElement(link,'inertial')
        ET.SubElement(inertial,'origin',xyz=' '.join(map(str,p['com_m'])),rpy='0 0 0')
        ET.SubElement(inertial,'mass',value=str(p['mass_kg']))
        ET.SubElement(inertial,'inertia',**dict(zip(('ixx','ixy','ixz','iyy','iyz','izz'),map(str,p['inertia_kg_m2']))))
        for tag in ('visual','collision'):
            shape=ET.SubElement(link,tag)
            ET.SubElement(shape,'origin',xyz=' '.join(map(str,p['collision']['center_m'])),rpy='0 0 0')
            ET.SubElement(ET.SubElement(shape,'geometry'),'box',size=' '.join(map(str,p['collision']['size_m'])))
        j=ET.SubElement(tree,'joint',name='attached_payload_joint',type='fixed')
        ET.SubElement(j,'parent',link=p['attachment_link']); ET.SubElement(j,'child',link='attached_payload')
        ET.SubElement(j,'origin',xyz='0 0 0',rpy='0 0 0')
    return tree


def _geometry(model):
    geometry=json.loads(_path(model,model['collision_geometry_path']).read_text())
    p=model.get('payload')
    if p:
        c=p['collision'];radius=float(np.linalg.norm(c['size_m'])/2)
        geometry['links']['attached_payload']={'kind':'declared_payload','boxes':[{'center':c['center_m'],'size':c['size_m']}], 'spheres':[{'center':c['center_m'],'radius':radius}]}
        # Only mechanically attached hand interfaces may overlap the held load.
        side=p['attachment_link'].split('_')[0]
        for link in (p['attachment_link'],side+'_rh56h1_collision_link',side+'_hand_palm_link'):
            geometry['self_collision_exclusions'].append({'links':['attached_payload',link]})
    return geometry


def transform_scene_for_model(scene, state, model):
    """Freeze obstacles in target frame using the current pose, before waist motion."""
    from .core import validate_scene
    validate_scene(scene)
    result=copy.deepcopy(scene)
    if scene['frame']==model['base_link']: return result
    transforms=link_transforms(model,state)
    if scene['frame'] not in transforms: raise ValueError('Unknown scene frame')
    t=transforms[scene['frame']]
    for b in result['boxes']:
        x,y,z,w=b['quaternion_xyzw']
        r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        b['position']=(t[:3,:3]@b['position']+t[:3,3]).tolist()
        b['quaternion_xyzw']=quaternion_xyzw(t[:3,:3]@r)
    result['frame']=model['base_link']
    result['frame_conversion']={'source_frame':scene['frame'],'method':'current_state_rigid_transform_frozen_for_plan','joint_positions':dict(state.get('joint_positions',state))}
    return result


def refresh_model_signature(root, model):
    """Re-sign effective station/model after explicit context overrides."""
    root=Path(root)
    content={'model':{k:v for k,v in model.items() if not k.startswith('_') and k!='model_signature'},
             'geometry':json.loads((root/model['collision_geometry_path']).read_text()),
             'urdf':(root/model['urdf_path']).read_text(),
             'inertial_candidate':(root/model['dynamics']['candidate_path']).read_text()}
    model['model_signature']=hashlib.sha256(json.dumps(content,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return model
