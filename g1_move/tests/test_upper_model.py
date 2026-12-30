import json
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from g1_move.model import load_model, link_transforms, forward_kinematics, build_curobo_config
from g1_move.core import validate_goal
ROOT=Path(__file__).resolve().parents[1]
Q=json.loads((ROOT/'config/offline_state.json').read_text())['joint_positions']

def test_all_groups_snapshot_fk_and_limits():
    for group,count in [('left_arm',7),('right_arm',7),('waist',2),('upper_body',16)]:
        model=load_model(ROOT,group=group)
        assert len(model['joint_names'])==count
        assert set(model['joint_limits'])==set(model['joint_names'])
        with tempfile.TemporaryDirectory() as d:
            cfg=json.loads(build_curobo_config(model,Q,d).read_text())['robot_cfg']['kinematics']
            assert len(cfg['cspace']['null_space_weight'])==count
            snapshot=dict(model,urdf_path=cfg['urdf_path'])
            for link,t in link_transforms(model,Q).items():
                np.testing.assert_allclose(t,link_transforms(snapshot,Q)[link],atol=1e-12)
            assert len(cfg['collision_link_names'])>=20
        if group in ('waist','upper_body'): assert model['base_link']=='AGV_link'

def test_root_tcp_changes_with_waist_and_bilateral_fk():
    m=load_model(ROOT,group='upper_body'); q=dict(Q,Yaw_Joint=.2)
    a,b=link_transforms(m,Q),link_transforms(m,q)
    for side in ('left','right'):
        assert not np.allclose(a[side+'_grasp_tcp'],b[side+'_grasp_tcp'])
    m=load_model(ROOT,group='right_arm')
    np.testing.assert_allclose(forward_kinematics(m,Q)['position'],link_transforms(m,Q)['right_grasp_tcp'][:3,3])

def test_joint_goal_is_exact_and_bounded():
    m=load_model(ROOT,group='waist')
    goal={'type':'joint','joint_positions':{n:Q[n] for n in m['joint_names']},'frame':'AGV_link'}
    assert validate_goal(goal,m)['type']=='joint'
    with pytest.raises(ValueError): validate_goal(dict(goal,joint_positions={'Yaw_Joint':999}),m)
    with pytest.raises(ValueError): validate_goal({'position':[0,0,0],'frame':'torso_link'},m)

def test_payload_is_in_snapshot_and_validated():
    p={'id':'test','attachment_link':'right_grasp_tcp','mass_kg':.1,'com_m':[0,0,0],
       'inertia_kg_m2':[.0001,0,0,.0001,0,.0001],
       'collision':{'center_m':[0,0,0],'size_m':[.04,.04,.04]},'verified':False}
    m=load_model(ROOT,group='right_arm',payload=p)
    with tempfile.TemporaryDirectory() as d:
        cfg=json.loads(build_curobo_config(m,Q,d).read_text())['robot_cfg']['kinematics']
        assert 'attached_payload' in cfg['collision_link_names']
        assert ET.parse(cfg['urdf_path']).find("link[@name='attached_payload']/inertial/mass").get('value')=='0.1'
    with pytest.raises(ValueError):load_model(ROOT,payload=dict(p,mass_kg=-1))
    with pytest.raises(ValueError):load_model(ROOT,payload=dict(p,attachment_link='imaginary'))

def test_scene_conversion_preserves_current_world_pose():
    from g1_move.model import transform_scene_for_model
    scene={'schema_version':1,'frame':'torso_link','revision':0,'onsite_verified':False,'boxes':[{'name':'box','position':[.4,0,0],'size':[.1,.1,.1],'quaternion_xyzw':[0,0,0,1]}]}
    model=load_model(ROOT,group='waist')
    converted=transform_scene_for_model(scene,Q,model)
    t=link_transforms(model,Q)['torso_link']
    np.testing.assert_allclose(converted['boxes'][0]['position'],(t@np.array([.4,0,0,1]))[:3])
    assert converted['frame']=='AGV_link' and scene['frame']=='torso_link'

def test_planner_joint_order_permutation_is_named_and_reversible():
    from g1_move.planner import joint_permutation
    model=['torso_Joint','Yaw_Joint'];solver=['Yaw_Joint','torso_Joint']
    to_solver,to_model=joint_permutation(model,solver)
    q=np.array([[.1,.2]])
    np.testing.assert_allclose(q[:,to_solver],[[.2,.1]])
    np.testing.assert_allclose(q[:,to_solver][:,to_model],q)
    with pytest.raises(ValueError):joint_permutation(model,['Yaw_Joint','Yaw_Joint'])

def test_station_refresh_changes_signature_and_caps_match_board():
    from g1_move.model import refresh_model_signature
    m=load_model(ROOT,group='upper_body');signature=m['model_signature']
    assert m['velocity_limits']['torso_Joint']==.075
    assert m['velocity_limits']['left_elbow_joint']==.15
    m['fixed_joint_defaults']['LZ_mt_Joint']=.08
    refresh_model_signature(ROOT,m)
    assert m['model_signature']!=signature

def test_goal_speed_scale_and_geometric_retime():
    from g1_move.planner import retime_for_board
    m=load_model(ROOT)
    goal={'position':[.4,0,.1],'speed_scale':.25}
    assert validate_goal(goal,m)['speed_scale']==.25
    for value in (0,-1,1.1,True,float('nan')):
        with pytest.raises(ValueError):validate_goal(dict(goal,speed_scale=value),m)
    q=np.array([m['default_joint_position'],m['default_joint_position']]);q[1,0]+=.05
    fast,_=retime_for_board(q,m['joint_names'],m,.1,speed_scale=1)
    slow,_=retime_for_board(q,m['joint_names'],m,.1,speed_scale=.25)
    assert slow['points'][-1]['time_from_start']>fast['points'][-1]['time_from_start']
    assert [x['positions'] for x in slow['points']]==[x['positions'] for x in fast['points']]
    with pytest.raises(ValueError):retime_for_board(q,m['joint_names'],m,.1,speed_scale=.00001)
