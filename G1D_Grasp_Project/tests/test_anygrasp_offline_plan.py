"""Real numerical boundary checks; no ROS services, robot or model invocation."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def mod():
    source = ROOT/'tools/offline/anygrasp_plan.py'
    assert source.is_file(), 'independent AnyGrasp planning reviewer missing'
    spec = importlib.util.spec_from_file_location('anygrasp_plan_under_test', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def replay():
    return dict(mode='service_replay',frame='color_optical_frame',units='metres',
        execution_allowed=False,response_validated=True,grasp_returned=True,
        service_response_received=True,response=dict(success=True,score=.1,pose=np.eye(4).tolist()))

def state(mod):
    return S(joint_state=S(name=mod.LEFT+['head_joint'],position=[0.]*7+[.3]))

def trajectory(mod,points):
    return S(joint_trajectory=S(joint_names=mod.LEFT, points=[S(positions=p) for p in points]),
             multi_dof_joint_trajectory=S(points=[]))

def test_historical_policy_uses_world_offset_and_taught_rotation_without_duplicate_offset(mod):
    r=replay(); r['response']['pose'][0][3]=.4
    c=dict(artifact_type='g1_left_grasp_manual_teach_calibration',frame_id='torso_link',tcp_link='left_grasp_tcp',
        source_anygrasp_position_m=[.1,.2,.3],endpoint_tcp_position_m_diagnostic=[.12,.19,.26],
        world_tcp_position_offset_m=[.02,-.01,-.04],endpoint_tcp_quaternion_xyzw=[0,0,0,1])
    camera=np.eye(4); camera[1,3]=.2
    out=mod.make_targets(r,camera,c)
    assert np.allclose(out['grasp'][:3,3],[.42,.19,-.04])
    assert np.allclose(out['pregrasp'][:3,3],[.42,.19,.01])
    assert np.allclose(out['grasp'][:3,:3],np.eye(3))
    assert np.allclose(out['candidate_a'][:3,1],[0,0,-1])

def test_validated_service_and_direct_sdk_keep_distinct_provenance(mod):
    r=replay(); r['response_validated']=False
    with pytest.raises(ValueError,match='validated'): mod.validate_replay(r)
    r=replay(); r.update(mode='offline_sdk_comparison',service_response_received=False,model_inference_verified=True,selected_observed_cloud_checks={'offline_usable':True})
    assert np.allclose(mod.validate_replay(r),np.eye(4))
    r['selected_observed_cloud_checks']['offline_usable']=False
    with pytest.raises(ValueError): mod.validate_replay(r)
    r['selected_observed_cloud_checks']['offline_usable']=True
    r['model_inference_verified']=False
    with pytest.raises(ValueError): mod.validate_replay(r)
    r=replay(); r['service_response_received']=False
    with pytest.raises(ValueError): mod.validate_replay(r)

def test_rejects_left_handed_or_nonfinite_pose(mod):
    for value in (-1.,float('nan')):
        r=replay(); r['response']['pose'][0][0]=value
        with pytest.raises(ValueError): mod.validate_replay(r)

def test_taught_start_preserves_other_joints_and_is_not_manual_endpoint(mod):
    s=state(mod); m=dict(artifact_type='g1_left_taught_motion',joint_names=mod.LEFT,taught_end_positions_rad=[.2]*7)
    got=mod.assumed_start(s,m)
    assert got.joint_state.position==[.2]*7+[.3]
    assert s.joint_state.position==[0.]*7+[.3]

def test_isolation_gate_rejects_real_domain_or_nonlocal_transport(mod):
    for env in ({},{'ROS_DOMAIN_ID':'0','ROS_LOCALHOST_ONLY':'1'},{'ROS_DOMAIN_ID':'91','ROS_LOCALHOST_ONLY':'0'}):
        with pytest.raises(RuntimeError): mod.guard(env)
    mod.guard({'ROS_DOMAIN_ID':'91','ROS_LOCALHOST_ONLY':'1'})

def test_joint_limits_and_wrist_constraint_cannot_be_silently_relaxed(mod):
    limits={name:(-1.,1.) for name in mod.LEFT}
    for values in ([.95]+[0.]*6,[0.]*6+[.2]):
        with pytest.raises(ValueError): mod.validate_joints(mod.LEFT,values,limits,(-.1,.1))

def test_trajectory_joint_seam_is_a_hard_gate(mod):
    with pytest.raises(ValueError,match='start'):
        mod.audit_trajectory(trajectory(mod,[[.3]*7,[.4]*7]),state(mod),np.eye(4),
            lambda s:np.eye(4),lambda s:None,{n:(-2.,2.) for n in mod.LEFT})

def test_collision_between_waypoints_is_detected(mod):
    def collision(s):
        if .02<s.joint_state.position[0]<.06: raise RuntimeError('intermediate collision')
    with pytest.raises(RuntimeError,match='intermediate collision'):
        mod.audit_trajectory(trajectory(mod,[[0.]*7,[.08]+[0.]*6]),state(mod),np.eye(4),
            lambda s:np.eye(4),collision,{n:(-2.,2.) for n in mod.LEFT})

def test_endpoint_fk_must_match_requested_target(mod):
    wrong=np.eye(4); wrong[0,3]=.02
    with pytest.raises(ValueError,match='endpoint'):
        mod.audit_trajectory(trajectory(mod,[[0.]*7,[.01]+[0.]*6]),state(mod),np.eye(4),
            lambda s:wrong,lambda s:None,{n:(-2.,2.) for n in mod.LEFT})

def test_inconsistent_historical_calibration_offset_rejected(mod):
    calibration=json.loads((ROOT/'data/references/left_grasp_manual_teach_calibration_20260909.json').read_text())
    calibration['world_tcp_position_offset_m'][0]+=.03
    with pytest.raises(ValueError,match='offset'):
        mod.make_targets(replay(),np.eye(4),calibration)


def test_partial_ik_result_preserves_seed_nonleft_and_extra_state(mod):
    seed=state(mod); seed.multi_dof_joint_state=S(frame='fixed_base'); seed.is_diff=True
    answer=S(joint_state=S(name=list(reversed(mod.LEFT)),position=[.7,.6,.5,.4,.3,.2,.1]))
    merged=mod.merge_ik_state(seed,answer)
    assert merged.joint_state.position==[.1,.2,.3,.4,.5,.6,.7,.3]
    assert merged.multi_dof_joint_state.frame=='fixed_base'
    assert merged.is_diff is False
    assert seed.joint_state.position==[0.]*7+[.3]
    assert answer.joint_state.name==list(reversed(mod.LEFT))


@pytest.mark.parametrize('defect',['missing_left','nonfinite_left','duplicate_left','changed_other','unknown_other','nonfinite_other'])
def test_ik_result_rejects_incomplete_or_changed_joint_context(mod,defect):
    answer=state(mod)
    if defect=='missing_left':
        answer.joint_state.name.pop(0);answer.joint_state.position.pop(0)
    elif defect=='nonfinite_left': answer.joint_state.position[0]=float('nan')
    elif defect=='duplicate_left': answer.joint_state.name[1]=answer.joint_state.name[0]
    elif defect=='changed_other': answer.joint_state.position[-1]=.4
    elif defect=='unknown_other': answer.joint_state.name[-1]='unknown_joint'
    else: answer.joint_state.position[-1]=float('inf')
    with pytest.raises(ValueError): mod.merge_ik_state(state(mod),answer)


def test_trajectory_rejects_historical_excessive_waypoint_reversal(mod):
    points=[[value]+[0.]*6 for value in (0.,.8,0.,.8,0.)]
    with pytest.raises(ValueError,match='detour'):
        mod.audit_trajectory(trajectory(mod,points),state(mod),np.eye(4),
            lambda s:np.eye(4),lambda s:None,{n:(-2.,2.) for n in mod.LEFT})


def test_combined_reversal_rejected_even_when_each_stage_is_monotonic(mod):
    pre=trajectory(mod,[[0.]*7,[.8]+[0.]*6])
    down=trajectory(mod,[[.8]+[0.]*6,[0.]*7])
    assert mod.require_detour_limit(pre)['maximum_joint_detour_rad']==0.
    assert mod.require_detour_limit(down)['maximum_joint_detour_rad']==0.
    with pytest.raises(ValueError,match='detour'): mod.require_detour_limit(pre,down)


def test_historical_detour_boundary_accepts_and_joint_order_is_name_based(mod):
    pre=trajectory(mod,[[0.]*7,[.6]+[0.]*6])
    down=trajectory(mod,[[0.]*6+[.6],[0.]*7])
    down.joint_trajectory.joint_names=list(reversed(mod.LEFT))
    metrics=mod.require_detour_limit(pre,down)
    assert metrics['maximum_joint_detour_rad']==pytest.approx(1.2)
    assert metrics['joint_detours_rad'][mod.LEFT[0]]==pytest.approx(1.2)
    assert metrics['joint_detours_rad'][mod.LEFT[1]]==0.


def test_historical_reference_is_explicit_and_uses_archived_tcp_not_model(mod):
    cal=json.loads((ROOT/'data/references/left_grasp_manual_teach_calibration_20260909.json').read_text())
    targets=mod.historical_targets(cal)
    assert np.allclose(targets['grasp'][:3,3],[.3021408971772454,.1793890435724622,-.05824937879163937])
    assert targets['pregrasp'][2,3]==pytest.approx(-.00824937879163937)
    assert 'camera_grasp' not in targets


def test_table_profile_checks_dimensions_and_does_not_promote_verification(mod):
    profile=json.loads((ROOT/'config/geometry/column_15cm_existing_tf_operator_confirmed.json').read_text())
    profile['verified']=False
    parsed=mod.table_spec(profile)
    assert parsed['size_xyz_m']==[.4,1.,.12]
    assert parsed['center_xyz_m']==[.48,0.,-.18]
    assert profile['verified'] is False
    for change in ({'size_xyz_m':[-.4,1.,.12]}, {'top_z_m':0.}, {'frame_id':'world'}):
        invalid=copy.deepcopy(profile);invalid['work_table'].update(change)
        with pytest.raises(ValueError): mod.table_spec(invalid)


def test_world_readback_resolves_object_pose_and_checks_preserved_obstacles(mod):
    def pose(x=0.,z=0.):
        return S(position=S(x=x,y=0.,z=z),orientation=S(x=0.,y=0.,z=0.,w=1.))
    obj=S(id='work_table',header=S(frame_id='world'),pose=pose(x=.48),
          primitives=[S(type=1,dimensions=[.4,1.,.12])],primitive_poses=[pose(z=-.18)],meshes=[],planes=[])
    spec={'id':'work_table','size_xyz_m':[.4,1.,.12],'center_xyz_m':[.48,0.,-.18],'frame_id':'torso_link'}
    actual=S(world=S(collision_objects=[obj,S(id='other')]))
    mod.verify_table_world(actual,spec,lambda frame:np.eye(4),preserved_ids=['other'])
    with pytest.raises(RuntimeError,match='disappeared'):
        mod.verify_table_world(actual,spec,lambda frame:np.eye(4),preserved_ids=['missing'])
    obj.primitive_poses[0].position.z=-.12
    with pytest.raises(RuntimeError,match='pose'):
        mod.verify_table_world(actual,spec,lambda frame:np.eye(4))


def test_candidate_table_profile_keeps_support_and_yaw(mod):
    profile=json.loads((ROOT/'config/geometry/onsite_20261012_two_layer_candidate_unverified.json').read_text())
    tables=mod.table_specs(profile)
    assert [t['id'] for t in tables]==['work_table','support_table']
    assert tables[1]['center_xyz_m']==[.565,0.,-.254]
    assert tables[0]['yaw_rad']==pytest.approx(.116)
    assert mod.table_matrix(tables[0])[1,0]==pytest.approx(.11574,abs=1e-6)
    profile['support_table']['yaw_rad']=float('nan')
    with pytest.raises(ValueError):mod.table_specs(profile)


def test_delayed_scene_visibility_waits_for_exact_geometry_and_rejects_timeout(mod):
    def pose(z):
        return S(position=S(x=.48,y=0.,z=z),orientation=S(x=0.,y=0.,z=0.,w=1.))
    spec=dict(id='work_table',size_xyz_m=[.4,1.,.12],center_xyz_m=[.48,0.,-.18])
    origin=S(position=S(x=0.,y=0.,z=0.),orientation=S(x=0.,y=0.,z=0.,w=1.))
    obj=S(id='work_table',header=S(frame_id='torso_link'),pose=origin,
        primitives=[S(type=1,dimensions=spec['size_xyz_m'])],primitive_poses=[pose(-.18)],meshes=[],planes=[])
    good=S(world=S(collision_objects=[obj]))
    stale=S(world=S(collision_objects=[]))
    updates=iter([stale,good]);pauses=[]
    actual,reads=mod.read_verified_tables(lambda:next(updates),[spec],lambda frame:np.eye(4),attempts=2,pause=pauses.append)
    assert actual is good and reads==2 and pauses==[.05]
    obj.primitive_poses[0].position.z=-.12
    with pytest.raises(RuntimeError,match='pose readback mismatch'):
        mod.read_verified_tables(lambda:good,[spec],lambda frame:np.eye(4),attempts=2,pause=lambda _:None)


def test_nonzero_measured_waist_table_uses_fixed_frame_instead_of_static_tf(mod):
    from tools.offline.anygrasp_scene import table_in_fixed_frame
    # Captured hardware torso yaw, while the isolated TF broadcaster stays at zero.
    yaw=-0.09964284300804138
    fixed_from_torso=np.eye(4)
    fixed_from_torso[:2,:2]=[[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]
    fixed_from_torso[:3,3]=[.053371430065905015,.000167718,.733508566]
    spec=dict(id='work_table',size_xyz_m=[.2,1.,.07],center_xyz_m=[.364,0.,-.169],yaw_rad=.116)
    actual_matrix=table_in_fixed_frame(spec,fixed_from_torso)
    assert actual_matrix[:3,3]==pytest.approx([.4155659019845056,-.03604228768359555,.564508566])
    assert np.arctan2(actual_matrix[1,0],actual_matrix[0,0])==pytest.approx(.116+yaw)
    from graspnet_offline.planning import quaternion
    def pose(matrix):
        q=quaternion(matrix[:3,:3])
        return S(position=S(**dict(zip('xyz',matrix[:3,3]))),orientation=S(**dict(zip('xyzw',q))))
    obj=S(id='work_table',header=S(frame_id='AGV_link'),pose=pose(actual_matrix),
          primitives=[S(type=1,dimensions=spec['size_xyz_m'])],primitive_poses=[pose(np.eye(4))],meshes=[],planes=[])
    scene=S(world=S(collision_objects=[obj]))
    mod.verify_table_world(scene,spec,lambda frame:np.linalg.inv(fixed_from_torso))
    static_tf=fixed_from_torso.copy();static_tf[:3,:3]=np.eye(3)
    with pytest.raises(RuntimeError,match='pose readback mismatch'):
        mod.verify_table_world(scene,spec,lambda frame:np.linalg.inv(static_tf))


def recorded_snapshot():
    measured=['Yaw_Joint','torso_Joint',
        'left_shoulder_pitch_joint','left_shoulder_roll_joint','left_shoulder_yaw_joint',
        'left_elbow_joint','left_wrist_roll_joint','left_wrist_pitch_joint','left_wrist_yaw_joint',
        'right_shoulder_pitch_joint','right_shoulder_roll_joint','right_shoulder_yaw_joint',
        'right_elbow_joint','right_wrist_roll_joint','right_wrist_pitch_joint','right_wrist_yaw_joint']
    assumed=['Left_Wheel_Joint','Right_Wheel_Joint','LZ_mt_Joint','LZ_it_Joint',
        'left_hand_index_0_joint','left_hand_index_1_joint','left_hand_middle_0_joint',
        'left_hand_middle_1_joint','left_hand_thumb_0_joint','left_hand_thumb_1_joint','left_hand_thumb_2_joint',
        'right_hand_index_0_joint','right_hand_index_1_joint','right_hand_middle_0_joint',
        'right_hand_middle_1_joint','right_hand_thumb_0_joint','right_hand_thumb_1_joint','right_hand_thumb_2_joint']
    names=assumed[:4]+measured+assumed[4:]
    positions=[0.]*4+[.12,-.07,-.3,.2,.1,1.4,-.2,.05,.03,.31,-.22,-.11,1.21,.23,-.04,-.02]+[0.]*14
    header=dict(stamp=dict(sec=1792100000,nanosec=250000000),frame_id='')
    scene=S(joint_state=S(name=names,position=[0.]*34,velocity=[],effort=[],
        header=S(stamp=S(sec=0,nanosec=0),frame_id='')),is_diff=True,
        multi_dof_joint_state=S(frame='fixed_base'))
    report=dict(schema='g1d_recorded_live_start_state_v1',execution_allowed=False,
        source='recorded_live_joint_states',captured_unix_s=1792100000.5,
        joint_state=dict(header=header,name=names[::-1],position=positions[::-1],velocity=[],effort=[]),
        measured_joint_names=measured,assumed_joint_names=assumed)
    return scene,report


def test_recorded_full_start_uses_snapshot_including_nonleft_and_reports_assumptions(mod):
    scene,report=recorded_snapshot()
    start,provenance=mod.recorded_start(scene,report)
    values=dict(zip(start.joint_state.name,start.joint_state.position))
    assert values['left_elbow_joint']==1.4
    assert values['right_shoulder_pitch_joint']==.31
    assert values['Yaw_Joint']==.12
    assert values['torso_Joint']==-.07
    assert values['LZ_mt_Joint']==0.
    assert start.joint_state.header.stamp.sec==1792100000
    assert start.joint_state.header.stamp.nanosec==250000000
    assert start.multi_dof_joint_state.frame=='fixed_base'
    assert start.is_diff is False
    assert scene.joint_state.position==[0.]*34
    assert provenance['source']=='recorded_live_joint_states'
    assert provenance['is_current_live_state'] is False
    assert provenance['fully_measured'] is False
    assert provenance['contains_assumed_joints'] is True
    assert provenance['captured_unix_s']==1792100000.5
    assert provenance['measured_joint_names']==report['measured_joint_names']
    assert provenance['assumed_joint_names']==report['assumed_joint_names']
    answer=S(joint_state=S(name=mod.LEFT,position=[.1]*7))
    merged=mod.merge_ik_state(start,answer)
    after=dict(zip(merged.joint_state.name,merged.joint_state.position))
    assert after['right_shoulder_pitch_joint']==.31
    assert after['Yaw_Joint']==.12
    assert after['LZ_mt_Joint']==0.


def test_recorded_start_preserves_optional_full_vectors_by_joint_name(mod):
    scene,report=recorded_snapshot()
    report['joint_state']['velocity']=[.01*i for i in range(34)]
    report['joint_state']['effort']=[.1*i for i in range(34)]
    start,_=mod.recorded_start(scene,report)
    assert start.joint_state.velocity[0]==.33
    assert start.joint_state.effort[-1]==0.
    assert start.joint_state.velocity[-1]==0.


@pytest.mark.parametrize('defect',[
    'schema','execution','source','timestamp_zero','timestamp_nan','timestamp_bool','timestamp_string',
    'missing_joint','unknown_joint','duplicate_joint','position_short','position_nan','position_bool',
    'velocity_short','effort_nan','header_stamp','header_unknown','joint_unknown_field',
    'measured_missing','measured_duplicate','assumed_duplicate','misclassified','partition_overlap',
    'assumed_nonzero','scene_missing','scene_duplicate','scene_unknown'])
def test_recorded_start_rejects_incomplete_or_false_measurement_contract(mod,defect):
    scene,report=recorded_snapshot(); joint=report['joint_state']
    if defect=='schema': report['schema']='unknown'
    elif defect=='execution': report['execution_allowed']=True
    elif defect=='source': report['source']='current_live'
    elif defect=='timestamp_zero': report['captured_unix_s']=0.
    elif defect=='timestamp_nan': report['captured_unix_s']=float('nan')
    elif defect=='timestamp_bool': report['captured_unix_s']=True
    elif defect=='timestamp_string': report['captured_unix_s']='123'
    elif defect=='missing_joint': joint['name'].pop();joint['position'].pop()
    elif defect=='unknown_joint': joint['name'][0]='unknown_joint'
    elif defect=='duplicate_joint': joint['name'][0]=joint['name'][1]
    elif defect=='position_short': joint['position'].pop()
    elif defect=='position_nan': joint['position'][0]=float('nan')
    elif defect=='position_bool': joint['position'][0]=False
    elif defect=='velocity_short': joint['velocity']=[0.]
    elif defect=='effort_nan': joint['effort']=[float('nan')]*34
    elif defect=='header_stamp': joint['header']['stamp']['nanosec']=1000000000
    elif defect=='header_unknown': joint['header']['extra']=True
    elif defect=='joint_unknown_field': joint['unknown']=[]
    elif defect=='measured_missing': report['measured_joint_names'].pop()
    elif defect=='measured_duplicate': report['measured_joint_names'].append('Yaw_Joint')
    elif defect=='assumed_duplicate': report['assumed_joint_names'].append('LZ_mt_Joint')
    elif defect=='misclassified':
        report['measured_joint_names'][0],report['assumed_joint_names'][0]=report['assumed_joint_names'][0],report['measured_joint_names'][0]
    elif defect=='partition_overlap': report['assumed_joint_names'][0]='Yaw_Joint'
    elif defect=='assumed_nonzero': joint['position'][0]=.1
    elif defect=='scene_missing': scene.joint_state.name.pop();scene.joint_state.position.pop()
    elif defect=='scene_duplicate': scene.joint_state.name[0]=scene.joint_state.name[1]
    elif defect=='scene_unknown': scene.joint_state.name[0]='unknown_joint'
    with pytest.raises(ValueError): mod.recorded_start(scene,report)


def test_recorded_start_cli_refuses_taught_end_before_opening_ros_or_output(mod,tmp_path):
    output=tmp_path/'output'
    with pytest.raises(SystemExit) as exc:
        mod.main(['--historical-reference','--start-state-report',str(tmp_path/'snapshot.json'),
            '--start-mode','taught-end','--output-dir',str(output)])
    assert exc.value.code==2
    assert not output.exists()


def live_board_replay():
    report=replay()
    report.update(mode='live_board_service_capture',capture_evidence=dict(
        source_color_time=1792100000.1,source_depth_time=1792100000.2,
        receive_time=1792100000.3,observed_unix_s=1792100000.4),
        pose_provenance={'source':'reconstructed_from_board_torso_pose'})
    return report


def test_live_board_capture_accepts_actual_service_response_with_camera_frame(mod):
    report=live_board_replay();report['response']['pose'][0][3]=.4
    assert mod.validate_replay(report)[0,3]==.4
    assert report['pose_provenance']['source']=='reconstructed_from_board_torso_pose'
    report['service_response_received']=False
    with pytest.raises(ValueError):mod.validate_replay(report)


@pytest.mark.parametrize('field',['source_color_time','source_depth_time','receive_time','observed_unix_s'])
@pytest.mark.parametrize('value',[None,0.,-1.,float('nan'),float('inf'),True,'1792100000.1'])
def test_live_board_capture_requires_four_positive_finite_numeric_times(mod,field,value):
    report=live_board_replay();report['capture_evidence'][field]=value
    with pytest.raises(ValueError):mod.validate_replay(report)


@pytest.mark.parametrize('defect',['missing_evidence','missing_time','receive_before_color','receive_before_depth','wrong_frame'])
def test_live_board_capture_rejects_missing_evidence_or_impossible_receive_order(mod,defect):
    report=live_board_replay()
    if defect=='missing_evidence': report.pop('capture_evidence')
    elif defect=='missing_time': report['capture_evidence'].pop('source_depth_time')
    elif defect=='receive_before_color': report['capture_evidence']['source_color_time']=1792100000.5
    elif defect=='receive_before_depth': report['capture_evidence']['source_depth_time']=1792100000.5
    else: report['frame']='torso_link'
    with pytest.raises(ValueError):mod.validate_replay(report)
