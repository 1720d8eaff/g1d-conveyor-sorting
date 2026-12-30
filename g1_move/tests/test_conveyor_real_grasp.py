"""Ready-target, nominal continuity and two-phase grasp contracts; no ROS."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from g1_move.joints import LEFT_JOINTS, WAIST_JOINTS


@pytest.fixture
def runner():
    path = Path(__file__).parents[1]/'tools/run_conveyor_real_grasp.py'
    assert path.exists(), 'two-phase grasp executor missing'
    spec = importlib.util.spec_from_file_location('real_grasp_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepared_mode_fixture(runner, tmp_path, monkeypatch, *, record_mode='with_waist',
                          plan_mode='with_waist', scope='arm_then_waist_preparation'):
    """Exercise the loader contract; the separate first-step suite audits paths."""
    import json
    tools = tmp_path/'tools'
    tools.mkdir()
    (tools/'run_conveyor_real_first_step.py').write_text(
        'import json\n'
        'def prepare(path, *, require_review):\n'
        '    assert require_review is True\n'
        '    return json.loads(path.read_text()), json.loads(path.with_name("timing.json").read_text())\n')
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    run = tmp_path/'prepared'
    run.mkdir()
    nominal = dict.fromkeys(LEFT_JOINTS, .04)
    nominal.update(torso_Joint=.62, Yaw_Joint=.12)
    record = dict(completed=True, full_preaction_completed=True, holding_observation_pose=True,
                  control_released=False, controller_state='ARMED', motion_scope=scope,
                  nominal_joint_positions=nominal)
    plan = dict(phase='diagnostic_plan_available')
    if record_mode is not Ellipsis:
        record['preaction_mode'] = record_mode
    if plan_mode is not Ellipsis:
        plan['preaction_mode'] = plan_mode
    timing = dict(trajectories=[dict(joint_names=LEFT_JOINTS+WAIST_JOINTS,
        points=[dict(positions=[nominal[n] for n in LEFT_JOINTS+WAIST_JOINTS])])])
    for filename, value in [('real_first_step.json', record), ('moveit_preaction_plan.json', plan),
                            ('timing.json', timing)]:
        (run/filename).write_text(json.dumps(value))
    return run, record, plan


@pytest.mark.parametrize('record_mode,plan_mode', [
    ('with_waist', 'with_waist'), ('without_waist', 'without_waist'),
    (Ellipsis, Ellipsis), (Ellipsis, 'with_waist'), ('with_waist', Ellipsis),
])
def test_prepared_modes_accept_same_mode_and_historical_default(
        runner, tmp_path, monkeypatch, record_mode, plan_mode):
    run, record, plan = prepared_mode_fixture(
        runner, tmp_path, monkeypatch, record_mode=record_mode, plan_mode=plan_mode,
        scope='arm_preparation_fixed_measured_waist' if record_mode == 'without_waist' else 'arm_then_waist_preparation')
    actual_record, actual_plan, _ = runner.load_prepared(run)
    assert actual_record == record and actual_plan == plan
    assert {n: actual_record['nominal_joint_positions'][n] for n in WAIST_JOINTS} == {
        'torso_Joint': .62, 'Yaw_Joint': .12}


@pytest.mark.parametrize('record_mode,plan_mode', [
    ('without_waist', 'with_waist'), ('with_waist', 'without_waist'),
    (Ellipsis, 'without_waist'), ('without_waist', Ellipsis),
])
def test_prepared_mode_must_match_reviewed_plan_even_when_nominal_endpoint_matches(
        runner, tmp_path, monkeypatch, record_mode, plan_mode):
    run, _, _ = prepared_mode_fixture(
        runner, tmp_path, monkeypatch, record_mode=record_mode, plan_mode=plan_mode)
    with pytest.raises(ValueError, match='预动作.*模式|版本'):
        runner.load_prepared(run)


@pytest.mark.parametrize('field', ['record_mode', 'plan_mode'])
@pytest.mark.parametrize('value', [None, True, '', 'waist_only'])
def test_prepared_mode_rejects_unknown_or_invalid_explicit_values(
        runner, tmp_path, monkeypatch, field, value):
    run, _, _ = prepared_mode_fixture(runner, tmp_path, monkeypatch, **{field: value})
    with pytest.raises(ValueError, match='预动作.*版本|模式'):
        runner.load_prepared(run)


def test_waist_only_record_cannot_be_promoted_by_full_preaction_flag(runner, tmp_path, monkeypatch):
    run, _, _ = prepared_mode_fixture(
        runner, tmp_path, monkeypatch, scope='waist_only_current_arms_held')
    with pytest.raises(ValueError, match='waist-only'):
        runner.load_prepared(run)


def test_grasp_reader_uses_configured_lift_and_preserves_snapshot(runner, tmp_path, monkeypatch):
    import json
    import sys
    import types
    first_path = Path(__file__).parents[1]/'tools/run_conveyor_real_first_step.py'
    spec = importlib.util.spec_from_file_location('grasp_lift_reference_test', first_path)
    first = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(first)
    source = dict(kind='column_motion_result_snapshot', boot_id='new-boot', continuous_feedback=False)
    (tmp_path/'config').mkdir()
    (tmp_path/'config/hardware.json').write_text(json.dumps(dict(
        forwarded_url='http://127.0.0.1:8877', token_file='unused-token',
        lift_reference_m=.14924370215279245, lift_reference_source=source)))
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setenv('G1D_RUN_DIR', 'fixture')
    references = []
    node = SimpleNamespace(create_client=lambda *a: None)
    modules = {
        'rclpy': dict(init=lambda: None),
        'execute_left_taught_then_anygrasp': dict(TaughtThenAnyGrasp=lambda: node),
        'rclpy.action': dict(ActionClient=lambda *a: None),
        'control_msgs.action': dict(FollowJointTrajectory=object),
        'std_srvs.srv': dict(SetBool=object),
        'g1_move.hardware_control': dict(BoardHTTPClient=lambda *a: None),
        'g1_move.conveyor_joint_state': dict(JointStateReader=lambda *a, **kw: references.append(kw['lift_reference_m'])),
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    io = runner.RealIO(SimpleNamespace(run=tmp_path), {}, {}, first)
    assert references == [.14924370215279245]
    assert io.lift_reference == dict(lift_reference_m=.14924370215279245, lift_reference_source=source)



def target():
    return dict(status='ready', source_mode='real_rgbd_anygrasp_legacy_taught_mapping',
        source_session='camera-one', seq=12, sample_id='camera-one:12', geometric_fallback_used=False,
        request_id='request-one', request_path='/fixed/request', network_result_path='/fixed/result',
        tcp_target_torso=dict(frame_id='torso_link', tcp_link='left_grasp_tcp',
                              position_m=[.4,.2,.1], quaternion_xyzw=[0.,0.,0.,1.]),
        object_width_m=.0495, execution_allowed=False)


def trajectory():
    return dict(joint_names=list(LEFT_JOINTS), points=[
        dict(positions=[.04]*7,time_from_start=dict(sec=0,nanosec=0)),
        dict(positions=[.05]*7,time_from_start=dict(sec=1,nanosec=0))])


def test_ready_network_target_is_required_without_geometry_fallback(runner):
    assert runner.target_binding(target())['tcp_target_torso']['position_m'] == [.4,.2,.1]
    for change in [dict(status='blocked'), dict(geometric_fallback_used=True),
                   dict(sample_id='other:12'), dict(object_width_m=float('nan'))]:
        with pytest.raises(ValueError):
            runner.target_binding(dict(target(), **change))


def test_taught_reference_se3_target_preserves_the_selected_orientation(runner):
    value = target()
    value['source_mode'] = 'real_rgbd_anygrasp_taught_reference_se3'
    value['tcp_target_torso']['quaternion_xyzw'] = [0., 0., .6, .8]
    assert runner.target_binding(value)['tcp_target_torso']['quaternion_xyzw'] == [0., 0., .6, .8]
    with pytest.raises(ValueError):
        runner.target_binding(dict(value, source_mode='unbound_simulation_pose'))


def test_nominal_to_actual_prefix_is_bounded_and_keeps_planner_path(runner):
    planned = trajectory()
    result = runner.prepend_nominal_bridge(planned, dict.fromkeys(LEFT_JOINTS, 0.))
    points = result['trajectory']['points']
    assert points[0]['positions'] == [0.]*7
    assert points[-1]['positions'] == [.05]*7
    assert points[-2]['positions'] == [.04]*7
    assert planned['points'][0]['positions'] == [.04]*7
    assert result['max_segment_speed_rad_s'] <= .15 + 1e-9
    assert result['actual_duration_s'] > 8.4
    assert max(max(abs(b-a) for a,b in zip(p['positions'],q['positions'])) for p,q in zip(points,points[1:])) <= .02 + 1e-9
    assert result['trajectory']['joint_names'] == list(LEFT_JOINTS)


def test_bridge_refuses_nonfinite_or_changed_nominal_context(runner):
    for values in [dict.fromkeys(LEFT_JOINTS, float('nan')), dict.fromkeys(LEFT_JOINTS, .2)]:
        with pytest.raises(ValueError):
            runner.prepend_nominal_bridge(trajectory(), values)


def test_grasp_start_keeps_nominal_command_separate_from_stable_measured_waist(runner):
    from g1_move.joints import UPPER_JOINTS
    original=dict.fromkeys(UPPER_JOINTS,0.)
    nominal=dict.fromkeys(LEFT_JOINTS+WAIST_JOINTS,0.)
    nominal['torso_Joint']=1.00233
    actual=dict(original,torso_Joint=.96820)
    runner.validate_start_positions(actual,nominal,original)
    runner.validate_start_positions(actual,nominal,original,planned_start=actual)
    with pytest.raises(RuntimeError):
        runner.validate_start_positions(dict(actual,torso_Joint=.90),nominal,original)
    with pytest.raises(RuntimeError):
        runner.validate_start_positions(dict(actual,torso_Joint=.977),nominal,original,planned_start=actual)
    with pytest.raises(RuntimeError):
        runner.validate_start_positions(dict(actual,right_elbow_joint=.009),nominal,original)


def cad_packet(runner):
    from g1_move.joints import UPPER_JOINTS
    nominal=dict.fromkeys(LEFT_JOINTS+WAIST_JOINTS,0.)
    nominal['torso_Joint']=1.00233
    measured=dict.fromkeys(UPPER_JOINTS,0.)
    measured['torso_Joint']=.96820
    sample=dict(name=list(measured),position=list(measured.values()),metadata={'sample_id':'live:1'})
    t=runner.prepend_nominal_bridge(trajectory(),nominal)['trajectory']
    lift=dict(joint_names=list(LEFT_JOINTS),points=[
        dict(positions=[.05]*7,time_from_start=dict(sec=0,nanosec=0)),
        dict(positions=[.06]*7,time_from_start=dict(sec=1,nanosec=0))])
    paths=dict(approach=t,lift=lift)
    context=runner.build_cad_context({},sample,paths,nominal,{})
    return dict(prepared_record=dict(nominal_joint_positions=nominal),trajectories=paths,**context)


def save_review(run,packet):
    import json
    (run/'preaction_review_input_snapshot.json').write_text(json.dumps(
        dict(plan=packet['cad_plan'],trajectories=packet['cad_trajectories'])))
    (run/'preaction_review.json').write_text(json.dumps(
        dict(complete=True,full_preaction_cad_queries_above_2mm=True)))


def test_cad_uses_measured_waist_without_rewriting_the_seven_axis_commands(runner):
    packet=cad_packet(runner)
    assert packet['waist_command_reference']['torso_Joint']==1.00233
    assert packet['waist_measured_reference']['torso_Joint']==.96820
    assert packet['cad_plan']['measured_state']==packet['measured_state']
    assert packet['cad_plan']['measured_state']['torso_Joint']==.96820
    assert packet['cad_geometry_scope']=='seven_axis_motion_with_fixed_measured_waist'
    for name,model in zip(('approach','lift'),packet['cad_trajectories']):
        assert packet['trajectories'][name]['joint_names']==LEFT_JOINTS
        assert all(p['positions'][-2:]==[.96820,0.] for p in model['points'])


def test_executable_trajectory_cannot_diverge_from_exact_cad_snapshot(runner,tmp_path):
    packet=cad_packet(runner)
    save_review(tmp_path,packet)
    runner.checked_cad(tmp_path,packet)
    packet['trajectories']['approach']['points'][1]['positions'][0]+=.001
    with pytest.raises(ValueError,match='CAD'):
        runner.checked_cad(tmp_path,packet)


@pytest.mark.parametrize('field',['waist_command_reference','waist_measured_reference','cad_waist','cad_scope','cad_model_path'])
def test_cad_rejects_changed_waist_references_even_with_matching_saved_snapshot(runner,tmp_path,field):
    packet=cad_packet(runner)
    if field in ('waist_command_reference','waist_measured_reference'):
        packet[field]['torso_Joint']+=.001
    elif field=='cad_waist':
        packet['cad_plan']['measured_state']['torso_Joint']=1.00233
    elif field=='cad_model_path':
        for model in packet['cad_trajectories']:
            for point in model['points']:point['positions'][-2]=1.00233
    else:
        packet['cad_geometry_scope']='nine_axis_commanded_trajectory'
    save_review(tmp_path,packet)
    with pytest.raises(ValueError,match='CAD|腰'):
        runner.checked_cad(tmp_path,packet)


@pytest.mark.parametrize('drift',[0.,.009,float('nan')])
def test_goal_wait_monitors_measured_waist_without_comparing_it_to_nominal(runner,drift):
    io=object.__new__(runner.RealIO)
    reference=dict.fromkeys(WAIST_JOINTS,0.)
    reference['torso_Joint']=.96820
    io.plan={'waist_measured_reference':reference}
    actual=dict(reference,torso_Joint=.96820+drift)
    io.fresh=lambda:dict(name=list(actual),position=list(actual.values()))
    state={'done':False}
    io.rclpy=SimpleNamespace(spin_once=lambda *a,**kw:state.update(done=True))
    io.node=None
    future=SimpleNamespace(done=lambda:state['done'],result=lambda:'completed')
    if drift==0.:
        assert io.wait(future,1.,monitor_waist=True)=='completed'
    else:
        with pytest.raises(RuntimeError,match='腰'):
            io.wait(future,1.,monitor_waist=True)


@pytest.mark.parametrize('change', [dict(confirmed=False),dict(source_session='other'),
    dict(object_shift_m=.0101),dict(observed_at_unix_s=98.9),dict(observed_at_unix_s=100.1),
    dict(observed_at_unix_s=99.7),dict(ready_id='previous'),dict(sample_id='camera-one:12'),
    dict(sample_id='camera-one:invalid'),dict(sample_id='camera-one:13junk')])
def test_visual_handoff_rejects_stale_shifted_or_wrong_handshake(runner, change):
    value=dict(ready_id='current',source_session='camera-one',sample_id='camera-one:13',
               observed_at_unix_s=99.9,object_shift_m=.005,confirmed=True)
    assert runner.visual_validation_ok(value,target(),ready_id='current',ready_at=99.8,now=100.)
    assert not runner.visual_validation_ok(dict(value,**change),target(),ready_id='current',ready_at=99.8,now=100.)


def test_second_visual_handshake_requires_frame_newer_than_first(runner):
    value=dict(ready_id='second',source_session='camera-one',sample_id='camera-one:13',
               observed_at_unix_s=99.9,object_shift_m=.005,confirmed=True)
    assert not runner.visual_validation_ok(value,target(),ready_id='second',ready_at=99.8,now=100.,previous_sample_id='camera-one:13')
    value['sample_id']='camera-one:14'
    assert runner.visual_validation_ok(value,target(),ready_id='second',ready_at=99.8,now=100.,previous_sample_id='camera-one:13')


class FakeIO:
    def __init__(self, validations=(True,True), fail=None):
        self.calls=[]
        self.validations=iter(validations)
        self.fail=fail
    def check_start(self): self.calls.append('check_start')
    def read_hand(self): self.calls.append('read_hand'); return {'ready':True}
    def validate_visual(self, stage): self.calls.append(stage); return next(self.validations)
    def preopen(self): self.calls.append('preopen')
    def close(self): self.calls.append('close')
    def execute_arm(self, name):
        self.calls.append(name)
        if name == self.fail: raise RuntimeError('trajectory failed')
    def check_endpoint(self, name): self.calls.append(name+'_endpoint')
    def stop(self): self.calls.append('stop'); return {'accepted':True,'control_released':None}


def test_first_visual_wait_rejection_sends_no_physical_commands_or_stop(runner):
    io=FakeIO(validations=(False,))
    result=runner.execute_cycle(io)
    assert result['status']=='needs_new_observation' and result['completed'] is False
    assert io.calls==['check_start','read_hand','before_preopen']


def test_second_visual_wait_never_moves_arm_or_closes(runner):
    io=FakeIO(validations=(True,False))
    result=runner.execute_cycle(io)
    assert result['status']=='needs_new_observation'
    assert 'preopen' in io.calls
    assert all(name not in io.calls for name in ['approach','close','lift','stop'])


def test_success_reuses_two_original_arm_goals_and_preserves_hold(runner):
    io=FakeIO()
    result=runner.execute_cycle(io)
    assert result['completed'] is True and result['physical_grasp_verified'] is False
    assert io.calls==['check_start','read_hand','before_preopen','preopen','read_hand',
                     'before_approach','check_start','approach','approach_endpoint','close','read_hand',
                     'lift','lift_endpoint']
    assert 'stop' not in io.calls


def test_post_preopen_start_drift_prevents_arm_goal_and_closure(runner):
    io=FakeIO()
    count=0
    def changed_start():
        nonlocal count
        count+=1
        io.calls.append('check_start')
        if count==2:raise RuntimeError('实测起点漂移')
    io.check_start=changed_start
    with pytest.raises(RuntimeError,match='实测起点漂移'):
        runner.execute_cycle(io)
    assert io.calls.count('stop')==1
    assert all(name not in io.calls for name in ['approach','close','lift'])


def test_approach_error_stops_once_without_close_lift_or_retry(runner):
    io=FakeIO(fail='approach')
    with pytest.raises(RuntimeError,match='trajectory failed'):
        runner.execute_cycle(io)
    assert io.calls.count('stop')==1
    assert all(name not in io.calls for name in ['close','lift'])


def test_monitored_waist_drift_stops_cycle_before_close_or_lift(runner):
    io=FakeIO()
    monitor=object.__new__(runner.RealIO)
    reference=dict.fromkeys(WAIST_JOINTS,0.)
    reference['torso_Joint']=.96820
    monitor.plan={'waist_measured_reference':reference}
    actual=dict(reference,torso_Joint=.97820)
    monitor.fresh=lambda:dict(name=list(actual),position=list(actual.values()))
    monitor.rclpy=SimpleNamespace(spin_once=lambda *a,**kw:None)
    monitor.node=None
    future=SimpleNamespace(done=lambda:False,result=lambda:None)
    def drift_during_approach(name):
        io.calls.append(name)
        monitor.wait(future,1.,monitor_waist=True)
    io.execute_arm=drift_during_approach
    with pytest.raises(RuntimeError,match='实测腰'):
        runner.execute_cycle(io)
    assert io.calls.count('stop')==1
    assert all(name not in io.calls for name in ['close','lift'])


def test_release_failure_preserves_original_motion_error(runner):
    io=FakeIO(fail='approach')
    def failed_stop():
        io.calls.append('stop')
        raise RuntimeError('DISARM 未确认')
    io.stop=failed_stop
    with pytest.raises(RuntimeError,match='trajectory failed.*DISARM 未确认'):
        runner.execute_cycle(io)
    assert io.calls.count('stop')==1


def test_visual_age_expiry_before_goal_keeps_hold_without_motion_retry(runner):
    io=FakeIO()
    def expired(name):
        raise runner.NeedsObservation('视觉确认在等待接口期间过期')
    io.execute_arm=expired
    result=runner.execute_cycle(io)
    assert result['status']=='needs_new_observation'
    assert all(name not in io.calls for name in ['close','lift','stop'])


@pytest.mark.parametrize('execute',[False,True])
def test_cli_separates_new_plan_from_exact_plan_execution(runner,tmp_path,monkeypatch,execute):
    import json
    import sys
    import types
    target_path=tmp_path/'target.json';target_path.write_text(json.dumps(target()))
    run=tmp_path/'motion';run.mkdir()
    prepared=tmp_path/'prepared'
    record={'fixture':'prepared'}
    packet=dict(target=runner.target_binding(target()),prepared_record=record,prepared_run=str(prepared))
    if execute:(run/'real_grasp_plan.json').write_text(json.dumps(packet))
    monkeypatch.setattr(sys,'argv',['runner','--target',str(target_path),'--prepared-run',str(prepared),
                                   '--run',str(run)]+(['--execute'] if execute else []))
    monkeypatch.setattr(runner,'load_prepared',lambda path:(record,{},None))
    calls=[]
    io=FakeIO(validations=(False,))
    io.events=[]
    io.shutdown=lambda:calls.append('shutdown')
    monkeypatch.setattr(runner,'RealIO',lambda *args:io)
    monkeypatch.setattr(runner,'checked_cad',lambda *args:calls.append('exact_cad'))
    monkeypatch.setattr(runner,'make_plan',lambda *args:calls.append('new_plan') or packet)
    hand=types.ModuleType('rh56h1_gripper_stage')
    hand.RH56H1GripperStage=lambda *args,**kwargs:SimpleNamespace()
    monkeypatch.setitem(sys.modules,'rh56h1_gripper_stage',hand)
    io.node=SimpleNamespace()
    assert runner.main()==0
    result=json.loads((run/'real_grasp_result.json').read_text())
    assert result['status']==('needs_new_observation' if execute else 'planned')
    assert ('new_plan' in calls) is (not execute)
    assert ('exact_cad' in calls) is execute
    assert all(name not in io.calls for name in ['preopen','approach','close','lift','stop'])


def cli_failure_fixture(runner,tmp_path,monkeypatch,*,execute=False):
    import json,sys,types
    target_path=tmp_path/'target.json';target_path.write_text(json.dumps(target()))
    run=tmp_path/'motion';run.mkdir()
    prepared=tmp_path/'prepared';record={'fixture':'prepared'}
    packet=dict(target=runner.target_binding(target()),prepared_record=record,prepared_run=str(prepared))
    if execute:(run/'real_grasp_plan.json').write_text(json.dumps(packet))
    monkeypatch.setattr(sys,'argv',['runner','--target',str(target_path),'--prepared-run',str(prepared),
                                   '--run',str(run)]+(['--execute'] if execute else []))
    monkeypatch.setattr(runner,'load_prepared',lambda path:(record,{},None))
    io=FakeIO();io.events=[];io.node=SimpleNamespace();io.shutdown=lambda:io.calls.append('shutdown')
    monkeypatch.setattr(runner,'RealIO',lambda *args:io)
    monkeypatch.setattr(runner,'checked_cad',lambda *args:None)
    hand=types.ModuleType('rh56h1_gripper_stage')
    hand.RH56H1GripperStage=lambda *args,**kwargs:SimpleNamespace()
    monkeypatch.setitem(sys.modules,'rh56h1_gripper_stage',hand)
    return io,run


@pytest.mark.parametrize('code',['FINAL_GRASP_IK_NO_SOLUTION','TOP_DOWN_OVERHEAD_IK_NO_SOLUTION'])
def test_cli_plan_only_explicit_ik_miss_preserves_hold_and_reports_zero_actions(
        runner,tmp_path,monkeypatch,capsys,code):
    import json
    io,run=cli_failure_fixture(runner,tmp_path,monkeypatch)
    message=f'AnyGrasp抓取规划失败：{code} with left_wrist_yaw_joint in [-0.087266, 0.087266]rad'
    def no_solution(*args):raise RuntimeError(message)
    monkeypatch.setattr(runner,'make_plan',no_solution)
    assert runner.main()==0
    result=json.loads((run/'real_grasp_result.json').read_text())
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])==result
    assert result['status']=='needs_new_observation' and result['reason_code']=='ik_no_solution'
    assert result['planner_reason']==code and result['planner_diagnostic']==message
    assert result['completed'] is result['physical_grasp_verified'] is result['execution_allowed'] is False
    assert result['events']==[]
    assert [result[k] for k in ('hardware_commands_sent','hand_commands_sent','motion_goals_submitted')]==[0,0,0]
    assert io.calls==['shutdown']
    assert not (run/'real_grasp_plan.json').exists()


@pytest.mark.parametrize('error',[
    RuntimeError('实测腰相对本次规划姿态漂移，需要停止并重新规划'),
    RuntimeError('AnyGrasp抓取规划失败：TOP_DOWN_PATH_FAILED failures=[FINAL_GRASP_IK_NO_SOLUTION]'),
    RuntimeError('CAD mismatch FINAL_GRASP_IK_NO_SOLUTION'),
    RuntimeError('TOP_DOWN_OVERHEAD_IK_NO_SOLUTION extra failure'),
    ValueError('FINAL_GRASP_IK_NO_SOLUTION'),
])
def test_cli_other_planning_errors_remain_failures(runner,tmp_path,monkeypatch,error):
    import json
    io,run=cli_failure_fixture(runner,tmp_path,monkeypatch)
    def failed(*args):raise error
    monkeypatch.setattr(runner,'make_plan',failed)
    assert runner.main()==1
    result=json.loads((run/'real_grasp_result.json').read_text())
    assert result['status']=='error' and result['error']==str(error)


def test_ik_named_execution_error_still_calls_stop(runner,tmp_path,monkeypatch):
    import json
    io,run=cli_failure_fixture(runner,tmp_path,monkeypatch,execute=True)
    def failed(*args):raise RuntimeError('FINAL_GRASP_IK_NO_SOLUTION')
    monkeypatch.setattr(runner,'execute_cycle',failed)
    assert runner.main()==1
    assert json.loads((run/'real_grasp_result.json').read_text())['status']=='error'
    assert io.calls.count('stop')==1


def test_ik_named_error_before_make_plan_is_not_softened(runner,tmp_path,monkeypatch):
    import json
    io,run=cli_failure_fixture(runner,tmp_path,monkeypatch)
    def failed(*args):raise RuntimeError('FINAL_GRASP_IK_NO_SOLUTION')
    monkeypatch.setattr(runner,'RealIO',failed)
    assert runner.main()==1
    assert json.loads((run/'real_grasp_result.json').read_text())['status']=='error'
