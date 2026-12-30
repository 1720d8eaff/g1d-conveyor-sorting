"""First-step preparation and cleanup contracts, with no ROS or device access."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS, UPPER_JOINTS


@pytest.fixture
def runner():
    path = Path(__file__).parents[1] / 'tools/run_conveyor_real_first_step.py'
    spec = importlib.util.spec_from_file_location('first_step_runner_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('height', [0., .14924370215279245, .15])
def test_lift_snapshot_uses_configured_height_and_preserves_boot_evidence(runner, height):
    source = dict(kind='column_motion_result_snapshot', boot_id='new-boot',
                  evidence_file='reboot_resume/column_result.json', continuous_feedback=False)
    value = runner.lift_reference_snapshot(dict(lift_reference_m=height, lift_reference_source=source))
    assert value == dict(lift_reference_m=height, lift_reference_source=source)
    value['lift_reference_source']['boot_id'] = 'changed-copy'
    assert source['boot_id'] == 'new-boot'


@pytest.mark.parametrize('height', [None, True, '0.149', -.001, .150001,
                                  float('nan'), float('inf'), -float('inf')])
def test_lift_snapshot_rejects_missing_nonfinite_or_out_of_15cm_range(runner, height):
    with pytest.raises(ValueError, match='0.*15'):
        runner.lift_reference_snapshot(dict(lift_reference_m=height))


def plan():
    return dict(phase='diagnostic_plan_available',
        measured_state=dict.fromkeys(UPPER_JOINTS, 0.),
        model_torso_world_m=[0., 0., .8],
        candidate_geometry=[dict(id='work_table', center=[.3, 0., .785], padded_size=[.204,1.104,.074])],
        operator_confirmed_stationary_baseline=dict(right_joint_reference=dict.fromkeys(RIGHT_JOINTS, 0.)),
        combined=dict(joint_trajectory=dict(joint_names=list(LEFT_JOINTS), points=[
            dict(positions=[0.] * 7, time_from_start=dict(sec=0, nanosec=0)),
            dict(positions=[.01] * 7, time_from_start=dict(sec=1, nanosec=0))])))


def write_plan(tmp_path, value, runner):
    run = tmp_path / 'run'
    run.mkdir(exist_ok=True)
    baseline = tmp_path / 'yesterday/config'
    baseline.mkdir(parents=True, exist_ok=True)
    (baseline / 'conveyor_web_preset.json').write_text(json.dumps(dict(observation_side='left',spawn_mode='random_left')))
    path = run / 'plan.json'
    path.write_text(json.dumps(value))
    _, timing = runner.prepare(path, require_review=False)
    snapshot = run / 'preaction_review_input_snapshot.json'
    snapshot.write_text(json.dumps(dict(plan=value, trajectories=timing['trajectories'])))
    (run / 'preaction_review.json').write_text(json.dumps(dict(
        complete=True, full_preaction_cad_queries_above_2mm=True)))
    return path


@pytest.mark.parametrize('field', ['measured_state', 'candidate_geometry', 'operator_confirmed_stationary_baseline'])
def test_cad_review_cannot_be_reused_after_frozen_pose_or_scene_changes(runner, tmp_path, field):
    value = plan()
    path = write_plan(tmp_path, value, runner)
    value[field] = {}
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='CAD'):
        runner.prepare(path)


def test_unchanged_saved_plan_keeps_original_relay_timing(runner, tmp_path):
    value = plan()
    checked, timing = runner.prepare(write_plan(tmp_path, value, runner))
    assert checked == value
    first = timing['trajectories'][0]
    assert first['joint_names'] == list(LEFT_JOINTS) + ['torso_Joint','Yaw_Joint']
    assert first['points'][1]['time_from_start'] == dict(sec=1,nanosec=0)
    assert first['points'][1]['positions'][-2:] == [0.,0.]
    assert timing['trajectories'][-1]['points'][-1]['positions'][-2] > 1.


@pytest.mark.parametrize('mode', ['with_waist', 'without_waist'])
def test_speed_frozen_in_plan_scales_motion_and_preserves_reviewed_geometry(runner, tmp_path, mode):
    value = dict(plan(), preaction_mode=mode)
    path = write_plan(tmp_path, value, runner)
    _, baseline = runner.prepare(path)
    value['preaction_speed_scale'] = 2.
    path = write_plan(tmp_path, value, runner)
    _, faster = runner.prepare(path)
    assert faster['preaction_speed_scale'] == 2.
    assert faster['effective_movement_speedup'] == pytest.approx(2., abs=1e-6)
    for before, after in zip(baseline['trajectories'], faster['trajectories']):
        assert [p['positions'] for p in before['points']] == [p['positions'] for p in after['points']]
    assert faster['actual_duration_s'] == pytest.approx(
        (baseline['actual_duration_s']-3*len(baseline['trajectories']))/2
        +3*len(faster['trajectories']), abs=1e-6)
    # A previously reviewed path cannot silently take a changed timing value.
    value['preaction_speed_scale'] = 1.
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='CAD review'):
        runner.prepare(path)


@pytest.mark.parametrize('mode', ['with_waist', 'without_waist'])
def test_long_preaction_uses_extended_budget_without_cutting_arm_path(runner, tmp_path, mode):
    value = plan()
    value['preaction_mode'] = mode
    value['combined']['joint_trajectory']['points'][-1]['time_from_start']['sec'] = 12
    _, timing = runner.prepare(write_plan(tmp_path, value, runner))
    assert len(timing['trajectories']) == 1
    assert 60. < timing['actual_duration_s'] <= 120.
    assert timing['trajectory']['points'][1]['positions'][:7] == [.01]*7
    assert timing['trajectory']['points'][1]['time_from_start'] == dict(sec=12, nanosec=0)
    assert timing['max_arm_speed_rad_s'] <= .15


@pytest.mark.parametrize('sample,expected', [(0, '实测起始姿态'), (7, '路径采样 7')])
def test_cad_rejection_explains_actual_pair_and_clearance(runner, tmp_path, sample, expected):
    path = write_plan(tmp_path, plan(), runner)
    review = dict(complete=True, full_preaction_cad_queries_above_2mm=False,
        first_cad_failure=dict(sample=sample, cad=[dict(
            links=['left_shoulder_yaw_link', 'torso_link'],
            distance_m=.0001677, above_2mm=False)]))
    (path.parent / 'preaction_review.json').write_text(json.dumps(review))
    with pytest.raises(ValueError) as raised:
        runner.prepare(path)
    message = str(raised.value)
    assert expected in message
    assert '左肩旋转连杆' in message and '躯干' in message
    assert '0.168 mm' in message and '2.000 mm' in message
    assert 'CAD' in message and '尚未发送动作' in message


@pytest.mark.parametrize('mode', ['with_waist','without_waist'])
def test_supervised_taught_policy_requires_no_cad_report_but_checks_limits(runner,tmp_path,mode):
    value = plan()
    value.update(phase='supervised_taught_plan_available', review_policy='supervised_taught',
                 review_scope='operator_supervised_replay', cad_checked=False, preaction_mode=mode)
    run = tmp_path/'run'
    run.mkdir()
    baseline = tmp_path/'yesterday/config'
    baseline.mkdir(parents=True)
    (baseline/'conveyor_web_preset.json').write_text(json.dumps(dict(observation_side='left',spawn_mode='random_left')))
    path = run/'plan.json'
    path.write_text(json.dumps(value))
    checked,timing = runner.prepare(path,require_review=True)
    assert checked['cad_checked'] is False
    assert timing['review_policy'] == 'supervised_taught'
    assert timing['cad_checked'] is False
    value['combined']['joint_trajectory']['points'][-1]['positions'][0] = 3.
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='限位'):
        runner.prepare(path,require_review=True)


def test_unknown_preaction_review_policy_is_not_a_bypass(runner,tmp_path):
    value = plan()
    value['review_policy'] = 'ignore_everything'
    path = tmp_path/'plan.json'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='策略'):
        runner.prepare(path,require_review=False)


def test_missing_board_frontend_identifies_control_service_without_claiming_plan_failed(runner):
    class AvailableAction:
        def wait_for_server(self, timeout_sec):
            return True

    class MissingControl:
        def wait_for_service(self, timeout_sec):
            return False

    with pytest.raises(RuntimeError, match='机器人板端.*trajectory_frontend.*set_trajectory_control'):
        runner.require_trajectory_channel(AvailableAction(), MissingControl())


def test_without_waist_keeps_both_nonzero_start_axes_and_original_arm_path(runner, tmp_path):
    value = plan()
    value['preaction_mode'] = 'without_waist'
    value['measured_state'].update(torso_Joint=.974, Yaw_Joint=-.12)
    path = write_plan(tmp_path, value, runner)
    checked, timing = runner.prepare(path, preaction_mode='without_waist')
    arm = runner.retime_left_arm_trajectory(value['combined']['joint_trajectory'])
    assert checked == value
    assert timing['preaction_mode'] == 'without_waist'
    assert timing['waist_motion_requested'] is False
    assert timing['observation_target'] is None
    assert timing['phase_durations_s']['waist'] == 0.
    assert timing['max_waist_speed_rad_s'] == 0.
    assert timing['goal_durations_s'] == [arm['actual_duration_s']]
    assert len(timing['trajectories']) == 1
    points = timing['trajectories'][0]['points']
    assert len(points) == len(arm['trajectory']['points'])
    for actual, original in zip(points, arm['trajectory']['points']):
        assert actual['positions'] == original['positions'] + [.974, -.12]
        assert actual['time_from_start'] == original['time_from_start']
    assert value['combined']['joint_trajectory']['points'][0]['positions'] == [0.] * 7


@pytest.mark.parametrize('requested', ['with_waist', 'invalid', True])
def test_saved_mode_cannot_be_switched_after_review(runner, tmp_path, requested):
    value = plan()
    value['preaction_mode'] = 'without_waist'
    path = write_plan(tmp_path, value, runner)
    with pytest.raises(ValueError):
        runner.prepare(path, preaction_mode=requested)


@pytest.mark.parametrize('joint', ['torso_Joint', 'Yaw_Joint'])
def test_without_waist_rejects_nonfinite_or_changed_waist_review(runner, tmp_path, joint):
    value = plan()
    value['preaction_mode'] = 'without_waist'
    value['measured_state'][joint] = .1
    path = write_plan(tmp_path, value, runner)
    snapshot = path.parent / 'preaction_review_input_snapshot.json'
    checked = json.loads(snapshot.read_text())
    index = checked['trajectories'][0]['joint_names'].index(joint)
    checked['trajectories'][0]['points'][-1]['positions'][index] = 0.
    snapshot.write_text(json.dumps(checked))
    with pytest.raises(ValueError, match='CAD'):
        runner.prepare(path)
    value['measured_state'][joint] = float('nan')
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        runner.prepare(path, require_review=False)


@pytest.mark.parametrize('joint', ['torso_Joint', 'Yaw_Joint', LEFT_JOINTS[0], RIGHT_JOINTS[-1]])
def test_all_measured_collision_joints_must_retain_the_checked_start(runner, joint):
    assert hasattr(runner, 'verify_start'), 'start verification helper is missing'
    value = plan()
    sample = dict(name=list(UPPER_JOINTS), position=[0.] * 16, metadata={'sample_id': 'one'})
    sample['position'][sample['name'].index(joint)] = .009
    with pytest.raises(RuntimeError, match='姿态'):
        runner.verify_start(sample, value, value['combined']['joint_trajectory'])


def test_original_start_tolerance_is_preserved_for_fixed_waist(runner):
    assert hasattr(runner, 'verify_start'), 'start verification helper is missing'
    value = plan()
    sample = dict(name=list(UPPER_JOINTS), position=[.007] * 16, metadata={'sample_id': 'one'})
    result = runner.verify_start(sample, value, value['combined']['joint_trajectory'])
    assert result['fixed_waist_error_rad'] == pytest.approx(.007)
    assert result['start_sample']['sample_id'] == 'one'


@pytest.mark.parametrize('http_failed', [False, True])
def test_one_stop_attempt_falls_back_to_original_disarm_only_if_http_fails(runner, http_failed):
    assert hasattr(runner, 'request_release'), 'release fallback helper is missing'
    calls = []
    class Board:
        def request(self, path, payload):
            calls.append(('http', path, payload))
            if http_failed:
                raise OSError('HTTP connection lost')
            return dict(accepted=True, request_id='one')
    class Control:
        def call_async(self, request):
            calls.append(('legacy_disarm', request.data))
            return 'future'
    def wait(future, timeout):
        calls.append(('wait', future, timeout))
        return SimpleNamespace(success=True, message='original DISARM finished')
    result = runner.request_release(Board(), Control(), lambda: SimpleNamespace(data=False), wait)
    assert calls[0] == ('http', '/conveyor/stop', {})
    assert len([c for c in calls if c[0] == 'legacy_disarm']) == int(http_failed)
    if http_failed:
        assert calls[1] == ('legacy_disarm', False)
        assert result['via'] == 'legacy_set_control_false'
        assert result['control_released'] is None  # Until fresh readback.
    else:
        assert result['request_id'] == 'one'


def test_failed_disarm_is_reported_without_automatic_retry(runner):
    assert hasattr(runner, 'request_release'), 'release fallback helper is missing'
    calls = []
    class Board:
        def request(self, *args):
            raise OSError('HTTP connection lost')
    class Control:
        def call_async(self, request):
            calls.append(request.data)
            return 'future'
    with pytest.raises(RuntimeError, match='DISARM'):
        runner.request_release(Board(), Control(), lambda: SimpleNamespace(data=False),
                               lambda *args: SimpleNamespace(success=False, message='mode transition busy'))
    assert calls == [False]


def test_changed_waist_tail_invalidates_review(runner, tmp_path):
    path = write_plan(tmp_path, plan(), runner)
    snap = path.parent / 'preaction_review_input_snapshot.json'
    data = json.loads(snap.read_text())
    data['trajectories'][-1]['points'][-1]['positions'][-2] += .02
    snap.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='CAD'):
        runner.prepare(path)


@pytest.mark.parametrize('change', [None, 'clearance_monotonic', 'all_other_queries_above_2mm',
                                  'all_post_departure_queries_above_2mm', 'wrong_pair', 'unconfirmed'])
def test_current_pose_model_exception_only_permits_monotonic_outward_departure(runner, change):
    value=plan()
    value['outward_departure']=dict(joint='left_shoulder_roll_joint',
                                   current_model_discrepancy_operator_confirmed=True)
    scoped=dict(scope='operator_confirmed_current_pose_outward_departure_only',
        pair=['LZ_it_Link','left_rh56h1_collision_link'], passed=True,
        clearance_monotonic=True, all_other_queries_above_2mm=True,
        all_post_departure_queries_above_2mm=True)
    if change == 'wrong_pair': scoped['pair']=['Pitching_Link','left_rh56h1_collision_link']
    elif change == 'unconfirmed': value['outward_departure']['current_model_discrepancy_operator_confirmed']=False
    elif change: scoped[change]=False
    assert runner.reviewed_current_pose_departure(value,dict(scoped_departure_review=scoped)) == (change is None)


@pytest.mark.parametrize('mode,stop_id', [('DISARMED','old'),('ARMED','new'),('DISABLING','old')])
def test_stop_or_release_between_phases_prevents_waist_goal(runner, mode, stop_id):
    names=list(LEFT_JOINTS)+['torso_Joint','Yaw_Joint']
    trajectory=dict(joint_names=names,points=[dict(positions=[0.]*9)])
    sample=dict(name=names,position=[0.]*9)
    with pytest.raises(RuntimeError,match='停止'):
        runner.verify_phase_transition(trajectory,trajectory,
            dict(backend_state=mode,stop_status=dict(request_id=stop_id)), 'old',sample)


def test_phase_seam_retains_nominal_support_even_with_small_measured_error(runner):
    names=list(LEFT_JOINTS)+['torso_Joint','Yaw_Joint']
    previous=dict(joint_names=names,points=[dict(positions=[.1]*9)])
    following=dict(joint_names=names,points=[dict(positions=[.1]*9)])
    sample=dict(name=names,position=[.02]*9)
    live=dict(backend_state='ARMED',stop_status=dict(request_id='old'))
    assert runner.verify_phase_transition(previous,following,live,'old',sample) == pytest.approx(.08)
    following['points'][0]['positions'] = sample['position']
    with pytest.raises(RuntimeError,match='接缝'):
        runner.verify_phase_transition(previous,following,live,'old',sample)


@pytest.mark.parametrize('change', [dict(feedback_fresh=False),
    dict(command_writer_error='DDS publisher failed')])
def test_observation_hold_faults_take_existing_release_path(runner, change):
    assert hasattr(runner, 'observation_hold_active'), 'hold feedback guard is missing'
    live = dict(backend_state='ARMED', stop_status=dict(request_id='old'),
                feedback_fresh=True, command_writer_error=None)
    live.update(change)
    with pytest.raises(RuntimeError, match='保持'):
        runner.observation_hold_active(live, 'old')


def test_observation_stop_wins_even_if_feedback_has_disappeared(runner):
    assert hasattr(runner, 'observation_hold_active'), 'hold feedback guard is missing'
    live = dict(backend_state='ARMED', stop_status=dict(request_id='new'),
                feedback_fresh=False, command_writer_error='stopping')
    assert runner.observation_hold_active(live, 'old') is False


def test_observation_hold_continues_only_with_fresh_same_control_cycle(runner):
    assert hasattr(runner, 'observation_hold_active'), 'hold feedback guard is missing'
    live = dict(backend_state='ARMED', stop_status=dict(request_id='old'),
                feedback_fresh=True, command_writer_error=None)
    assert runner.observation_hold_active(live, 'old') is True


@pytest.mark.parametrize('preaction_mode', ['with_waist', 'without_waist'])
@pytest.mark.parametrize('review_policy', ['cad_checked','supervised_taught'])
@pytest.mark.parametrize('exit_kind', ['stop', 'stale', 'terminate',
    'leave_holding', 'leave_stop', 'leave_stale', 'leave_error'])
def test_main_hold_exit_keeps_control_only_after_verified_handoff(runner, tmp_path, monkeypatch, exit_kind, preaction_mode, review_policy):
    """Run the real main/finally; replace only ROS and board I/O boundaries."""
    import sys
    import types
    names = list(LEFT_JOINTS) + ['torso_Joint', 'Yaw_Joint']
    trajectory = dict(joint_names=names, points=[dict(positions=[0.] * 9)])
    saved_plan = dict(plan(), preaction_mode=preaction_mode)
    saved_plan.update(review_policy=review_policy,
        review_scope='operator_supervised_replay' if review_policy == 'supervised_taught' else 'exact_preaction_cad')
    monkeypatch.setattr(runner, 'prepare', lambda *a, **kw:
        (saved_plan, dict(trajectories=[trajectory], preaction_speed_scale=1., actual_duration_s=3.)))
    monkeypatch.setattr(sys, 'argv', ['runner', '--plan', str(tmp_path/'plan.json'),
                                     '--execute', '--leave-holding' if exit_kind.startswith('leave_') else '--hold-after'])
    monkeypatch.setattr(runner.signal, 'signal', lambda *a: None)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    (tmp_path/'config').mkdir()
    lift_source = dict(kind='column_motion_result_snapshot', boot_id='new-boot', continuous_feedback=False)
    (tmp_path/'config/hardware.json').write_text(json.dumps(dict(
        forwarded_url='http://127.0.0.1:8877', token_file='unused-token',
        lift_reference_m=.14924370215279245, lift_reference_source=lift_source)))
    calls, state_reads = [], []
    future = lambda result: SimpleNamespace(done=lambda: True, result=lambda: result)
    handle = SimpleNamespace(accepted=True,
        get_result_async=lambda: future(SimpleNamespace(result=SimpleNamespace(
            error_code=1 if exit_kind == 'leave_error' else 0, error_string='fixture trajectory failure'))),
        cancel_goal_async=lambda: calls.append('cancel'))
    control = SimpleNamespace(wait_for_service=lambda **kw: True,
        call_async=lambda request: calls.append(('control', request.data)) or
            future(SimpleNamespace(success=True)))
    node = SimpleNamespace(create_client=lambda *a: control,
                           destroy_node=lambda: calls.append('destroy'))

    def spin(*args, **kwargs):
        if exit_kind == 'terminate':
            raise KeyboardInterrupt('fixture SIGTERM')

    def module(name, **attributes):
        value = types.ModuleType(name)
        vars(value).update(attributes)
        monkeypatch.setitem(sys.modules, name, value)

    module('rclpy', init=lambda: None, create_node=lambda *a: node,
           spin_once=spin, shutdown=lambda: calls.append('shutdown'))
    module('rclpy.action', ActionClient=lambda *a: SimpleNamespace(
        wait_for_server=lambda **kw: True, send_goal_async=lambda goal: future(handle)))
    module('control_msgs.action', FollowJointTrajectory=SimpleNamespace(
        Goal=lambda: SimpleNamespace(trajectory=SimpleNamespace())))
    module('std_srvs.srv', SetBool=SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw)))
    module('rosidl_runtime_py.set_message', set_message_fields=lambda *a: None)

    class Board:
        released = False

        def request(self, path, *args):
            calls.append(('http', path))
            if path == '/conveyor/stop':
                self.released = True
                return dict(accepted=True, request_id='stop')
            state_reads.append(path)
            if len(state_reads) == 1 or self.released:
                return dict(backend_state='DISARMED', control_released=True)
            return dict(backend_state='ARMED', control_released=False,
                feedback_fresh=exit_kind not in ('stale', 'leave_stale'), command_writer_error=None,
                stop_status=dict(request_id='new' if len(state_reads) >= 3 and exit_kind in ('stop', 'leave_stop') else None))

    board = Board()
    module('g1_move.hardware_control', BoardHTTPClient=lambda *a: board)
    references = []
    def reader(*a, **kw):
        references.append(kw['lift_reference_m'])
        return SimpleNamespace(poll=lambda: dict(name=list(UPPER_JOINTS), position=[0.] * 16,
                                                metadata=dict(sample_id='fixture')))
    module('g1_move.conveyor_joint_state', JointStateReader=reader)
    if exit_kind in ('stop', 'leave_holding'):
        runner.main()
    else:
        with pytest.raises(KeyboardInterrupt if exit_kind == 'terminate' else RuntimeError):
            runner.main()
    saved = json.loads((tmp_path/'real_first_step.json').read_text())
    assert saved['preaction_mode'] == preaction_mode
    assert saved['review_policy'] == review_policy
    assert saved['cad_checked'] is (review_policy == 'cad_checked')
    assert saved['waist_motion_requested'] is (preaction_mode == 'with_waist')
    if preaction_mode == 'without_waist':
        assert saved['waist_motion_completed'] is False
    assert references == [.14924370215279245]
    assert saved['lift_reference_m'] == .14924370215279245
    assert saved['lift_reference_source'] == lift_source
    assert calls.count(('http', '/conveyor/stop')) == (0 if exit_kind == 'leave_holding' else 1)
    assert calls.count(('control', True)) == 1
    assert saved['control_released'] is (exit_kind != 'leave_holding')
    assert saved['holding_observation_pose'] is (exit_kind == 'leave_holding')
    if exit_kind == 'leave_holding':
        assert saved['full_preaction_completed'] is True
        assert saved['nominal_joint_positions'] == dict.fromkeys(names, 0.)
        assert saved['stage'] == 'watching_green_belt'
    assert calls[-2:] == ['destroy', 'shutdown']
