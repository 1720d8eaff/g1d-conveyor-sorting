"""Checks for a bounded ROS baseline; none connect to a robot."""
import importlib.util
import json
import math
from pathlib import Path
import signal
import sys
from types import ModuleType, SimpleNamespace

import pytest


SOURCE = Path(__file__).parents[1] / 'tools' / 'run_shoulder_baseline.py'


@pytest.fixture
def mod():
    assert SOURCE.exists(), 'baseline runner has not been implemented'
    spec = importlib.util.spec_from_file_location('shoulder_baseline', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample(module, q=.04, age=.01):
    positions = dict.fromkeys(module.CONTROL_NAMES, 0.)
    positions[module.SHOULDER] = q
    return dict(q=positions, dq=dict.fromkeys(module.CONTROL_NAMES, 0.), age=age)


def test_plan_is_left_seven_only_and_preserves_other_joints(mod):
    initial = sample(mod)
    plan = mod.make_plan(initial)
    assert plan['joint_names'] == list(mod.LEFT_NAMES)
    assert plan['duration_s'] == 6.
    assert plan['hold_s'] == 3.
    assert plan['target_q'] == pytest.approx(.04 + math.radians(3))
    assert plan['positions'][0][1] == .04
    assert plan['positions'][1][1] == plan['target_q']
    for index in (0, 2, 3, 4, 5, 6):
        assert plan['positions'][0][index] == plan['positions'][1][index]


def test_plan_anchors_existing_commands_without_withdrawing_support(mod):
    initial = sample(mod)
    held = {str(i): {'q': .02} for i in mod.CONTROL_INDICES}
    held['16']['q'] = .05
    plan = mod.make_plan(initial, held)
    assert plan['positions'][0][1] == .05
    assert plan['target_q'] == pytest.approx(.04 + math.radians(3))
    for index in (0, 2, 3, 4, 5, 6):
        assert plan['positions'][0][index] == .02
        assert plan['positions'][1][index] == .02


def test_absolute_target_uses_shared_trial_origin_not_latest_ai_position(mod):
    held = {str(i): {'q': .03} for i in mod.CONTROL_INDICES}
    held['16']['q'] = .055
    plan = mod.make_plan(sample(mod, .052), held, target_deg=7.5490722828852)
    assert plan['target_q'] == pytest.approx(math.radians(7.5490722828852))
    assert plan['positions'][0][1] == .055
    assert plan['positions'][1][0] == .03


@pytest.mark.parametrize('target', [0., -1., 20., float('nan'), float('inf')])
def test_invalid_absolute_target_rejected(mod, target):
    with pytest.raises(ValueError):
        mod.make_plan(sample(mod, .052), target_deg=target)


def test_absolute_target_rejects_more_than_nine_degree_change(mod):
    with pytest.raises(ValueError):
        mod.make_plan(sample(mod, .0), target_deg=10.)


def test_absolute_target_rejects_command_above_point_two_five_rad(mod):
    with pytest.raises(ValueError):
        mod.make_plan(sample(mod, .14), target_deg=14.5)


def test_fixed_series_has_only_thirty_forty_holds_and_bounded_reference(mod):
    held = {str(i): {'q': .02} for i in mod.CONTROL_INDICES}
    held['16']['q'] = .04
    plan = mod.make_series_plan(sample(mod), held)
    assert [stage['group'] for stage in plan['stages']] == [30, 40]
    assert plan['total_duration_s'] < 60.
    assert plan['samples'][0]['positions'][1] == .04
    assert plan['samples'][-1]['positions'][1] == pytest.approx(math.radians(40))
    for stage in plan['stages']:
        assert stage['end_s']-stage['hold_start_s'] == 5.
        assert stage['timeout_s'] == stage['ramp_s'] + 10.
    for before, after in zip(plan['samples'], plan['samples'][1:]):
        dt = after['time_s']-before['time_s']
        delta = after['positions'][1]-before['positions'][1]
        assert 0 <= delta <= .020000000001
        assert delta/dt <= .020000000001
        for index in (0, 2, 3, 4, 5, 6):
            assert after['positions'][index] == .02


def test_series_permission_does_not_widen_default_or_start_window(mod):
    with pytest.raises(ValueError):
        mod.validate_sample(sample(mod, .5))
    mod.validate_sample(sample(mod, .5), series=True)
    with pytest.raises(ValueError):
        mod.make_series_plan(sample(mod, .5))
    with pytest.raises(ValueError):
        mod.validate_sample(sample(mod, math.radians(40)+.031), series=True)


def test_series_guard_uses_current_command_error_not_distant_nominal_goal(mod):
    mod.validate_tracking_error(.03, .02)
    with pytest.raises(ValueError):
        mod.validate_tracking_error(.31, .1)


@pytest.mark.parametrize('q', [-.021, .151, float('nan'), float('inf')])
def test_start_outside_small_window_rejected(mod, q):
    with pytest.raises(ValueError):
        mod.make_plan(sample(mod, q))


@pytest.mark.parametrize('age', [-.01, .101, float('nan')])
def test_stale_or_invalid_actual_state_rejected(mod, age):
    with pytest.raises(ValueError):
        mod.validate_sample(sample(mod, age=age))


def test_all_arm_velocity_and_non_shoulder_drift_are_checked(mod):
    initial = sample(mod)
    changed = sample(mod)
    changed['dq']['right_elbow_joint'] = .151
    with pytest.raises(ValueError, match='speed'):
        mod.validate_sample(changed, initial['q'])
    changed = sample(mod)
    changed['q']['left_wrist_roll_joint'] = .036
    with pytest.raises(ValueError, match='drift'):
        mod.validate_sample(changed, initial['q'])


def test_missing_measured_velocity_rejected(mod):
    value = sample(mod)
    del value['dq']['right_elbow_joint']
    with pytest.raises(ValueError):
        mod.validate_sample(value)


def test_excessive_shoulder_position_rejected(mod):
    with pytest.raises(ValueError):
        mod.validate_sample(sample(mod, .251))


@pytest.mark.parametrize('updates', [dict(state='ARMED'), dict(active_goal_id='old'),
    dict(lowcmd_active=True), dict(lowstate_age=.101)])
def test_preflight_rejects_active_or_stale_backend(mod, updates):
    payload = dict(state='DISARMED', active_goal_id='', lowcmd_active=False,
                   lowstate_age=.01)
    payload.update(updates)
    with pytest.raises(ValueError):
        mod.validate_backend(payload)


def test_disabled_endpoint_marker_required(mod):
    mod.validate_backend_log('左臂有限终点反馈=DISABLED；环境变量 G1D_ENABLE_BOUNDED_ENDPOINT_FEEDBACK=0')
    for text in ('', '左臂有限终点反馈=ENABLED',
                 '左臂有限终点反馈=DISABLED\n左臂有限终点反馈=ENABLED'):
        with pytest.raises(ValueError):
            mod.validate_backend_log(text)


def test_actual_command_must_keep_official_gains_and_zero_feedforward(mod):
    motor = dict(q=.04, dq=0., tau=0., kp=40., kd=1., mode=1)
    mod.validate_command(motor)
    for key, value in [('tau', .1), ('kp', 80.), ('kd', 3.), ('mode', 0),
                       ('q', float('nan')), ('dq', .01)]:
        invalid = dict(motor, **{key: value})
        with pytest.raises(ValueError):
            mod.validate_command(invalid)


def test_summary_reports_errors_without_claiming_robot_precision(mod):
    report = mod.summarize([dict(phase='hold', error_rad=.02),
                            dict(phase='hold', error_rad=.03)], 'succeeded')
    assert report['mean_hold_error_rad'] == pytest.approx(.025)
    assert report['precision_pass'] is None
    assert report['backend_status'] == 'succeeded'


def fake_ros(monkeypatch, module, *, arm_delay=.02, interrupt_arm=False, disarm_success=True,
             early_query_transition=False):
    """Exercise the real ROS adapter with a clocked, in-memory ROS boundary."""
    env = SimpleNamespace(now=0., armed=False, callbacks={}, pending=[], controls=[],
                          publications=[], trajectory=None, interrupt_sent=False,
                          subscriptions=[], arm_delay=arm_delay, messages=[], observer_enabled=False)

    class Message:
        def __init__(self):
            self.header = SimpleNamespace(frame_id='')
            self.time_from_start = SimpleNamespace(sec=0, nanosec=0)
            self.points = []

    class Future:
        def __init__(self, deadline, callback):
            self.deadline, self.callback = deadline, callback
            self.answer = None
        def done(self):
            return self.answer is not None
        def result(self):
            return self.answer

    class Client:
        def __init__(self, name):
            self.name = name
        def service_is_ready(self):
            return True
        def call_async(self, request):
            if self.name.endswith('get_trajectory_control'):
                answer = lambda: SimpleNamespace(success=True, message=json.dumps(dict(
                    state=('ENABLING' if early_query_transition and env.controls == [True, False]
                           else ('DISARMED' if not env.armed else 'ARMED')), active_goal_id='',
                    lowcmd_active=env.armed, lowstate_age=0.)))
                delay = .01
            else:
                env.controls.append(bool(request.data))
                def answer():
                    success = request.data or disarm_success
                    if success:
                        env.armed = bool(request.data)
                    return SimpleNamespace(success=success, message='ok' if success else 'cannot recover ai')
                delay = arm_delay if request.data else .02
            future = Future(env.now + delay, answer)
            env.pending.append(future)
            return future

    class Publisher:
        def get_subscription_count(self):
            return 1
        def publish(self, message):
            env.publications.append(message)
            env.trajectory = (env.now, message)
            callback = env.callbacks['/g1_d/trajectory_status']
            callback(SimpleNamespace(data=json.dumps(dict(
                goal_id=message.header.frame_id.removeprefix('g1d:'), state='executing'))))

    class Node:
        def __init__(self, name):
            pass
        def create_subscription(self, typ, topic, callback, qos):
            env.callbacks[topic] = callback
            env.subscriptions.append((topic, env.armed))
            return topic
        def create_client(self, typ, topic):
            return Client(topic)
        def create_publisher(self, typ, topic, qos):
            assert topic == '/g1_d/trajectory_command'
            return Publisher()
        def count_publishers(self, topic):
            return int(env.armed) if topic == '/lowcmd' else 1
        def count_subscribers(self, topic):
            return 1
        def destroy_subscription(self, sub):
            env.callbacks.pop(sub, None)
        def destroy_node(self):
            pass

    def spin_once(node, timeout_sec):
        env.now += .01
        for future in env.pending:
            if not future.done() and env.now >= future.deadline:
                future.answer = future.callback()
        if interrupt_arm and env.controls == [True] and not env.interrupt_sent and env.now > .2:
            env.interrupt_sent = True
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        positions = dict.fromkeys(module.CONTROL_NAMES, 0.)
        positions[module.SHOULDER] = .04
        if env.trajectory:
            start, msg = env.trajectory
            elapsed = env.now-start
            positions[module.SHOULDER] = msg.points[-1].positions[1]
            for before, after in zip(msg.points, msg.points[1:]):
                if elapsed <= after.time_from_start.sec:
                    ratio = max(0., (elapsed-before.time_from_start.sec) /
                                (after.time_from_start.sec-before.time_from_start.sec))
                    positions[module.SHOULDER] = before.positions[1] + (
                        after.positions[1]-before.positions[1])*ratio
                    break
        motors = [SimpleNamespace(q=0., dq=0., tau_est=0., motorstate=0) for _ in range(35)]
        for name, index in zip(module.CONTROL_NAMES, module.CONTROL_INDICES):
            motors[index].q = positions[name]
        env.messages.append(dict(kind='state', motors=[vars(item) for item in motors],
                                 mode_machine=5, mode_pr=0, tick=int(env.now*1000), received=env.now))
        env.callbacks['/joint_states'](SimpleNamespace(name=list(positions), position=list(positions.values())))
        if env.armed and env.observer_enabled:
            commands = [SimpleNamespace(q=item.q, dq=0., tau=0., kp=40., kd=1., mode=1) for item in motors]
            env.messages.append(dict(kind='command', motors=[vars(item) for item in commands],
                                     mode_machine=5, mode_pr=0, received=env.now))

    class Observer:
        def __init__(self, args):
            pass
        def read_messages(self):
            messages, env.messages = env.messages, []
            return messages
        def enable_commands(self):
            assert env.armed
            env.observer_enabled = True
        def close(self):
            pass

    packages = {
        'rclpy': dict(init=lambda args: None, spin_once=spin_once, ok=lambda: True, shutdown=lambda: None),
        'rclpy.node': dict(Node=Node), 'rclpy.qos': dict(qos_profile_sensor_data=object()),
        'sensor_msgs.msg': dict(JointState=Message), 'std_msgs.msg': dict(String=Message),
        'std_srvs.srv': dict(SetBool=SimpleNamespace(Request=Message), Trigger=SimpleNamespace(Request=Message)),
        'trajectory_msgs.msg': dict(JointTrajectory=Message, JointTrajectoryPoint=Message),
        'unitree_hg.msg': dict(LowCmd=Message, LowState=Message),
    }
    for name, fields in packages.items():
        package = ModuleType(name)
        package.__dict__.update(fields)
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setattr(module.time, 'monotonic', lambda: env.now)
    monkeypatch.setattr(module.time, 'time', lambda: 1000. + env.now)
    monkeypatch.setattr(module, 'validate_process', lambda *_: None)
    monkeypatch.setattr(module, 'RawObserver', Observer)
    return env


def arguments(tmp_path, execute=True):
    return SimpleNamespace(execute=execute, backend_pid=42, backend_log='unused',
                           output=tmp_path/'baseline.jsonl', increment_deg=3, target_deg=None)


def test_default_check_never_arms_or_subscribes_lowcmd(mod, monkeypatch, tmp_path):
    env = fake_ros(monkeypatch, mod)
    assert mod.ros_run(arguments(tmp_path, execute=False)) == 0
    assert env.controls == []
    assert env.publications == []
    assert '/lowcmd' not in [topic for topic, _ in env.subscriptions]


def test_execute_records_actual_commands_and_always_disarms(mod, monkeypatch, tmp_path):
    env = fake_ros(monkeypatch, mod)
    assert mod.ros_run(arguments(tmp_path)) == 0
    assert env.controls == [True, False]
    assert not env.armed
    assert len(env.publications) == 1
    assert env.observer_enabled
    data = [json.loads(row) for row in (tmp_path/'baseline.jsonl').read_text().splitlines()]
    assert any(row['kind'] == 'command' for row in data)
    assert data[-1]['disarm_confirmed']
    assert data[-1]['precision_pass'] is None


@pytest.mark.parametrize('arm_delay,interrupt', [(2., True), (110., False)])
def test_interrupted_or_timed_out_arm_waits_late_result_then_disarms(mod, monkeypatch, tmp_path, arm_delay, interrupt):
    env = fake_ros(monkeypatch, mod, arm_delay=arm_delay, interrupt_arm=interrupt)
    assert mod.ros_run(arguments(tmp_path)) == 2
    assert env.controls[0] is True
    assert len(env.controls) >= 2 and all(value is False for value in env.controls[1:])
    assert not env.armed
    assert not env.publications


def test_disarm_failure_reports_recovery_without_killing_backend(mod, monkeypatch, tmp_path):
    env = fake_ros(monkeypatch, mod, disarm_success=False)
    assert mod.ros_run(arguments(tmp_path)) == 3
    assert env.armed
    data = [json.loads(row) for row in (tmp_path/'baseline.jsonl').read_text().splitlines()]
    assert data[-1]['disarm_confirmed'] is False
    assert 'RECOVERY_REQUIRED' in data[-1]['error']


def test_early_disarm_must_not_query_transition_and_skip_final_disarm(mod, monkeypatch, tmp_path):
    env = fake_ros(monkeypatch, mod, arm_delay=2., interrupt_arm=True, early_query_transition=True)
    assert mod.ros_run(arguments(tmp_path)) == 2
    assert not env.armed
    assert len(env.controls) >= 3


def test_nine_degree_ros_trajectory_passes_actual_backend_segment_validation(mod, monkeypatch, tmp_path):
    from test_backend_start_transition import load_backend

    env = fake_ros(monkeypatch, mod)
    args = arguments(tmp_path)
    args.increment_deg = 9
    assert mod.ros_run(args) == 0
    sent = env.publications[0]
    backend_module = load_backend()
    backend = backend_module.UnitreeTrajectoryBackend.__new__(backend_module.UnitreeTrajectoryBackend)
    q = [0.] * backend_module.EXPECTED_MOTOR_SLOTS
    q[16] = .04
    backend._cache = SimpleNamespace(snapshot=lambda: (q, [0.]*len(q), 5, 0, .001))
    backend._writer = SimpleNamespace(get_targets=lambda: {i: q[i] for i in backend_module.CONTROL_INDICES})
    payload = dict(joint_names=list(sent.joint_names), points=[dict(
        positions=point.positions, time_from_start_ns=point.time_from_start.sec*1_000_000_000
    ) for point in sent.points])
    error, group, normalized = backend._validate_trajectory(payload)
    assert error is None, error
    assert group == 'left_arm'
    assert [point['time_from_start'] for point in normalized['points']] == list(range(7))
    assert normalized['points'][0]['positions'][1] == .04
    assert normalized['points'][-1]['positions'][1] == pytest.approx(.04 + math.radians(9.))
    for first, second in zip(normalized['points'], normalized['points'][1:]):
        assert second['positions'][1] - first['positions'][1] == pytest.approx(math.radians(9.)/6.)


def test_fixed_series_one_arm_one_trajectory_two_distinct_holds_passes_real_backend(mod, monkeypatch, tmp_path):
    from test_backend_start_transition import load_backend

    env = fake_ros(monkeypatch, mod)
    args = arguments(tmp_path)
    args.series_30_40 = True
    assert mod.ros_run(args) == 0
    assert env.controls == [True, False]
    assert len(env.publications) == 1
    sent = env.publications[0]
    backend_module = load_backend()
    backend = backend_module.UnitreeTrajectoryBackend.__new__(backend_module.UnitreeTrajectoryBackend)
    q = [0.] * backend_module.EXPECTED_MOTOR_SLOTS
    q[16] = .04
    backend._cache = SimpleNamespace(snapshot=lambda: (q, [0.]*len(q), 5, 0, .001))
    backend._writer = SimpleNamespace(get_targets=lambda: {i: q[i] for i in backend_module.CONTROL_INDICES})
    payload = dict(joint_names=list(sent.joint_names), points=[dict(
        positions=point.positions, time_from_start_ns=point.time_from_start.sec*1_000_000_000
    ) for point in sent.points])
    error, _, normalized = backend._validate_trajectory(payload)
    assert error is None, error
    assert normalized['points'][-1]['time_from_start'] < 60
    data = [json.loads(row) for row in args.output.read_text().splitlines()]
    for group in (30, 40):
        rows = [row for row in data if row.get('phase') == 'hold' and row.get('group') == group]
        assert len(rows) >= 490
        assert all(row['nominal_target_rad'] == pytest.approx(math.radians(group)) for row in rows)
    assert data[-1]['disarm_confirmed']
    assert data[-1]['groups']['30']['hold_samples'] >= 490
    assert data[-1]['groups']['40']['hold_samples'] >= 490
