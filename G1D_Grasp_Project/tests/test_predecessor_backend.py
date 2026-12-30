"""Recovered predecessor control contract; all SDK/ROS transport is stubbed."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'tracks/predecessor_anygrasp/runtime'
BACKEND = RUNTIME / 'onboard/trajectory_bridge/g1_d_trajectory_bridge/trajectory_backend.py'


def load_backend():
    tree = ast.parse(BACKEND.read_text())
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and
        (node.level or (node.module or '').startswith('unitree_sdk2py')))]
    tree.body.insert(0, ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0))
    namespace = {'__name__': 'offline_predecessor_backend',
                 'DEFAULT_SOCKET_PATH': '/unused-test-socket'}
    exec(compile(ast.fix_missing_locations(tree), str(BACKEND), 'exec'), namespace)
    return SimpleNamespace(**namespace)


class WaitingThread:
    def __init__(self, joins_until_done=2):
        self.remaining = joins_until_done
        self.joins = 0

    def is_alive(self):
        return self.remaining > 0

    def join(self, timeout=None):
        self.joins += 1
        self.remaining -= 1


@pytest.fixture
def case(tmp_path):
    mod = load_backend()
    namespace = mod.build_hold_command.__globals__
    namespace['LEFT_ARM_FINAL_FEEDBACK_ENABLED'] = False
    namespace['unitree_hg_msg_dds__LowCmd_'] = lambda: SimpleNamespace(
        motor_cmd=[SimpleNamespace() for _ in range(35)])
    clock = SimpleNamespace(now=-3.)

    def now():
        clock.now += 3.
        return clock.now

    namespace['time'] = SimpleNamespace(monotonic=now, sleep=lambda _: None)
    q, dq = [0.] * 35, [0.] * 35
    q[16] = .87
    command = mod.build_hold_command(q, 5)
    command.motor_cmd[22].q = .25
    order, statuses, logs = [], [], []
    publisher = SimpleNamespace(Close=lambda: order.append('close'))
    writer = mod.ContinuousCommandWriter(publisher, None, command)
    b = mod.UnitreeTrajectoryBackend.__new__(mod.UnitreeTrajectoryBackend)
    b._writer, b._lowcmd_publisher = writer, publisher
    b._cache = SimpleNamespace(wait=lambda _: True,
        snapshot=lambda: (q, dq, 5, 0, .001))
    b._state_lock = threading.RLock()
    b._mode_operation_lock = threading.Lock()
    b._execution_lock = threading.Lock()
    b._state = 'ARMED'
    b._execution_thread = None
    b._active_goal_id = 'test'
    b._cancel_event = threading.Event()
    b._shutdown_requested = threading.Event()
    b._publish_status = lambda *args: statuses.append(args)
    b._send_backend_state = lambda *args: None
    b._log = lambda *args: logs.append(args)
    b._high_level_released = True
    b._restore_ai_mode = lambda *a, **kw: order.append('restore') or True
    b._check_ai_once = lambda: True
    b._socket_path = str(tmp_path / 'backend.sock')
    b._lock_file = None
    b._server_socket = None
    b._connection_lock = threading.Lock()
    b._client = None
    return SimpleNamespace(mod=mod, b=b, writer=writer, publisher=publisher,
        command=command, q=q, dq=dq, order=order, statuses=statuses, logs=logs)


def payload(case, first_time=0):
    names = list(case.mod.LEFT_ARM_JOINTS)
    positions = [case.q[case.mod.JOINT_TO_INDEX[n]] for n in names]
    return {'goal_id': 'test', 'joint_names': names, 'points': [
        {'positions': positions.copy(), 'time_from_start_ns': first_time},
        {'positions': positions.copy(), 'time_from_start_ns': 1_000_000_000}]}


def test_incident_zero_time_first_point_is_accepted_without_lead_in(case):
    case.q[18] = 1.404779
    case.command.motor_cmd[18].q = 1.404887
    data = payload(case)
    for point in data['points']:
        point['positions'][3] = 1.404899
    error, group, normalized = case.b._validate_trajectory(data)
    assert error is None
    assert normalized['points'][0]['time_from_start'] == 0
    assert normalized['points'][0]['positions'][3] == 1.404899
    writes = []
    update = case.writer.update_targets

    def record(targets):
        update(targets)
        writes.append(targets)

    case.writer.update_targets = record
    case.b._check_running_safety = lambda _: (_ for _ in ()).throw(
        RuntimeError('stop fixture after first real update'))
    case.b._execute_trajectory('test', group, normalized)
    assert any(event[1] == 'executing' for event in case.statuses)
    assert writes[0][18] == 1.404899


@pytest.mark.parametrize('invalid, reason', [
    ('start', '首点与实测当前位置差异过大'),
    ('negative', 'time_from_start 非法'),
    ('repeated', 'time_from_start 非法'),
    ('speed', '分段速度过大'),
    ('initial_speed', '起点到首点分段速度过大'),
    ('duration', '超过 60.0s'),
])
def test_original_rejections_are_retained(case, invalid, reason):
    data = payload(case)
    if invalid == 'start':
        data['points'][0]['positions'][0] += case.mod.MAX_START_TARGET_ERROR + .001
    elif invalid == 'negative':
        data['points'][0]['time_from_start_ns'] = -1
    elif invalid == 'repeated':
        data['points'][1]['time_from_start_ns'] = 0
    elif invalid == 'speed':
        data['points'][1]['positions'][0] += .04
        data['points'][1]['time_from_start_ns'] = 100_000_000
    elif invalid == 'initial_speed':
        data['points'][0]['positions'][0] += .04
        data['points'][0]['time_from_start_ns'] = 100_000_000
    elif invalid == 'duration':
        data['points'][1]['time_from_start_ns'] = 60_000_000_001
    assert reason in case.b._validate_trajectory(data)[0]


def test_fault_preserves_last_command_and_latches_recovery(case):
    data = payload(case)
    data['points'][1]['positions'][1] += .1
    _, group, normalized = case.b._validate_trajectory(data)
    captured = []

    def fail(_):
        captured.append(deepcopy([vars(m) for m in case.command.motor_cmd]))
        raise RuntimeError('transport or tracking fault')

    case.b._check_running_safety = fail
    case.b._execute_trajectory('test', group, normalized)
    assert captured
    assert [vars(m) for m in case.command.motor_cmd] == captured[0]
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert '未确认实物停稳' in case.statuses[-1][2]
    assert not case.b._enable_control()[0]
    assert not case.b._submit_trajectory(data)[0]


def test_writer_stop_reports_actual_thread_exit(case):
    case.writer._thread = WaitingThread()
    assert case.writer.stop() is False
    assert case.writer.is_running() is True
    assert case.writer.stop() is True
    assert case.writer.is_running() is False


@pytest.mark.parametrize('outcome', [False, RuntimeError('mode disconnected')])
def test_failed_ai_recovery_retains_publisher_and_command(case, outcome):
    def restore(_):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    case.b._restore_ai_mode = restore
    before = deepcopy([vars(m) for m in case.command.motor_cmd])
    assert not case.b._disable_control()[0]
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.b._writer is case.writer
    assert case.b._lowcmd_publisher is case.publisher
    assert not case.writer._stop.is_set()
    assert case.order == []
    assert [vars(m) for m in case.command.motor_cmd] == before


def test_disarm_cannot_claim_release_while_writer_lives(case):
    case.writer._thread = WaitingThread()
    assert not case.b._disable_control()[0]
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.b._writer is case.writer
    assert case.b._lowcmd_publisher is case.publisher
    assert case.order == ['restore']
    assert case.b._disable_control()[0]
    assert case.b._state == 'DISARMED'
    assert case.b._writer is None and case.b._lowcmd_publisher is None
    assert case.order == ['restore', 'restore', 'close']


def test_worker_timeout_does_not_begin_ai_handoff(case):
    case.b._execution_thread = WaitingThread()
    assert not case.b._disable_control()[0]
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.order == []
    assert not case.writer._stop.is_set()


def test_publisher_close_failure_is_not_disarmed(case):
    case.publisher.Close = lambda: (_ for _ in ()).throw(RuntimeError('DDS busy'))
    assert not case.b._disable_control()[0]
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.b._writer is case.writer
    assert case.b._lowcmd_publisher is case.publisher


def test_shutdown_waits_for_worker_and_writer_exit(case):
    worker, writer_thread = WaitingThread(), WaitingThread()
    case.b._execution_thread = worker
    case.writer._thread = writer_thread

    def restore(*args, **kwargs):
        assert not worker.is_alive()
        case.order.append('restore')
        return True

    def close():
        assert not writer_thread.is_alive()
        case.order.append('close')

    case.b._restore_ai_mode = restore
    case.publisher.Close = close
    case.b.safe_shutdown()
    assert worker.joins == writer_thread.joins == 2
    assert case.order == ['restore', 'close']
    assert case.b._state == 'DISARMED'


def test_hold_command_uses_waist_12_14_and_leaves_13_unused(case):
    enabled = {i for i, m in enumerate(case.command.motor_cmd) if m.mode}
    assert enabled == {12, 14, *range(15, 29)}
    case.dq[14] = .21
    with pytest.raises(RuntimeError, match='14:'):
        case.mod.validate_state(case.b._cache.snapshot(), require_stationary=True)
    case.dq[14], case.dq[13] = 0, .21
    case.mod.validate_state(case.b._cache.snapshot(), require_stationary=True)


def test_state_reader_and_bridge_share_correct_physical_mapping():
    path = RUNTIME / 'onboard/state/unitree_reader.py'
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.ImportFrom) and (n.module or '').startswith('unitree_sdk2py'))]
    ns = {'__name__': 'offline_reader'}
    exec(compile(tree, str(path), 'exec'), ns)
    states = [SimpleNamespace(q=i / 10, dq=i / 100, tau_est=0.) for i in range(35)]
    ns['lowstate_callback'](SimpleNamespace(motor_state=states))
    assert ns['latest_state']['waist_yaw_position'] == 1.2
    assert ns['latest_state']['waist_pitch_position'] == 1.4

    path = RUNTIME / 'onboard/state/g1_d_state_bridge/g1_d_state_bridge/state_bridge_node.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    publish = next(n for n in cls.body if getattr(n, 'name', '') == 'publish_joint_state')
    joint_names = next(n for n in tree.body if isinstance(n, ast.Assign)
        and any(getattr(t, 'id', '') == 'JOINT_NAMES' for t in n.targets))
    result = []
    from io import StringIO
    ns.update({'JointState': lambda: SimpleNamespace(header=SimpleNamespace()),
        'open': lambda *_: StringIO(json.dumps(ns['latest_state'])),
        'os': SimpleNamespace(path=SimpleNamespace(exists=lambda _: True)),
        'math': __import__('math'), 'STATE_FILE': '/unused'})
    exec(compile(ast.Module(body=[joint_names, publish], type_ignores=[]), str(path), 'exec'), ns)
    fake = SimpleNamespace(publisher=SimpleNamespace(publish=result.append),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None)))
    ns['publish_joint_state'](fake)
    actual = dict(zip(result[0].name, result[0].position))
    assert actual['Yaw_Joint'] == 1.4
    assert actual['torso_Joint'] == 1.2


def test_endpoint_feedback_speed_restores_original_point_one(case):
    config = json.loads((RUNTIME / 'config/endpoint_feedback_v2.json').read_text())
    assert case.mod.LEFT_ARM_FINAL_FEEDBACK_HARD_ABS_DQ == .10
    assert config['left_arm']['hard_abort_above_abs_dq_rad_sec'] == .10
    assert not hasattr(case.mod.UnitreeTrajectoryBackend, '_validate_start_transition')
    assert not hasattr(case.mod.ContinuousCommandWriter, 'update_shoulder_command')


def test_frontend_reports_latched_recovery_before_publisher_preflight():
    path = RUNTIME / 'onboard/trajectory_bridge/g1_d_trajectory_bridge/trajectory_frontend.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
        and any(getattr(m, 'name', '') == '_set_control_callback' for m in n.body))
    method = next(n for n in cls.body if getattr(n, 'name', '') == '_set_control_callback')
    ns = {'COMMAND_ACK_TIMEOUT': 1.}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), ns)
    fake = SimpleNamespace(_client=SimpleNamespace(request=lambda *a, **kw:
        (True, '', {'state': 'RECOVERY_REQUIRED'})),
        count_publishers=lambda _: 1, count_subscribers=lambda _: 1)
    response = ns['_set_control_callback'](fake, SimpleNamespace(data=True), SimpleNamespace())
    assert response.success is False
    assert 'RECOVERY_REQUIRED' in response.message
    assert 'DISARM' in response.message
