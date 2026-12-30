"""Real backend/writer logic with in-memory messages; no ROS, DDS or motors."""
import ast
from copy import deepcopy
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from test_backend_start_transition import load_backend


@pytest.fixture
def case():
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
    cmd = mod.build_hold_command(q, 5)
    cmd.motor_cmd[22].q = .25  # Non-executing arm also needs its support preserved.
    writer = mod.ContinuousCommandWriter(None, None, cmd)
    backend = mod.UnitreeTrajectoryBackend.__new__(mod.UnitreeTrajectoryBackend)
    backend._writer = writer
    backend._cache = SimpleNamespace(snapshot=lambda: (q, dq, 5, 0, .001))
    backend._state_lock = threading.RLock()
    backend._mode_operation_lock = threading.Lock()
    backend._execution_lock = threading.Lock()
    backend._state = 'ARMED'
    backend._execution_thread = None
    backend._active_goal_id = 'test'
    backend._cancel_event = threading.Event()
    backend._shutdown_requested = threading.Event()
    statuses, events = [], []
    backend._publish_status = lambda *args: statuses.append(args)
    backend._send_backend_state = lambda text: events.append((backend._state, text))
    backend._log = lambda *args: None
    backend._high_level_released = True
    positions = [q[i] for i in range(15, 22)]
    trajectory = {'joint_names': list(mod.LEFT_ARM_JOINTS), 'points': []}
    for seconds, shoulder in [(1., .87), (2., .97), (3., 1.078960849)]:
        point = positions.copy()
        point[1] = shoulder
        trajectory['points'].append({'positions': point, 'time_from_start': seconds})
    return SimpleNamespace(mod=mod, backend=backend, writer=writer, cmd=cmd,
                           q=q, dq=dq, trajectory=trajectory, statuses=statuses,
                           events=events)


def command_values(case):
    return deepcopy([vars(motor) for motor in case.cmd.motor_cmd])


@pytest.mark.parametrize('fault', ['speed', 'stale', 'writer'])
def test_abort_does_not_remove_pd_support_or_change_other_joints(case, fault):
    b = case.backend
    captured = []

    def fail_after_command(writer):
        captured.append(command_values(case))
        if fault == 'stale':
            b._cache = SimpleNamespace(snapshot=lambda: ([], [], 5, 0, 1.))
        elif fault == 'writer':
            writer._error = RuntimeError('transport unavailable')
        raise RuntimeError(fault)

    b._check_running_safety = fail_after_command
    b._execute_trajectory('test', 'left_arm', case.trajectory)
    assert captured and command_values(case) == captured[0]
    assert case.cmd.motor_cmd[16].q == pytest.approx(1.078960849)
    # Recorded failure had about 8.36 Nm of proportional support before reset.
    assert 40 * (case.cmd.motor_cmd[16].q - .87) == pytest.approx(8.35843396)
    assert b._state == 'RECOVERY_REQUIRED'
    assert case.statuses[-1][1] == 'aborted'
    assert '未确认实物停稳' in case.statuses[-1][2]
    if fault == 'writer':
        assert 'transport unavailable' in case.statuses[-1][2]


@pytest.mark.parametrize('phase', ['interpolation', 'settling'])
def test_cancel_preserves_current_command_in_both_loops(case, phase):
    b = case.backend
    captured = []
    checks = 0
    original_check = b._check_running_safety

    def cancel_after_check(writer):
        nonlocal checks
        checks += 1
        result = original_check(writer)
        if (phase == 'interpolation' and checks == 1) or checks == 2:
            b._cancel_event.set()
            captured.append(command_values(case))
        return result

    if phase == 'interpolation':
        case.trajectory['points'][-1]['time_from_start'] = 6.
    b._check_running_safety = cancel_after_check
    b._execute_trajectory('test', 'left_arm', case.trajectory)
    assert command_values(case) == captured[0]
    assert b._state == 'RECOVERY_REQUIRED'
    assert case.statuses[-1][1] == 'canceled'


def test_recovery_blocks_goals_and_repeated_arm_without_dds_preflight(case):
    b = case.backend
    b._state = 'RECOVERY_REQUIRED'
    b._state_payload = lambda: {'state': b._state}
    before = command_values(case)
    success, message, _ = b._handle_request('set_control', {'enabled': True})
    assert not success and 'RECOVERY_REQUIRED' in message
    assert not b._submit_trajectory({'goal_id': 'new'})[0]
    assert command_values(case) == before
    assert b._execution_thread is None


def test_writer_failure_before_first_trajectory_write_still_latches_recovery(case):
    b = case.backend
    case.writer._error = RuntimeError('writer failed before first update')
    before = command_values(case)
    b._execute_trajectory('test', 'left_arm', case.trajectory)
    assert b._state == 'RECOVERY_REQUIRED'
    assert command_values(case) == before
    assert not b._enable_control()[0]
    assert case.statuses[-1][1] == 'aborted'


def test_cancel_preserves_actual_bounded_feedback_offset(case):
    namespace = case.mod.build_hold_command.__globals__
    namespace['LEFT_ARM_FINAL_FEEDBACK_ENABLED'] = True
    clock = SimpleNamespace(now=0.)

    def now():
        clock.now += .05
        return clock.now

    namespace['time'] = SimpleNamespace(monotonic=now, sleep=lambda _: None)
    update = case.writer.update_targets
    captured = []
    nominal = case.trajectory['points'][-1]['positions'][1]

    def cancel_after_compensation(targets):
        update(targets)
        if case.cmd.motor_cmd[16].q > nominal + .0001:
            captured.append(command_values(case))
            case.backend._cancel_event.set()

    case.writer.update_targets = cancel_after_compensation
    case.backend._execute_trajectory('test', 'left_arm', case.trajectory)
    assert len(captured) == 1
    assert command_values(case) == captured[0]
    assert case.cmd.motor_cmd[16].q > nominal
    assert case.backend._state == 'RECOVERY_REQUIRED'
    assert case.statuses[-1][1] == 'canceled'


def test_submit_rechecks_state_after_validation(case):
    b = case.backend

    def validate(_):
        b._state = 'RECOVERY_REQUIRED'
        return None, 'left_arm', case.trajectory

    b._validate_trajectory = validate
    assert not b._submit_trajectory({'goal_id': 'new'})[0]
    assert b._execution_thread is None


@pytest.mark.parametrize('active', [False, True])
def test_frontend_disconnect_latches_recovery_even_when_idle(case, active):
    b = case.backend
    if active:
        b._execution_thread = SimpleNamespace(is_alive=lambda: True)
    before = command_values(case)
    b._on_frontend_disconnect()
    assert b._state == 'RECOVERY_REQUIRED'
    assert command_values(case) == before
    if active:
        assert b._cancel_event.is_set()


def test_disarm_keeps_ownership_of_state_when_worker_exits(case):
    b = case.backend

    def disabling_during_motion(writer):
        b._state = 'DISABLING'
        raise RuntimeError('cancel while disarming')

    b._check_running_safety = disabling_during_motion
    b._execute_trajectory('test', 'left_arm', case.trajectory)
    assert b._state == 'DISABLING'


def test_disarm_worker_timeout_remains_recovery_required(case):
    b = case.backend
    b._execution_thread = SimpleNamespace(is_alive=lambda: True, join=lambda **_: None)
    assert not b._disable_control()[0]
    assert b._state == 'RECOVERY_REQUIRED'
    assert b._cancel_event.is_set()
    assert not case.writer._stop.is_set()


@pytest.mark.parametrize('restored', [False, True])
def test_disarm_only_releases_writer_after_ai_confirmation(case, restored):
    b = case.backend
    b._state = 'RECOVERY_REQUIRED'
    order = []
    b._restore_ai_mode = lambda _: order.append('confirm_ai') or restored
    stop = case.writer.stop

    def stop_writer():
        order.append('stop_writer')
        stop()

    case.writer.stop = stop_writer
    b._release_lowcmd_publisher = lambda: order.append('release_publisher') or True
    assert b._disable_control()[0] == restored
    assert order == (['confirm_ai', 'stop_writer', 'release_publisher']
                     if restored else ['confirm_ai'])
    assert b._state == ('DISARMED' if restored else 'RECOVERY_REQUIRED')
    assert case.writer._stop.is_set() == restored


def test_frontend_reports_recovery_before_endpoint_count_error():
    path = Path(__file__).resolve().parents[1] / (
        'onboard/trajectory_bridge/g1_d_trajectory_bridge/trajectory_frontend.py')
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and any(isinstance(m, ast.FunctionDef) and m.name == '_set_control_callback'
                       for m in n.body))
    method = next(n for n in cls.body if getattr(n, 'name', '') == '_set_control_callback')
    namespace = {'COMMAND_ACK_TIMEOUT': 1.}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    frontend = SimpleNamespace(
        _client=SimpleNamespace(request=lambda *a, **k:
            (True, '', {'state': 'RECOVERY_REQUIRED'})),
        count_publishers=lambda _: 1, count_subscribers=lambda _: 1)
    response = namespace['_set_control_callback'](
        frontend, SimpleNamespace(data=True), SimpleNamespace())
    assert response.success is False
    assert 'RECOVERY_REQUIRED' in response.message
    assert 'DISARM' in response.message
