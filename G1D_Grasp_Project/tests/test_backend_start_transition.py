"""Exercise real backend methods with fake state/writer; no SDK, DDS or ROS."""
import ast
import math
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'onboard/trajectory_bridge/g1_d_trajectory_bridge/trajectory_backend.py'


def load_backend():
    tree = ast.parse(SOURCE.read_text())
    # Only omit hardware/transport imports, keeping the actual backend code.
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and
        (node.level or (node.module or '').startswith('unitree_sdk2py')))]
    tree.body.insert(0, ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0))
    namespace = {'__name__': 'offline_backend_test', 'DEFAULT_SOCKET_PATH': '/unused-test-socket'}
    exec(compile(ast.fix_missing_locations(tree), str(SOURCE), 'exec'), namespace)
    return SimpleNamespace(**namespace)


@pytest.fixture
def setup():
    mod = load_backend()
    backend = mod.UnitreeTrajectoryBackend.__new__(mod.UnitreeTrajectoryBackend)
    q = [0.] * mod.EXPECTED_MOTOR_SLOTS
    targets = {i: 0. for i in mod.CONTROL_INDICES}
    writes, statuses = [], []
    backend._cache = SimpleNamespace(snapshot=lambda: (q, [0.] * len(q), 5, 0, .001))
    backend._writer = SimpleNamespace(get_targets=lambda: targets.copy(),
        update_targets=lambda value: writes.append(value), raise_if_failed=lambda: None)
    backend._execution_lock = threading.Lock()
    backend._cancel_event = threading.Event()
    backend._shutdown_requested = threading.Event()
    backend._publish_status = lambda *args: statuses.append(args)
    backend._send_backend_state = lambda *args: None
    backend._log = lambda *args: None
    backend._state_lock = threading.Lock()
    backend._state = 'ARMED'
    backend._execution_thread = None
    backend._active_goal_id = None
    backend._check_running_safety = lambda writer: (_ for _ in ()).throw(RuntimeError('test stops after first write'))
    return mod, backend, q, targets, writes, statuses


def payload(mod, q, group='left_arm', first_time=.2):
    names = list(mod.EXPECTED_GROUPS[group])
    positions = [q[mod.JOINT_TO_INDEX[n]] for n in names]
    return {'goal_id': 'test', 'joint_names': names, 'points': [
        {'positions': positions, 'time_from_start_ns': round(first_time * 1e9)},
        {'positions': positions, 'time_from_start_ns': 1_000_000_000}]}


def test_historical_hidden_jump_rejected_before_acceptance(setup):
    mod, backend, q, targets, writes, statuses = setup
    q[16], targets[16] = .9479, 1.1163
    error, _, _ = backend._validate_trajectory(payload(mod, q))
    assert error is not None and 'left_shoulder_roll_joint' in error
    assert not writes


@pytest.mark.parametrize('group', ['left_arm', 'right_arm', 'dual_arm'])
def test_command_origin_speed_checked_for_every_group(setup, group):
    mod, backend, q, targets, writes, statuses = setup
    index = mod.JOINT_TO_INDEX[mod.EXPECTED_GROUPS[group][-1]]
    targets[index] = .08  # Below position/increment gates, but .4 rad/s in .2 s.
    error, _, _ = backend._validate_trajectory(payload(mod, q, group))
    assert error is not None


def test_safe_continuous_start_allowed(setup):
    mod, backend, q, targets, *_ = setup
    targets[16] = .01
    assert backend._validate_trajectory(payload(mod, q))[0] is None


def test_zero_time_jump_rejected(setup):
    mod, backend, q, targets, *_ = setup
    targets[16] = .001
    assert backend._validate_trajectory(payload(mod, q, first_time=0))[0] is not None


@pytest.mark.parametrize('value', [float('nan'), float('inf')])
def test_nonfinite_held_target_rejected(setup, value):
    mod, backend, q, targets, *_ = setup
    targets[16] = value
    assert backend._validate_trajectory(payload(mod, q))[0] is not None


def test_execution_rechecks_changed_writer_without_writing_or_freezing(setup):
    mod, backend, q, targets, writes, statuses = setup
    error, group, trajectory = backend._validate_trajectory(payload(mod, q))
    assert error is None
    targets[16] = .1684  # Change between acceptance and worker startup.
    backend._execute_trajectory('test', group, trajectory)
    assert writes == []
    assert statuses[-1][1] == 'aborted'
    assert 'left_shoulder_roll_joint' in statuses[-1][2]
    assert backend._active_goal_id is None


def test_submission_rejects_incident_without_starting_worker(setup):
    mod, backend, q, targets, writes, statuses = setup
    q[16], targets[16] = .9479, 1.1163
    accepted, message, _ = backend._submit_trajectory(payload(mod, q))
    assert not accepted
    assert backend._execution_thread is None
    assert statuses[-1][1] == 'rejected'
    assert 'held=+1.116300' in message
    assert writes == []


@pytest.mark.parametrize('change', ['stale', 'measured', 'disarmed'])
def test_worker_rechecks_live_state_before_any_write(setup, change):
    mod, backend, q, targets, writes, statuses = setup
    error, group, trajectory = backend._validate_trajectory(payload(mod, q))
    assert error is None
    if change == 'stale':
        backend._cache = SimpleNamespace(snapshot=lambda: (q, [], 5, 0, 1.))
    elif change == 'measured':
        q[16] = .15
    else:
        backend._state = 'DISARMED'
    backend._execute_trajectory('test', group, trajectory)
    assert not writes
    assert statuses[-1][1] == 'aborted'


def test_failure_after_motion_preserves_command_and_requires_recovery(setup):
    mod, backend, q, targets, writes, statuses = setup
    error, group, trajectory = backend._validate_trajectory(payload(mod, q))
    assert error is None
    backend._execute_trajectory('test', group, trajectory)
    assert len(writes) == 1  # Stop interpolation without rewriting the command.
    assert backend._state == 'RECOVERY_REQUIRED'
    assert statuses[-1][1] == 'aborted'
    assert '未确认实物停稳' in statuses[-1][2]


def test_zero_time_continuous_start_allowed(setup):
    mod, backend, q, targets, *_ = setup
    assert backend._validate_trajectory(payload(mod, q, first_time=0))[0] is None
