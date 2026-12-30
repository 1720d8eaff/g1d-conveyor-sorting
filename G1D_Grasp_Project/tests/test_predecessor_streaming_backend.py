"""Streaming control contracts exercised without ROS, DDS, sockets or motors."""

from types import SimpleNamespace
import threading

import pytest

from test_predecessor_backend import load_backend


class DeferredThread:
    def __init__(self, *, target, args, **_):
        self.target, self.args, self.alive = target, args, False

    def start(self):
        self.alive = True

    def is_alive(self):
        return self.alive


@pytest.fixture
def stream_case():
    mod = load_backend()
    namespace = mod.build_hold_command.__globals__
    clock = SimpleNamespace(now=100.0, on_sleep=None)

    def sleep(duration):
        clock.now += duration
        if clock.on_sleep is not None:
            clock.on_sleep()

    namespace['time'] = SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep)
    namespace['threading'] = SimpleNamespace(Thread=DeferredThread)
    q, dq = [0.0] * 35, [0.0] * 35
    q[16], q[22] = .87, .25
    targets = {index: q[index] for index in mod.CONTROL_INDICES}
    writes, statuses = [], []

    def update(values):
        writes.append((clock.now, dict(values)))
        targets.update(values)
        for index, value in values.items():
            q[index] = value

    writer = SimpleNamespace(get_targets=lambda: dict(targets),
                             update_targets=update, raise_if_failed=lambda: None)
    backend = mod.UnitreeTrajectoryBackend.__new__(mod.UnitreeTrajectoryBackend)
    backend._writer = writer
    backend._cache = SimpleNamespace(snapshot=lambda: (q, dq, 5, 0, .001))
    backend._state_lock = threading.RLock()
    backend._execution_lock = threading.Lock()
    backend._state = 'ARMED'
    backend._execution_thread = None
    backend._active_goal_id = None
    backend._stream_session = None
    backend._cancel_event = threading.Event()
    backend._shutdown_requested = threading.Event()
    backend._high_level_released = True
    backend._send_backend_state = lambda *_: backend._state_payload()
    backend._publish_status = lambda *args: statuses.append(args)
    backend._log = lambda *_: None
    return SimpleNamespace(mod=mod, b=backend, writer=writer, q=q, dq=dq,
                           targets=targets, writes=writes, statuses=statuses, clock=clock)


def start(case, **kwargs):
    data = {'session_id': 'test-stream',
            'joint_names': list(case.mod.LEFT_ARM_WAIST_PREPARATION_JOINTS)}
    data.update(kwargs)
    accepted, text, result = case.b._handle_request('start_stream', data)
    assert accepted, text
    return result['stream']


def packet(case, seq=0, **kwargs):
    session = case.b._stream_session
    data = {'session_id': session.session_id, 'stream_token': session.stream_token,
            'seq': seq, 'positions': [case.targets[i] for i in session.indices],
            'issued_at_monotonic': case.clock.now, 'valid_for_s': .20}
    data.update(kwargs)
    return data


def bound(case):
    session = case.b._stream_session
    return {'session_id': session.session_id, 'stream_token': session.stream_token}


def legacy_payload(case):
    names = list(case.mod.LEFT_ARM_JOINTS)
    positions = [case.q[case.mod.JOINT_TO_INDEX[n]] for n in names]
    return {'goal_id': 'legacy', 'joint_names': names, 'points': [
        {'positions': positions.copy(), 'time_from_start_ns': 0},
        {'positions': positions.copy(), 'time_from_start_ns': 1_000_000_000}]}


def test_stream_and_legacy_trajectory_are_mutually_exclusive(stream_case):
    case = stream_case
    start(case)
    assert not case.b._submit_trajectory(legacy_payload(case))[0]
    assert not case.b._start_stream({'session_id': 'other',
        'joint_names': list(case.mod.LEFT_ARM_WAIST_PREPARATION_JOINTS)})[0]
    case.b._execution_thread = None
    case.b._stream_session = None
    assert case.b._submit_trajectory(legacy_payload(case))[0]
    assert not case.b._start_stream({'session_id': 'other',
        'joint_names': list(case.mod.LEFT_ARM_WAIST_PREPARATION_JOINTS)})[0]
    assert not case.writes


def test_start_never_enables_control_or_creates_a_writer(stream_case):
    case = stream_case
    case.b._state = 'DISARMED'
    original_writer = case.b._writer
    assert not case.b._start_stream({'session_id': 'test',
        'joint_names': list(case.mod.LEFT_ARM_WAIST_PREPARATION_JOINTS)})[0]
    assert case.b._writer is original_writer and not case.writes


@pytest.mark.parametrize('change, message', [
    ({'seq': True}, 'seq'),
    ({'seq': -1}, 'seq'),
    ({'issued_at_monotonic': 99.79}, '已过期'),
    ({'issued_at_monotonic': 101.0}, '未来'),
    ({'issued_at_monotonic': float('nan')}, '非法'),
    ({'valid_for_s': .51}, '非法'),
    ({'valid_for_s': 0.0}, '非法'),
    ({'positions': [0.]}, '等长'),
])
def test_bad_packets_do_not_extend_watchdog_or_change_targets(stream_case, change, message):
    case = stream_case
    start(case)
    session = case.b._stream_session
    before = (session.seq, session.expires_at, dict(session.targets))
    ok, text, _ = case.b._update_stream(packet(case, **change))
    assert not ok and message in text
    assert (session.seq, session.expires_at, session.targets) == before
    assert not case.writes


def test_latest_only_sequence_and_timestamp_order(stream_case):
    case = stream_case
    start(case)
    first = packet(case, seq=4)
    first['positions'][0] = .2
    assert case.b._update_stream(first)[0]
    assert not case.b._update_stream(first)[0]
    older = packet(case, seq=5, issued_at_monotonic=99.99)
    assert not case.b._update_stream(older)[0]
    latest = packet(case, seq=8)
    latest['positions'][0] = -.2
    assert case.b._update_stream(latest)[0]
    assert case.b._stream_session.targets[15] == -.2
    assert not case.writes


def test_expired_session_cannot_be_revived_by_fresh_update_or_finish(stream_case):
    case = stream_case
    start(case)
    case.clock.now += .251
    assert not case.b._update_stream(packet(case))[0]
    assert not case.b._stop_stream(bound(case), finish=True)[0]


@pytest.mark.parametrize('operation', ['update_stream', 'finish_stream', 'stop_stream'])
def test_all_stream_mutations_are_bound_to_session_and_token(stream_case, operation):
    case = stream_case
    start(case)
    for field in ('session_id', 'stream_token'):
        data = packet(case)
        data[field] = 'wrong'
        assert not case.b._handle_request(operation, data)[0]
    assert not case.b._cancel_event.is_set()
    assert not case.writes


@pytest.mark.parametrize('slot, value', [(0, 3.0), (6, 2.0), (7, 3.0), (8, -.1), (0, float('nan'))])
def test_real_position_limits_apply_to_all_nine_stream_joints(stream_case, slot, value):
    case = stream_case
    start(case)
    data = packet(case)
    data['positions'][slot] = value
    assert not case.b._update_stream(data)[0]
    assert case.b._stream_session.seq == -1


def test_stream_speed_acceleration_and_held_right_arm(stream_case):
    case = stream_case
    start(case, command_timeout_s=.5)
    session = case.b._stream_session
    previous_positions = dict(session.positions)
    previous_velocities = dict(session.velocities)
    for tick in range(400):
        if tick % 20 == 0:
            data = packet(case, seq=tick, valid_for_s=.5)
            data['positions'][0] = 1.0 if tick < 200 else -.5
            data['positions'][7] = .4
            assert case.b._update_stream(data)[0]
        case.clock.now += .002
        command = session.step(case.clock.now)
        case.writer.update_targets(command)
        for index in session.indices:
            speed = abs(command[index] - previous_positions[index]) / .002
            accel = abs(session.velocities[index] - previous_velocities[index]) / .002
            assert speed <= session.speed_limits[index] + 1e-9
            assert accel <= session.acceleration_limits[index] + 1e-9
        previous_positions = dict(command)
        previous_velocities = dict(session.velocities)
    assert case.targets[22] == .25
    assert all(22 not in values for _, values in case.writes)
    assert max(abs(values[12]) for _, values in case.writes) <= .075 * .8


def test_watchdog_brakes_then_ends_without_restoring_ai_or_replacing_writer(stream_case):
    case = stream_case
    start(case)
    data = packet(case)
    data['positions'][0] = 1.0
    assert case.b._update_stream(data)[0]
    original_writer = case.writer
    case.b._execute_stream(case.b._stream_session, case.writer)
    result = case.b._state_payload()['stream']
    assert result['finished'] and not result['completed'] and not result['active']
    assert result['reason'] == 'command_timeout'
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.b._writer is original_writer
    assert case.clock.now <= 100.20 + .25 + .10 + .01
    assert case.statuses[-1][1] == 'aborted'


def test_finish_brakes_and_returns_to_armed_without_grasp_claim(stream_case):
    case = stream_case
    start(case)
    assert case.b._update_stream(packet(case))[0]
    assert case.b._stop_stream(bound(case), finish=True)[0]
    assert not case.b._update_stream(packet(case, seq=1))[0]
    case.b._execute_stream(case.b._stream_session, case.writer)
    result = case.b._state_payload()['stream']
    assert result['finished'] and result['completed']
    assert case.b._state == 'ARMED'
    assert '不代表物体已抓住' in case.statuses[-1][2]
    assert case.b._submit_trajectory(legacy_payload(case))[0]


@pytest.mark.parametrize('stop', ['stop_stream', 'cancel_trajectory', 'shutdown'])
def test_stop_has_priority_and_rejects_late_update(stream_case, stop):
    case = stream_case
    start(case)
    data = packet(case)
    data['positions'][0] = .5
    assert case.b._update_stream(data)[0]
    if stop == 'stop_stream':
        assert case.b._stop_stream(bound(case))[0]
    elif stop == 'cancel_trajectory':
        assert case.b._cancel_trajectory('test-stream')[0]
    else:
        case.b._shutdown_requested.set()
    assert not case.b._update_stream(packet(case, seq=1))[0]
    case.b._execute_stream(case.b._stream_session, case.writer)
    assert not case.writes
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.statuses[-1][1] == 'canceled'


def test_feedback_fault_never_writes_a_new_command(stream_case):
    case = stream_case
    start(case)
    case.b._cache.snapshot = lambda: (case.q, case.dq, 5, 0, .2)
    case.b._execute_stream(case.b._stream_session, case.writer)
    assert not case.writes
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.b._state_payload()['stream']['reason'] == 'execution_fault'


def test_stop_during_motion_has_no_command_writes_after_ack(stream_case):
    case = stream_case
    start(case)
    data = packet(case)
    data['positions'][0] = .5
    assert case.b._update_stream(data)[0]
    stopped = []

    def stop_after_motion():
        if case.clock.now >= 100.05 and not stopped:
            assert case.b._stop_stream(bound(case))[0]
            stopped.append(len(case.writes))
            assert not case.b._update_stream(packet(case, seq=1))[0]

    case.clock.on_sleep = stop_after_motion
    case.b._execute_stream(case.b._stream_session, case.writer)
    assert stopped and stopped[0] > 0
    assert len(case.writes) == stopped[0]
    assert case.b._state == 'RECOVERY_REQUIRED'


def test_finish_during_motion_decelerates_without_position_jump(stream_case):
    case = stream_case
    start(case)
    data = packet(case)
    data['positions'][0] = .5
    assert case.b._update_stream(data)[0]
    finished = []

    def finish_after_motion():
        if case.clock.now >= 100.10 and not finished:
            assert case.b._stop_stream(bound(case), finish=True)[0]
            finished.append((case.clock.now, case.targets[15]))

    case.clock.on_sleep = finish_after_motion
    case.b._execute_stream(case.b._stream_session, case.writer)
    assert finished
    session = case.b._stream_session
    assert case.b._state == 'ARMED' and session.completed
    assert all(abs(value) <= 1e-10 for value in session.velocities.values())
    assert case.clock.now <= finished[0][0] + .25 + .10 + .01
    for (prev_time, previous), (now, current) in zip(case.writes, case.writes[1:]):
        assert abs(current[15] - previous[15]) <= .35 * (now - prev_time) + 1e-9


def test_session_token_changes_on_reusing_external_session_id(stream_case):
    case = stream_case
    first = start(case)
    assert case.b._stop_stream(bound(case), finish=True)[0]
    case.b._execute_stream(case.b._stream_session, case.writer)
    second = start(case)
    assert first['stream_token'] != second['stream_token']
    stale = packet(case, stream_token=first['stream_token'])
    assert not case.b._update_stream(stale)[0]
