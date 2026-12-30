"""Original backend streaming protocol through HTTP/client, with no DDS I/O."""
import ast
import copy
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from g1_move.conveyor_stream_client import ContinuousArmSession
from g1_move.joints import LEFT_JOINTS, WAIST_JOINTS, MOTOR_INDICES
from g1_move.legacy_backend_observer import LegacyBackendObserver, make_server
from test_legacy_backend_observer import Backend, Writer


def backend_module(clock):
    path = (Path(__file__).resolve().parents[2]/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime'
            '/onboard/trajectory_bridge/g1_d_trajectory_bridge/trajectory_backend.py')
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom)
        and (node.level or (node.module or '').startswith('unitree_sdk2py')))]
    tree.body.insert(0, ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0))
    namespace = {'__name__': 'offline_stream_bridge_backend', 'DEFAULT_SOCKET_PATH': '/unused'}
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), namespace)

    class DeferredThread:
        def __init__(self, **kwargs):
            self.alive = False
        def start(self):
            self.alive = True
        def is_alive(self):
            return self.alive

    namespace['threading'] = SimpleNamespace(Thread=DeferredThread)
    namespace['time'] = SimpleNamespace(monotonic=lambda: clock.board, sleep=lambda _: None)
    return SimpleNamespace(**namespace)


@pytest.fixture
def bridge():
    clock = SimpleNamespace(host=50., board=100.)
    module = backend_module(clock)
    base = Backend()
    backend = module.UnitreeTrajectoryBackend.__new__(module.UnitreeTrajectoryBackend)
    backend.__dict__.update(base.__dict__)
    backend._state, backend._high_level_released = 'ARMED', True
    backend._lowcmd_publisher = object()
    targets = {i: base._cache._q[i] for i in MOTOR_INDICES.values()}
    writer = Writer()
    writer.get_targets = lambda: dict(targets)
    writer.update_targets = lambda values: targets.update(values)
    backend._writer = writer
    backend._cache.snapshot = lambda: (list(base._cache._q), list(base._cache._dq), 5, 0, .001)
    backend._stream_session = None
    backend._publish_status = lambda *_: None
    backend._send_backend_state = lambda *_: None
    backend._log = lambda *_: None
    backend._disable_control = base._disable_control
    observer = LegacyBackendObserver(backend, endpoint_feedback_enabled=True,
                                     allow_streaming=True, clock=lambda: 10.02)

    class Board:
        def __init__(self):
            self.calls = []
            self.after_request = None
        def request(self, path, payload=None):
            self.calls.append((path, copy.deepcopy(payload)))
            if path == '/conveyor/stop':
                # Stop is exercised separately with the real observer release
                # fixture; here it latches cancellation without mode RPCs.
                with backend._execution_lock:
                    backend._cancel_event.set()
                result = dict(accepted=True)
            else:
                result = observer.stream_request(path.rsplit('/', 1)[1], payload)
            if self.after_request:
                self.after_request(path, result)
            return result

    board = Board()
    client = ContinuousArmSession(board, clock=lambda: clock.host, speed_profile='legacy')
    return SimpleNamespace(clock=clock, module=module, backend=backend, observer=observer,
                           board=board, client=client, targets=targets)


def http(server, path, payload=None, token='x'*32):
    request = Request('http://127.0.0.1:%d%s' % (server.server_port, path),
        data=None if payload is None else json.dumps(payload).encode(),
        headers={'Authorization': 'Bearer '+token, 'Content-Type': 'application/json'})
    try:
        with urlopen(request, timeout=1) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def test_http_stream_requires_opt_in_and_authentication(bridge):
    b = bridge
    payload = dict(session_id='http-test', joint_names=LEFT_JOINTS+WAIST_JOINTS)
    for allow, expected in ((False, 405), (True, 200)):
        b.observer.allow_streaming = allow
        server = make_server(b.observer, 'x'*32, port=0)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
        thread.start()
        try:
            assert http(server, '/conveyor/stream/start', payload, token='bad')[0] == 403
            assert b.backend._stream_session is None
            code, result = http(server, '/conveyor/stream/start', payload)
            assert code == expected
            if allow:
                assert result['accepted'] and result['stream']['session_id'] == 'http-test'
                stream = result['stream']
                bound = {name: stream[name] for name in ('session_id', 'stream_token')}
                update = dict(bound, seq=0, positions=stream['positions'],
                              issued_at_monotonic=100., valid_for_s=.2)
                for action, body in (('update', update), ('finish', bound), ('stop', bound)):
                    path = '/conveyor/stream/'+action
                    assert http(server, path, body, token='bad')[0] == 403
                    status, response = http(server, path, body)
                    assert status == 200 and response['accepted']
                assert b.backend._cancel_event.is_set()
                assert http(server, '/execution/policy')[1]['http_arm_allowed'] is False
            assert http(server, '/arm', {})[0] == 405
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


def test_bridge_preserves_packet_time_and_rejects_expired_or_duplicate_sequence(bridge):
    b = bridge
    original_writer = b.backend._writer
    positions = b.client.start()
    b.clock.host += .1
    b.clock.board += .1
    result = b.client.update(positions)
    sent = b.board.calls[-1][1]
    assert sent['issued_at_monotonic'] == pytest.approx(100.1)
    assert result['stream']['expires_at_monotonic'] == pytest.approx(100.55)
    assert not b.observer.stream_request('update', sent)['accepted']
    expired = dict(sent, seq=1, issued_at_monotonic=99.9, valid_for_s=.1)
    assert not b.observer.stream_request('update', expired)['accepted']
    assert b.backend._stream_session.seq == 0
    assert b.backend._writer is original_writer


@pytest.mark.parametrize('duration', [None, 110., 120.])
def test_transport_duration_is_explicit_and_preserves_original_grasp_default(bridge, duration):
    b = bridge
    options = {} if duration is None else {'max_duration_s': duration}
    client = ContinuousArmSession(b.board, clock=lambda: b.clock.host,
                                  speed_profile='legacy', **options)
    client.start()
    expected = 60. if duration is None else duration
    assert b.board.calls[-1][1]['max_duration_s'] == expected
    assert b.backend._stream_session.max_duration_s == expected
    assert b.board.calls[-1][1]['command_timeout_s'] == .5
    assert b.backend._stream_session.command_timeout_s == .5
    assert b.module.MAX_TRAJECTORY_DURATION == 60.


@pytest.mark.parametrize('duration', [False, '110', None, .49, 120.001,
                                     float('nan'), float('inf')])
def test_invalid_client_duration_is_rejected_before_any_request(bridge, duration):
    b = bridge
    with pytest.raises(ValueError, match='duration'):
        ContinuousArmSession(b.board, max_duration_s=duration)
    assert b.board.calls == []
    assert b.backend._stream_session is None


@pytest.mark.parametrize('change', [{'max_duration_s': 120.001},
    {'max_duration_s': float('nan')}, {'max_duration_s': float('inf')},
    {'max_duration_s': .49}, {'command_timeout_s': .501}])
def test_board_rejects_duration_or_watchdog_outside_independent_bounds(bridge, change):
    b = bridge
    request = dict(session_id='bounded-transport', joint_names=LEFT_JOINTS+WAIST_JOINTS,
                   command_timeout_s=.5, max_duration_s=110.)
    request.update(change)
    response = b.observer.stream_request('start', request)
    assert response['accepted'] is False
    assert b.backend._stream_session is None


def test_transport_crosses_old_sixty_second_limit_but_expires_at_requested_duration(bridge):
    b = bridge
    client = ContinuousArmSession(b.board, clock=lambda: b.clock.host,
                                  speed_profile='legacy', max_duration_s=110.)
    positions = client.start()
    # Keep packets fresh while crossing the old 60 second total-session limit.
    for index in range(1, 275):
        b.clock.host = 50.+index*.4
        b.clock.board = 100.+index*.4
        b.backend._stream_session.step(b.clock.board)
        assert client.update(positions)['accepted'] is True
    assert b.backend._stream_session.phase == 'tracking'
    b.clock.host, b.clock.board = 160., 210.
    b.backend._stream_session.step(b.clock.board)
    assert b.backend._stream_session.reason == 'duration_timeout'
    with pytest.raises(RuntimeError, match='流式会话'):
        client.update(positions)


def test_long_transport_session_still_expires_on_missing_fresh_packet(bridge):
    b = bridge
    client = ContinuousArmSession(b.board, clock=lambda: b.clock.host,
                                  speed_profile='legacy', max_duration_s=110.)
    positions = client.start()
    client.update(positions)
    b.clock.host, b.clock.board = 50.46, 100.46
    b.backend._stream_session.step(b.clock.board)
    assert b.backend._stream_session.reason == 'command_timeout'
    assert b.backend._stream_session.command_timeout_s == .5


@pytest.mark.parametrize('with_live_snapshot', [False, True])
def test_long_session_refreshes_board_clock_without_adding_requests(bridge, with_live_snapshot):
    """A small relative clock-rate error must not accumulate for 35 seconds."""
    b = bridge
    positions = b.client.start()
    initial_board, initial_host = b.client.clock_origin, b.client.host_origin
    for _ in range(350):
        b.clock.host += .10008  # 800 ppm relative rate difference, not a jump.
        b.clock.board += .1
        if with_live_snapshot:
            before = len(b.board.calls)
            b.client.sync_writer_snapshot(b.backend._stream_session.snapshot(b.clock.board))
            assert len(b.board.calls) == before
        result = b.client.update(positions)
        issued = b.board.calls[-1][1]['issued_at_monotonic']
        assert result['accepted'] is True
        assert issued <= b.clock.board+b.module.STREAM_FUTURE_STAMP_TOLERANCE
        assert b.board.calls[-1][1]['valid_for_s'] == .45
    # The former once-at-start extrapolation would be 28 ms in the future,
    # beyond the unchanged board's 5 ms allowance.
    former = initial_board+(b.clock.host-initial_host)
    assert former-b.clock.board > .025
    assert len(b.board.calls) == 351  # START + one POST per requested update.
    assert b.backend._stream_session.seq == 349


def test_update_receipt_delay_stays_command_age_instead_of_being_cancelled(bridge):
    b = bridge
    positions = b.client.start()
    b.clock.host += .1
    b.clock.board += .1
    def receive_later(path, result):
        if path.endswith('/update'):
            b.clock.host += .02
            b.clock.board += .02
    b.board.after_request = receive_later
    b.client.update(positions)
    assert b.client.clock_origin == pytest.approx(100.1)
    assert b.client.host_origin == pytest.approx(50.12)
    b.board.after_request = None
    b.clock.host += .05
    b.clock.board += .05
    result = b.client.update(positions)
    issued = b.board.calls[-1][1]['issued_at_monotonic']
    assert issued == pytest.approx(100.15)
    assert b.clock.board-issued == pytest.approx(.02)
    assert result['stream']['expires_at_monotonic'] == pytest.approx(issued+.45)


def test_refreshing_last_target_preserves_stream_across_slow_proposal(bridge):
    b = bridge
    initial = b.client.start()
    first_target = dict(initial)
    first_target[LEFT_JOINTS[0]] += .02
    b.client.update(first_target)
    b.clock.host += .32
    b.clock.board += .32
    snapshot = b.backend._stream_session.snapshot(b.clock.board)
    assert snapshot['expires_at_monotonic']-b.clock.board == pytest.approx(.13)
    b.client.sync_writer_snapshot(snapshot)
    b.client.update(first_target)  # The same target, before the slow proposal.
    b.clock.host += .18
    b.clock.board += .18
    b.backend._stream_session.step(b.clock.board)
    second_target = dict(first_target)
    second_target[LEFT_JOINTS[0]] += .01
    result = b.client.update(second_target)
    assert result['accepted'] is True
    assert b.backend._stream_session.phase == 'tracking'
    assert b.backend._stream_session.seq == 2


def test_clock_reanchor_keeps_previously_acknowledged_stamp_nondecreasing(bridge):
    b = bridge
    positions = b.client.start()
    b.clock.host += .104
    b.clock.board += .1
    b.client.update(positions)  # 4 ms ahead: accepted by the original board.
    accepted_stamp = b.board.calls[-1][1]['issued_at_monotonic']
    assert accepted_stamp == pytest.approx(100.104)
    assert b.client.clock_origin == pytest.approx(100.1)
    b.client.update(positions)
    assert b.board.calls[-1][1]['issued_at_monotonic'] == accepted_stamp
    assert b.backend._stream_session.seq == 1


def test_duplicate_clock_sample_does_not_refresh_its_receipt_time(bridge):
    b = bridge
    b.client.start()
    snapshot = b.backend._stream_session.snapshot(b.clock.board)
    before = (b.client.clock_origin, b.client.host_origin)
    b.clock.host += .1
    b.clock.board += .1
    b.client.sync_writer_snapshot(snapshot)
    assert (b.client.clock_origin, b.client.host_origin) == before
    assert len(b.board.calls) == 1


@pytest.mark.parametrize('change', [dict(session_id='other'), dict(stream_token='other'),
    dict(seq=4), dict(backend_monotonic=99.), dict(backend_monotonic=True),
    dict(backend_monotonic=float('nan')), dict(backend_monotonic=float('inf'))])
def test_untrusted_update_ack_cannot_refresh_clock_or_command_state(bridge, change):
    b = bridge
    positions = b.client.start()
    before = (b.client.clock_origin, b.client.host_origin, b.client._writer_snapshot_time,
              b.client._ack_sequence, b.client._last_issued_at, dict(b.client.positions))
    b.clock.host += .1
    b.clock.board += .1
    def corrupt(path, result):
        if path.endswith('/update'):
            result['stream'].update(change)
    b.board.after_request = corrupt
    with pytest.raises(RuntimeError):
        b.client.update(positions)
    assert (b.client.clock_origin, b.client.host_origin, b.client._writer_snapshot_time,
            b.client._ack_sequence, b.client._last_issued_at, b.client.positions) == before
    assert len(b.board.calls) == 2  # No recovery resend of the same packet.


@pytest.mark.parametrize('host_time', [49., float('nan'), float('inf')])
def test_invalid_local_clock_cannot_reanchor_from_live_snapshot(bridge, host_time):
    b = bridge
    b.client.start()
    before = (b.client.clock_origin, b.client.host_origin, b.client._writer_snapshot_time)
    snapshot = b.backend._stream_session.snapshot(100.1)
    b.clock.host = host_time
    with pytest.raises(RuntimeError, match='时钟'):
        b.client.sync_writer_snapshot(snapshot)
    assert (b.client.clock_origin, b.client.host_origin, b.client._writer_snapshot_time) == before
    assert len(b.board.calls) == 1


def test_client_keeps_actual_limited_writer_positions_not_unreached_target(bridge):
    b = bridge
    actual = b.client.start()
    desired = dict(actual)
    desired[LEFT_JOINTS[0]] += .1
    b.client.update(desired)
    assert b.backend._stream_session.targets[MOTOR_INDICES[LEFT_JOINTS[0]]] == desired[LEFT_JOINTS[0]]
    assert b.client.positions == actual


def test_hold_uses_new_writer_snapshot_instead_of_old_update_ack(bridge):
    b = bridge
    old = b.client.start()
    desired = dict(old)
    name = LEFT_JOINTS[0]
    desired[name] += .0375
    b.client.update(desired)
    session = b.backend._stream_session
    for _ in range(20):
        b.clock.host += .01
        b.clock.board += .01
        session.step(b.clock.board)
    snapshot = session.snapshot(b.clock.board)
    writer = dict(zip(snapshot['joint_names'], snapshot['positions']))
    assert writer[name]-old[name] > .02
    assert b.client.positions == old
    calls = len(b.board.calls)
    b.client.sync_writer_snapshot(snapshot)
    assert len(b.board.calls) == calls  # Synchronizing does not send a command.
    b.client.update(b.client.positions)
    assert session.targets[MOTOR_INDICES[name]] == pytest.approx(writer[name])
    assert session.targets[MOTOR_INDICES[name]] != pytest.approx(old[name])


@pytest.mark.parametrize('change', [dict(session_id='other'), dict(stream_token='other'),
    dict(seq=4), dict(backend_monotonic=99.), dict(finished=True), dict(phase='braking'),
    dict(positions=[float('nan')]*9)])
def test_invalid_writer_snapshot_never_changes_command_or_sends_update(bridge, change):
    b = bridge
    original = b.client.start()
    snapshot = b.backend._stream_session.snapshot(b.clock.board)
    snapshot.update(change)
    count = len(b.board.calls)
    before_clock = (b.client.clock_origin, b.client.host_origin, b.client._writer_snapshot_time)
    with pytest.raises(RuntimeError):
        b.client.sync_writer_snapshot(snapshot)
    assert b.client.positions == original and len(b.board.calls) == count
    assert (b.client.clock_origin, b.client.host_origin, b.client._writer_snapshot_time) == before_clock


def test_later_snapshot_cannot_be_replaced_by_older_same_sequence(bridge):
    b = bridge
    b.client.start()
    session = b.backend._stream_session
    b.client.sync_writer_snapshot(session.snapshot(100.2))
    with pytest.raises(RuntimeError, match='时间'):
        b.client.sync_writer_snapshot(session.snapshot(100.1))
    b.client.stop()
    with pytest.raises(RuntimeError):
        b.client.sync_writer_snapshot(session.snapshot(100.3))
    assert not b.client.active


def test_client_exposes_original_arm_and_waist_speed_caps(bridge):
    b = bridge
    b.client.start()
    assert b.client.speed_limits == {**dict.fromkeys(LEFT_JOINTS, .35), **dict.fromkeys(WAIST_JOINTS, .075)}
    assert b.client.acceleration_limits == {
        **dict.fromkeys(LEFT_JOINTS, 1.4), **dict.fromkeys(WAIST_JOINTS, .3)}


def test_second_step_profile_reaches_simulation_speed_with_original_acceleration(bridge):
    b = bridge
    client = ContinuousArmSession(b.board, clock=lambda: b.clock.host)
    desired = client.start()
    desired[LEFT_JOINTS[0]] += 1.5
    desired['torso_Joint'] += 2.
    desired['Yaw_Joint'] += 2.
    session = b.backend._stream_session
    assert session.speed_profile == 'simulation_aligned'
    assert client.speed_limits == dict.fromkeys(LEFT_JOINTS+WAIST_JOINTS, .75)
    assert client.acceleration_limits == {
        **dict.fromkeys(LEFT_JOINTS, 1.4), **dict.fromkeys(WAIST_JOINTS, .3)}
    assert client.finish_timeout_s == pytest.approx(3.2)
    peak = dict.fromkeys(session.indices, 0.)
    previous_velocity = dict(session.velocities)
    for tick in range(1500):
        if tick % 25 == 0:
            client.update(desired)
        b.clock.host += .002
        b.clock.board += .002
        session.step(b.clock.board)
        for index, velocity in session.velocities.items():
            assert abs(velocity) <= .75+1e-10
            assert abs(velocity-previous_velocity[index]) <= session.acceleration_limits[index]*.002+1e-10
            peak[index] = max(peak[index], abs(velocity))
        previous_velocity = dict(session.velocities)
    assert peak[12] == pytest.approx(.75)
    assert peak[14] == pytest.approx(.75)
    assert peak[15] == pytest.approx(.75)
    # Raising preparation speed must not change legacy streaming or braking.
    assert b.module.MAX_SEGMENT_SPEED == .35
    assert b.module.PREPARATION_MAX_WAIST_SEGMENT_SPEED == .075
    assert b.module.PREPARATION_TRAJECTORY_MAX_WAIST_SEGMENT_SPEED == .15
    client.finish()
    finishing_at = b.clock.board
    for _ in range(int(client.finish_timeout_s/.002)):
        b.clock.board += .002
        session.step(b.clock.board)
        for index, velocity in session.velocities.items():
            assert abs(velocity-previous_velocity[index]) <= session.acceleration_limits[index]*.002+1e-10
        previous_velocity = dict(session.velocities)
        if session.finished:
            break
    assert session.finished and session.completed
    assert b.clock.board-finishing_at < client.finish_timeout_s
    assert client.confirm_finished(session.snapshot(b.clock.board))


def test_old_board_profile_cannot_silently_clamp_second_step_speed(bridge):
    b = bridge
    client = ContinuousArmSession(b.board, clock=lambda: b.clock.host)
    def old_response(path, result):
        if path.endswith('/start'):
            result['stream']['speed_profile'] = 'legacy'
            result['stream']['speed_limits'] = [.35]*7+[.075]*2
    b.board.after_request = old_response
    with pytest.raises(RuntimeError, match='旧限速静默'):
        client.start()
    assert not any(path.endswith('/update') for path, _ in b.board.calls)
    client.stop()
    assert b.backend._cancel_event.is_set()


@pytest.mark.parametrize('name,trajectory_limit', [(LEFT_JOINTS[0], .35), ('torso_Joint', .15)])
@pytest.mark.parametrize('speed_profile', ['simulation_aligned', 'grasp_2x', 'grasp_3x', 'grasp_3_5x', 'grasp_4x'])
def test_second_step_profile_does_not_raise_preparation_trajectory_limits(bridge, name, trajectory_limit, speed_profile):
    b = bridge
    names = LEFT_JOINTS+WAIST_JOINTS
    initial = [b.backend._cache._q[MOTOR_INDICES[n]] for n in names]
    def validate(speed):
        final = list(initial)
        final[names.index(name)] += speed*.1
        return b.backend._validate_trajectory(dict(
            joint_names=names, speed_profile=speed_profile, points=[
                dict(positions=initial, time_from_start_ns=0),
                dict(positions=final, time_from_start_ns=100000000)]))
    assert validate(trajectory_limit*.99)[0] is None
    error, _, normalized = validate(.75)
    assert '分段速度过大' in error
    assert normalized is None


@pytest.mark.parametrize('name', WAIST_JOINTS)
@pytest.mark.parametrize('nonzero_first_time', [False, True])
def test_preparation_accepts_double_waist_speed_only_within_new_ceiling(bridge, name, nonzero_first_time):
    """Exercise both backend velocity checks without DDS or robot commands."""
    b = bridge
    names = LEFT_JOINTS+WAIST_JOINTS
    initial = [b.backend._cache._q[MOTOR_INDICES[n]] for n in names]
    def validate(speed):
        final = list(initial)
        final[names.index(name)] += speed*.1
        points = [] if nonzero_first_time else [dict(positions=initial, time_from_start_ns=0)]
        points.append(dict(positions=final, time_from_start_ns=100000000))
        return b.backend._validate_trajectory(dict(joint_names=names, points=points))
    # Real retiming rounds intervals upward; keep the same tiny headroom so
    # binary position subtraction does not put an exact decimal above .15.
    error, group, normalized = validate(.15-1e-10)
    assert error is None and group == 'left_arm_waist_preparation'
    assert normalized is not None
    error, _, normalized = validate(.1501)
    assert '分段速度过大' in error and normalized is None
    # The independent grasp/stream configuration keeps its original values.
    assert b.module.STREAM_SPEED_PROFILES['legacy'] == {'arm': .35, 'waist': .075}
    assert b.module.STREAM_SPEED_PROFILES['simulation_aligned'] == {'arm': .75, 'waist': .75}


def test_backend_reports_actual_preparation_trajectory_limits(bridge):
    assert bridge.backend._state_payload()['preparation_trajectory_limits'] == {
        'arm_speed_rad_s': .35, 'waist_speed_rad_s': .15,
        'max_duration_s': 120., 'max_increment_rad': .12,
    }


def test_http_packet_moves_waist_and_arm_in_same_writer_tick_and_preserves_right_arm(bridge):
    b = bridge
    server = make_server(b.observer, 'x'*32, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
    thread.start()
    writes = []
    initial = dict(b.targets)
    try:
        class HTTPBoard:
            def request(self, path, payload=None):
                status, reply = http(server, path, payload)
                assert status == 200, reply
                return reply
        client = ContinuousArmSession(HTTPBoard(), clock=lambda: b.clock.host)
        desired = client.start()
        desired[LEFT_JOINTS[0]] += .05
        desired['torso_Joint'] += .03
        desired['Yaw_Joint'] += .02
        client.update(desired)
        session = b.backend._stream_session
        assert session.targets[12] == desired['torso_Joint']
        assert session.targets[14] == desired['Yaw_Joint']
        assert session.targets[15] == desired[LEFT_JOINTS[0]]

        def write(values):
            assert b.backend._execution_lock.locked()
            writes.append(dict(values))
            b.targets.update(values)
        b.backend._writer.update_targets = write
        def step_clock(dt):
            b.clock.board += dt
            if b.clock.board >= 100.10:
                session.request_finish()
        b.module.UnitreeTrajectoryBackend._execute_stream.__globals__['time'] = SimpleNamespace(
            monotonic=lambda: b.clock.board, sleep=step_clock)
        b.backend._execute_stream(session, b.backend._writer)
        expected = {MOTOR_INDICES[name] for name in LEFT_JOINTS+WAIST_JOINTS}
        assert writes and all(set(values) == expected for values in writes)
        assert all(index not in values for values in writes for index in range(22, 29))
        assert {index: b.targets[index] for index in range(22, 29)} == {
            index: initial[index] for index in range(22, 29)}
        assert any(all(values[i] > initial[i] for i in (12, 14, 15)) for values in writes)
        previous = initial
        for values in writes:
            for name, cap in client.speed_limits.items():
                index = MOTOR_INDICES[name]
                assert abs(values[index]-previous[index]) <= cap*.002+1e-12
            previous = values
        assert session.completed
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_finish_still_allows_stop_during_backend_braking(bridge):
    b = bridge
    b.client.start()
    result = b.client.finish()
    assert result['completed'] is False
    assert b.client.active and b.client.finishing
    with pytest.raises(RuntimeError, match='No active'):
        b.client.update(b.client.positions)
    b.client.stop()
    assert b.board.calls[-1][0] == '/conveyor/stream/stop'
    assert b.backend._cancel_event.is_set()
    assert not b.client.active


def test_finish_requires_bound_completed_readback(bridge):
    b = bridge
    b.client.start()
    b.client.finish()
    state = b.backend._stream_session.snapshot(b.clock.board)
    state.update(finished=True, completed=True, active=False)
    with pytest.raises(RuntimeError, match='不匹配'):
        b.client.confirm_finished(dict(state, stream_token='old'))
    assert b.client.confirm_finished(state) is True
    assert not b.client.active and not b.client.finishing


def test_late_update_response_cannot_change_a_stopped_client(bridge):
    b = bridge
    b.client.start()
    before = dict(b.client.positions)
    entered, release = threading.Event(), threading.Event()
    failures = []

    def delay(path, result):
        if path.endswith('/update'):
            entered.set()
            assert release.wait(2)

    b.board.after_request = delay
    def update():
        try:
            b.client.update(before)
        except Exception as exc:
            failures.append(str(exc))
    thread = threading.Thread(target=update)
    thread.start()
    assert entered.wait(1)
    b.client.stop()
    release.set()
    thread.join(2)
    assert failures and '已停止' in failures[0]
    assert not b.client.active and b.client.positions == before


def test_stop_while_start_response_is_pending_cannot_reactivate_client(bridge):
    b = bridge
    entered, release = threading.Event(), threading.Event()
    failures = []
    def delay(path, result):
        if path.endswith('/start'):
            entered.set()
            assert release.wait(2)
    b.board.after_request = delay
    def start():
        try:
            b.client.start()
        except Exception as exc:
            failures.append(str(exc))
    thread = threading.Thread(target=start)
    thread.start()
    assert entered.wait(1)
    b.client.stop()
    assert b.board.calls[-1][0] == '/conveyor/stop'
    release.set()
    thread.join(2)
    assert failures and '已取消' in failures[0]
    assert not b.client.active and b.backend._cancel_event.is_set()



def test_timed_out_start_can_still_be_stopped_without_retrying_start(bridge):
    b = bridge
    b.board.timeout = .3
    timeout = TimeoutError('timed out')

    def lose_start_reply(path, result):
        if path.endswith('/start'):
            b.clock.host += .31
            raise timeout

    b.board.after_request = lose_start_reply
    with pytest.raises((RuntimeError, TimeoutError)) as caught:
        b.client.start()
    # The real offline backend accepted start before the transport lost its ACK.
    assert b.backend._stream_session.seq == -1
    assert not b.client.active and b.client.token is None
    b.client.stop()
    assert b.backend._cancel_event.is_set()
    assert [path for path, _ in b.board.calls] == [
        '/conveyor/stream/start', '/conveyor/stop']
    assert '/conveyor/stream/start' in str(caught.value)
    assert '0.310' in str(caught.value)
    assert caught.value.__cause__ is timeout
    with pytest.raises(RuntimeError, match='single-use'):
        b.client.start()
    b.client.stop()
    assert len(b.board.calls) == 2


def test_failed_stop_preserves_uncertain_start_for_explicit_cleanup(bridge):
    b = bridge
    request = b.board.request
    failed_stop = False

    def interrupted_transport(path, payload=None):
        nonlocal failed_stop
        if path == '/conveyor/stop' and not failed_stop:
            failed_stop = True
            raise TimeoutError('stop reply unavailable')
        result = request(path, payload)
        if path.endswith('/start'):
            raise TimeoutError('start reply unavailable')
        return result

    b.board.request = interrupted_transport
    with pytest.raises((RuntimeError, TimeoutError)):
        b.client.start()
    with pytest.raises(TimeoutError, match='stop reply unavailable'):
        b.client.stop()
    assert not b.backend._cancel_event.is_set()
    b.client.stop()
    assert b.backend._cancel_event.is_set()
    assert b.backend._stream_session.seq == -1
    assert sum(path.endswith('/start') for path, _ in b.board.calls) == 1

def test_global_stop_latches_cancel_under_the_original_execution_lock():
    backend = Backend()
    observer = LegacyBackendObserver(backend, endpoint_feedback_enabled=True, clock=lambda: 10.02)
    lock_states = []
    original_set = backend._cancel_event.set
    def checked_set():
        lock_states.append(backend._execution_lock.locked())
        original_set()
    backend._cancel_event.set = checked_set
    result = observer.stop()
    assert result['completed'] is True  # Already DISARMED, no worker or device.
    assert lock_states == [True]


def test_pending_global_stop_prevents_new_start_and_update(bridge):
    b = bridge
    b.observer._stop_record = dict(completed=False)
    with pytest.raises(ValueError, match='停止交接'):
        b.client.start()
    assert b.backend._stream_session is None


def test_same_client_cannot_start_a_second_stream_and_lose_first_token(bridge):
    b = bridge
    b.client.start()
    with pytest.raises(RuntimeError, match='single-use'):
        b.client.start()
    assert len(b.board.calls) == 1


def test_expired_update_reaches_backend_unchanged_and_is_not_retried(bridge):
    b = bridge
    b.client.start()
    b.clock.board += .49
    with pytest.raises(RuntimeError, match='过期'):
        b.client.update(b.client.positions)
    updates = [call for call in b.board.calls if call[0].endswith('/update')]
    assert len(updates) == 1
    assert updates[0][1]['issued_at_monotonic'] == 100.
    assert b.backend._stream_session.seq == -1
