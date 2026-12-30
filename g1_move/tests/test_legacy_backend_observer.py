"""Only the hardware boundary is fake; HTTP and state consumers are real."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from g1_move.conveyor_hardware_context import HardwareContext
from g1_move.conveyor_joint_state import JointStateReader


def observer_module():
    # A missing implementation must fail as a feature assertion, not collection.
    spec = importlib.util.find_spec('g1_move.legacy_backend_observer')
    assert spec is not None, 'the single-backend HTTP observer is not implemented'
    from g1_move import legacy_backend_observer
    return legacy_backend_observer


class Cache:
    def __init__(self):
        self._lock = threading.Lock()
        self._q = [i / 100 for i in range(35)]
        self._dq = [0.] * 35
        self._mode_machine, self._mode_pr = 5, 0
        self._receive_time = 10.


class Writer:
    def raise_if_failed(self):
        pass

    def is_running(self):
        return True


class Backend:
    def __init__(self):
        self._cache = Cache()
        self._state_lock = threading.RLock()
        self._execution_lock = threading.Lock()
        self._mode_operation_lock = threading.Lock()
        self._state = 'DISARMED'
        self._active_goal_id = None
        self._writer = self._lowcmd_publisher = None
        self._high_level_released = False
        self._execution_thread = None
        self._cancel_event = threading.Event()
        self._shutdown_requested = threading.Event()
        self.serving = threading.Event()
        self.cleaning = threading.Event()
        self.finish_cleanup = threading.Event()
        self.cleaned = False
        self.calls = []
        self.disarm_entered = threading.Event()
        self.allow_disarm = threading.Event()
        self.allow_disarm.set()
        self.disarm_success = True

    def _state_payload(self):
        # Older controllers have no preparation capability field. Observation
        # must preserve that absence instead of assuming a deployed speed cap.
        return {'stream': None}

    def _cancel_trajectory(self, goal_id):
        self.calls.append(('cancel', goal_id))
        self._cancel_event.set()
        return True, 'cancel accepted', {}

    def _disable_control(self):
        assert self._mode_operation_lock.locked()
        self.calls.append(('disable',))
        self._state = 'DISABLING'
        self.disarm_entered.set()
        assert self.allow_disarm.wait(3)
        if not self.disarm_success:
            self._state = 'RECOVERY_REQUIRED'
            return False, 'ai recovery not confirmed'
        self._state = 'DISARMED'
        self._writer = self._lowcmd_publisher = None
        self._high_level_released = False
        return True, 'ai restored, writer and publisher released'

    def _send_backend_state(self, message):
        self.calls.append(('publish_state', message))

    def serve_forever(self):
        self.serving.set()
        assert self._shutdown_requested.wait(3)

    def request_shutdown(self):
        self._shutdown_requested.set()

    def safe_shutdown(self):
        self._state = 'RECOVERY_REQUIRED'
        self.cleaning.set()
        assert self.finish_cleanup.wait(3)
        self.cleaned = True


def make_observer(backend=None, clock=lambda: 10.02):
    return observer_module().LegacyBackendObserver(
        backend or Backend(), endpoint_feedback_enabled=True, clock=clock)


class Client:
    def __init__(self, observer):
        self.observer = observer

    def request(self, path):
        return self.observer.read(path)


def test_import_does_not_load_hardware_or_teleop_modules():
    observer_module()
    result = subprocess.run([sys.executable, '-c',
        "import sys; import g1_move.legacy_backend_observer; "
        "assert not any(n.startswith(('unitree_sdk2py', 'g1_d_trajectory_bridge', "
        "'g1_move.teleop_board')) for n in sys.modules)"],
        env={**__import__('os').environ, 'PYTHONPATH': str(Path(__file__).parents[1] / 'src')},
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_raw_receipt_identity_survives_polls_and_is_consumable():
    backend = Backend()
    now = [10.02]
    observer = make_observer(backend, lambda: now[0])
    first = observer.read('/execution/state')
    assert first['joint_positions']['torso_Joint'] == .12
    assert first['joint_positions']['Yaw_Joint'] == .14
    assert first['joint_positions']['left_shoulder_pitch_joint'] == .15
    assert first['joint_positions']['right_wrist_yaw_joint'] == .28
    assert first['age_sec'] == pytest.approx(.02)
    reader = JointStateReader(Client(observer), lift_reference_m=.14911, clock=lambda: 20.)
    result = reader.poll()
    assert result['metadata']['lift_measured'] is False
    assert len(result['metadata']['measured_joints']) == 16
    now[0] = 10.04
    assert observer.read('/execution/state')['sample_id'] == first['sample_id']
    assert reader.poll() is None
    backend._cache._receive_time = 10.03
    assert reader.poll() is not None
    now[0] = 10.2
    assert observer.read('/state/live')['feedback_fresh'] is False
    with pytest.raises(ValueError, match='age'):
        reader.poll()


@pytest.mark.parametrize('change', [
    lambda c: c._q.pop(),
    lambda c: c._dq.__setitem__(15, float('nan')),
    lambda c: setattr(c, '_mode_machine', 0),
    lambda c: setattr(c, '_receive_time', float('nan')),
])
def test_invalid_feedback_is_not_promoted_to_measured_state(change):
    backend = Backend()
    change(backend._cache)
    observer = make_observer(backend)
    with pytest.raises(ValueError):
        observer.read('/execution/state')
    live = observer.read('/state/live')
    assert live['feedback_fresh'] is False
    assert live['measured_stopped'] is None
    json.dumps(live, allow_nan=False)


def test_hardware_context_observes_same_backend_and_never_invents_stop():
    backend = Backend()
    observer = make_observer(backend)
    context = HardwareContext(Client(observer), lambda: {}, lambda _: b'', clock=lambda: 20.)
    state = context.snapshot()
    assert state['connected'] is True and state['feedback_fresh'] is True
    assert state['measured_positions']['left_shoulder_pitch_joint'] == .15
    assert state['control_released'] is True
    assert state['measured_stopped'] is None
    live = observer.read('/state/live')
    assert live['conveyor_stop_available'] is True
    assert live['stop_status'] is None
    backend._state = 'ARMED'
    backend._writer, backend._lowcmd_publisher = Writer(), object()
    backend._high_level_released = True
    backend._active_goal_id = 'one-legacy-goal'
    control = observer.read('/execution/control')
    assert control['holding'] is True and control['control_released'] is False
    assert control['active_goal_id'] == 'one-legacy-goal'
    policy = observer.read('/execution/policy')
    assert policy['endpoint_setpoint_compensation_enabled'] is True
    assert policy['http_motion_allowed'] is False
    assert backend._state == 'ARMED' and backend._active_goal_id == 'one-legacy-goal'


def test_preparation_limits_are_read_only_visible_without_enabling_streams():
    backend = Backend()
    limits = {'arm_speed_rad_s': .35, 'waist_speed_rad_s': .15,
              'max_duration_s': 120., 'max_increment_rad': .12}
    backend._state_payload = lambda: {
        'preparation_trajectory_limits': dict(limits),
        'stream': {'stream_token': 'must-not-expose-when-disabled'},
    }
    observer = make_observer(backend)
    live = observer.read('/state/live')
    assert live['preparation_trajectory_limits'] == limits
    assert live['stream'] is None
    assert live['continuous_control_available'] is False
    assert live['http_motion_allowed'] is False
    assert backend.calls == []
    assert backend._state == 'DISARMED' and backend._writer is None
    # Values come from the same live backend rather than a laptop constant.
    limits['waist_speed_rad_s'] = .075
    assert observer.read('/state/live')['preparation_trajectory_limits']['waist_speed_rad_s'] == .075
    backend._state_payload = lambda: {'stream': None}
    assert observer.read('/state/live')['preparation_trajectory_limits'] is None
    assert backend.calls == []


def request(server, path, token='x' * 32, method='GET'):
    req = Request('http://127.0.0.1:%d%s' % (server.server_port, path), method=method,
                  headers={'Authorization': 'Bearer ' + token})
    try:
        with urlopen(req, timeout=1) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def test_http_authentication_and_no_write_routes():
    module = observer_module()
    backend = Backend()
    server = module.make_server(make_observer(backend), 'x' * 32, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
    thread.start()
    try:
        assert server.server_address[0] == '127.0.0.1'
        for path in ('/state/live', '/execution/state', '/execution/control', '/execution/policy'):
            assert request(server, path)[0] == 200
            assert request(server, path, token='bad')[0] == 403
        for method in ('POST', 'PUT', 'PATCH', 'DELETE'):
            for path in ('/arm', '/disarm', '/command', '/trajectory/submit'):
                assert request(server, path, method=method)[0] == 405
        assert request(server, '/state')[0] == 404
        assert request(server, '/conveyor/stop', token='bad', method='POST')[0] == 403
        assert backend._writer is None and backend._state == 'DISARMED'
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_http_stays_available_until_original_safe_shutdown_finishes():
    module = observer_module()
    backend = Backend()
    server = module.make_server(make_observer(backend), 'x' * 32, port=0)
    thread = threading.Thread(target=module.serve_backend, args=(backend, server))
    thread.start()
    assert backend.serving.wait(1)
    backend.request_shutdown()
    assert backend.cleaning.wait(1)
    try:
        code, body = request(server, '/state/live')
        assert code == 200 and body['backend_state'] == 'RECOVERY_REQUIRED'
    finally:
        backend.finish_cleanup.set()
        thread.join(2)
    assert not thread.is_alive() and backend.cleaned


@pytest.mark.parametrize('success', [True, False])
def test_stop_is_prompt_idempotent_and_reports_actual_release(success):
    module = observer_module()
    backend = Backend()
    backend._state = 'ARMED'
    backend._writer, backend._lowcmd_publisher = Writer(), object()
    backend._high_level_released = True
    backend._active_goal_id = 'approved-first-step'
    backend.disarm_success = success
    backend.allow_disarm.clear()
    observer = make_observer(backend)
    server = module.make_server(observer, 'x' * 32, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
    thread.start()
    try:
        started = time.monotonic()
        code, first = request(server, '/conveyor/stop', method='POST')
        assert code == 202 and time.monotonic() - started < .5
        assert backend._cancel_event.is_set()
        assert backend.disarm_entered.wait(.5)
        assert first['release_pending'] is True
        assert first['control_released'] is False
        for _ in range(3):
            _, again = request(server, '/conveyor/stop', method='POST')
            assert again['request_id'] == first['request_id']
        assert backend.calls == [('cancel', 'approved-first-step'), ('disable',)]
        backend.allow_disarm.set()
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            result = observer.read('/state/live')['stop_status']
            if not result['release_pending']:
                break
            time.sleep(.005)
        assert result['completed'] is True and result['success'] is success
        assert result['control_released'] is success
        assert result['physical_stop_verified'] is False
        assert result['backend_state'] == ('DISARMED' if success else 'RECOVERY_REQUIRED')
        _, repeated = request(server, '/conveyor/stop', method='POST')
        assert repeated['request_id'] == first['request_id']
        assert [call[0] for call in backend.calls] == ['cancel', 'disable', 'publish_state']
    finally:
        backend.allow_disarm.set()
        observer.finish_before_shutdown()
        server.shutdown()
        server.server_close()
        thread.join()


def test_stop_cancels_immediately_while_waiting_for_existing_mode_transition():
    backend = Backend()
    backend._state = 'ENABLING'
    backend._mode_operation_lock.acquire()
    observer = make_observer(backend)
    try:
        first = observer.stop()
        assert backend._cancel_event.is_set()
        assert first['release_pending'] is True
        assert not backend.disarm_entered.is_set()
        assert observer.stop()['request_id'] == first['request_id']
    finally:
        backend._mode_operation_lock.release()
        observer.finish_before_shutdown()
    result = observer.read('/state/live')['stop_status']
    assert result['completed'] is True and result['control_released'] is True
    assert [call[0] for call in backend.calls] == ['disable', 'publish_state']


def test_stop_cannot_report_released_from_success_ack_alone():
    backend = Backend()
    backend._state = 'RECOVERY_REQUIRED'
    backend._writer, backend._lowcmd_publisher = Writer(), object()
    backend._high_level_released = True
    def incomplete_release():
        assert backend._mode_operation_lock.locked()
        backend.calls.append(('disable',))
        return True, 'incomplete simulated ACK'
    backend._disable_control = incomplete_release
    observer = make_observer(backend)
    observer.stop()
    observer.finish_before_shutdown()
    status = observer.read('/state/live')['stop_status']
    assert status['success'] is False and status['control_released'] is False
    assert 'readback' in status['error']


def test_new_arm_in_progress_can_be_stopped_after_previous_release():
    backend = Backend()
    observer = make_observer(backend)
    first = observer.stop()
    assert first['completed'] is True and first['control_released'] is True
    backend._state = 'ENABLING'
    backend._mode_operation_lock.acquire()
    try:
        second = observer.stop()
        assert second['request_id'] != first['request_id']
        assert second['release_pending'] is True
    finally:
        backend._mode_operation_lock.release()
        observer.finish_before_shutdown()


def test_failed_stop_does_not_disable_stop_after_explicit_legacy_recovery_and_rearm():
    backend = Backend()
    backend._state = 'ARMED'
    backend._writer, backend._lowcmd_publisher = Writer(), object()
    backend._high_level_released = True
    backend.disarm_success = False
    observer = make_observer(backend)
    first = observer.stop()
    observer._stop_thread.join(1)
    assert observer.stop()['request_id'] == first['request_id']
    assert len([call for call in backend.calls if call[0] == 'disable']) == 1
    # The independent legacy frontend explicitly recovered and re-ARMED.
    # No observer poll during the intervening release is required for STOP.
    backend._state = 'ARMED'
    backend._writer = Writer()
    backend.disarm_success = True
    second = observer.stop()
    observer._stop_thread.join(1)
    assert second['request_id'] != first['request_id']
    assert observer.read('/state/live')['stop_status']['control_released'] is True
    assert len([call for call in backend.calls if call[0] == 'disable']) == 2


def test_cli_refuses_disabled_endpoint_feedback_before_hardware_import(tmp_path, monkeypatch):
    module = observer_module()
    token = tmp_path / 'token'
    token.write_text('x' * 32)
    monkeypatch.setenv('G1D_ENABLE_BOUNDED_ENDPOINT_FEEDBACK', '0')
    with pytest.raises(SystemExit) as exc:
        module.main(['--token-file', str(token)])
    assert exc.value.code == 2
    assert 'g1_d_trajectory_bridge.trajectory_backend' not in sys.modules
