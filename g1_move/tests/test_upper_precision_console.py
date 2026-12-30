"""Upper-profile console uses explicit prepare, transfer and tracking requests."""
import copy
import threading
import time

import pytest

from g1_move.hardware_control import HardwareRuntime
from test_hardware_control import PrecisionClient, Scene


class UpperClient(PrecisionClient):
    def __init__(self):
        super().__init__()
        self.state['precision_profile'] = dict(
            profile_id='upper-reviewed', strategy_kind='upper', allow_tracking=True,
            allow_restore=False, consumed=False)
        self.state['precision_runtime'] = dict(
            prepared=False, preparing=False, epoch=3, profile_id='upper-reviewed')
        self.prepare_entered = self.prepare_release = None

    def request(self, path, payload=None):
        if path not in ('/precision/prepare', '/precision/tracking'):
            result = super().request(path, payload)
            if path == '/command' and payload['action'] == 'stop':
                self.state['precision_runtime']['prepared'] = False
                result = copy.deepcopy(self.state)
            return result
        self.calls.append((path, payload))
        if path == '/precision/prepare':
            if self.prepare_entered:
                self.prepare_entered.set()
            if self.prepare_release:
                assert self.prepare_release.wait(2)
            # A late acknowledgement is deliberately stale after STOP.
            if self.state['epoch'] == payload['epoch']:
                self.state['precision_runtime'].update(prepared=True, startup_ms=900.)
        else:
            self.state['precision_experiment']['phase'] = 'tracking'
        return dict(accepted=True)


def setup(root):
    client = UpperClient()
    runtime = HardwareRuntime(root, client=client, scene_factory=Scene,
                              start_threads=False, clock=lambda: 100.)
    runtime.frame_at = time.monotonic()
    runtime.jpeg = b'isolated'
    return client, runtime


def prepare_payload():
    return dict(epoch=3, reviewed_profile_id='upper-reviewed')


def test_upper_profile_requires_prepare_then_explicit_tracking(tmp_path):
    client, runtime = setup(tmp_path)
    begin = dict(prepare_payload(), physical_ready=True)
    with pytest.raises(ValueError):
        runtime.precision_begin(begin)
    assert runtime.precision_prepare(prepare_payload())['precision_runtime']['prepared']
    assert not any(path == '/precision/begin' for path, _ in client.calls)
    runtime.precision_begin(begin)
    client.state['precision_experiment'].update(
        active=True, phase='ready_to_track', run_id='isolated-a')
    runtime._receive(client.request('/state/live'))
    tracking = dict(begin, run_id='isolated-a')
    with pytest.raises(ValueError):
        runtime.precision_restore(tracking)
    with pytest.raises(ValueError):
        runtime.precision_tracking(dict(tracking, physical_ready=False))
    result = runtime.precision_tracking(tracking)
    assert result['precision_experiment']['phase'] == 'tracking'
    assert [payload for path, payload in client.calls if path == '/precision/tracking'] == [tracking]
    assert not any(path in ('/arm', '/disarm', '/precision/restore') for path, _ in client.calls)


def test_stop_interrupts_prepare_without_accepting_late_result(tmp_path):
    client, runtime = setup(tmp_path)
    client.prepare_entered, client.prepare_release = threading.Event(), threading.Event()
    errors = []

    def prepare():
        try:
            runtime.precision_prepare(prepare_payload())
        except ValueError as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=prepare)
    thread.start()
    try:
        assert client.prepare_entered.wait(1)
        with pytest.raises(ValueError):
            runtime.precision_prepare(prepare_payload())
        with pytest.raises(ValueError):
            runtime.command(dict(action='enable'))
        runtime.stop()
    finally:
        client.prepare_release.set()
        thread.join(2)
    assert not thread.is_alive() and errors and '过期' in errors[0]
    assert runtime.snapshot()['epoch'] == 4
    assert not runtime.snapshot()['precision_runtime']['prepared']
    assert not runtime._precision_prepare_pending
    assert [path for path, _ in client.calls].count('/precision/prepare') == 1
    assert [path for path, _ in client.calls].count('/command') == 1
