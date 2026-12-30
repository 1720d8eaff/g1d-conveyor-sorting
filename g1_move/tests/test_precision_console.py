import threading
import time
import pytest
from g1_move.hardware_control import HardwareRuntime
from test_hardware_control import PrecisionClient, Scene, precision_payload

class RestoreClient(PrecisionClient):
    restore_error = None
    restore_entered = None
    restore_release = None
    def request(self, path, payload=None):
        if path != '/precision/restore': return super().request(path, payload)
        self.calls.append((path, payload))
        reply = dict(accepted=True, epoch=self.state['epoch'], run_id='isolated-a')
        self.state['precision_experiment']['phase'] = 'restoring'
        if self.restore_entered: self.restore_entered.set()
        if self.restore_release: assert self.restore_release.wait(2)
        if self.restore_error: raise self.restore_error
        return reply

def setup(root):
    c = RestoreClient()
    c.state['precision_profile'].update(allow_restore=True, stage_plan='manual_A_then_B',
        restore_delta_rad=.0125, restore_q_rate_rad_s=.005, restore_ideal_torque_rate_nm_s=.2,
        restore_phase_deadline_s=6., restored_hold_s=20., max_total_duration_s=50.)
    r = HardwareRuntime(root, client=c, scene_factory=Scene, start_threads=False, clock=lambda:100.)
    r.frame_at = time.monotonic()
    r.jpeg = b'isolated'
    return c, r

def ready(c, r):
    c.state['precision_profile']['consumed'] = True
    c.state['precision_experiment'].update(active=True, phase='ready_to_restore', run_id='isolated-a')
    r._receive(c.request('/state'))

def payload():
    return dict(precision_payload(), run_id='isolated-a')

def test_B_requires_completed_same_A_and_explicit_request(tmp_path):
    c, r = setup(tmp_path)
    with pytest.raises(ValueError): r.precision_restore(payload())
    r.precision_begin(precision_payload())
    ready(c, r)
    with pytest.raises(ValueError): r.precision_restore(dict(payload(), run_id='old'))
    assert not any(p == '/precision/restore' for p, _ in c.calls)
    result = r.precision_restore(payload())
    assert result['precision_experiment']['phase'] == 'restoring'
    assert r.owns_session and not r._precision_restore_pending
    with pytest.raises(ValueError): r.precision_restore(payload())
    assert [v for p, v in c.calls if p == '/precision/restore'] == [payload()]
    assert not any(p in ('/arm','/disarm','/command') for p, _ in c.calls)

@pytest.mark.parametrize('error', [None, ValueError('late rejection'), RuntimeError('late disconnect')])
def test_late_B_cannot_stop_or_overwrite_new_run(tmp_path, error):
    c, r = setup(tmp_path)
    ready(c, r)
    c.restore_error = error
    c.restore_entered, c.restore_release = threading.Event(), threading.Event()
    errors = []
    def run():
        try: r.precision_restore(payload())
        except ValueError as exc: errors.append(str(exc))
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert c.restore_entered.wait(1)
        assert r._precision_restore_pending and r.owns_session
        r.stop()
        c.state.update(epoch=5, backend_state='ARMED')
        c.state['precision_experiment'].update(active=True, requires_recovery=False, run_id='new')
        r._receive(c.request('/state'))
    finally:
        c.restore_release.set()
        thread.join(2)
    assert not thread.is_alive() and errors
    assert r.cached['epoch'] == 5 and r.cached['precision_experiment']['run_id'] == 'new'
    assert [v for p, v in c.calls if p == '/command'] == [{'action':'stop'}]

def test_uncertain_B_stops_only_current_run(tmp_path):
    c, r = setup(tmp_path)
    ready(c, r)
    c.restore_error = RuntimeError('isolated disconnect')
    with pytest.raises(ValueError): r.precision_restore(payload())
    assert [v for p, v in c.calls if p == '/command'] == [{'action':'stop'}]
    assert r.cached['precision_experiment']['requires_recovery']
