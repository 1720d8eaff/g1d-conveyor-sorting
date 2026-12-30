"""Restart/retry ordering with real state machines and no external transports."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Event, Thread
import time
from types import SimpleNamespace

import pytest

from g1_move.anygrasp_worker import AnyGraspWorkerCancelled
from g1_move.conveyor_hardware_adapter import RealHardwareAdapter
from g1_move.conveyor_hardware_context import HardwareContext
from g1_move.conveyor_hardware_workflow import HardwareWorkflow

BOOT = '56a4be91-2e76-4196-bb40-719183930750'


class Board:
    def request(self, path, payload=None):
        if path == '/conveyor/stop':
            assert payload == {}
            return dict(accepted=True)
        assert path == '/state/live' and payload is None
        return dict(mode='hardware', hardware_enabled=True, feedback_fresh=True,
            lowstate_age=.001, backend_state='DISARMED', control_released=True,
            board_clock_id=BOOT, positions={}, measured_stopped=True)


def finished(owner):
    deadline = time.monotonic() + 2.
    while owner.snapshot()['busy'] and time.monotonic() < deadline:
        time.sleep(.002)
    state = owner.snapshot()
    assert not state['busy']
    return state


def restarted_context(tmp_path, runner, board=None):
    evidence = tmp_path/'old_column.json'
    saved = dict(action='raise15', completed=True, boot_id=BOOT, zero_feedback_m=-.0007,
        final_feedback_m=.1493, final_height_cm=15., target_cm=15., stop_confirmed=True)
    evidence.write_text(json.dumps(saved))
    source = dict(kind='column_motion_result_snapshot', boot_id=BOOT,
        current_boot_verified=True, zero_confirmed_this_boot=True,
        continuous_feedback=False, evidence_path=str(evidence))
    config = tmp_path/'hardware.json'
    config.write_text(json.dumps(dict(lift_reference_m=.15, lift_reference_source=source)))
    workflow = HardwareWorkflow(SimpleNamespace(prepared=None, stop=lambda: dict(accepted=True)))
    return HardwareContext(board or Board(), lambda: {}, lambda _: b'', workflow=workflow,
        column_runner=runner, hardware_config_path=config,
        lift_reference_m=.15, lift_reference_source=source)


@pytest.mark.parametrize('outcome', ['failure', 'cancelled', 'exception', 'success'])
def test_new_column_outcome_survives_first_restart_snapshot(tmp_path, outcome):
    def runner(action, cancel):
        if outcome == 'exception':
            raise RuntimeError('new controller cleanup unconfirmed')
        if outcome == 'failure':
            return dict(completed=False, error='new column failure', stop_confirmed=True)
        if outcome == 'cancelled':
            return dict(completed=False, cancelled=True, stop_confirmed=True)
        return dict(action='raise15', completed=True, boot_id=BOOT, zero_feedback_m=.001,
            final_feedback_m=.151, final_height_cm=15., target_cm=15., stop_confirmed=True,
            local_evidence_path=str(tmp_path/'new_column.json'))
    context = restarted_context(tmp_path, runner)
    assert context.start_column_raise15()['accepted']
    before = finished(context.column)
    current_source = deepcopy(context.lift_reference_source)
    snapshot = context.snapshot()
    assert snapshot['column'] == before
    assert snapshot['lift_reference_source'] == current_source
    if outcome != 'success':
        assert snapshot['lift_reference_source']['current_boot_verified'] is False
        assert snapshot['workflow']['can_prepare'] is False
        assert json.loads((tmp_path/'hardware.json').read_text())['lift_reference_source']['current_boot_verified'] is False


def test_stop_prevents_pending_restore_from_reappearing_after_next_column_failure(tmp_path):
    context = restarted_context(tmp_path, lambda *args:
        dict(completed=False, error='after stop failure', stop_confirmed=True))
    assert context.stop()['accepted']
    finished(context.workflow)
    assert context.start_column_raise15()['accepted']
    before = finished(context.column)
    snapshot = context.snapshot()
    assert snapshot['column'] == before
    assert snapshot['lift_reference_source']['current_boot_verified'] is False


def test_unrevoked_restart_record_restores_without_starting_column(tmp_path):
    def forbidden(*args):
        pytest.fail('restoration must not run a column controller')
    context = restarted_context(tmp_path, forbidden)
    snapshot = context.snapshot()
    assert snapshot['column']['stage'] == 'completed'
    assert snapshot['column']['height_m'] == .15
    assert snapshot['lift_reference_source']['current_boot_verified'] is True


def test_startup_restore_does_not_override_reference_revoked_on_disk(tmp_path):
    context = restarted_context(tmp_path, lambda *args: pytest.fail('no movement'))
    config = tmp_path/'hardware.json'
    value = json.loads(config.read_text())
    value['lift_reference_source']['current_boot_verified'] = False
    config.write_text(json.dumps(value))
    snapshot = context.snapshot()
    assert snapshot['lift_reference_source']['current_boot_verified'] is False
    assert snapshot['workflow']['can_prepare'] is False


def test_stop_remains_prompt_while_restart_snapshot_waits_for_board(tmp_path):
    entered, release, stopped = Event(), Event(), Event()
    class WaitingBoard(Board):
        def request(self, path, payload=None):
            if path == '/state/live':
                entered.set()
                assert release.wait(2)
            return super().request(path, payload)
    context = restarted_context(tmp_path, lambda *args: pytest.fail('no movement'), WaitingBoard())
    snapshots = []
    reader = Thread(target=lambda: snapshots.append(context.snapshot()))
    stopper = Thread(target=lambda: (context.stop(), stopped.set()))
    reader.start()
    try:
        assert entered.wait(1)
        stopper.start()
        assert stopped.wait(1), 'snapshot must not hold action lock during network IO'
    finally:
        release.set()
        reader.join(2)
        if stopper.ident is not None:
            stopper.join(2)
    assert not reader.is_alive() and not stopper.is_alive()
    assert snapshots[0]['lift_reference_source']['current_boot_verified'] is False


class Client:
    def __init__(self, name, entered=None, release=None, outcome='success'):
        self.name, self.entered, self.release, self.outcome = name, entered, release, outcome
        self.closed = False
    def close(self):
        self.closed = True
    def warmup(self, **kwargs):
        if self.entered is not None:
            self.entered.set()
            assert self.release.wait(2)
        if self.outcome == 'cancelled':
            raise AnyGraspWorkerCancelled('old warmup cancelled')
        if self.outcome == 'error':
            raise RuntimeError('old warmup failed')
        return dict(ready=True, client=self.name)


def adapter_for_retry(tmp_path, old, new):
    class Preparation:
        def prepare(self, cancel, progress, *, preaction_mode):
            return dict(completed=True, full_preaction_completed=True,
                preaction_mode=preaction_mode, control_released=False,
                holding_observation_pose=True)
    adapter = RealHardwareAdapter(tmp_path, Board(), preaction=Preparation(), inference=old)
    adapter._inference_factory = lambda: new
    adapter._camera = lambda *args, **kwargs: dict(state='running', conveyor_observation_enabled=True)
    return adapter


@pytest.mark.parametrize('outcome', ['success', 'cancelled', 'error'])
@pytest.mark.parametrize('old_finishes_first', [False, True])
def test_old_warmup_cannot_overwrite_replacement_client_state(tmp_path, outcome, old_finishes_first):
    entered, release = Event(), Event()
    old, new = Client('old', entered, release, outcome), Client('new')
    adapter = adapter_for_retry(tmp_path, old, new)
    adapter._start_inference_warmup(Event())
    old_thread = adapter._warmup_thread
    try:
        assert entered.wait(1)
        adapter.stop()
        if old_finishes_first:
            release.set()
            old_thread.join(1)
        adapter.prepare(Event(), lambda **_: None)
        new_thread = adapter._warmup_thread
        new_thread.join(1)
        assert not new_thread.is_alive()
        before = adapter.inference_status()
        assert before['state'] == 'ready' and before['warmup']['client'] == 'new'
    finally:
        release.set()
        old_thread.join(1)
    assert not old_thread.is_alive()
    assert adapter.inference_status() == before
    assert adapter.inference is new and not new.closed


@pytest.mark.parametrize('outcome', ['success', 'cancelled', 'error'])
def test_late_warmup_cannot_overwrite_stop_status(tmp_path, outcome):
    entered, release = Event(), Event()
    adapter = adapter_for_retry(tmp_path, Client('old', entered, release, outcome), Client('new'))
    adapter._start_inference_warmup(Event())
    worker = adapter._warmup_thread
    try:
        assert entered.wait(1)
        adapter.stop()
        stopped = adapter.inference_status()
        assert stopped['state'] == 'stopped'
    finally:
        release.set()
        worker.join(1)
    assert not worker.is_alive()
    assert adapter.inference_status() == stopped


def test_old_gpu_priming_never_switches_to_replacement_client(tmp_path):
    entered, release = Event(), Event()
    class PrimingClient(Client):
        def prime(self, path, **kwargs):
            assert self.name == 'old', 'old warmup must not prime replacement client'
            return dict(client=self.name)
    adapter = adapter_for_retry(tmp_path, PrimingClient('old'), PrimingClient('new'))
    references = []
    def reference():
        references.append(True)
        if len(references) == 1:
            entered.set()
            assert release.wait(2)
            return tmp_path/'old_recorded_cloud.npz'
        return None
    adapter._warmup_reference = reference
    adapter._start_inference_warmup(Event())
    old_thread = adapter._warmup_thread
    try:
        assert entered.wait(1)
        adapter.stop()
        adapter.prepare(Event(), lambda **_: None)
        adapter._warmup_thread.join(1)
        before = adapter.inference_status()
        assert before['state'] == 'ready' and before['warmup']['client'] == 'new'
    finally:
        release.set()
        old_thread.join(1)
    assert not old_thread.is_alive()
    assert adapter.inference_status() == before


@pytest.mark.parametrize('outcome', ['success', 'error'])
def test_late_frame_inference_cannot_overwrite_stop_status(tmp_path, outcome):
    from g1_move.anygrasp_worker import AnyGraspWorkerError
    from g1_move.conveyor_hardware_adapter import Cancelled
    entered, release, cancel = Event(), Event(), Event()
    class LateInference(Client):
        def infer(self, source, output, **kwargs):
            entered.set()
            assert release.wait(2)
            if outcome == 'error':
                raise AnyGraspWorkerError('old frame failed')
            return dict(status='ready', output=str(output))
    adapter = adapter_for_retry(tmp_path, LateInference('old'), Client('new'))
    errors = []
    def infer():
        try:
            adapter._infer(dict(input_npz_path=str(tmp_path/'frame.npz')), tmp_path, cancel)
        except Exception as exc:
            errors.append(exc)
    worker = Thread(target=infer)
    worker.start()
    try:
        assert entered.wait(1)
        cancel.set()
        adapter.stop()
        stopped = adapter.inference_status()
        assert stopped['state'] == 'stopped'
    finally:
        release.set()
        worker.join(1)
    assert not worker.is_alive()
    assert adapter.inference_status() == stopped
    assert len(errors) == 1
    assert isinstance(errors[0], Cancelled)


@pytest.mark.parametrize('outcome', ['success', 'license'])
def test_retired_frame_result_is_cancelled_even_without_caller_event(tmp_path, outcome):
    from g1_move.anygrasp_worker import AnyGraspWorkerError
    from g1_move.conveyor_hardware_adapter import Cancelled
    entered, release = Event(), Event()
    class LateInference(Client):
        def infer(self, source, output, **kwargs):
            entered.set()
            assert release.wait(2)
            if outcome == 'license':
                raise AnyGraspWorkerError('old license unavailable')
            return dict(status='ready', output=str(output))
    adapter = adapter_for_retry(tmp_path, LateInference('old'), Client('new'))
    errors, returned = [], []
    def infer():
        try:
            returned.append(adapter._infer(dict(input_npz_path=str(tmp_path/'frame.npz')), tmp_path, Event()))
        except Exception as exc:
            errors.append(exc)
    worker = Thread(target=infer)
    worker.start()
    try:
        assert entered.wait(1)
        adapter.stop()
    finally:
        release.set()
        worker.join(1)
    assert not worker.is_alive()
    assert returned == []
    assert len(errors) == 1 and isinstance(errors[0], Cancelled)
    assert not (tmp_path/'anygrasp.log').exists()


@pytest.mark.parametrize('blocked_phase', ['close', 'factory'])
def test_stop_during_client_replacement_cannot_resume_preparation(tmp_path, blocked_phase):
    from g1_move.conveyor_hardware_adapter import Cancelled
    entered, release = Event(), Event()
    class PreviousClient(Client):
        def __init__(self):
            super().__init__('old')
            self.close_count = 0
        def close(self):
            self.close_count += 1
            self.closed = True
            if blocked_phase == 'close' and self.close_count == 1:
                entered.set()
                assert release.wait(2)
    old, new = PreviousClient(), Client('new')
    adapter = adapter_for_retry(tmp_path, old, new)
    def factory():
        if blocked_phase == 'factory':
            entered.set()
            assert release.wait(2)
        return new
    adapter._inference_factory = factory
    errors = []
    def prepare():
        try:
            adapter.prepare(Event(), lambda **_: None)
        except Exception as exc:
            errors.append(exc)
    worker = Thread(target=prepare)
    worker.start()
    try:
        assert entered.wait(1)
        adapter.stop()
        stopped = adapter.inference_status()
        assert stopped['state'] == 'stopped'
    finally:
        release.set()
        worker.join(1)
        if adapter._warmup_thread is not None:
            adapter._warmup_thread.join(1)
    assert not worker.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], Cancelled)
    assert adapter.prepared is None
    assert adapter.inference_status() == stopped
    if blocked_phase == 'factory':
        assert new.closed, 'an uninstalled cancelled client must be closed'


@pytest.mark.parametrize('stop_at', ['diagnostic_write', 'license_publish'])
def test_stop_before_result_publication_rejects_late_frame(tmp_path, monkeypatch, stop_at):
    from g1_move.anygrasp_worker import AnyGraspWorkerError
    from g1_move.conveyor_hardware_adapter import Cancelled
    class Inference(Client):
        def infer(self, source, output, **kwargs):
            if stop_at == 'license_publish':
                raise AnyGraspWorkerError('license unavailable')
            return dict(status='ready', output=str(output))
    adapter = adapter_for_retry(tmp_path, Inference('active'), Client('unused'))
    if stop_at == 'diagnostic_write':
        write_text = Path.write_text
        def interrupted_write(path, *args, **kwargs):
            if path.name == 'anygrasp.log':
                adapter.stop()
            return write_text(path, *args, **kwargs)
        monkeypatch.setattr(Path, 'write_text', interrupted_write)
    else:
        publish = adapter._set_inference_status
        def interrupted_publish(state, message, **fields):
            if state == 'unavailable':
                adapter.stop()
            return publish(state, message, **fields)
        monkeypatch.setattr(adapter, '_set_inference_status', interrupted_publish)
    with pytest.raises(Cancelled):
        adapter._infer(dict(input_npz_path=str(tmp_path/'frame.npz')), tmp_path, Event())
    assert adapter.inference_status()['state'] == 'stopped'
