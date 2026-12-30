"""Shutdown keeps DDS ownership until worker and writer completion is proven."""
from types import SimpleNamespace
import threading

import pytest

from test_backend_start_transition import load_backend


class WaitingThread:
    def __init__(self, joins_until_done=1):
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
    b = mod.UnitreeTrajectoryBackend.__new__(mod.UnitreeTrajectoryBackend)
    b._state_lock = threading.RLock()
    b._mode_operation_lock = threading.Lock()
    b._state = 'ARMED'
    b._cancel_event = threading.Event()
    b._shutdown_requested = threading.Event()
    b._execution_thread = None
    b._high_level_released = True
    b._socket_path = str(tmp_path / 'backend.sock')
    b._lock_file = None
    order, logs = [], []
    publisher = SimpleNamespace(Close=lambda: order.append('close'))
    b._lowcmd_publisher = publisher
    b._writer = mod.ContinuousCommandWriter(publisher, None, None)
    b._log = lambda level, text: logs.append((level, text))
    b._send_backend_state = lambda text: None
    b._restore_ai_mode = lambda *a, **kw: order.append('restore') or True
    b._check_ai_once = lambda: True
    b.request_shutdown = lambda: (b._shutdown_requested.set(), b._cancel_event.set())
    b._crc = None
    q = [0.] * mod.EXPECTED_MOTOR_SLOTS
    b._cache = SimpleNamespace(wait=lambda _: True,
        snapshot=lambda: (q, q.copy(), 5, 0, .001))
    b._wait_for_ai_ready = lambda **_: None
    namespace = mod.build_hold_command.__globals__
    namespace['time'] = SimpleNamespace(sleep=lambda _: None)
    namespace['unitree_hg_msg_dds__LowCmd_'] = lambda: SimpleNamespace(
        motor_cmd=[SimpleNamespace() for _ in q])
    return SimpleNamespace(mod=mod, b=b, order=order, logs=logs,
                           publisher=publisher, namespace=namespace)


def test_stop_reports_actual_thread_completion(case):
    writer = case.b._writer
    writer._thread = WaitingThread(2)
    assert writer.is_running() is True
    assert writer.stop() is False
    assert writer.is_running() is True
    assert writer.stop() is True
    assert writer.is_running() is False


def test_unstarted_writer_stop_is_confirmed(case):
    assert case.b._writer.stop() is True
    assert case.b._writer.is_running() is False


def test_disarm_timeout_retains_writer_publisher_and_recovery(case):
    writer = case.b._writer
    writer._thread = WaitingThread(2)
    success, _ = case.b._disable_control()
    assert success is False
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.b._writer is writer
    assert case.b._lowcmd_publisher is case.publisher
    assert case.order == ['restore']
    assert case.b._cancel_event.is_set()
    # An explicit retry can finish the ownership handoff once exit is proven.
    assert case.b._disable_control()[0] is True
    assert case.b._writer is None
    assert case.b._lowcmd_publisher is None
    assert case.b._state == 'DISARMED'


@pytest.mark.parametrize('reported', [None, True])
def test_stop_return_value_never_overrides_live_thread_evidence(case, reported):
    writer = case.b._writer
    writer._thread = WaitingThread(1)
    writer.stop = lambda: reported
    assert case.b._disable_control()[0] is False
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.b._writer is writer
    assert case.order == ['restore']


def test_none_stop_wrapper_accepted_only_with_independent_exit_proof(case):
    writer = case.b._writer
    stop = writer.stop
    writer.stop = lambda: (stop(), None)[1]
    assert case.b._disable_control()[0] is True
    assert case.order == ['restore', 'close']


def test_unverifiable_writer_keeps_ownership(case):
    writer = SimpleNamespace(stop=lambda: None)
    case.b._writer = writer
    assert case.b._disable_control()[0] is False
    assert case.b._writer is writer
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.order == ['restore']


def test_stop_exception_keeps_ownership_and_recovery(case):
    writer = case.b._writer
    writer.stop = lambda: (_ for _ in ()).throw(RuntimeError('join failed'))
    assert case.b._disable_control()[0] is False
    assert case.b._writer is writer
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.order == ['restore']


def test_release_itself_rejects_running_writer(case):
    case.b._writer._thread = WaitingThread(1)
    case.b._high_level_released = False
    assert case.b._release_lowcmd_publisher() is False
    assert case.b._lowcmd_publisher is case.publisher
    assert case.order == []


def test_release_itself_rejects_unconfirmed_ai(case):
    assert case.b._release_lowcmd_publisher() is False
    assert case.b._lowcmd_publisher is case.publisher
    assert case.order == []


def test_close_failure_is_not_disarmed(case):
    case.publisher.Close = lambda: (_ for _ in ()).throw(RuntimeError('DDS busy'))
    assert case.b._disable_control()[0] is False
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.b._lowcmd_publisher is case.publisher
    assert case.b._writer is not None


@pytest.mark.parametrize('start_raises', [False, True])
def test_failed_enable_does_not_drop_partially_started_writer(case, start_raises):
    b = case.b
    b._state = 'DISARMED'
    b._high_level_released = False
    writer = b._writer
    writer._thread = WaitingThread(2)
    def start():
        if start_raises:
            raise RuntimeError('startup wait timed out after spawning')
    writer.start = start
    writer.raise_if_failed = lambda: (_ for _ in ()).throw(RuntimeError('write failed'))
    case.namespace['ContinuousCommandWriter'] = lambda *args: writer
    assert b._enable_control()[0] is False
    assert b._state == 'RECOVERY_REQUIRED'
    assert b._writer is writer
    assert b._lowcmd_publisher is case.publisher
    assert case.order == []


def test_shutdown_waits_for_worker_before_ai_handoff(case):
    worker = WaitingThread(2)
    case.b._execution_thread = worker
    def restore(*args, **kwargs):
        assert worker.is_alive() is False
        case.order.append('restore')
        return True
    case.b._restore_ai_mode = restore
    case.b.safe_shutdown()
    assert worker.joins == 2
    assert case.order == ['restore', 'close']
    assert any('RECOVERY_REQUIRED' in text for _, text in case.logs)


def test_shutdown_does_not_finish_after_writer_join_timeout(case):
    writer = case.b._writer
    thread = WaitingThread(2)
    writer._thread = thread
    def close():
        assert not thread.is_alive()
        case.order.append('close')
    case.publisher.Close = close
    case.b.safe_shutdown()
    assert thread.joins == 2
    assert case.b._writer is None
    assert case.b._state == 'DISARMED'
    assert any('RECOVERY_REQUIRED' in text for _, text in case.logs)


def test_shutdown_waits_for_positive_ai_confirmation(case):
    answers = iter([False, True])
    writer = case.b._writer
    def restore(*args, **kwargs):
        assert not writer._stop.is_set()
        case.order.append('restore')
        return next(answers)
    case.b._restore_ai_mode = restore
    case.b.safe_shutdown()
    assert case.order == ['restore', 'restore', 'close']
    assert case.b._state == 'DISARMED'


def test_disarm_restore_exception_retains_hold(case):
    writer = case.b._writer
    case.b._restore_ai_mode = lambda *a, **kw: (_ for _ in ()).throw(
        RuntimeError('mode service disconnected'))
    assert case.b._disable_control()[0] is False
    assert case.b._state == 'RECOVERY_REQUIRED'
    assert case.b._writer is writer
    assert not writer._stop.is_set()
    assert case.order == []


def test_shutdown_restore_exception_does_not_exit_process(case):
    calls = 0
    def restore(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError('mode service disconnected')
        return True
    case.b._restore_ai_mode = restore
    case.b.safe_shutdown()
    assert calls == 2
    assert case.order == ['close']
    assert case.b._state == 'DISARMED'


def test_failed_enable_before_resource_creation_does_not_claim_ai_confirmation(case):
    case.b._state = 'DISARMED'
    case.b._writer = None
    case.b._lowcmd_publisher = None
    case.b._cache.wait = lambda _: False
    success, message = case.b._enable_control()
    assert success is False
    assert case.b._state == 'DISARMED'
    assert '未创建 LowCmd' in message
    assert case.order == []
