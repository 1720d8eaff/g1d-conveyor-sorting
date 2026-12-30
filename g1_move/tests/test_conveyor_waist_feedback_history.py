"""Board callback and HTTP history are exercised without any SDK or devices."""
import json
import math
from types import SimpleNamespace
import threading

import pytest

from g1_move.legacy_backend_observer import LegacyBackendObserver
from test_conveyor_stream_bridge import backend_module
from test_legacy_backend_observer import Backend


@pytest.fixture
def history_case():
    clock = SimpleNamespace(board=100.)
    module = backend_module(clock)
    module.LowStateCache.__init__.__globals__['threading'] = threading
    backend = Backend()
    backend._cache = module.LowStateCache()
    observer = LegacyBackendObserver(backend, endpoint_feedback_enabled=True, clock=lambda: clock.board)

    def push(stamp, yaw=0., pitch=.1, mode=5):
        clock.board = stamp
        motors = [SimpleNamespace(q=0., dq=0.) for _ in range(35)]
        motors[12].q, motors[14].q = yaw, pitch
        backend._cache.callback(SimpleNamespace(motor_state=motors, mode_machine=mode, mode_pr=0))
    return SimpleNamespace(clock=clock, backend=backend, observer=observer, push=push)


def test_callback_history_keeps_three_seconds_at_ten_ms_and_real_receipt_times(history_case):
    case = history_case
    for i in range(2001):
        case.push(100.+i*.002, yaw=i*.0001, pitch=.1+i*.00005)
    case.clock.board += .003
    state = case.observer.snapshot()
    history = state['waist_feedback_history']
    assert state['waist_feedback_history_available'] is True
    assert state['sample_monotonic'] == pytest.approx(104.003)
    assert state['feedback_received_monotonic_s'] == pytest.approx(104.)
    assert 295 <= len(history) <= 301
    assert history[0]['received_monotonic_s'] >= 101.003
    assert history[-1] == dict(received_monotonic_s=104., positions={'torso_Joint': .2, 'Yaw_Joint': .2})
    stamps = [row['received_monotonic_s'] for row in history]
    assert all(b-a == pytest.approx(.01) for a, b in zip(stamps, stamps[1:]))
    assert len(json.dumps(state).encode()) < 65536
    assert state['waist_feedback_history_time_semantics'] == 'board_lowstate_receipt_monotonic'
    # Repeated reads do not manufacture a new pose or timestamp.
    assert case.observer.snapshot()['waist_feedback_history'] == history
    assert case.backend._writer is None


def test_observer_marks_old_backend_as_history_unavailable():
    observer = LegacyBackendObserver(Backend(), endpoint_feedback_enabled=True, clock=lambda: 10.02)
    state = observer.snapshot()
    assert state['waist_feedback_history_available'] is False
    assert state['waist_feedback_history'] == []


def test_invalid_waist_or_modes_are_not_recorded_and_stale_history_expires(history_case):
    case = history_case
    case.push(100., .1, .2)
    case.push(100.02, math.nan, .2)
    case.push(100.04, .1, .2, mode=0)
    state = case.observer.snapshot()
    assert len(state['waist_feedback_history']) == 1
    assert state['feedback_fresh'] is False
    case.clock.board = 104.
    assert case.observer.snapshot()['waist_feedback_history'] == []


def test_returned_history_cannot_mutate_callback_cache(history_case):
    case = history_case
    case.push(100., .1, .2)
    state = case.observer.snapshot()
    state['waist_feedback_history'][0]['positions']['torso_Joint'] = 99.
    assert case.observer.snapshot()['waist_feedback_history'][0]['positions']['torso_Joint'] == .1
