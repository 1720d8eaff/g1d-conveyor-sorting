"""Failure diagnostics are read-only and precede controller cleanup."""
import importlib.util
from pathlib import Path

import pytest


def executor():
    path = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'
    spec = importlib.util.spec_from_file_location('predictive_update_diagnostics', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failed_update_preserves_original_reason_and_timing_without_sending_a_command():
    events, calls = [], []
    class Board:
        def request(self, path, payload=None):
            # Failure timing is already durable before even a slow state read.
            assert events[0][0] == 'grasp_update_failed'
            calls.append((path, payload))
            return dict(backend_state='ARMED', sample_monotonic=42., stream=dict(
                session_id='s', reason='command_timeout', phase='stopping', seq=39,
                stream_token='secret', expires_at_monotonic=41.9))
    executor().record_failed_update(Board(), lambda name, **data: events.append((name, data)),
        RuntimeError('update refused'), proposal_elapsed_s=.49, control_period_s=.2)
    assert calls == [('/state/live', None)]
    assert events[0][1]['proposal_elapsed_s'] == .49
    assert events[1][1]['stream']['reason'] == 'command_timeout'
    assert events[1][1]['stream']['seq'] == 39
    assert 'secret' not in str(events)


def test_failed_diagnostic_read_is_recorded_without_retry_or_stop_commands():
    events, calls = [], []
    class Board:
        def request(self, path, payload=None):
            calls.append((path, payload))
            raise TimeoutError('state read timeout')
    executor().record_failed_update(Board(), lambda name, **data: events.append((name, data)),
                                    RuntimeError('original update failure'))
    assert calls == [('/state/live', None)]
    assert events[0][1]['error'] == 'original update failure'
    assert events[1][1]['read_error'] == 'state read timeout'


def test_operator_interrupt_does_not_wait_for_diagnostic_retries():
    class Board:
        def request(self, path):
            raise KeyboardInterrupt('operator stop')
    with pytest.raises(KeyboardInterrupt):
        executor().record_failed_update(Board(), lambda *a, **k: None, RuntimeError('failure'))
