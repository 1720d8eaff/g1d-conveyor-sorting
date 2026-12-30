"""Real spawned-process lifecycle checks with model-free child fixtures."""
import multiprocessing
import json
import os
from threading import Thread
import time

import pytest

from g1_move.conveyor_entry_process import EntryProcessError, EntryWindowProcess


class FixtureFinder:
    def __init__(self, config):
        self.config = config

    def advance(self, now_s, budget_s, *, refine=False):
        mode = self.config.get('mode')
        if mode == 'crash':
            os._exit(23)
        if mode == 'advance_fail':
            raise ValueError('synthetic invalid scene')
        if mode == 'blocked':
            time.sleep(10.)
        if mode == 'busy':
            end = time.monotonic()+.35
            while time.monotonic() < end:
                sum(range(500))
        return dict(status='searching', board_now_s=now_s,
                    received_board_s=now_s, received_budget_s=budget_s,
                    received_refine=refine,
                    child_pid=os.getpid(), start_method=multiprocessing.get_start_method())


class FixtureModel:
    def close(self):
        pass


def fixture_factory(payload):
    config = payload['cfg']
    if config.get('mode') == 'init_fail':
        raise RuntimeError('synthetic missing mesh')
    time.sleep(config.get('init_delay_s', 0.))
    return FixtureFinder(config), FixtureModel()


def json_entry_factory(payload):
    from test_conveyor_entry_window import make_search
    search, _, clock, _ = make_search(point=(0., 0., .815), origin=100.,
        prioritize_midpoints=True, feasible=lambda p: p[0] >= .08-1e-9)
    if payload['cfg'].get('pending'):
        class PendingPlanner:
            def __init__(self, model, **options):
                self.budget_s = options['budget_s']
            def plan(self, *args):
                clock.now += self.budget_s
                return dict(status='search_budget', reason='whole_stage_search_budget')
        search.planner_factory = PendingPlanner
    return search, FixtureModel()


@pytest.mark.parametrize('pending,expected', [(False, 'entry_found'), (True, 'pending_budget')])
def test_real_entry_result_remains_json_serializable_after_process_transfer(pending, expected):
    process = EntryWindowProcess('/unused', {}, {'pending': pending}, {}, {}, [], {},
        worker_factory=json_entry_factory, startup_timeout_s=5.)
    try:
        result = process.advance(100., budget_s=.05)
        assert result['status'] == expected
        assert type(result['refinement_possible']) is bool
        diagnostic = {key: value for key, value in result.items() if key != 'plan'}
        assert json.loads(json.dumps(diagnostic, allow_nan=False)) == diagnostic
    finally:
        process.close()


def proxy(config=None, **kwargs):
    return EntryWindowProcess('/unused', {}, config or {}, {}, {}, [], {},
        worker_factory=fixture_factory, startup_timeout_s=5., **kwargs)


def test_spawn_owns_search_and_cold_initialization_advances_board_time():
    process = proxy({'init_delay_s': .25})
    try:
        start = time.monotonic()
        result = process.advance(100., budget_s=.3)
        elapsed = time.monotonic()-start
        assert result['child_pid'] != os.getpid()
        assert result['start_method'] == 'spawn'
        assert result['received_board_s'] >= 100.24
        assert result['received_board_s'] <= 100.+elapsed+.02
        assert result['received_budget_s'] == .3
        assert result['process_request_delay_s'] >= .24
        assert result['board_now_s'] >= result['received_board_s']
    finally:
        process.close()
    assert not process.is_alive


def test_explicit_refinement_flag_reaches_the_same_spawned_worker():
    process = proxy()
    try:
        first = process.advance(100., budget_s=.3)
        refined = process.advance(first['board_now_s']+.1, budget_s=.2, refine=True)
        assert first['received_refine'] is False
        assert refined['received_refine'] is True
        assert refined['received_budget_s'] == .2
        assert refined['child_pid'] == first['child_pid']
    finally:
        process.close()


@pytest.mark.parametrize('mode, message', [
    ('init_fail', 'synthetic missing mesh'),
    ('advance_fail', 'synthetic invalid scene'),
    ('crash', '23'),
])
def test_child_failure_keeps_root_cause_and_cleans_up(mode, message):
    process = proxy({'mode': mode})
    with pytest.raises(EntryProcessError, match=message):
        process.advance(100., budget_s=.1)
    process.close()
    assert not process.is_alive


def test_close_interrupts_blocked_advance_without_waiting_for_its_lock():
    process = proxy({'mode': 'blocked'})
    errors = []
    def advance():
        try:
            process.advance(100., budget_s=3.)
        except EntryProcessError as exc:
            errors.append(str(exc))
    worker = Thread(target=advance)
    worker.start()
    time.sleep(.15)
    started = time.monotonic()
    process.close()
    assert time.monotonic()-started < .65
    worker.join(1.)
    assert not worker.is_alive() and not process.is_alive and errors
    process.close()  # Idempotent, including after interrupted startup.


def test_response_timeout_is_bounded_and_terminates_child():
    process = proxy({'mode': 'blocked'}, response_timeout_s=.1)
    with pytest.raises(EntryProcessError, match='timeout'):
        process.advance(100., budget_s=.05)
    assert not process.is_alive


def test_cpu_bound_child_does_not_starve_parent_python_heartbeat():
    process = proxy({'mode': 'busy'})
    ticks = []
    errors = []
    def calculate():
        try:
            process.advance(100., budget_s=1.)
        except Exception as exc:
            errors.append(exc)
    worker = Thread(target=calculate)
    try:
        worker.start()
        while worker.is_alive():
            ticks.append(time.monotonic())
            time.sleep(.01)
        assert not errors and len(ticks) >= 20
        assert max(b-a for a, b in zip(ticks, ticks[1:])) < .25
    finally:
        process.close()
        worker.join(1.)


def test_invalid_requests_and_closed_proxy_do_not_start_work():
    process = proxy()
    try:
        with pytest.raises(ValueError):
            process.advance(float('nan'))
        with pytest.raises(ValueError):
            process.advance(1., budget_s=0.)
    finally:
        process.close()
    with pytest.raises(EntryProcessError, match='closed'):
        process.advance(1.)


def test_concurrent_close_before_exitcode_read_preserves_closed_error(monkeypatch):
    process = proxy({'mode': 'blocked'})
    original_alive = process._process.is_alive
    raced = [False]
    def close_in_alive():
        if not raced[0]:
            raced[0] = True
            process.close()
            return False
        return original_alive()
    monkeypatch.setattr(process._process, 'is_alive', close_in_alive)
    with pytest.raises(EntryProcessError, match='closed'):
        process.advance(100., budget_s=.1)
    assert raced[0]
