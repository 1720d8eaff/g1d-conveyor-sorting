"""Entry timing only schedules a fresh plan; it never authorizes the saved path."""
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from g1_move.conveyor_entry_wait import wait_for_entry
from g1_move.conveyor_planning_recovery import STREAM_JOINTS


def scheduling_fixture(monkeypatch, *, entry=None, ready_at=100., pending_refinement=False):
    now = [100.]
    calls, events, progress, starts, closed = [], [], [], [], []
    pending = []
    if entry is None:
        entry = dict(status='entry_found', entry_board_s=105., estimated_handoff_s=2.,
                     planning_lead_s=1., refinement_possible=False,
                     requires_intercept_replan=True, execution_allowed=False)

    class Executor:
        def __init__(self, **kwargs):
            pass

        def submit(self, function, *args, **kwargs):
            future = Future()
            if function.__name__ == 'advance' and len(args) == 4 and pending_refinement:
                calls.append(dict(at=now[0], budget=args[2], refine=True))
                pending.append(future)
            else:
                try:
                    future.set_result(function(*args, **kwargs))
                except BaseException as exc:
                    future.set_exception(exc)
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr('g1_move.conveyor_entry_wait.ThreadPoolExecutor', Executor)

    class Arm:
        session_id = 'watch-owner'
        finish_timeout_s = 1.
        positions = dict.fromkeys(STREAM_JOINTS, .01)
        finished = False
        finish_at = None

        def start(self):
            starts.append(now[0])
            return dict(self.positions)

        def update(self, positions):
            self.positions = dict(positions)

        def finish(self):
            self.finished = True
            self.finish_at = now[0]

        def confirm_finished(self, stream):
            return stream['session_id'] == self.session_id and stream['completed']

    arm = Arm()

    class Search:
        close_while_advancing = True

        def advance(self, stamp, budget_s, *, refine=False):
            calls.append(dict(at=now[0], budget=budget_s, refine=refine))
            return dict(entry() if callable(entry) else entry)

        def close(self):
            closed.append((now[0], arm.finished))
            for future in pending:
                if not future.done():
                    future.set_result(dict(status='cancelled'))

    search = Search()

    def read(stage, active=False):
        assert not active or now[0] >= ready_at
        # The acknowledged holding endpoint intentionally differs from the
        # watch target and from measured joints, as on the real writer.
        command = dict(arm.positions)
        measured = dict(arm.positions)
        if arm.finished:
            command['torso_Joint'] = .41
            measured['torso_Joint'] = .42
        return dict(sample_monotonic=now[0], active_goal_id=None,
            stream=dict(session_id=arm.session_id, finished=arm.finished,
                completed=arm.finished, joint_names=STREAM_JOINTS,
                positions=[command[name] for name in STREAM_JOINTS])), measured

    def sleep(delay):
        now[0] = round(now[0]+delay, 9)

    def propose(positions, center, velocity, dt, command, *, held_arm_positions):
        return dict(blocked=False, positions={**command, 'torso_Joint': command['torso_Joint']+.001})

    kwargs = dict(arm=arm, model=SimpleNamespace(propose_watch_heading=propose),
        read_state=read, search_factory=lambda: (search, search),
        center_m=[.4, 0., .815], velocity_m_s=[0., -.014, 0.], origin_s=100.,
        held_arm_positions=dict.fromkeys(STREAM_JOINTS, 0.),
        hand_ready=lambda: now[0] >= ready_at, wait_for_hand=True,
        progress=lambda *args, **kwargs: progress.append((args, kwargs)),
        diagnostic=lambda name, **payload: events.append((name, payload)),
        on_started=lambda: None, clock=lambda: now[0], sleep=sleep)
    return SimpleNamespace(now=now, calls=calls, events=events, progress=progress,
                           starts=starts, closed=closed, arm=arm, kwargs=kwargs)


def test_intercept_wait_starts_fresh_planning_before_target_arrives(monkeypatch):
    entry = dict(status='entry_found', entry_board_s=124., estimated_handoff_s=8.385,
        planning_lead_s=2.304530889, refinement_possible=False,
        requires_intercept_replan=True, execution_allowed=False,
        plan={'saved_nominal': 'must not execute'})
    fixture = scheduling_fixture(monkeypatch, entry=entry)
    result = wait_for_entry(**fixture.kwargs, anticipate_intercept=True)

    # 124 - 8.385 - 2.304530889 = 113.310469111; the loop runs at 20 Hz.
    assert 113.31 <= fixture.arm.finish_at < 113.37
    assert result['entry']['entry_board_s'] == 124.
    assert result['positions']['torso_Joint'] == .42
    assert result['command_origin']['torso_Joint'] == .41
    assert result['entry']['execution_allowed'] is False
    due = [payload for name, payload in fixture.events
           if name == 'entry_intercept_planning_due']
    assert len(due) == 1
    assert due[0]['intercept_planning_board_s'] == pytest.approx(113.310469111)
    assert due[0]['entry_board_s'] == 124.
    assert 'plan' not in due[0]
    windows = [kwargs['telemetry']['entry_window'] for _, kwargs in fixture.progress]
    assert any(window.get('intercept_planning_board_s') == pytest.approx(113.310469111)
               for window in windows)


def test_default_wait_preserves_target_arrival_contract(monkeypatch):
    fixture = scheduling_fixture(monkeypatch)
    result = wait_for_entry(**fixture.kwargs)
    assert fixture.arm.finish_at == 105.
    assert result['entry']['entry_board_s'] == 105.
    assert not any(name == 'entry_intercept_planning_due' for name, _ in fixture.events)


@pytest.mark.parametrize('field', ['estimated_handoff_s', 'planning_lead_s'])
@pytest.mark.parametrize('invalid', [None, 0., -1., float('nan'), float('inf'), True, '2'])
def test_invalid_intercept_estimate_preserves_original_wait(monkeypatch, field, invalid):
    entry = dict(status='entry_found', entry_board_s=105., estimated_handoff_s=2.,
                 planning_lead_s=1., refinement_possible=False)
    entry[field] = invalid
    fixture = scheduling_fixture(monkeypatch, entry=entry)
    wait_for_entry(**fixture.kwargs, anticipate_intercept=True)
    assert fixture.arm.finish_at == 105.
    assert not any(name == 'entry_intercept_planning_due' for name, _ in fixture.events)


def test_missing_intercept_estimates_preserve_original_wait(monkeypatch):
    fixture = scheduling_fixture(monkeypatch, entry=dict(status='entry_found', entry_board_s=105.))
    wait_for_entry(**fixture.kwargs, anticipate_intercept=True)
    assert fixture.arm.finish_at == 105.


def test_hand_ready_after_planning_due_keeps_unexpired_target(monkeypatch):
    fixture = scheduling_fixture(monkeypatch, ready_at=103.)
    result = wait_for_entry(**fixture.kwargs, anticipate_intercept=True)
    assert fixture.starts == [103.]
    assert fixture.arm.finish_at == 103.
    assert len(fixture.calls) == 1
    assert result['entry']['entry_board_s'] == 105.


def test_target_expiring_before_hand_ready_is_still_researched(monkeypatch):
    entries = iter([105., 110.])
    fixture = scheduling_fixture(monkeypatch, ready_at=105.05, entry=lambda: dict(
        status='entry_found', entry_board_s=next(entries), estimated_handoff_s=2.,
        planning_lead_s=1., refinement_possible=False))
    result = wait_for_entry(**fixture.kwargs, anticipate_intercept=True)
    assert fixture.starts == [105.05]
    assert fixture.arm.finish_at == 107.
    assert len(fixture.calls) == 2
    assert result['entry']['entry_board_s'] == 110.


def test_refinement_budget_and_cancellation_use_planning_due_time(monkeypatch):
    entry = dict(status='entry_found', entry_board_s=105., estimated_handoff_s=2.,
        planning_lead_s=1., refinement_possible=True, refinement_min_budget_s=.01)
    fixture = scheduling_fixture(monkeypatch, entry=entry, pending_refinement=True)
    result = wait_for_entry(**fixture.kwargs, anticipate_intercept=True)
    assert len(fixture.calls) == 2 and fixture.calls[1]['refine']
    assert fixture.calls[1]['budget'] == pytest.approx(1.65)
    assert fixture.arm.finish_at == 102.
    assert fixture.closed[0] == (102., True)
    assert result['entry']['entry_board_s'] == 105.


def test_late_search_result_starts_fresh_planning_without_another_refinement(monkeypatch):
    fixture = scheduling_fixture(monkeypatch)
    original = fixture.kwargs['search_factory']()[0].advance

    def delayed(*args, **kwargs):
        fixture.now[0] = 103.
        return {**original(*args, **kwargs), 'refinement_possible': True,
                'refinement_min_budget_s': .01}

    fixture.kwargs['search_factory']()[0].advance = delayed
    result = wait_for_entry(**fixture.kwargs, anticipate_intercept=True)
    assert 103. <= fixture.arm.finish_at < 103.1
    assert len(fixture.calls) == 1
    assert result['entry']['entry_board_s'] == 105.
