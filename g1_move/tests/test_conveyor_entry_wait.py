"""Exercise the watch/search handoff with fake devices, including cancellation."""
from threading import Event
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_entry_wait import wait_for_entry, _entry_failure_diagnostics
from g1_move.conveyor_planning_recovery import PlanningRejection, STREAM_JOINTS


def test_exhausted_entry_explains_numeric_and_model_rejections_without_overclaim():
    search = dict(probe_history=[
        dict(reason_counts=dict(ik_search_failed=4, grasp_cad=2),
             last_failure=dict(minimum_pair=['LZ_mt_Link', 'right_rh56h1_collision_link'])),
        dict(reason_counts=dict(ik_search_failed=3, search_budget=1),
             last_failure=dict(minimum_pair=['left_wrist_roll_link', 'work_table']))])
    detail = _entry_failure_diagnostics(search)
    assert 'IK 未收敛 7 个分支' in detail
    assert '抓取位姿 CAD 拒绝 2 个分支' in detail
    assert '观察到右手与立柱模型' in detail
    assert _entry_failure_diagnostics(dict(probe_history=[])) == ''


class Arm:
    session_id = 'watch-owner'
    finish_timeout_s = 1.
    def __init__(self):
        self.positions = dict.fromkeys(STREAM_JOINTS, .01)
        self.started = self.finished = False
        self.updates = 0
        self.allow_search = Event()
    def start(self):
        assert not self.started
        self.started = True
        return dict(self.positions)
    def update(self, value):
        self.positions = dict(value)
        self.updates += 1
        if self.updates >= 4:
            self.allow_search.set()
    def finish(self):
        self.finished = True
    def confirm_finished(self, stream):
        assert stream['session_id'] == self.session_id
        return True


def fixture(*, fail=False, stop=False, follow=True):
    arm, cleaned = Arm(), Event()
    centers, messages = [], []
    def read(stage, active=False):
        if stop and arm.updates >= 4:
            raise KeyboardInterrupt('operator stop')
        return dict(sample_monotonic=time.monotonic(), stream=dict(
            session_id=arm.session_id, finished=arm.finished, completed=arm.finished,
            joint_names=STREAM_JOINTS, positions=[arm.positions[n] for n in STREAM_JOINTS])), dict(arm.positions)
    def propose(positions, center, velocity, dt, command, *, held_arm_positions):
        centers.append(center.copy())
        # The writer START acknowledgement supersedes older prepared nominal.
        assert held_arm_positions[STREAM_JOINTS[0]] == .01
        result = dict(command)
        result['torso_Joint'] += .001
        return dict(blocked=False, positions=result, report=dict(heading='fake'))
    class Search:
        def advance(self, now, budget_s):
            if follow:
                assert arm.allow_search.wait(1.), 'main loop blocked by planning'
            if fail:
                return dict(status='search_exhausted', reason='no_future_path')
            return dict(status='entry_found', entry_board_s=time.monotonic()+.05,
                        entry_center_m=[.4, .08, .815], execution_allowed=False)
    started = time.monotonic()
    kwargs = dict(arm=arm, model=SimpleNamespace(propose_watch_heading=propose), read_state=read,
        search_factory=lambda: (Search(), SimpleNamespace(close=cleaned.set)),
        center_m=[.4, 0., .815], velocity_m_s=[0., .01, 0.], origin_s=started,
        held_arm_positions=dict.fromkeys(STREAM_JOINTS, 0.), hand_ready=lambda: True,
        progress=lambda *a, **k: messages.append(k), on_started=lambda: None,
        follow_waist=follow, timeout_s=2.)
    return arm, cleaned, centers, messages, kwargs


def test_planning_runs_separately_from_watch_and_returns_actual_writer_origin():
    arm, cleaned, centers, messages, kwargs = fixture()
    out = wait_for_entry(**kwargs)
    assert arm.updates >= 5 and arm.finished
    assert cleaned.wait(1.)
    assert out['command_origin'] == arm.positions
    assert all(c[0] == .4 and c[2] == .815 for c in centers)
    assert np.all(np.diff([c[1] for c in centers]) > 0.)
    assert messages[0]['telemetry']['entry_window']['prediction_origin_board_s'] == kwargs['origin_s']


@pytest.mark.parametrize('stop', [False, True])
def test_failure_leaves_active_writer_for_callers_stop_or_preaction_recovery(stop):
    arm, cleaned, _, _, kwargs = fixture(fail=not stop, stop=stop)
    with pytest.raises(KeyboardInterrupt if stop else PlanningRejection):
        wait_for_entry(**kwargs)
    assert arm.started and not arm.finished
    assert cleaned.wait(1.)


def test_explicit_fixed_waist_wait_does_not_start_a_yaw_writer():
    arm, cleaned, centers, _, kwargs = fixture(follow=False)
    out = wait_for_entry(**kwargs)
    assert not arm.started and not centers
    assert out['command_origin'] == kwargs['held_arm_positions']
    assert cleaned.wait(1.)


@pytest.mark.parametrize('follow', [False, True])
def test_pure_entry_search_overlaps_hand_initialization_without_early_motor_start(follow):
    arm, cleaned, _, _, kwargs = fixture(follow=follow)
    searching, ready = Event(), Event()
    start_checks = []
    reads = []
    began = time.monotonic()
    original_read = kwargs['read_state']
    def hand_ready():
        if searching.is_set() and time.monotonic()-began > .12:
            ready.set()
        return ready.is_set()
    def read(stage, active=False):
        reads.append(active)
        assert not active or ready.is_set()
        assert ready.is_set() or not arm.started
        return original_read(stage, active=active)
    class Search:
        def advance(self, now, budget_s):
            assert not arm.started and not ready.is_set()
            searching.set()
            return dict(status='entry_found', entry_board_s=time.monotonic()+.25)
    kwargs.update(read_state=read, hand_ready=hand_ready, wait_for_hand=True,
        on_started=lambda:start_checks.append(ready.is_set()),
        search_factory=lambda:(Search(), SimpleNamespace(close=cleaned.set)))
    result = wait_for_entry(**kwargs)
    assert searching.is_set() and ready.is_set() and reads[0] is False
    assert result['entry']['status'] == 'entry_found'
    assert start_checks == ([True] if follow else [])
    assert arm.finished is follow
    assert cleaned.wait(1.)


def test_stop_during_hand_initialization_cleans_search_without_motor_start():
    arm, _, _, _, kwargs = fixture()
    searching, closed = Event(), Event()
    class Proxy:
        close_while_advancing = True
        def advance(self, now, budget_s):
            searching.set()
            assert closed.wait(2.)
            return dict(status='cancelled')
        def close(self):
            closed.set()
    proxy = Proxy()
    original_read = kwargs['read_state']
    def read(stage, active=False):
        assert not active
        if searching.is_set():
            raise KeyboardInterrupt('operator stop during hand initialization')
        return original_read(stage, active=active)
    kwargs.update(read_state=read, hand_ready=lambda:False, wait_for_hand=True,
                  search_factory=lambda:(proxy, proxy))
    with pytest.raises(KeyboardInterrupt):
        wait_for_entry(**kwargs)
    assert searching.is_set() and closed.is_set()
    assert not arm.started and arm.updates == 0


def test_hand_loss_after_parallel_initialization_still_stops_watch():
    arm, cleaned, _, _, kwargs = fixture()
    kwargs.update(wait_for_hand=True, hand_ready=lambda:arm.updates < 4)
    with pytest.raises(RuntimeError, match='灵巧手反馈失效'):
        wait_for_entry(**kwargs)
    assert arm.started and not arm.finished
    assert cleaned.wait(1.)


def test_hand_initialization_timeout_never_acquires_motor_ownership():
    arm, cleaned, _, _, kwargs = fixture(follow=False)
    now = [0.]
    class Search:
        def advance(self, stamp, budget_s):
            return dict(status='searching')
    def sleep(delay):
        now[0] += max(.1, delay)
        time.sleep(.001)
    kwargs.update(wait_for_hand=True, hand_ready=lambda:False, timeout_s=45.,
        clock=lambda:now[0], sleep=sleep, origin_s=0.,
        search_factory=lambda:(Search(), SimpleNamespace(close=cleaned.set)))
    with pytest.raises(RuntimeError, match='预张手反馈未就绪'):
        wait_for_entry(**kwargs)
    assert 15. < now[0] < 15.2
    assert not arm.started and arm.updates == 0 and cleaned.wait(1.)


def test_expired_entry_is_researched_while_hand_is_initializing():
    arm, cleaned, _, _, kwargs = fixture(follow=False)
    calls = []
    began = time.monotonic()
    class Search:
        def advance(self, now, budget_s):
            calls.append(time.monotonic())
            return dict(status='entry_found', entry_board_s=time.monotonic()+.08)
    kwargs.update(wait_for_hand=True, hand_ready=lambda:time.monotonic()-began > .23,
        search_factory=lambda:(Search(), SimpleNamespace(close=cleaned.set)))
    result = wait_for_entry(**kwargs)
    assert len(calls) >= 2 and result['entry']['entry_board_s']-began > .23
    assert not arm.started and cleaned.wait(1.)


@pytest.mark.parametrize('follow', [False, True])
def test_entry_expiring_on_first_hand_ready_tick_is_researched(monkeypatch, follow):
    from concurrent.futures import Future
    # Complete search slices deterministically; this regression concerns the
    # main-loop hand-ready transition, not thread scheduling or wall clocks.
    class ImmediateExecutor:
        def __init__(self, **kwargs):
            pass
        def submit(self, function, *args, **kwargs):
            future = Future()
            try:
                future.set_result(function(*args, **kwargs))
            except BaseException as exc:
                future.set_exception(exc)
            return future
        def shutdown(self, **kwargs):
            pass
    monkeypatch.setattr('g1_move.conveyor_entry_wait.ThreadPoolExecutor', ImmediateExecutor)
    arm, cleaned, _, _, kwargs = fixture(follow=follow)
    now, probes, start_times = [0.], [], []
    class Search:
        def advance(self, stamp, budget_s):
            probes.append(now[0])
            return dict(status='entry_found',
                        entry_board_s=.125 if len(probes) == 1 else .25)
    def sleep(delay):
        now[0] += .05
    def read(stage, active=False):
        assert not active or now[0] >= .15
        return dict(sample_monotonic=now[0], stream=dict(
            session_id=arm.session_id, finished=arm.finished, completed=arm.finished,
            joint_names=STREAM_JOINTS, positions=[arm.positions[n] for n in STREAM_JOINTS])), dict(arm.positions)
    kwargs.update(clock=lambda:now[0], sleep=sleep, origin_s=0., read_state=read,
        hand_ready=lambda:now[0] >= .15, wait_for_hand=True,
        on_started=lambda:start_times.append(now[0]),
        search_factory=lambda:(Search(), SimpleNamespace(close=cleaned.set)))
    result = wait_for_entry(**kwargs)
    assert len(probes) == 2
    assert result['entry']['entry_board_s'] == .25
    assert result['live']['sample_monotonic'] >= .25
    assert all(value >= .15 for value in start_times)
    assert len(start_times) == int(follow)
    assert arm.finished is follow and cleaned.is_set()


@pytest.mark.parametrize('pending_first', [False, True])
def test_real_midpoint_search_diagnostic_can_be_written_as_json(pending_first):
    from test_conveyor_entry_window import make_search
    arm, cleaned, _, _, kwargs = fixture(follow=False)
    search, _, clock, _ = make_search(point=(0., 0., .815), origin=100.,
        prioritize_midpoints=True, feasible=lambda p: p[0] >= .08-1e-9)
    original_planner = search.planner_factory
    if pending_first:
        class PendingOnce:
            def __init__(self, model, **options):
                self.budget_s = options['budget_s']
            def plan(self, *args):
                clock.now += self.budget_s
                search.planner_factory = original_planner
                return dict(status='search_budget', reason='whole_stage_search_budget')
        search.planner_factory = PendingOnce
    board_now = [100.]
    records = []
    def read(stage, active=False):
        return dict(sample_monotonic=board_now[0]), dict(arm.positions)
    def diagnostic(name, **fields):
        records.append(json.loads(json.dumps(dict(event=name, **fields), allow_nan=False)))
        board_now[0] = fields.get('entry_board_s', fields['board_now_s'])+.001
    kwargs.update(read_state=read, origin_s=100., diagnostic=diagnostic,
        search_factory=lambda: (search, SimpleNamespace(close=cleaned.set)), search_budget_s=.05)
    result = wait_for_entry(**kwargs)
    assert result['entry']['status'] == 'entry_found'
    assert records[-1]['status'] == 'entry_found'
    assert all(row['event'] == 'entry_search_slice' for row in records)
    assert all(type(row['refinement_possible']) is bool for row in records)
    if pending_first:
        assert records[0]['status'] == 'pending_budget'
    assert not arm.started and cleaned.wait(1.)


def test_model_initialization_time_advances_board_clock_for_entry_search():
    arm, cleaned, _, _, kwargs = fixture(follow=False)
    board_origin, host_origin = 100., time.monotonic()
    def read(stage, active=False):
        return dict(sample_monotonic=board_origin+time.monotonic()-host_origin), dict(arm.positions)
    class Search:
        def advance(self, now, budget_s):
            # A 120 ms cold model build must not leave the entry search clock
            # behind by 120 ms (and thus propose an already-passed entry).
            actual = board_origin+time.monotonic()-host_origin
            assert abs(actual-now) < .04
            return dict(status='entry_found', entry_board_s=actual+.04)
    def factory():
        time.sleep(.12)
        return Search(), SimpleNamespace(close=cleaned.set)
    kwargs.update(read_state=read, search_factory=factory, origin_s=board_origin)
    wait_for_entry(**kwargs)
    assert cleaned.wait(1.)


def test_finished_watch_waits_for_board_owner_release_before_grasp_handoff():
    arm, cleaned, _, _, kwargs = fixture()
    original_read = kwargs['read_state']
    settling_reads = []
    def read(stage, active=False):
        live, positions = original_read(stage, active=active)
        if arm.finished:
            settling_reads.append(stage)
            live['active_goal_id'] = arm.session_id if len(settling_reads) < 3 else None
        return live, positions
    kwargs['read_state'] = read
    result = wait_for_entry(**kwargs)
    assert len(settling_reads) == 3
    assert result['live']['active_goal_id'] is None
    assert cleaned.wait(1.)


def test_search_clock_does_not_regress_when_live_receipt_latency_changes():
    arm, cleaned, _, _, kwargs = fixture(follow=False)
    start, calls, previous_end = time.monotonic(), [], []
    def read(stage, active=False):
        # Later GETs return an older snapshot; do not re-anchor the worker to
        # the old snapshot as though it was produced at the receipt instant.
        lag = .04 if calls else 0.
        return dict(sample_monotonic=100.+time.monotonic()-start-lag), dict(arm.positions)
    class Search:
        def advance(self, now, budget_s):
            if previous_end:
                assert now >= previous_end[-1]
            calls.append(now)
            time.sleep(.03)
            previous_end.append(now+.03)
            if len(calls) < 2:
                return dict(status='searching')
            return dict(status='entry_found', entry_board_s=now+.06)
    kwargs.update(read_state=read, origin_s=100.,
                  search_factory=lambda: (Search(), SimpleNamespace(close=cleaned.set)))
    wait_for_entry(**kwargs)
    assert len(calls) == 2
    assert cleaned.wait(1.)


def test_stop_aborts_process_proxy_before_queued_advance_finishes():
    _, _, _, _, kwargs = fixture(stop=True)
    closed, entered = Event(), Event()
    class ProcessProxy:
        close_while_advancing = True
        def advance(self, now, budget_s):
            entered.set()
            assert closed.wait(2.), 'CLOSE must not queue behind the blocked advance'
            return dict(status='searching')
        def close(self):
            closed.set()
    proxy = ProcessProxy()
    kwargs['search_factory'] = lambda: (proxy, proxy)
    with pytest.raises(KeyboardInterrupt):
        wait_for_entry(**kwargs)
    assert entered.is_set() and closed.is_set()


def test_stop_during_factory_does_not_begin_a_new_search_slice_afterward():
    _, _, _, _, kwargs = fixture(stop=True)
    factory_entered, release_factory, closed = Event(), Event(), Event()
    calls = []
    class Proxy:
        close_while_advancing = True
        def advance(self, now, budget_s):
            calls.append(now)
            return dict(status='searching')
        def close(self):
            closed.set()
    proxy = Proxy()
    def factory():
        factory_entered.set()
        assert release_factory.wait(2.)
        return proxy, proxy
    kwargs['search_factory'] = factory
    try:
        with pytest.raises(KeyboardInterrupt):
            wait_for_entry(**kwargs)
        assert factory_entered.is_set()
    finally:
        release_factory.set()
    assert closed.wait(1.)
    assert not calls


def test_default_budget_allows_full_plan_without_stalling_watch_commands():
    arm, cleaned, _, _, kwargs = fixture()
    diagnostics = []
    class Search:
        def advance(self, now, budget_s):
            assert arm.allow_search.wait(1.), 'watch commands must continue while searching'
            # Regression: the old 3 s slice always restarted a solve needing
            # 3.5 s, so no complete checked path could reach the handoff.
            if budget_s < 3.5:
                return dict(status='search_exhausted', reason='budget_starved')
            return dict(status='entry_found', entry_board_s=time.monotonic()+.05,
                        plan={'large': 'not needed in event'}, slice_budget_s=budget_s)
    kwargs.update(search_factory=lambda: (Search(), SimpleNamespace(close=cleaned.set)),
                  diagnostic=lambda name, **data: diagnostics.append((name, data)))
    out = wait_for_entry(**kwargs)
    assert arm.finished and out['entry']['slice_budget_s'] == 12.
    # A 50 ms test entry may expire while the test process is descheduled.
    # Retrying that stale result is valid; every slice must retain its budget
    # and omit the large plan from the diagnostic payload.
    assert diagnostics
    assert all(name == 'entry_search_slice' and row['slice_budget_s'] == 12.
               and 'plan' not in row for name, row in diagnostics)
    assert cleaned.wait(1.)


def test_terminal_search_diagnostics_survive_recovery_of_live_progress():
    _, cleaned, _, _, kwargs = fixture(fail=True)
    diagnostics = []
    kwargs['diagnostic'] = lambda name, **data: diagnostics.append((name, data))
    with pytest.raises(PlanningRejection):
        wait_for_entry(**kwargs)
    assert diagnostics == [('entry_search_slice', {
        'status': 'search_exhausted', 'reason': 'no_future_path'})]
    assert cleaned.wait(1.)


def test_slow_watch_cycle_keeps_nominal_step_and_uses_latest_writer_origin():
    arm, cleaned, _, _, kwargs = fixture()
    clock_value, reads, proposals = [0.], [], []

    def read(stage, active=False):
        assert active
        if len(reads) == 3:
            raise KeyboardInterrupt('end offline timing example')
        # Production read_state synchronizes the latest writer snapshot. Its
        # endpoint can be behind the previously acknowledged target; do not
        # accumulate the next yaw request from that old target instead.
        writer_yaw = .4+.001*len(reads)
        arm.positions['torso_Joint'] = writer_yaw
        reads.append(writer_yaw)
        clock_value[0] += .09
        return dict(sample_monotonic=clock_value[0]), dict(arm.positions)

    def propose(positions, center, velocity, dt, command, *, held_arm_positions):
        proposals.append((dt, command['torso_Joint']))
        # A slow CAD audit must not enlarge the following integration step,
        # otherwise it also expands that following measured-to-command seam.
        clock_value[0] += .12
        return dict(blocked=False, positions={**command, 'torso_Joint': command['torso_Joint']+.01})

    class Search:
        def advance(self, now, budget_s):
            return dict(status='searching')

    def sleep(duration):
        clock_value[0] += duration
        time.sleep(.001)  # Give the independent test search a scheduling turn.

    kwargs.update(read_state=read, model=SimpleNamespace(propose_watch_heading=propose),
        search_factory=lambda: (Search(), SimpleNamespace(close=cleaned.set)),
        clock=lambda: clock_value[0], sleep=sleep, origin_s=0.)
    with pytest.raises(KeyboardInterrupt):
        wait_for_entry(**kwargs)
    assert [command for _, command in proposals] == reads
    assert [dt for dt, _ in proposals] == pytest.approx([.005, .05, .05])
    assert cleaned.wait(1.)


def test_wait_refines_future_anchor_without_stopping_waist_and_hands_off_earlier():
    arm, cleaned, _, _, kwargs = fixture()
    calls, anchors = [], []
    class Search:
        def advance(self, now, budget_s, *, refine=False):
            assert arm.allow_search.wait(1.)
            calls.append((refine, arm.updates))
            stamp = time.monotonic()+(.06 if refine else .7)
            anchors.append(stamp)
            return dict(status='entry_found', entry_board_s=stamp,
                refinement_possible=not refine, refinement_min_budget_s=.01,
                execution_allowed=False, requires_intercept_replan=True)
    kwargs['search_factory'] = lambda: (Search(), SimpleNamespace(close=cleaned.set))
    result = wait_for_entry(**kwargs)
    assert [refine for refine, _ in calls] == [False, True]
    assert calls[1][1] > calls[0][1]
    assert result['entry']['entry_board_s'] == anchors[1] < anchors[0]
    assert time.monotonic() < anchors[0] and arm.finished
    assert result['entry']['requires_intercept_replan']
    assert cleaned.wait(1.)


def test_no_remaining_earlier_samples_does_not_poll_the_search_worker():
    arm, cleaned, _, _, kwargs = fixture()
    calls = []
    class Search:
        def advance(self, now, budget_s, *, refine=False):
            calls.append(refine)
            return dict(status='entry_found', entry_board_s=time.monotonic()+.35,
                        refinement_possible=False)
    kwargs['search_factory'] = lambda: (Search(), SimpleNamespace(close=cleaned.set))
    wait_for_entry(**kwargs)
    assert calls == [False] and arm.finished
    assert cleaned.wait(1.)


@pytest.mark.parametrize('operator_stop', [False, True])
def test_long_refinement_is_cancelled_at_entry_or_on_stop_without_delaying_handoff(operator_stop):
    arm, _, _, _, kwargs = fixture()
    closed, refining = Event(), Event()
    anchor = []
    class ProcessProxy:
        close_while_advancing = True
        def advance(self, now, budget_s, *, refine=False):
            if not refine:
                assert arm.allow_search.wait(1.)
                anchor.append(time.monotonic()+.5)
                return dict(status='entry_found', entry_board_s=anchor[0],
                    refinement_possible=True, refinement_min_budget_s=.01)
            refining.set()
            assert closed.wait(2.), 'entry handoff or STOP must interrupt the running refinement'
            return dict(status='searching')
        def close(self):
            if not operator_stop:
                assert arm.finished, 'finish writer before process shutdown can block on join'
            closed.set()
    proxy = ProcessProxy()
    original_read = kwargs['read_state']
    def read(stage, active=False):
        if operator_stop and refining.is_set():
            raise KeyboardInterrupt('operator stop during refinement')
        return original_read(stage, active=active)
    kwargs.update(search_factory=lambda: (proxy, proxy), read_state=read)
    if operator_stop:
        with pytest.raises(KeyboardInterrupt):
            wait_for_entry(**kwargs)
        assert not arm.finished
    else:
        result = wait_for_entry(**kwargs)
        assert result['entry']['entry_board_s'] == anchor[0]
        assert arm.finished and time.monotonic()-anchor[0] < .25
    assert refining.is_set() and closed.is_set()
