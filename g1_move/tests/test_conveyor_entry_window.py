"""Time-sliced future entry search; no devices or fabricated physical success."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_entry_window import EntryWindowSearch


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now


def make_search(*, point=(-.08, 0., .815), velocity=(.01, 0., 0.),
                feasible=None, cost=.01, origin=0., horizon=30., timing_cost=0.,
                prioritize_midpoints=False):
    clock = Clock()
    calls = []
    feasible = feasible or (lambda p: p[0] >= -1e-9)
    model = SimpleNamespace(speed_profile='grasp_3x', speed_caps=np.ones(8),
                            lower=np.full(8, -2.), upper=np.full(8, 2.))

    class Planner:
        def __init__(self, model, **options):
            self.options = options

        def plan(self, positions, nominal, candidates):
            calls.append((deepcopy(candidates), deepcopy(positions), deepcopy(nominal), self.options))
            clock.now += cost
            for candidate in candidates:
                if feasible(np.asarray(candidate['position_m'])):
                    return dict(status='planned', candidate_id=candidate['id'],
                        target_position_m=np.asarray(candidate['position_m']).tolist(),
                        start_positions=positions, control_mode='coordinated')
            return dict(status='search_exhausted', reason='bounded_search_did_not_find_complete_path')

    def timing(plan, **options):
        clock.now += timing_cost
        return dict(status='estimated', estimated_handoff_s=4.)

    candidates = [dict(id=5, position_m=np.array(point), rotation=np.eye(3))]
    search = EntryWindowSearch(model, {'measured': .1}, {'commanded': .2}, candidates,
        trajectory_origin_s=origin, velocity_m_s=velocity,
        trajectory_center_m=np.array(point)-[0., 0., .015], horizon_s=horizon,
        prioritize_midpoints=prioritize_midpoints,
        planner_factory=Planner, timing_estimator=timing, clock=clock)
    return search, calls, clock, candidates


def test_one_cm_per_second_reaches_boundary_eight_seconds_later_not_fixed_radius():
    search, calls, clock, _ = make_search(point=(-.08, .31, .815),
        feasible=lambda p: p[0] >= -1e-9 and abs(p[1]-.31) < .001)
    out = search.advance(0., budget_s=3.)
    assert out['status'] == 'entry_found'
    assert out['entry_board_s'] == pytest.approx(8.)
    assert out['entry_center_m'] == pytest.approx([0., .31, .8])
    assert out['entry_target_tcp_m'] == pytest.approx([0., .31, .815])
    assert out['candidate_id'] == 5
    assert len(calls) == 17  # Check nearby samples too, then refine the future anchor.
    assert out['skipped_for_compute_count'] == 1
    assert out['estimated_handoff_s'] == 4.
    assert out['entry_board_s'] != out['estimated_handoff_s']
    assert out['board_now_s'] == pytest.approx(clock.now)
    assert out['candidate_not_passed'] and out['requires_intercept_replan']
    assert out['execution_allowed'] is False
    assert out['physical_grasp_verified'] is False


@pytest.mark.parametrize('axis,sign', [(0, 1), (0, -1), (1, 1), (1, -1)])
def test_signed_fixed_agv_trajectory_and_absolute_entry_time(axis, sign):
    point = np.array([.3, .2, .815]); point[axis] = -.08*sign
    velocity = np.zeros(3); velocity[axis] = .01*sign
    search, _, _, _ = make_search(point=point, velocity=velocity, origin=100.,
                                  feasible=lambda p: p[axis]*sign >= -1e-9)
    out = search.advance(100., budget_s=3.)
    assert out['entry_board_s'] == pytest.approx(108.)
    assert out['entry_target_tcp_m'][axis] == pytest.approx(0.)


def test_slices_preserve_frontier_and_measured_to_nominal_difference():
    search, calls, _, candidates = make_search(cost=.02, feasible=lambda p: 0. <= p[0] <= .01)
    original = deepcopy(candidates)
    out = search.advance(0., budget_s=.1)
    assert out['status'] == 'searching'
    first_count = len(calls)
    out = search.advance(out['board_now_s'], budget_s=3.)
    assert out['status'] == 'entry_found' and len(calls) > first_count
    assert all(p == {'measured': .1} and q == {'commanded': .2} for _, p, q, _ in calls)
    assert np.array_equal(candidates[0]['position_m'], original[0]['position_m'])
    assert np.array_equal(candidates[0]['rotation'], original[0]['rotation'])
    assert calls[0][3]['feedback_approach'] is True


def test_planner_budget_is_undecided_and_same_future_candidate_is_retried():
    search, calls, clock, _ = make_search(point=(0., 0., .815), origin=10.)
    original = search.planner_factory
    class BudgetOnce:
        def __init__(self, model, **options):
            self.options = options
        def plan(self, *args):
            clock.now += self.options['budget_s']
            return dict(status='search_budget', reason='whole_stage_search_budget')
    search.planner_factory = BudgetOnce
    out = search.advance(0., budget_s=.1)
    assert out['status'] == 'pending_budget'
    assert out['next_probe_board_s'] == 40.  # First reserve the endpoint before retrying the earlier sample.
    search.planner_factory = original
    out = search.advance(.1, budget_s=1.)
    assert out['status'] == 'entry_found' and out['entry_board_s'] == 10.
    assert calls[-1][0][0]['position_m'] == pytest.approx([0., 0., .815])


def test_planner_and_timing_time_are_both_used_to_discard_passed_candidate():
    search, calls, clock, _ = make_search(point=(0., 0., .815), cost=2.9, timing_cost=.2)
    out = search.advance(0., budget_s=3.)
    assert out['status'] == 'searching'
    assert 'plan' not in out and 'entry_board_s' not in out
    assert out['board_now_s'] == pytest.approx(3.1)
    assert out['planning_elapsed_s'] == pytest.approx(3.1)
    assert out['planning_lead_s'] == pytest.approx(3.1)
    assert out['discarded_expired_count'] == 1
    assert out['probe_history'][0]['discard_reason'] == 'candidate_passed_during_planning'


def test_cached_entry_is_not_reused_after_object_passed_it():
    search, _, _, _ = make_search(origin=10., point=(0., 0., .815))
    found = search.advance(0., budget_s=1.)
    assert found['entry_board_s'] == 10.
    later = search.advance(11., budget_s=1.)
    assert later['entry_board_s'] >= later['board_now_s']
    assert later['entry_board_s'] > found['entry_board_s']


def test_first_probe_reserves_one_grid_step_then_uses_measured_compute_cost():
    search, calls, _, _ = make_search(point=(0., 0., .815), cost=.7)
    out = search.advance(0., budget_s=3.)
    assert out['status'] == 'entry_found'
    assert out['entry_board_s'] >= out['board_now_s']
    assert out['planning_lead_s'] == pytest.approx(.7)
    assert out['initial_compute_reserve_s'] == .5
    assert calls[0][3]['budget_s'] == .5
    assert out['probe_history'][0]['discard_reason'] == 'candidate_passed_during_planning'


def test_final_copy_time_cannot_return_a_passed_entry_as_fresh(monkeypatch):
    import g1_move.conveyor_entry_window as module
    search, _, clock, _ = make_search(point=(0., 0., .815), cost=.5)
    original_copy = module.deepcopy
    def slow_result_copy(value):
        copied = original_copy(value)
        if isinstance(value, dict) and 'entry_board_s' in value:
            clock.now += .01
        return copied
    monkeypatch.setattr(module, 'deepcopy', slow_result_copy)
    out = search.advance(0., budget_s=3.)
    assert out['status'] == 'searching'
    assert out['reason'] == 'candidate_passed_during_result'
    assert out['candidate_not_passed'] is False
    assert 'plan' not in out and 'entry_board_s' not in out


def test_timing_cost_is_reported_even_when_it_overruns_planner_slice():
    search, _, _, _ = make_search(point=(0., 0., .815), origin=10., cost=.1, timing_cost=.2)
    out = search.advance(0., budget_s=.2)
    assert out['status'] == 'entry_found'
    assert out['slice_elapsed_s'] == pytest.approx(.3)
    assert out['slice_budget_overrun_s'] == pytest.approx(.1)


def test_exhaustion_is_not_unreachability_proof_and_past_horizon_skips_all_work():
    search, calls, _, _ = make_search(feasible=lambda p: False, horizon=1.)
    out = search.advance(0., budget_s=3.)
    assert out['status'] == 'search_exhausted'
    assert out['reason'] == 'no_checked_entry_within_horizon_not_unreachable_proof'
    count = len(calls)
    out = search.advance(40., budget_s=3.)
    assert out['status'] == 'search_exhausted' and len(calls) == count


def test_invalid_generation_and_zero_velocity_fail_before_planning():
    for velocity in ((0., 0., 0.), (.01, 0., .01), (float('nan'), 0., 0.)):
        with pytest.raises(ValueError):
            make_search(velocity=velocity)
    search, calls, _, _ = make_search()
    for now, budget in ((float('nan'), 1.), (0., 0.), (0., float('inf'))):
        with pytest.raises(ValueError):
            search.advance(now, budget_s=budget)
    assert not calls


@pytest.mark.parametrize('solve_s', [3.6, 3.9])
def test_full_solver_budget_and_compute_reserve_can_find_last_future_entry(solve_s):
    """A short undecided near probe must retain a complete solve at the endpoint."""
    search, _, clock, _ = make_search(point=(0., 0., .815))
    calls = []
    class SlowPlanner:
        def __init__(self, model, **options):
            self.budget_s = options['budget_s']
        def plan(self, positions, nominal, candidates):
            point = np.asarray(candidates[0]['position_m'])
            required_s = solve_s if point[0] >= .3-1e-9 else 8.3
            calls.append((float(point[0]), self.budget_s))
            clock.now += min(required_s, self.budget_s)
            if self.budget_s < required_s:
                return dict(status='search_budget', reason='whole_stage_search_budget')
            if point[0] < .3-1e-9:
                return dict(status='search_exhausted', reason='whole_stage_ik_failed')
            return dict(status='planned', candidate_id=5, target_position_m=point.tolist())
    search.planner_factory = SlowPlanner
    now = 0.
    for _ in range(4):
        out = search.advance(now, budget_s=12.)
        now = out['board_now_s']
        if out['status'] not in ('searching', 'pending_budget'):
            break
    assert out['status'] == 'entry_found'
    assert out['entry_board_s'] == 30. and out['board_now_s'] < 30.
    assert calls[0][0] == pytest.approx(.005)
    assert calls[0][1] == .5
    assert out['trajectory_origin_s'] == 0. and out['search_until_board_s'] == 30.
    assert out['pending_budget_count'] >= 1
    assert out['no_solution_count']+out['pending_budget_count'] >= 2
    assert out['planned_count'] == 1
    assert out['probe_status_counts']['planned'] == 1
    assert len(out['probe_history']) == out['probes']
    assert all('plan' not in row for row in out['probe_history'])


def test_pending_budget_updates_compute_lead_and_reports_undecided_not_unreachable():
    search, _, clock, _ = make_search(point=(0., 0., .815), origin=20.)
    class OverrunPlanner:
        def __init__(self, model, **options):
            self.budget_s = options['budget_s']
        def plan(self, *args):
            clock.now += self.budget_s+.2  # One atomic CAD query exceeded the deadline.
            return dict(status='search_budget', reason='whole_stage_search_budget')
    search.planner_factory = OverrunPlanner
    out = search.advance(0., budget_s=3.)
    assert out['status'] == 'pending_budget'
    assert out['planning_lead_s'] >= 3.2
    assert out['pending_budget_count'] == 1 and out['no_solution_count'] == 0
    assert out['next_probe_board_s'] == 50.
    assert out['probe_history'][0]['probe_started_board_s'] == 0.
    assert out['probe_history'][0]['budget_s'] == 3.
    assert out['probe_status_counts'] == {'search_budget': 1}


def test_horizon_tail_attempt_has_only_time_until_entry_and_cannot_return_expired_plan():
    search, calls, clock, _ = make_search(point=(0., 0., .815), cost=2., horizon=5.)
    out = search.advance(4.5, budget_s=12.)
    assert len(calls) == 1
    assert calls[0][3]['budget_s'] == pytest.approx(.5)
    assert out['status'] == 'search_exhausted'
    assert out['discarded_expired_count'] >= 1
    assert out['probe_history'][0]['discard_reason'] == 'candidate_passed_during_planning'
    assert 'plan' not in out and 'entry_board_s' not in out
    assert out['search_until_board_s'] == 5.


def test_complete_search_failure_and_budget_failure_have_distinct_diagnostics():
    search, _, _, _ = make_search(feasible=lambda point: False, horizon=5.)
    out = search.advance(0., budget_s=1.)
    assert out['status'] == 'search_exhausted'
    assert out['pending_budget_count'] == 0
    assert out['no_solution_count'] == out['probes'] > 0
    assert out['probe_status_counts'] == {'search_exhausted': out['probes']}
    assert out['reason'] == 'no_checked_entry_within_horizon_not_unreachable_proof'


@pytest.mark.parametrize('budget_s', [3., 12.])
def test_unreachable_endpoint_does_not_prune_an_earlier_feasible_interval(budget_s):
    search, calls, _, _ = make_search(point=(0., 0., .815),
        feasible=lambda p: .08 <= p[0] <= .09)
    out = search.advance(0., budget_s=budget_s)
    assert out['status'] == 'entry_found'
    assert out['entry_board_s'] == pytest.approx(8.)
    assert calls[1][0][0]['position_m'][0] == pytest.approx(.3)
    assert out['probe_history'][1]['status'] == 'search_exhausted'
    assert out['probe_history'][1]['scheduling'] == 'horizon_probe'


def test_slow_search_reports_missed_near_window_without_claiming_unreachable():
    """A short probe and slow endpoint rejection can still miss a narrow window."""
    search, _, clock, _ = make_search(point=(0., 0., .815))
    class SlowPlanner:
        def __init__(self, model, **options):
            self.budget_s = options['budget_s']
        def plan(self, positions, nominal, candidates):
            point = np.asarray(candidates[0]['position_m'])
            feasible = .08 <= point[0] <= .09
            required_s = 3.6 if feasible else 8.3
            clock.now += min(required_s, self.budget_s)
            if self.budget_s < required_s:
                return dict(status='search_budget', reason='whole_stage_search_budget')
            if not feasible:
                return dict(status='search_exhausted', reason='whole_stage_ik_failed')
            return dict(status='planned', candidate_id=5, target_position_m=point.tolist())
    search.planner_factory = SlowPlanner
    now = 0.
    for _ in range(6):
        out = search.advance(now, budget_s=12.)
        now = out['board_now_s']
        if out['status'] not in ('searching', 'pending_budget'):
            break
    assert out['status'] == 'search_exhausted'
    assert out['reason'] == 'no_checked_entry_within_horizon_not_unreachable_proof'
    assert out['initial_compute_reserve_s'] == .5
    assert out['probe_history'][0]['entry_board_s'] == .5
    assert out['probe_history'][0]['status'] == 'search_budget'
    assert out['pending_budget_count'] >= 1 and out['no_solution_count'] >= 1
    assert out['planned_count'] == 0
    assert out['execution_allowed'] is False
    assert 'plan' not in out and 'entry_board_s' not in out


def test_failed_earlier_refinement_does_not_erase_checked_future_anchor():
    search, _, _, _ = make_search(point=(0., 0., .815), cost=.2,
        feasible=lambda p: p[0] >= .3-1e-9)
    out = search.advance(0., budget_s=1.)
    assert out['status'] == 'entry_found' and out['entry_board_s'] == 30.
    assert out['board_now_s'] <= 1.+1e-9
    assert out['probe_history'][1]['status'] == 'planned'
    assert out['probe_history'][-1]['status'] == 'search_exhausted'
    assert out['planned_count'] == 1 and out['no_solution_count'] >= 2
    assert out['candidate_not_passed'] and out['execution_allowed'] is False


def test_opt_in_midpoint_prioritizes_a_checked_anchor_without_skipping_earlier_grid():
    search, calls, _, _ = make_search(point=(0., 0., .815),
        feasible=lambda p: p[0] >= .08-1e-9, prioritize_midpoints=True)
    out = search.advance(0., budget_s=3.)
    assert out['entry_board_s'] == 8.
    assert out['probe_history'][1]['entry_board_s'] == 30.
    assert out['probe_history'][2]['entry_board_s'] == 15.5
    assert out['probe_history'][2]['scheduling'] == 'midpoint_refinement'
    checked = {row['entry_board_s'] for row in out['probe_history']}
    assert set(np.arange(.5, 8.5, .5)) <= checked
    assert all(p == {'measured': .1} and q == {'commanded': .2} for _, p, q, _ in calls)
    assert out['execution_allowed'] is False and out['requires_intercept_replan'] is True


def test_opt_in_failed_midpoint_does_not_prune_disjoint_earlier_reachable_island():
    search, _, _, _ = make_search(point=(0., 0., .815), prioritize_midpoints=True,
        feasible=lambda p: .04-1e-9 <= p[0] <= .05+1e-9 or p[0] >= .25-1e-9)
    out = search.advance(0., budget_s=3.)
    assert out['status'] == 'entry_found' and out['entry_board_s'] == 4.
    assert any(row['scheduling'] == 'midpoint_refinement' and row['status'] == 'search_exhausted'
               and row['entry_board_s'] > 5. for row in out['probe_history'])
    assert out['entry_target_tcp_m'][0] == pytest.approx(.04)
    assert out['candidate_not_passed'] and out['requires_intercept_replan']


def test_opt_in_budget_midpoint_keeps_anchor_and_prioritizes_another_sample():
    search, _, clock, _ = make_search(point=(0., 0., .815), prioritize_midpoints=True,
        feasible=lambda p: p[0] >= .24-1e-9)
    original = search.planner_factory
    class BudgetMidpoint:
        def __init__(self, model, **options):
            self.inner = original(model, **options)
            self.budget_s = options['budget_s']
        def plan(self, positions, command, candidates):
            if np.isclose(candidates[0]['position_m'][0], .155):
                clock.now += self.budget_s
                return dict(status='search_budget', reason='whole_stage_search_budget')
            return self.inner.plan(positions, command, candidates)
    search.planner_factory = BudgetMidpoint
    first = search.advance(0., budget_s=3.)
    assert first['status'] == 'entry_found' and first['entry_board_s'] == 30.
    assert first['probe_history'][-1]['entry_board_s'] == 15.5
    assert first['probe_history'][-1]['status'] == 'search_budget'
    assert first['next_probe_board_s'] > 15.5
    later = search.advance(first['board_now_s'], budget_s=3., refine=True)
    assert sum(row['entry_board_s'] == 15.5 for row in later['probe_history']) == 1
    assert later['status'] == 'entry_found' and later['entry_board_s'] <= 30.
    assert later['candidate_not_passed']


def test_midpoint_priority_option_requires_boolean_without_planner_calls():
    with pytest.raises(ValueError, match='must be boolean'):
        make_search(prioritize_midpoints='yes')


@pytest.mark.parametrize('budget_s', [.03, .05, 3.])
def test_midpoint_result_uses_native_json_scalars_at_every_refinement_stage(budget_s):
    search, _, _, _ = make_search(point=(0., 0., .815), prioritize_midpoints=True,
        feasible=lambda p: p[0] >= .08-1e-9)
    result = search.advance(0., budget_s=budget_s)
    assert result['status'] == 'entry_found'
    assert type(result['entry_board_s']) is float
    assert type(result['refinement_possible']) is bool
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_expired_refinement_copy_restores_previous_checked_future_anchor(monkeypatch):
    import g1_move.conveyor_entry_window as module
    search, _, clock, _ = make_search(point=(0., 0., .815),
        feasible=lambda p: p[0] >= .08-1e-9)
    original_copy = module.deepcopy
    delayed = False
    def slow_early_result(value):
        nonlocal delayed
        copied = original_copy(value)
        if (isinstance(value, dict) and value.get('entry_board_s') == 8.
                and not delayed):
            delayed = True
            clock.now = 8.1
        return copied
    monkeypatch.setattr(module, 'deepcopy', slow_early_result)
    out = search.advance(0., budget_s=3.)
    assert out['status'] == 'entry_found'
    assert out['entry_board_s'] == 30.
    assert out['board_now_s'] == pytest.approx(8.1)
    assert out['candidate_not_passed'] is True
    assert out['entry_target_tcp_m'][0] == pytest.approx(.3)
    expired = [row for row in out['probe_history'] if row['entry_board_s'] == 8.]
    assert expired[0]['discard_reason'] == 'candidate_passed_during_result'


def test_expired_cached_refinement_keeps_future_anchor_after_delivery_delay():
    search, calls, _, _ = make_search(point=(0., 0., .815),
        feasible=lambda p: p[0] >= .08-1e-9)
    first = search.advance(0., budget_s=3.)
    assert first['entry_board_s'] == 8.
    calls_before_delay = len(calls)
    later = search.advance(8.1, budget_s=3.)
    assert later['status'] == 'entry_found' and later['entry_board_s'] == 30.
    assert len(calls) == calls_before_delay
    assert later['candidate_not_passed'] is True


def test_waiting_can_resume_refinement_and_replace_thirty_second_anchor():
    search, calls, _, _ = make_search(point=(0., 0., .815),
        feasible=lambda p: p[0] >= .08-1e-9)
    first = search.advance(0., budget_s=.03)
    assert first['entry_board_s'] == 30. and first['refinement_possible']
    assert first['next_refinement_board_s'] < first['entry_board_s']
    count = len(calls)
    cached = search.advance(first['board_now_s'], budget_s=3.)
    assert cached['entry_board_s'] == 30. and len(calls) == count
    earlier = search.advance(cached['board_now_s'], budget_s=3., refine=True)
    assert earlier['entry_board_s'] == 8. and earlier['candidate_not_passed']
    assert earlier['refinement_requested'] is True
    assert earlier['refinement_possible'] is False
    assert earlier['execution_allowed'] is False and earlier['requires_intercept_replan']


def test_completed_earlier_grid_stops_refinement_without_rechecking_anchor():
    search, calls, _, _ = make_search(point=(0., 0., .815),
        feasible=lambda p: p[0] >= .3-1e-9)
    result = search.advance(0., budget_s=3.)
    assert result['entry_board_s'] == 30.
    assert result['refinement_possible'] is False
    assert result['refinement_reason'] == 'no_earlier_unchecked_future_sample'
    count = len(calls)
    later = search.advance(result['board_now_s'], budget_s=3., refine=True)
    assert later['entry_board_s'] == 30. and len(calls) == count


def test_refinement_cannot_offer_work_that_would_outlive_the_checked_entry():
    search, _, clock, _ = make_search(point=(0., 0., .815),
        feasible=lambda p: p[0] >= .08-1e-9)
    first = search.advance(0., budget_s=.03)
    assert first['entry_board_s'] == 30.
    clock.now = 29.99
    near = search.advance(29.99, budget_s=3.)
    assert near['entry_board_s'] == 30.
    assert near['refinement_possible'] is False
    assert near['next_refinement_board_s'] is None
