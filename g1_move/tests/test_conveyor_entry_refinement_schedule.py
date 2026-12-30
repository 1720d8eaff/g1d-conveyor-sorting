"""A search slice must return its checked anchor before intercept planning is due."""
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_entry_window import EntryWindowSearch


_OMITTED = object()


def recorded_search(*, anticipate_intercept=_OMITTED):
    """Replay only the recorded 12:48:43 probe costs, without a robot/model."""
    clock = SimpleNamespace(now=0.)
    calls = []
    costs = [.8358339639999031, 3.268723377999777,
             3.1592378029999963, 2.942576930001451]
    statuses = ['search_budget', 'planned', 'planned', 'search_exhausted']
    origin = 13688.945163011

    class Planner:
        def __init__(self, model, **options):
            self.budget = options['budget_s']

        def plan(self, measured, command, candidates):
            index = len(calls)
            calls.append(dict(stamp=origin+candidates[0]['position_m'][0]/.01,
                              budget=self.budget))
            clock.now += costs[index]
            return dict(status=statuses[index], candidate_id=5,
                        target_position_m=candidates[0]['position_m'].tolist())

    model = SimpleNamespace(speed_profile='grasp_3_5x', speed_caps=np.ones(8),
                            lower=np.full(8, -2.), upper=np.full(8, 2.))
    options = {} if anticipate_intercept is _OMITTED else dict(anticipate_intercept=anticipate_intercept)
    search = EntryWindowSearch(model, {'measured': .1}, {'commanded': .2},
        [dict(id=5, position_m=[0., 0., .815], rotation=np.eye(3))],
        trajectory_origin_s=origin, velocity_m_s=[.01, 0., 0.],
        prioritize_midpoints=True, planner_factory=Planner,
        timing_estimator=lambda *args, **kwargs: dict(status='estimated', estimated_handoff_s=8.17),
        clock=lambda: clock.now, **options)
    first = search.advance(13690.110851108999, budget_s=12.)
    assert first['status'] == 'pending_budget'
    return search, calls, clock


def test_recorded_initial_slice_returns_after_useful_midpoint_without_extra_failed_probe():
    original, original_calls, _ = recorded_search()
    old = original.advance(13691.071052371, budget_s=12.)
    search, calls, _ = recorded_search(anticipate_intercept=True)
    out = search.advance(13691.071052371, budget_s=12.)

    assert len(original_calls) == 4 and len(calls) == 3
    assert out['entry_board_s'] == old['entry_board_s'] == pytest.approx(13708.445163011)
    assert old['slice_elapsed_s']-out['slice_elapsed_s'] == pytest.approx(2.942576930001451)
    assert out['status'] == 'entry_found' and out['candidate_not_passed']
    assert out['board_now_s'] > out['intercept_planning_board_s']
    assert out['board_now_s'] < out['entry_board_s']
    assert out['refinement_possible'] is False
    assert out['refinement_reason'] == 'insufficient_time_before_intercept_planning'
    assert out['execution_allowed'] is False and out['requires_intercept_replan']
    # The new anchor's earlier deadline was only known after its solve.
    # Preserve it for immediate fresh planning instead of discarding it.
    assert out['discarded_expired_count'] == old['discarded_expired_count']


def test_disabled_option_preserves_recorded_default_results_and_probe_budgets():
    default, calls, _ = recorded_search()
    explicit, other_calls, _ = recorded_search(anticipate_intercept=False)
    assert default.advance(13691.071052371, budget_s=12.) == explicit.advance(
        13691.071052371, budget_s=12.)
    assert calls == other_calls


def cached_search(*, estimate=4., lead=1., anticipate_intercept=True):
    from test_conveyor_entry_window import make_search
    search, calls, clock, _ = make_search(point=(0., 0., .815),
        feasible=lambda p: p[0] >= .08-1e-9)
    # Obtain a real checked horizon anchor, then isolate the refinement slice.
    first = search.advance(0., budget_s=.03)
    assert first['entry_board_s'] == 30.
    search.anticipate_intercept = anticipate_intercept
    if estimate == 'missing':
        search._found.pop('estimated_handoff_s')
    else:
        search._found['estimated_handoff_s'] = estimate
    search._planning_lead_s = lead
    search._max_probe_cost_s = .1
    calls.clear()
    return search, calls, clock


@pytest.mark.parametrize('estimate', ['missing', None, 0., -1., float('nan'), float('inf'), True, '4'])
def test_unknown_handoff_keeps_original_refinement_deadline(estimate):
    search, calls, clock = cached_search(estimate=estimate)
    clock.now = 26.
    cached = search.advance(26., budget_s=.2)
    assert 'intercept_planning_board_s' not in cached
    out = search.advance(26., budget_s=.2, refine=True)
    assert calls, 'Missing timing evidence must not create an early cutoff'
    assert out['status'] == 'entry_found'


def test_refinement_probe_budget_stops_at_known_intercept_deadline_and_retains_anchor():
    search, calls, clock = cached_search()
    search._priority_index = 54  # Probe t=27; its entry cutoff alone would allow 3 s.
    search._priority_kind = 'midpoint_refinement'
    clock.now = 24.
    budgets = []
    class ExpensiveProbe:
        def __init__(self, model, **options):
            self.budget = options['budget_s']
        def plan(self, *args):
            budgets.append(self.budget)
            clock.now += self.budget
            return dict(status='search_budget', reason='whole_stage_search_budget')
    search.planner_factory = ExpensiveProbe
    out = search.advance(24., budget_s=12., refine=True)
    assert budgets == pytest.approx([1.])  # 30 - handoff 4 - planning 1 - now 24
    assert out['status'] == 'entry_found' and out['entry_board_s'] == 30.
    assert out['board_now_s'] == pytest.approx(25.)
    assert out['refinement_possible'] is False
    assert out['pending_budget_count'] == 1
    assert out['candidate_not_passed'] and out['execution_allowed'] is False


def test_cached_anchor_already_due_is_returned_without_another_probe():
    search, calls, clock = cached_search()
    clock.now = 26.
    out = search.advance(26., budget_s=12., refine=True)
    assert not calls
    assert out['status'] == 'entry_found' and out['entry_board_s'] == 30.
    assert out['intercept_planning_board_s'] == 25.
    assert out['refinement_possible'] is False


@pytest.mark.parametrize('value', ['yes', 1, None, np.bool_(True)])
def test_intercept_refinement_option_requires_boolean(value):
    with pytest.raises(ValueError, match='boolean'):
        recorded_search(anticipate_intercept=value)
