"""Device-free coverage for optional interior anchor ordering and diagnostics."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_entry_window import EntryWindowSearch


_OMITTED = object()


def make_search(outcome=None, *, enabled=_OMITTED, horizon=30., step=.5,
                anticipate=False, timing=None):
    clock = SimpleNamespace(now=0.)
    calls = []
    counts = {}
    model = SimpleNamespace(speed_profile='grasp_3_5x', speed_caps=np.ones(8),
                            lower=-np.ones(8), upper=np.ones(8))
    class Planner:
        def __init__(self, model, **options):
            self.options = options
        def plan(self, measured, command, candidates):
            stamp = round(candidates[0]['position_m'][0]/.01, 9)
            counts[stamp] = counts.get(stamp, 0)+1
            calls.append(dict(stamp=stamp, budget=self.options['budget_s'],
                start=clock.now, measured=deepcopy(measured), command=deepcopy(command),
                target=candidates[0]['position_m'].tolist()))
            report = deepcopy(outcome(stamp, counts[stamp], self.options['budget_s'])
                              if outcome else dict(status='search_exhausted'))
            clock.now += report.pop('_cost_s', .001)
            if report['status'] == 'planned':
                report.update(candidate_id=5, target_position_m=candidates[0]['position_m'].tolist())
            return report
    opts = {} if enabled is _OMITTED else dict(interior_anchor_search=enabled)
    search = EntryWindowSearch(model, {'measured': .1}, {'commanded': .2},
        [dict(id=5, position_m=[0., 0., .815], rotation=np.eye(3))],
        trajectory_origin_s=0., trajectory_center_m=[0., 0., .8], velocity_m_s=[.01, 0., 0.],
        horizon_s=horizon, time_step_s=step, prioritize_midpoints=True,
        anticipate_intercept=anticipate, planner_factory=Planner,
        timing_estimator=timing or (lambda *a, **kw: dict(status='estimated', estimated_handoff_s=4.)),
        clock=lambda: clock.now, **opts)
    return search, calls, clock


def test_complete_failed_horizon_prioritizes_interior_with_useful_budget():
    def outcome(stamp, count, budget):
        return dict(status='planned' if stamp == 15.5 else 'search_exhausted')
    search, calls, _ = make_search(outcome, enabled=True)
    result = search.advance(0., budget_s=12.)
    assert [row['stamp'] for row in calls[:3]] == [.5, 30., 15.5]
    assert calls[2]['budget'] > 10.
    assert result['probe_history'][2]['scheduling'] == 'interior_anchor_probe'
    assert result['status'] == 'entry_found' and result['entry_board_s'] == 15.5
    assert result['execution_allowed'] is False and result['requires_intercept_replan']
    assert all(c['measured'] == {'measured': .1} and c['command'] == {'commanded': .2} for c in calls)


def test_disabled_option_preserves_default_output_and_probe_order():
    default, calls, _ = make_search()
    disabled, other, _ = make_search(enabled=False)
    assert default.advance(0., budget_s=12.) == disabled.advance(0., budget_s=12.)
    assert calls == other


@pytest.mark.parametrize('anticipate', [False, True])
def test_successful_horizon_keeps_all_existing_refinement_values_and_budgets(anticipate):
    def outcome(stamp, count, budget):
        return dict(status='planned' if stamp >= 24. else 'search_exhausted')
    original, calls, _ = make_search(outcome, anticipate=anticipate)
    enabled, other, _ = make_search(outcome, enabled=True, anticipate=anticipate)
    assert original.advance(0., budget_s=12.) == enabled.advance(0., budget_s=12.)
    assert calls == other


@pytest.mark.parametrize('status', ['search_budget', 'blocked_start', 'other_failure'])
def test_only_completed_horizon_search_exhaustion_activates_new_order(status):
    def outcome(stamp, count, budget):
        return dict(status=status if stamp == 30. else 'search_exhausted')
    search, calls, clock = make_search(outcome, enabled=True)
    result = search.advance(0., budget_s=.05)
    if status == 'search_budget':
        assert result['status'] == 'pending_budget'
        result = search.advance(clock.now, budget_s=.05)
        assert calls[2]['stamp'] == 30.
    if status == 'blocked_start':
        assert result['status'] == 'blocked_start'
        assert len(calls) == 2
    assert not any(row['scheduling'] == 'interior_anchor_probe' for row in result['probe_history'])


@pytest.mark.parametrize('island', [4.5, 23.5])
def test_failed_interior_points_do_not_prune_either_disjoint_half(island):
    search, _, _ = make_search(lambda stamp, count, budget:
        dict(status='planned' if stamp == island else 'search_exhausted'), enabled=True)
    result = search.advance(0., budget_s=12.)
    assert result['status'] == 'entry_found' and result['entry_board_s'] == island
    assert result['probe_history'][2]['entry_board_s'] == 15.5
    assert result['probe_history'][2]['status'] == 'search_exhausted'


def test_timed_out_interior_yields_priority_but_remains_undecided_and_grid_retries_it():
    def outcome(stamp, count, budget):
        status = ('search_budget' if count == 1 else 'planned') if stamp == 15.5 else 'search_exhausted'
        return dict(status=status)
    search, calls, clock = make_search(outcome, enabled=True)
    first = search.advance(0., budget_s=.05)
    assert first['status'] == 'pending_budget'
    assert first['probe_history'][-1]['entry_board_s'] == 15.5
    assert first['next_probe_board_s'] != 15.5
    assert 31 not in search._completed_indexes
    assert first['pending_budget_count'] == 1 and first['no_solution_count'] == 2
    later = search.advance(clock.now, budget_s=12.)
    assert later['status'] == 'entry_found' and later['entry_board_s'] == 15.5
    retried = [row for row in later['probe_history'] if row['entry_board_s'] == 15.5]
    assert len(retried) == 2 and retried[-1]['scheduling'] == 'time_grid'


def test_result_reports_active_interior_search_then_false_after_checked_anchor():
    def outcome(stamp, count, budget):
        status = ('search_budget' if count == 1 else 'planned') if stamp == 15.5 else 'search_exhausted'
        return dict(status=status)
    search, _, clock = make_search(outcome, enabled=True)
    first = search.advance(0., budget_s=.05)
    assert first['interior_anchor_search_active'] is True
    later = search.advance(clock.now, budget_s=12.)
    assert later['status'] == 'entry_found'
    assert later['interior_anchor_search_active'] is False


def test_two_second_probes_find_interior_island_without_repeated_short_deadline_interrupts():
    def outcome(stamp, count, budget):
        required = .85 if stamp == 30. else 2.
        status = 'planned' if 14. <= stamp <= 17. else 'search_exhausted'
        if budget < required-1e-9:
            return dict(status='search_budget', _cost_s=budget)
        return dict(status=status, _cost_s=required)
    results = []
    for enabled in (False, True):
        search, _, _ = make_search(outcome, enabled=enabled, anticipate=True)
        now = .95  # Worker starts about one second after the frozen reference.
        for _ in range(40):
            result = search.advance(now, budget_s=12.)
            now = result['board_now_s']
            if result['status'] not in ('searching', 'pending_budget'):
                break
        results.append(result)
    original, interior = results
    assert original['status'] == 'search_exhausted'
    assert original['pending_budget_count'] >= 4
    assert interior['status'] == 'entry_found'
    assert interior['pending_budget_count'] == 1
    assert interior['planning_elapsed_s'] < original['planning_elapsed_s']/2.
    first_checked = next(row for row in interior['probe_history'] if row['status'] == 'planned')
    assert first_checked['scheduling'] == 'interior_anchor_probe'
    assert first_checked['elapsed_s'] == pytest.approx(2.)
    assert first_checked['probe_started_board_s']+first_checked['elapsed_s'] < 5.
    assert interior['candidate_not_passed'] and not interior['execution_allowed']


def test_first_effective_anchor_permanently_ends_interior_priority_even_after_expiry():
    search, _, clock = make_search(lambda stamp, count, budget:
        dict(status='planned' if stamp == 15.5 else 'search_exhausted'), enabled=True)
    found = search.advance(0., budget_s=.003)
    assert found['status'] == 'entry_found'
    before = sum(row['scheduling'] == 'interior_anchor_probe' for row in found['probe_history'])
    later = search.advance(16., budget_s=.05)
    assert sum(row['scheduling'] == 'interior_anchor_probe' for row in later['probe_history']) == before


def test_plan_without_valid_handoff_is_not_a_checked_anchor_for_scheduling():
    def outcome(stamp, count, budget):
        return dict(status='planned' if stamp in (15.5, 23.) else 'search_exhausted')
    def timing(plan, **options):
        stamp = plan['target_position_m'][0]/.01
        return dict(status='unavailable') if np.isclose(stamp, 15.5) else dict(status='estimated', estimated_handoff_s=4.)
    search, _, _ = make_search(outcome, enabled=True, timing=timing)
    result = search.advance(0., budget_s=12.)
    assert result['status'] == 'entry_found' and result['entry_board_s'] == 23.
    assert result['approach_unestimated_count'] == 1
    assert sum(row['scheduling'] == 'interior_anchor_probe' for row in result['probe_history']) > 1


@pytest.mark.parametrize('horizon,step', [(2.3, .5), (1., .5), (1., 1.)])
def test_nonintegral_and_tiny_grids_terminate_without_duplicates_or_pruning(horizon, step):
    search, calls, _ = make_search(enabled=True, horizon=horizon, step=step)
    result = search.advance(0., budget_s=12.)
    stamps = [c['stamp'] for c in calls]
    assert len(stamps) == len(set(stamps))
    assert all(0. < stamp <= horizon for stamp in stamps)
    assert result['status'] == 'search_exhausted'
    assert result['reason'] == 'no_checked_entry_within_horizon_not_unreachable_proof'
    json.dumps(result, allow_nan=False)


def test_interior_priority_does_not_extend_slice_or_target_deadline():
    def outcome(stamp, count, budget):
        if stamp == 15.5:
            return dict(status='search_budget', _cost_s=budget)
        return dict(status='search_exhausted')
    search, calls, _ = make_search(outcome, enabled=True)
    result = search.advance(0., budget_s=.05)
    assert result['status'] == 'pending_budget'
    assert result['slice_elapsed_s'] == pytest.approx(.05)
    for call in calls:
        assert call['budget'] <= .05-call['start']+1e-9
        assert call['budget'] <= call['stamp']-call['start']+1e-9


@pytest.mark.parametrize('value', [None, 1, 'yes', np.bool_(True)])
def test_interior_option_requires_builtin_boolean(value):
    with pytest.raises(ValueError, match='boolean'):
        make_search(enabled=value)


def test_probe_diagnostics_keep_compact_last_geometry_failure_not_full_reports():
    attempts = [dict(candidate_id=5, seed_index=0, reason='ik_search_failed', elapsed_s=.1),
        dict(candidate_id=7, seed_index=1, reason='grasp_cad', elapsed_s=.3,
            failure=dict(kind='cad', joint_positions=[0.]*800,
                report=dict(minimum_pair=['right_hand', 'column'], minimum_distance_m=.0019,
                            margin_m=.002, details=['large']*1000)))]
    search, _, _ = make_search(lambda *args: dict(status='search_exhausted', attempts=attempts),
                               enabled=True, horizon=1., step=1.)
    result = search.advance(0., budget_s=.05)
    row = result['probe_history'][0]
    assert row['attempt_count'] == 2
    assert row['reason_counts'] == {'ik_search_failed': 1, 'grasp_cad': 1}
    assert row['slowest_attempt'] == dict(candidate_id=7, seed_index=1, reason='grasp_cad', elapsed_s=.3)
    assert row['last_failure']['minimum_pair'] == ['right_hand', 'column']
    assert row['last_failure']['minimum_distance_m'] == .0019
    assert 'joint_positions' not in json.dumps(row) and 'details' not in json.dumps(row)
    assert len(json.dumps(row, allow_nan=False)) < 1500
