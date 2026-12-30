"""Opt-in bounded redundant-waist search; no devices or heavy CAD model."""
from copy import deepcopy
import time

import numpy as np
import pytest

import g1_move.conveyor_grasp_planner as module
from g1_move.conveyor_grasp_planner import GraspStagePlanner, SearchBudgetExceeded
from test_conveyor_near_side_search import search_fixture

PAIR = ['right_rh56h1_collision_link', 'LZ_mt_Link']
DEFAULT = object()


def fixture(*, enabled=True, pair=None, coordinated=True, blocked_start=False,
            closed_block=False, succeed_original=False):
    old, model, positions, candidates, _ = search_fixture(coordinated=coordinated)
    planner = GraspStagePlanner(model, **({} if enabled is DEFAULT else
                                        dict(waist_branch_fallback=enabled)))
    original_ik = old._ik
    calls = []
    def ik(seed, point, rotation):
        constraint = getattr(planner, '_waist_branch_constraint', None)
        calls.append((float(point[0]), constraint))
        q = original_ik(seed, point, rotation)
        if coordinated:
            q[-1] = -.2 if constraint is None else constraint
        return q
    planner._ik = ik
    planner._cartesian = old._cartesian
    planner._raised_connection = old._raised_connection
    def cad():
        q = model.data.qpos
        is_target = q[2] > .7
        blocked = blocked_start or (is_target and (not coordinated or q[-1] < 0.)
                  and not succeed_original) or (closed_block and model._closure_fraction > 0.)
        links = list(PAIR if pair is None else pair)
        return dict(passed=not blocked, minimum_distance_m=.001 if blocked else .02,
                    minimum_pair=links, margin_m=.002,
                    failures=[dict(links=links, distance_m=.001)] if blocked else []), [], []
    model._cad = cad
    return planner, model, positions, candidates, calls


@pytest.mark.parametrize('value', [0, 1, None, 'true', np.bool_(True)])
def test_opt_in_requires_actual_boolean(value):
    _, model, *_ = search_fixture()
    with pytest.raises(ValueError, match='waist'):
        GraspStagePlanner(model, waist_branch_fallback=value)


def test_default_and_explicit_false_keep_original_failure_search_identical(monkeypatch):
    monkeypatch.setattr(module.time, 'monotonic', lambda: 10.)
    off, _, positions, candidates, _ = fixture(enabled=False)
    default, _, _, _, _ = fixture(enabled=DEFAULT)
    assert off.plan(positions, positions, candidates) == default.plan(positions, positions, candidates)
    assert len(off.plan(positions, positions, candidates)['attempts']) == 26


@pytest.mark.parametrize('pair', [PAIR, list(reversed(PAIR)),
    ['right_rh56h1_collision_link', 'LZ_it_Link']])
def test_original_search_then_bounded_waist_branch_gets_full_validation(pair):
    planner, model, positions, candidates, calls = fixture(pair=pair)
    original = model.data.qpos.copy()
    validated = []
    def validate(plan, *, budget_s):
        validated.append(deepcopy(plan))
        assert plan['approach_joint_path'][0] == list(positions.values())
        assert plan['descent_joint_path'] and plan['lift_joint_path']
        assert 0. < budget_s <= 12.
        return dict(status='checked')
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'planned' and out['plan_validation']['status'] == 'checked'
    assert [(a['seed_index'], a['candidate_id']) for a in out['attempts'][:26]] == [
        (s, c) for s in range(13) for c in (0, 1)]
    assert len(calls) == 27 and len(validated) == 1
    assert out['attempts'][-1]['waist_constraint_rad'] == .15
    assert out['attempts'][-1]['waist_constraint_joint'] == 'torso_Joint'
    assert out['grasp_joint_positions'][-1] == .15
    assert out['grasp_waist_constraint_rad'] == .15
    assert validated[0]['grasp_waist_constraint_rad'] == .15
    assert out['cad_margin_m'] == .002 and out['budget_s'] == 12.
    assert planner._waist_branch_constraint is None
    np.testing.assert_array_equal(model.data.qpos, original)
    assert model._closure_fraction == .3


@pytest.mark.parametrize('pair', [
    ['left_wrist_roll_link', 'torso_link'], ['right_rh56h1_collision_link', 'table'],
    ['left_rh56h1_collision_link', 'LZ_mt_Link']])
def test_other_collision_pairs_cannot_trigger_fallback(pair):
    planner, _, positions, candidates, calls = fixture(pair=pair)
    out = planner.plan(positions, positions, candidates)
    assert out['status'] == 'search_exhausted' and len(calls) == 26
    assert all('waist_constraint_rad' not in a for a in out['attempts'])


def test_original_success_and_fixed_arm_never_enter_fallback():
    planner, _, positions, candidates, calls = fixture(succeed_original=True)
    out = planner.plan(positions, positions, candidates)
    assert out['status'] == 'planned' and len(calls) == 1
    assert 'waist_constraint_rad' not in out['attempts'][0]
    planner, _, positions, candidates, calls = fixture(coordinated=False)
    assert planner.plan(positions, positions, candidates)['status'] == 'search_exhausted'
    assert len(calls) == 18


def test_fallback_is_once_per_failed_candidate_and_round_robin_by_waist():
    planner, _, positions, candidates, calls = fixture()
    out = planner.plan(positions, positions, candidates,
        plan_validator=lambda *args, **kwargs: dict(status='search_failed', reason='not_safe'))
    assert out['status'] == 'search_exhausted'
    extra = [(a['candidate_id'], a['waist_constraint_rad']) for a in out['attempts']
             if 'waist_constraint_rad' in a]
    assert extra == [(0, .15), (1, .15), (0, 0.), (1, 0.), (0, .30), (1, .30)]
    assert len(calls) == 32
    assert planner._waist_branch_constraint is None


def test_blocked_start_never_reaches_original_or_fallback_ik():
    planner, _, positions, candidates, calls = fixture(blocked_start=True)
    out = planner.plan(positions, positions, candidates)
    assert out['status'] == 'blocked_start' and not calls
    assert planner._waist_branch_constraint is None


@pytest.mark.parametrize('argument', ['entry_plan', 'preferred_plan'])
def test_checked_waist_strategy_is_retained_by_only_the_preferred_attempt(argument):
    planner, model, positions, candidates, calls = fixture()
    hint = dict(status='planned', candidate_id=1, joint_names=list(model.joint_names),
        grasp_joint_positions=[.3, 0., .8, 0., 0., 0., 0., .15],
        grasp_waist_constraint_rad=.15, plan_validation=dict(status='checked'))
    attempts = []
    def validate(plan, **kwargs):
        attempts.append(deepcopy(plan))
        return dict(status='search_failed', reason='unrelated')
    out = planner.plan(positions, positions, candidates, plan_validator=validate, **{argument: hint})
    assert out['attempts'][0]['waist_constraint_rad'] == .15
    assert attempts[0]['grasp_waist_constraint_rad'] == .15
    assert calls[0] == (float(candidates[1]['position_m'][0]), .15)
    assert all(constraint is None for _, constraint in calls[1:27])
    assert planner._waist_branch_constraint is None


@pytest.mark.parametrize('bad', [True, float('nan'), .30, 3., '0.15'])
def test_inconsistent_preferred_constraint_is_rejected_before_model_changes(bad):
    planner, model, positions, candidates, calls = fixture()
    hint = dict(status='planned', candidate_id=1, joint_names=list(model.joint_names),
        grasp_joint_positions=[.3, 0., .8, 0., 0., 0., 0., .15],
        grasp_waist_constraint_rad=bad)
    before = model.data.qpos.copy()
    with pytest.raises(ValueError, match='waist constraint'):
        planner.plan(positions, positions, candidates, entry_plan=hint,
                     plan_validator=lambda *a, **kw: dict(status='checked'))
    assert not calls
    np.testing.assert_array_equal(model.data.qpos, before)


def test_closed_hand_collision_is_not_bypassed_by_new_branch():
    planner, _, positions, candidates, _ = fixture(closed_block=True)
    out = planner.plan(positions, positions, candidates,
        plan_validator=lambda *a, **kw: pytest.fail('closed collision reached validator'))
    assert out['status'] == 'search_exhausted'
    assert all(a['reason'] == 'hand_closure_cad' for a in out['attempts'][26:])


def test_fallback_uses_remaining_budget_and_restores_state_on_timeout(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    planner, model, positions, candidates, _ = fixture()
    old_ik = planner._ik
    def ik(*args):
        if planner._waist_branch_constraint is None: clock[0] += .1
        return old_ik(*args)
    planner._ik = ik
    def validate(plan, *, budget_s):
        assert budget_s == pytest.approx(9.4)
        clock[0] = 12.01
        return dict(status='checked')
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'search_budget' and out['budget_s'] == 12.
    assert planner._waist_branch_constraint is None and model._closure_fraction == .3


def test_fallback_restores_constraint_on_validator_exception():
    planner, model, positions, candidates, _ = fixture()
    def validate(*args, **kwargs):
        raise RuntimeError('validation failed')
    with pytest.raises(RuntimeError, match='validation failed'):
        planner.plan(positions, positions, candidates, plan_validator=validate)
    assert planner._waist_branch_constraint is None and model._closure_fraction == .3


def test_real_ik_constrains_only_selected_waist_and_continuations_keep_seed_waist():
    _, model, *_ = search_fixture()
    planner = GraspStagePlanner(model, waist_branch_fallback=True)
    planner.deadline = time.monotonic()+5.
    # Linear translation with redundant shoulder-X + waist: enough to expose
    # free DLS sharing, target locking, and the initial local raise's seed waist.
    def pose(q):
        p = np.eye(4); p[:3, 3] = [q[0]+q[7], q[1], q[2]]
        return p
    def jac(q):
        j = np.zeros((6, 8)); j[:3, :3] = np.eye(3); j[0, 7] = 1.
        return pose(q), j
    planner._pose = jac; planner._pose_only = pose
    seed = np.zeros(8); seed[-1] = .8
    planner._waist_branch_constraint = .15
    q = planner._ik(seed, np.array([.6, .2, .5]), np.eye(3))
    assert q is not None and q[-1] == .15 and q[0] == pytest.approx(.45, abs=.0015)
    q = planner._ik(seed, np.array([.8, 0., .08]), np.eye(3), iterations=30)
    assert q is not None and q[-1] == .8
    planner._waist_branch_constraint = None
    q = planner._ik(seed, np.array([.6, .2, .5]), np.eye(3))
    assert q is not None and abs(q[-1]-.8) > .05


def test_constrained_branch_is_rechecked_even_near_a_failed_unconstrained_solution():
    planner, model, positions, candidates, _ = fixture()
    old_ik = planner._ik
    def ik(*args):
        q = old_ik(*args)
        if planner._waist_branch_constraint is None:
            q[-1] = .14
        return q
    planner._ik = ik
    def cad():
        blocked = model.data.qpos[2] > .7 and model.data.qpos[-1] < .145
        return dict(passed=not blocked, minimum_distance_m=.001 if blocked else .02,
                    minimum_pair=PAIR, failures=[dict(links=PAIR)] if blocked else []), [], []
    model._cad = cad
    out = planner.plan(positions, positions, candidates)
    assert out['status'] == 'planned'
    assert out['grasp_joint_positions'][-1] == .15
    assert out['attempts'][-1]['reason'] == 'complete_stages'


def test_later_original_success_is_not_preempted_by_earlier_candidate_fallback():
    planner, model, positions, candidates, calls = fixture()
    old_cad = model._cad
    def cad():
        if model.data.qpos[0] > .26:
            return dict(passed=True, minimum_distance_m=.02), [], []
        return old_cad()
    model._cad = cad
    out = planner.plan(positions, positions, candidates)
    assert out['status'] == 'planned' and out['candidate_id'] == 1
    assert len(calls) == 2
    assert all('waist_constraint_rad' not in a for a in out['attempts'])


def test_only_candidates_with_explicit_column_failure_receive_fallback():
    planner, model, positions, candidates, _ = fixture()
    old_cad = model._cad
    def cad():
        report, first, second = old_cad()
        if model.data.qpos[0] > .26 and not report['passed']:
            report.update(minimum_pair=['left_wrist_roll_link', 'torso_link'],
                          failures=[dict(links=['left_wrist_roll_link', 'torso_link'])])
        return report, first, second
    model._cad = cad
    out = planner.plan(positions, positions, candidates,
        plan_validator=lambda *a, **kw: dict(status='search_failed', reason='unrelated'))
    assert out['status'] == 'search_exhausted'
    assert [(a['candidate_id'], a['waist_constraint_rad']) for a in out['attempts']
            if 'waist_constraint_rad' in a] == [(0, .15), (0, 0.), (0, .30)]
