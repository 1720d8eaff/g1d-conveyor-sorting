"""Bounded near-side branch scheduling; fake geometry, no devices or CAD runtime."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import g1_move.conveyor_grasp_planner as module
from g1_move.conveyor_grasp_planner import GraspStagePlanner
from g1_move.joints import LEFT_JOINTS


def search_fixture(*, coordinated=True, seed_count=None, reject_closed_wide=False):
    names = list(LEFT_JOINTS) + (['torso_Joint'] if coordinated else [])
    model = SimpleNamespace(joint_names=names,
        control_mode='coordinated' if coordinated else 'fixed',
        lower=np.full(len(names), -2.), upper=np.full(len(names), 2.),
        data=SimpleNamespace(qpos=np.full(len(names), .15)), _closure_fraction=.3,
        waist_reference={'Yaw_Joint': .01}, _held_waist_command={'Yaw_Joint': 0.},
        _resolve=lambda values: dict(values),
        sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda: None)))
    model._apply = lambda values: model.data.qpos.__setitem__(slice(None),
        [values[name] for name in names])
    model.set_hand_closure = lambda value: setattr(model, '_closure_fraction', value)
    def cad():
        blocked = (reject_closed_wide and coordinated
                   and abs(model.data.qpos[-1]) > .3 and model._closure_fraction == 1.)
        return dict(passed=not blocked, minimum_distance_m=.001 if blocked else .02), [], []
    model._cad = cad
    planner = GraspStagePlanner(model, budget_s=12., seed_count=seed_count)
    seeds = []
    def ik(seed, position, rotation):
        seeds.append(np.asarray(seed).copy())
        q = np.asarray(seed).copy()
        q[:3] = position
        if coordinated:
            # A numerical initial guess is not the returned robot waypoint.
            q[-1] *= .5
        return q
    planner._ik = ik
    def cartesian(q, start, end, rotation):
        target = q.copy()
        target[:3] = end
        return [q.copy(), target]
    planner._cartesian = cartesian
    planner._raised_connection = lambda command, overhead, point, rotation: dict(
        status='exact', path=[command.tolist(), overhead.tolist()])
    positions = dict.fromkeys(names, 0.)
    candidates = [dict(id=i, position_m=[.25 + .02*i, .11, .815], rotation=np.eye(3))
                  for i in range(2)]
    return planner, model, positions, candidates, seeds


def wrist_failure(*, wrapped=False, pair=('left_wrist_roll_link', 'torso_link'),
                  reason='future_lift_cad_or_joint_limit', kind='cad'):
    report = dict(status='search_failed', reason=reason, failure_kind=kind,
        failed_cad_report=dict(minimum_pair=list(pair), minimum_distance_m=.0017,
            margin_m=.002, failures=[dict(links=list(pair), distance_m=.0017)],
            hand_closure_fraction=1.))
    return dict(status='search_failed', reason=reason, moving_path=report) if wrapped else report


@pytest.mark.parametrize('wrapped', [False, True])
@pytest.mark.parametrize('pair', [
    ('left_wrist_roll_link', 'torso_link'),
    ('right_rh56h1_collision_link', 'LZ_mt_Link'),
    ('LZ_mt_Link', 'right_rh56h1_collision_link'),
])
def test_future_waist_branch_failure_reaches_alternate_candidate_before_narrow_search_spends_budget(
        monkeypatch, wrapped, pair):
    """Without prioritization the next narrow branch consumes the whole 12 s."""
    clock = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    planner, model, positions, candidates, _ = search_fixture()
    calls = []
    def validate(plan, *, budget_s):
        candidate, waist = plan['candidate_id'], plan['grasp_joint_positions'][-1]
        calls.append((candidate, waist, budget_s))
        assert model._closure_fraction == 0.
        assert model.waist_reference == {'Yaw_Joint': .01}
        assert model._held_waist_command == {'Yaw_Joint': 0.}
        model.data.qpos[:] = 9.
        model.set_hand_closure(.9)
        model.waist_reference = model._held_waist_command = {'Yaw_Joint': 9.}
        if candidate == 1 and waist > .3:
            clock[0] += 1.
            return dict(status='checked')
        clock[0] += .5 if not calls[:-1] else 12.
        return wrist_failure(wrapped=wrapped, pair=pair)
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'planned', out
    assert out['candidate_id'] == 1
    assert out['target_position_m'] == candidates[1]['position_m']
    assert out['grasp_joint_positions'][-1] == pytest.approx(.4)
    assert [call[:2] for call in calls] == [(0, 0.), (1, .4)]
    assert calls[-1][2] == pytest.approx(11.5)
    assert out['elapsed_s'] == 1.5 and out['budget_s'] == 12.
    assert out['cad_margin_m'] == .002
    assert out['plan_validation']['status'] == 'checked'
    np.testing.assert_array_equal(model.data.qpos, np.full(8, .15))
    assert model._closure_fraction == .3
    assert model.waist_reference == {'Yaw_Joint': .01}
    assert model._held_waist_command == {'Yaw_Joint': 0.}


@pytest.mark.parametrize('pair', [('left_wrist_roll_link', 'torso_link'),
                                  ('right_rh56h1_collision_link', 'LZ_mt_Link')])
def test_failed_wide_candidate_preserves_prompt_access_to_its_original_narrow_branch(monkeypatch, pair):
    """A historical near-side candidate passes narrowly after its wide branch fails."""
    clock = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    planner, _, positions, candidates, _ = search_fixture()
    calls = []
    def validate(plan, **kwargs):
        candidate, waist = plan['candidate_id'], plan['grasp_joint_positions'][-1]
        calls.append((candidate, waist))
        if candidate == 1 and waist == 0.:
            clock[0] += 1.
            return dict(status='checked')
        clock[0] += .5 if len(calls) <= 2 else 12.
        return wrist_failure(pair=pair)
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'planned', out
    assert calls == [(0, 0.), (1, .4), (1, 0.)]
    assert out['candidate_id'] == 1
    assert out['grasp_joint_positions'][-1] == 0.
    assert out['elapsed_s'] == 2.
    assert out['budget_s'] == 12. and out['cad_margin_m'] == .002


@pytest.mark.parametrize('seed_count', [1, 3, 11])
@pytest.mark.parametrize('pair', [('left_wrist_roll_link', 'torso_link'),
                                  ('right_rh56h1_collision_link', 'LZ_mt_Link')])
def test_explicit_seed_limit_does_not_gain_extra_branches(seed_count, pair):
    planner, _, positions, candidates, seeds = search_fixture(seed_count=seed_count)
    out = planner.plan(positions, positions, candidates,
        plan_validator=lambda plan, **kwargs: wrist_failure(pair=pair))
    assert out['status'] == 'search_exhausted'
    assert len(out['attempts']) == seed_count*len(candidates)
    assert max(abs(seed[-1]) for seed in seeds) <= .25


@pytest.mark.parametrize('pair', [('left_wrist_roll_link', 'torso_link'),
                                  ('right_rh56h1_collision_link', 'LZ_mt_Link')])
def test_fixed_mode_keeps_its_original_seed_search(pair):
    planner, model, positions, candidates, seeds = search_fixture(coordinated=False)
    out = planner.plan(positions, positions, candidates,
        plan_validator=lambda plan, **kwargs: wrist_failure(pair=pair))
    assert out['status'] == 'search_exhausted'
    assert len(out['attempts']) == 18
    assert all(len(seed) == 7 for seed in seeds)
    np.testing.assert_array_equal(model.data.qpos, np.full(7, .15))


@pytest.mark.parametrize('failure', [
    wrist_failure(pair=('right_rh56h1_collision_link', 'support_table')),
    wrist_failure(pair=('left_rh56h1_collision_link', 'LZ_mt_Link')),
    wrist_failure(pair=('right_rh56h1_collision_link', 'LZ_it_Link')),
    wrist_failure(pair=('right_rh56h1_collision_link', 'LZ_mt_Link'), kind='joint_limit'),
    wrist_failure(pair=('right_rh56h1_collision_link', 'LZ_mt_Link'), reason='current_grasp_cad'),
    wrist_failure(pair=('left_wrist_roll_link', 'support_table')),
    wrist_failure(reason='current_grasp_cad'),
    wrist_failure(kind='joint_limit'),
    dict(status='search_failed', reason='future_lift_cad_or_joint_limit'),
])
def test_unrelated_or_missing_failure_diagnostics_preserve_closest_candidate_order(failure):
    planner, _, positions, candidates, _ = search_fixture()
    def validate(plan, **kwargs):
        return deepcopy(failure) if plan['candidate_id'] == 0 else dict(status='checked')
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'planned' and out['candidate_id'] == 1
    assert out['grasp_joint_positions'][-1] == 0.
    assert [(a['candidate_id'], a['seed_index']) for a in out['attempts']] == [(0, 0), (1, 0)]


@pytest.mark.parametrize('direction', [1., -1.])
def test_both_wide_waist_directions_are_available_and_still_validate_future_path(direction):
    planner, _, positions, candidates, _ = search_fixture()
    def validate(plan, **kwargs):
        if direction*plan['grasp_joint_positions'][-1] > .3:
            return dict(status='checked')
        return wrist_failure(pair=('torso_link', 'left_wrist_pitch_link'))
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'planned'
    assert out['grasp_joint_positions'][-1] == pytest.approx(direction*.4)
    assert out['plan_validation']['status'] == 'checked'


def test_promoting_wide_branches_keeps_every_original_branch_and_candidate_as_fallback():
    planner, _, positions, candidates, seeds = search_fixture()
    out = planner.plan(positions, positions, candidates,
        plan_validator=lambda plan, **kwargs: wrist_failure())
    assert out['status'] == 'search_exhausted'
    pairs = [(a['seed_index'], a['candidate_id']) for a in out['attempts']]
    assert len(pairs) == len(set(pairs)) == 26
    assert set(pairs) == {(s, c) for s in range(13) for c in (0, 1)}
    assert any(seed[1] == .4 and seed[3] == -.4 for seed in seeds)
    assert any(seed[4] == -.7 and seed[6] == -.7 for seed in seeds)


@pytest.mark.parametrize('pair', [('left_wrist_roll_link', 'torso_link'),
                                  ('right_rh56h1_collision_link', 'LZ_mt_Link')])
def test_wide_branch_does_not_bypass_closed_hand_cad(pair):
    planner, _, positions, candidates, _ = search_fixture(reject_closed_wide=True)
    def validate(plan, **kwargs):
        assert abs(plan['grasp_joint_positions'][-1]) <= .3
        return wrist_failure(pair=pair)
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'search_exhausted'
    assert any(a['reason'] == 'hand_closure_cad' for a in out['attempts'])


def test_late_wide_branch_acceptance_still_expires_global_budget(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    planner, model, positions, candidates, _ = search_fixture()
    def validate(plan, **kwargs):
        if plan['grasp_joint_positions'][-1] > .3:
            clock[0] += 12.
            return dict(status='checked')
        clock[0] += .5
        return wrist_failure()
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'search_budget'
    assert out['attempts'][-1]['plan_validation']['status'] == 'checked'
    assert out['elapsed_s'] == 12.5
    assert model._closure_fraction == .3
