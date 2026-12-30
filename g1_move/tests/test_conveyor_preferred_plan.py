"""A checked plan is only an IK hint; every current path is checked afresh."""
from copy import deepcopy

import numpy as np
import pytest

import g1_move.conveyor_grasp_planner as module
from test_conveyor_near_side_search import search_fixture, wrist_failure


def checked_hint(model, candidate_id=1):
    return dict(status='planned', plan_validation=dict(status='checked', obsolete=True),
        joint_names=list(model.joint_names), candidate_id=candidate_id,
        grasp_joint_positions=[.3, -.2, .5, -.2, .4, -.1, .2] +
            ([.6] if len(model.joint_names) == 8 else []),
        approach_joint_path=[[9.]*len(model.joint_names)]*2,
        lift_joint_path=[[9.]*len(model.joint_names)]*2)


def test_preferred_plan_is_first_numerical_guess_but_gets_a_new_complete_plan():
    planner, model, positions, candidates, seeds = search_fixture()
    hint = checked_hint(model)
    saved_hint = deepcopy(hint)
    command = {name: .01 for name in model.joint_names}
    validated = []
    def validate(plan, *, budget_s):
        validated.append(deepcopy(plan))
        assert 0. < budget_s <= 12.
        assert 'plan_validation' not in plan
        assert plan['approach_joint_path'][0] == list(command.values())
        return dict(status='checked', current_validation=True)
    out = planner.plan(positions, command, candidates, preferred_plan=hint,
                       plan_validator=validate)
    assert out['status'] == 'planned' and out['candidate_id'] == 1
    np.testing.assert_array_equal(seeds[0], hint['grasp_joint_positions'])
    assert len(seeds) == len(validated) == 1
    assert out['target_position_m'] == candidates[1]['position_m']
    assert out['grasp_joint_positions'][-1] == .3
    assert out['plan_validation'] == dict(status='checked', current_validation=True)
    assert out['approach_joint_path'] != hint['approach_joint_path']
    assert out['lift_joint_path'] != hint['lift_joint_path']
    assert out['cad_queries'] > 0 and out['cad_margin_m'] == .002
    assert hint == saved_hint
    np.testing.assert_array_equal(model.data.qpos, np.full(8, .15))
    assert model._closure_fraction == .3


@pytest.mark.parametrize('seed_count', [None, 1, 3])
@pytest.mark.parametrize('seed_argument', ['preferred_plan', 'entry_plan'])
@pytest.mark.parametrize('candidate_id', [0, 1])
def test_preferred_failure_preserves_every_original_seed_candidate(seed_argument, seed_count,
                                                                   candidate_id):
    planner, model, positions, candidates, _ = search_fixture(seed_count=seed_count)
    count = planner.seed_count
    out = planner.plan(positions, positions, candidates,
        **{seed_argument: checked_hint(model, candidate_id=candidate_id)},
        plan_validator=lambda plan, **kwargs: dict(status='search_failed', reason='unrelated'))
    assert out['status'] == 'search_exhausted'
    pairs = [(row['seed_index'], row['candidate_id']) for row in out['attempts']]
    original = [(s, c) for s in range(count) for c in (0, 1)]
    if seed_argument == 'preferred_plan':
        original.remove((0, candidate_id))
        original.insert(len(candidates)-1, (0, candidate_id))
    assert pairs == [(count, candidate_id)] + original
    assert len(pairs) == len(set(pairs))
    assert out['budget_s'] == 12.


def test_failed_preferred_candidate_tries_other_current_seed_within_budget(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    planner, model, positions, candidates, _ = search_fixture(seed_count=1)
    hint = checked_hint(model, candidate_id=0)
    old = deepcopy(hint)
    validated = []
    def validate(plan, *, budget_s):
        validated.append(plan['candidate_id'])
        assert 0. < budget_s <= 12.
        assert 'plan_validation' not in plan
        assert plan['start_positions'] == positions
        # A second full probe of the old candidate would exhaust this budget;
        # another candidate can still pass a fresh full-path check in time.
        failed = plan['candidate_id'] == 0
        clock[0] += (5.3 if len(validated) == 1 else 7.) if failed else 2.
        return dict(status='search_failed' if failed else 'checked',
                    reason='future_descent_cad_or_joint_limit' if failed else 'checked')
    out = planner.plan(positions, positions, candidates, preferred_plan=hint,
                       plan_validator=validate)
    assert out['status'] == 'planned' and out['candidate_id'] == 1
    assert validated == [0, 1]
    assert [(row['seed_index'], row['candidate_id']) for row in out['attempts']] == [
        (1, 0), (0, 1)]
    assert out['plan_validation']['status'] == 'checked'
    assert out['elapsed_s'] == pytest.approx(7.3) and out['budget_s'] == 12.
    assert hint == old


@pytest.mark.parametrize('pair', [('left_wrist_roll_link', 'torso_link'),
    ('right_rh56h1_collision_link', 'LZ_mt_Link')])
@pytest.mark.parametrize('seed_argument', ['preferred_plan', 'entry_plan'])
def test_preferred_future_failure_immediately_promotes_wide_then_original_narrow(seed_argument, pair):
    planner, model, positions, candidates, _ = search_fixture()
    calls = []
    def validate(plan, **kwargs):
        item = (plan['candidate_id'], plan['grasp_joint_positions'][-1])
        calls.append(item)
        if item == (0, 0.):
            return dict(status='checked')
        return wrist_failure(pair=pair)
    out = planner.plan(positions, positions, candidates, **{seed_argument: checked_hint(model)},
                       plan_validator=validate)
    assert out['status'] == 'planned'
    assert calls == [(1, .3), (0, .4), (0, 0.)]
    assert [(row['seed_index'], row['candidate_id']) for row in out['attempts']] == [
        (13, 1), (11, 0), (0, 0)]


@pytest.mark.parametrize('seed_argument', ['preferred_plan', 'entry_plan'])
def test_preferred_plan_never_bypasses_current_start_or_command_seam(seed_argument):
    planner, model, positions, candidates, seeds = search_fixture()
    hint = checked_hint(model)
    original_cad = model._cad
    model._cad = lambda: (dict(passed=False, minimum_distance_m=.001), [], [])
    out = planner.plan(positions, positions, candidates, **{seed_argument: hint},
        plan_validator=lambda *args, **kwargs: pytest.fail('blocked start reached suffix'))
    assert out['status'] == 'blocked_start' and not seeds
    model._cad = original_cad
    command = dict(positions)
    command[model.joint_names[0]] = 3.
    out = planner.plan(positions, command, candidates, **{seed_argument: hint},
        plan_validator=lambda *args, **kwargs: pytest.fail('blocked seam reached suffix'))
    assert out['status'] == 'blocked_start' and not seeds
    np.testing.assert_array_equal(model.data.qpos, np.full(8, .15))
    assert model._closure_fraction == .3


@pytest.mark.parametrize('seed_argument', ['preferred_plan', 'entry_plan'])
def test_preferred_plan_never_bypasses_closed_hand_cad(seed_argument):
    planner, model, positions, candidates, _ = search_fixture(reject_closed_wide=True)
    hint = checked_hint(model)
    hint['grasp_joint_positions'][-1] = .8
    calls = []
    def validate(plan, **kwargs):
        calls.append(plan['grasp_joint_positions'][-1])
        return dict(status='checked')
    out = planner.plan(positions, positions, candidates, **{seed_argument: hint},
                       plan_validator=validate)
    assert out['status'] == 'planned'
    assert out['attempts'][0]['reason'] == 'hand_closure_cad'
    assert calls == [0.]


@pytest.mark.parametrize('seed_argument', ['preferred_plan', 'entry_plan'])
def test_preferred_suffix_failure_restores_model_before_original_fallback(seed_argument):
    planner, model, positions, candidates, _ = search_fixture(seed_count=1)
    calls = []
    def validate(plan, **kwargs):
        calls.append(plan['candidate_id'])
        assert model._closure_fraction == 0.
        assert model.waist_reference == {'Yaw_Joint': .01}
        assert model._held_waist_command == {'Yaw_Joint': 0.}
        model.data.qpos[:] = 9.
        model.set_hand_closure(.9)
        model.waist_reference = model._held_waist_command = {'Yaw_Joint': 9.}
        return dict(status='search_failed' if len(calls) == 1 else 'checked')
    out = planner.plan(positions, positions, candidates, **{seed_argument: checked_hint(model)},
                       plan_validator=validate)
    assert out['status'] == 'planned' and calls == [1, 0]
    np.testing.assert_array_equal(model.data.qpos, np.full(8, .15))
    assert model._closure_fraction == .3
    assert model.waist_reference == {'Yaw_Joint': .01}
    assert model._held_waist_command == {'Yaw_Joint': 0.}


@pytest.mark.parametrize('seed_argument', ['preferred_plan', 'entry_plan'])
def test_preferred_validation_cannot_extend_existing_global_budget(seed_argument, monkeypatch):
    clock = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    planner, model, positions, candidates, _ = search_fixture()
    def validate(plan, *, budget_s):
        assert budget_s == 12.
        clock[0] += 12.1
        return dict(status='checked')
    out = planner.plan(positions, positions, candidates, **{seed_argument: checked_hint(model)},
                       plan_validator=validate)
    assert out['status'] == 'search_budget' and out['budget_s'] == 12.
    assert out['attempts'][0]['plan_validation']['status'] == 'checked'


@pytest.mark.parametrize('fault', ['not_dict', 'not_planned', 'unchecked', 'bad_validation',
    'wrong_names', 'missing_id', 'unknown_id', 'missing_q', 'short_q', 'nested_q',
    'nan', 'inf', 'bool', 'string', 'oversized_integer', 'lower_limit', 'upper_limit'])
def test_invalid_preferred_plan_is_rejected_before_ik_or_model_mutation(fault):
    planner, model, positions, candidates, seeds = search_fixture()
    hint = checked_hint(model)
    if fault == 'not_dict': hint = []
    elif fault == 'not_planned': hint['status'] = 'search_failed'
    elif fault == 'unchecked': hint['plan_validation']['status'] = 'search_failed'
    elif fault == 'bad_validation': hint['plan_validation'] = []
    elif fault == 'wrong_names': hint['joint_names'] = list(reversed(model.joint_names))
    elif fault == 'missing_id': hint.pop('candidate_id')
    elif fault == 'unknown_id': hint['candidate_id'] = 100
    elif fault == 'missing_q': hint.pop('grasp_joint_positions')
    elif fault == 'short_q': hint['grasp_joint_positions'].pop()
    elif fault == 'nested_q': hint['grasp_joint_positions'] = [hint['grasp_joint_positions']]
    else:
        hint['grasp_joint_positions'][0] = dict(nan=float('nan'), inf=float('inf'),
            bool=True, string='.1', oversized_integer=10**400,
            lower_limit=-2.01, upper_limit=2.01)[fault]
    before = model.data.qpos.copy()
    with pytest.raises(ValueError):
        planner.plan(positions, positions, candidates, preferred_plan=hint,
                     plan_validator=lambda *args, **kwargs: pytest.fail('invalid hint used'))
    assert not seeds
    np.testing.assert_array_equal(model.data.qpos, before)
    assert model._closure_fraction == .3


@pytest.mark.parametrize('coordinated', [False, True])
def test_omitted_preferred_plan_and_none_preserve_all_default_output(monkeypatch, coordinated):
    monkeypatch.setattr(module.time, 'monotonic', lambda: 100.)
    first, _, positions, candidates, _ = search_fixture(coordinated=coordinated)
    second, _, _, _, _ = search_fixture(coordinated=coordinated)
    validate = lambda plan, **kwargs: dict(status='search_failed', reason='unrelated')
    old = first.plan(positions, positions, candidates, plan_validator=validate)
    explicit_none = second.plan(positions, positions, candidates,
                               plan_validator=validate, preferred_plan=None, entry_plan=None)
    assert explicit_none == old


def test_entry_plan_uses_only_numerical_hint_and_requires_new_full_validation():
    planner, model, positions, candidates, seeds = search_fixture()
    entry = checked_hint(model)
    entry.pop('plan_validation')
    original = deepcopy(entry)
    validated = []
    command = {name: .01 for name in model.joint_names}
    def validate(plan, *, budget_s):
        validated.append(deepcopy(plan))
        assert 0. < budget_s <= 12.
        assert 'plan_validation' not in plan
        assert plan['approach_joint_path'][0] == list(command.values())
        return dict(status='checked', current_future=True)
    out = planner.plan(positions, command, candidates, entry_plan=entry,
                       plan_validator=validate)
    assert out['status'] == 'planned' and out['candidate_id'] == 1
    np.testing.assert_array_equal(seeds[0], entry['grasp_joint_positions'])
    assert len(validated) == 1
    assert out['plan_validation'] == dict(status='checked', current_future=True)
    assert out['approach_joint_path'] != entry['approach_joint_path']
    assert out['lift_joint_path'] != entry['lift_joint_path']
    assert out['cad_margin_m'] == .002 and out['cad_queries'] > 0
    assert entry == original
    np.testing.assert_array_equal(model.data.qpos, np.full(8, .15))
    assert model._closure_fraction == .3


@pytest.mark.parametrize('validator', [None, False, {}])
def test_entry_plan_without_callable_full_validator_is_rejected(validator):
    planner, model, positions, candidates, seeds = search_fixture()
    entry = checked_hint(model)
    entry.pop('plan_validation')
    with pytest.raises(ValueError):
        planner.plan(positions, positions, candidates, entry_plan=entry,
                     plan_validator=validator)
    assert not seeds
    np.testing.assert_array_equal(model.data.qpos, np.full(8, .15))
    assert model._closure_fraction == .3


def test_entry_and_preferred_plan_cannot_be_combined():
    planner, model, positions, candidates, seeds = search_fixture()
    hint = checked_hint(model)
    with pytest.raises(ValueError):
        planner.plan(positions, positions, candidates, entry_plan=hint,
                     preferred_plan=hint, plan_validator=lambda *a, **k: dict(status='checked'))
    assert not seeds


def test_grasp_cad_failure_reports_current_pair_without_relaxing_two_mm_margin():
    planner, model, positions, candidates, _ = search_fixture(seed_count=1)
    distances = [.0019928, .0014746]
    pairs = [['right_rh56h1_collision_link', 'LZ_mt_Link'],
             ['right_rh56h1_collision_link', 'LZ_it_Link']]
    def cad():
        index = 0 if model.data.qpos[0] < .26 else 1
        distance = distances[index] if model.data.qpos[2] == .815 else .02
        return dict(passed=distance >= .002, minimum_distance_m=distance,
                    minimum_pair=pairs[index], margin_m=.002,
                    failures=[dict(links=pairs[index], distance_m=distance)] if distance < .002 else []), [], []
    model._cad = cad
    out = planner.plan(positions, positions, candidates)
    assert out['status'] == 'search_exhausted'
    assert [a['reason'] for a in out['attempts']] == ['grasp_cad', 'grasp_cad']
    assert out['cad_margin_m'] == .002
    for index, attempt in enumerate(out['attempts']):
        assert attempt['failure']['kind'] == 'cad'
        assert attempt['failure']['report']['minimum_pair'] == pairs[index]
        assert attempt['failure']['report']['minimum_distance_m'] == distances[index]
    planner.last_failure['report']['minimum_pair'][0] = 'later_mutation'
    assert out['attempts'][1]['failure']['report']['minimum_pair'] == pairs[1]


def test_grasp_cad_without_current_diagnostic_does_not_reuse_previous_branch_failure():
    planner, model, positions, candidates, _ = search_fixture(seed_count=1)
    original = planner._valid
    previous = dict(kind='cad', report=dict(minimum_pair=['old_link', 'old_table']))
    def valid(q):
        if q[2] == .815:
            if q[0] < .26:
                planner.last_failure = deepcopy(previous)
            return False
        return original(q)
    planner._valid = valid
    out = planner.plan(positions, positions, candidates)
    assert [a['reason'] for a in out['attempts']] == ['grasp_cad', 'grasp_cad']
    assert out['attempts'][0]['failure'] == previous
    assert out['attempts'][1].get('failure') is None


@pytest.mark.parametrize('field,value', [
    ('status', 'search_failed'), ('joint_names', ['wrong_joint']), ('candidate_id', 100),
    ('grasp_joint_positions', None), ('grasp_joint_positions', [0.]),
    ('grasp_joint_positions', [[0.]*8]),
    ('grasp_joint_positions', [float('nan')]+[0.]*7),
    ('grasp_joint_positions', [float('inf')]+[0.]*7),
    ('grasp_joint_positions', [True]+[0.]*7),
    ('grasp_joint_positions', ['.1']+[0.]*7),
    ('grasp_joint_positions', [10**400]+[0.]*7),
    ('grasp_joint_positions', [-2.01]+[0.]*7),
    ('grasp_joint_positions', [2.01]+[0.]*7),
])
def test_invalid_entry_seed_is_rejected_before_model_state_changes(field, value):
    planner, model, positions, candidates, seeds = search_fixture()
    entry = checked_hint(model)
    entry.pop('plan_validation')
    entry[field] = value
    with pytest.raises(ValueError):
        planner.plan(positions, positions, candidates, entry_plan=entry,
                     plan_validator=lambda *a, **k: pytest.fail('invalid entry used'))
    assert not seeds
    np.testing.assert_array_equal(model.data.qpos, np.full(8, .15))
    assert model._closure_fraction == .3
