"""Per-branch diagnostics use a fake clock and model, without a CAD runtime."""
import numpy as np
import pytest

import g1_move.conveyor_grasp_planner as module
from test_conveyor_near_side_search import search_fixture


@pytest.fixture
def clock(monkeypatch):
    value = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: value[0])
    return value


@pytest.mark.parametrize('last_status', ['checked', 'search_failed'])
def test_attempt_durations_are_individual_and_include_full_validation(clock, last_status):
    planner, model, positions, candidates, _ = search_fixture(seed_count=1)
    original_ik = planner._ik
    def ik(*args):
        clock[0] += .125
        return original_ik(*args)
    planner._ik = ik
    def validate(plan, **kwargs):
        clock[0] += .25 if plan['candidate_id'] == 0 else .5
        return dict(status='search_failed' if plan['candidate_id'] == 0 else last_status)
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == ('planned' if last_status == 'checked' else 'search_exhausted')
    assert [(a['candidate_id'], a['seed_index']) for a in out['attempts']] == [(0, 0), (1, 0)]
    assert [a['elapsed_s'] for a in out['attempts']] == [.375, .625]
    assert out['elapsed_s'] == 1.
    assert out['budget_s'] == 12. and out['cad_margin_m'] == .002
    np.testing.assert_array_equal(model.data.qpos, np.full(8, .15))
    assert model._closure_fraction == .3


@pytest.mark.parametrize('stage', ['ik', 'grasp_cad', 'descent', 'connector'])
def test_early_rejected_attempt_has_its_own_duration(clock, stage):
    planner, _, positions, candidates, _ = search_fixture(seed_count=1)
    original_ik, original_valid = planner._ik, planner._valid
    original_cartesian, original_connection = planner._cartesian, planner._raised_connection
    def ik(*args):
        clock[0] += .125
        return None if stage == 'ik' else original_ik(*args)
    planner._ik = ik
    def valid(q):
        if stage == 'grasp_cad' and q[0] > .2:
            clock[0] += .25
            return False
        return original_valid(q)
    planner._valid = valid
    def cartesian(*args):
        if stage == 'descent':
            clock[0] += .25
            return None
        return original_cartesian(*args)
    planner._cartesian = cartesian
    def connection(*args):
        if stage == 'connector':
            clock[0] += .25
            return dict(status='failed')
        return original_connection(*args)
    planner._raised_connection = connection
    out = planner.plan(positions, positions, candidates[:1])
    assert out['status'] == 'search_exhausted' and len(out['attempts']) == 1
    row = out['attempts'][0]
    assert row['reason'] == dict(ik='ik_search_failed', grasp_cad='grasp_cad',
        descent='descent_path', connector='connector_failed')[stage]
    assert row['elapsed_s'] == (.125 if stage == 'ik' else .375)


@pytest.mark.parametrize('stage', ['ik', 'validation'])
def test_budget_interrupt_finalizes_the_active_attempt_once(clock, stage):
    planner, model, positions, candidates, _ = search_fixture(seed_count=1)
    original_ik = planner._ik
    def expire():
        clock[0] = 12.125
        planner._check_budget()
    def ik(*args):
        if stage == 'ik':
            expire()
        return original_ik(*args)
    planner._ik = ik
    def validate(*args, **kwargs):
        expire()
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'search_budget' and len(out['attempts']) == 1
    assert out['attempts'][0]['reason'] == 'search_budget'
    assert out['attempts'][0]['elapsed_s'] == out['elapsed_s'] == 12.125
    np.testing.assert_array_equal(model.data.qpos, np.full(8, .15))
    assert model._closure_fraction == .3


def test_budget_between_branches_does_not_invent_an_attempt(clock):
    planner, _, positions, candidates, _ = search_fixture(seed_count=1)
    def ik(*args):
        clock[0] = 12.125
        return None
    planner._ik = ik
    out = planner.plan(positions, positions, candidates)
    assert out['status'] == 'search_budget' and len(out['attempts']) == 1
    assert out['attempts'][0]['reason'] == 'ik_search_failed'
    assert out['attempts'][0]['elapsed_s'] == 12.125


def test_presearch_seam_time_is_not_assigned_to_an_attempt(clock):
    planner, _, positions, candidates, _ = search_fixture(seed_count=1)
    original_edge = planner._edge
    def edge(*args):
        # The first edge is the measured/command seam, before branch search.
        if clock[0] == 0.:
            clock[0] = .5
        return original_edge(*args)
    planner._edge = edge
    def validate(*args, **kwargs):
        clock[0] += .25
        return dict(status='checked')
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'planned'
    assert out['elapsed_s'] == .75
    assert [a['elapsed_s'] for a in out['attempts']] == [.25]


def test_blocked_start_does_not_invent_an_attempt(clock):
    planner, _, positions, candidates, _ = search_fixture(seed_count=1)
    def blocked(*args):
        clock[0] = .5
        return False
    planner._valid = blocked
    out = planner.plan(positions, positions, candidates)
    assert out['status'] == 'blocked_start'
    assert out['attempts'] == [] and out['elapsed_s'] == .5
