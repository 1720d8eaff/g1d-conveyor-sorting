"""Timing guesses cannot become executable plans or change live model state."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from g1_move import conveyor_intercept_guess as module
from g1_move.conveyor_grasp_planner import GraspStagePlanner, SearchBudgetExceeded
from g1_move.conveyor_intercept_timing import moving_handoff_estimate
from g1_move.joints import LEFT_JOINTS


def model_fixture(coordinated):
    names = LEFT_JOINTS+(['torso_Joint'] if coordinated else [])
    model = SimpleNamespace(joint_names=names, control_mode='coordinated' if coordinated else 'fixed',
        speed_profile='grasp_3_5x', speed_caps=np.full(len(names), 2.625),
        lower=np.full(len(names), -2.), upper=np.full(len(names), 2.),
        _closure_fraction=.3, data=SimpleNamespace(qpos=np.zeros(len(names))),
        _resolve=lambda values: dict(values), _command=lambda values: dict(values),
        _tcp_chain=None, _cad_report_cache={'unchanged':'exact state'},
        sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda:None)))
    def fk(chain, values, jacobian=False):
        q = np.asarray([values[n] for n in names])
        pose = np.eye(4); pose[:3,3] = q[:3]
        jac = np.zeros((6,len(names))); jac[:3,:3] = np.eye(3)
        return (pose,jac) if jacobian else pose
    model._fk = fk
    model._apply = Mock(side_effect=AssertionError('timing cannot apply model state'))
    model._cad = Mock(side_effect=AssertionError('timing cannot certify CAD'))
    model.set_hand_closure = Mock(side_effect=AssertionError('timing cannot change hand'))
    start = dict(zip(names,[.1,0.,.8]+[0.]*(len(names)-3)))
    candidates = [dict(id=7,position_m=[.3,.1,.815],rotation=np.eye(3))]
    return model,start,candidates


@pytest.mark.parametrize('coordinated',[False,True])
def test_guess_matches_complete_simple_path_eta_without_mutating_model(coordinated):
    model,start,candidates = model_fixture(coordinated)
    snapshot = deepcopy((start,candidates,model.data.qpos,model._cad_report_cache,model._closure_fraction))
    options = dict(pregrasp_height_m=.01,travel_height_m=.05,feedback_approach=True)
    guess = module.current_start_intercept_guess(model,start,start,candidates,[0.,0.,0.],
        planning_guess_s=2.,approach_guess_s=9.,candidate_id=7,planner_options=options)
    assert guess['status']=='estimated'
    assert guess['execution_allowed'] is guess['collision_checked'] is False
    assert 'approach_joint_path' not in guess and 'plan' not in guess
    assert start == snapshot[0] and candidates[0]['position_m']==snapshot[1][0]['position_m']
    np.testing.assert_array_equal(model.data.qpos,snapshot[2])
    assert model._cad_report_cache==snapshot[3] and model._closure_fraction==snapshot[4]
    model._apply.assert_not_called(); model._cad.assert_not_called(); model.set_hand_closure.assert_not_called()
    model._apply = lambda values:model.data.qpos.__setitem__(slice(None),[values[n] for n in model.joint_names])
    model._cad = lambda:(dict(passed=True,minimum_distance_m=.02),[],[])
    model.set_hand_closure = lambda value:setattr(model,'_closure_fraction',value)
    full = GraspStagePlanner(model,budget_s=2.,**options).plan(start,start,candidates)
    assert full['status']=='planned'
    expected = moving_handoff_estimate(full,speed_profile=model.speed_profile,
        joint_speed_caps=model.speed_caps,joint_lower=model.lower,joint_upper=model.upper)
    assert guess['approach_guess_s']==pytest.approx(expected['estimated_handoff_s'])
    assert guess['calibration']['target_profile_measured'] is False


def test_fixed_point_uses_current_origin_velocity_and_its_own_elapsed_time(monkeypatch):
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(module.time,'monotonic',lambda:clock.now)
    targets=[]
    def probe(model,positions,command,candidate,options,deadline):
        targets.append(np.array(candidate['position_m']))
        clock.now+=.1
        return dict(status='estimated',estimated_handoff_s=6.,calibration={})
    monkeypatch.setattr(module,'_kinematic_approach',probe)
    result=module.current_start_intercept_guess(None,{}, {},
        [dict(id=7,position_m=[.4,.5,.815])],[0.,-.014,0.],
        planning_guess_s=2.,approach_guess_s=9.,candidate_id=7)
    assert result['status']=='estimated' and len(targets)==2
    assert targets[0]==pytest.approx([.4,.5-.014*11.,.815])
    assert targets[1]==pytest.approx([.4,.5-.014*8.1,.815])
    assert result['elapsed_s']==pytest.approx(.2)


@pytest.mark.parametrize('failure',[ValueError('ik failed'),SearchBudgetExceeded('budget')])
def test_probe_failure_is_unavailable_without_an_eta_or_executable_path(monkeypatch,failure):
    monkeypatch.setattr(module,'_kinematic_approach',Mock(side_effect=failure))
    result=module.current_start_intercept_guess(None,{}, {},
        [dict(id=0,position_m=[.4,.5,.815])],[0.,-.014,0.],planning_guess_s=2.,approach_guess_s=9.)
    assert result['status']=='unavailable' and result['execution_allowed'] is False
    assert 'approach_guess_s' not in result and 'approach_joint_path' not in result


def test_late_probe_result_cannot_escape_total_budget(monkeypatch):
    clock=SimpleNamespace(now=100.)
    monkeypatch.setattr(module.time,'monotonic',lambda:clock.now)
    def late(*args):
        clock.now+=1.
        return dict(status='estimated',estimated_handoff_s=6.,calibration={})
    monkeypatch.setattr(module,'_kinematic_approach',late)
    result=module.current_start_intercept_guess(None,{}, {},[dict(position_m=[.4,.5,.815])],
        [0.,-.014,0.],planning_guess_s=2.,approach_guess_s=9.)
    assert result['status']=='unavailable' and result['reason']=='timing_guess_budget'


@pytest.mark.parametrize('bad',[
    {'planning_guess_s':float('nan')},{'approach_guess_s':float('inf')},
    {'velocity_m_s':[0.,float('nan'),0.]},{'velocity_m_s':[0.,-.014,.01]},
    {'budget_s':3.},{'candidates_at_now':[]},
])
def test_invalid_inputs_fail_before_kinematic_work(monkeypatch,bad):
    probe=Mock(side_effect=AssertionError('invalid input must not start work'))
    monkeypatch.setattr(module,'_kinematic_approach',probe)
    args=dict(candidates_at_now=[dict(position_m=[.4,.5,.815])],velocity_m_s=[0.,-.014,0.],
              planning_guess_s=2.,approach_guess_s=9.)
    result=module.current_start_intercept_guess(None,{}, {},**{**args,**bad})
    assert result['status']=='unavailable'
    probe.assert_not_called()


def test_entry_seed_is_only_an_ik_hint_and_connection_still_starts_at_current_command(monkeypatch):
    model, start, candidates = model_fixture(True)
    seed = [.3, .1, .815, .2, 0., 0., 0., .15]
    plan = dict(status='planned', candidate_id=7, joint_names=list(model.joint_names),
                grasp_joint_positions=seed, grasp_waist_constraint_rad=.15,
                approach_joint_path='must not reuse')
    before = deepcopy(plan)
    seen = []
    original_ik = module._KinematicTimingProbe._ik
    def ik(self, q, point, rotation, **kwargs):
        assert self._waist_branch_constraint == .15
        if not kwargs:
            seen.append(('grasp', np.array(q)))
        return original_ik(self, q, point, rotation, **kwargs)
    original_connection = module._KinematicTimingProbe._raised_connection
    def connection(self, command, *args):
        seen.append(('command', np.array(command)))
        return original_connection(self, command, *args)
    monkeypatch.setattr(module._KinematicTimingProbe, '_ik', ik)
    monkeypatch.setattr(module._KinematicTimingProbe, '_raised_connection', connection)
    result = module.current_start_intercept_guess(model, start, start, candidates, [0., 0., 0.],
        planning_guess_s=2., approach_guess_s=9., candidate_id=7, seed_plan=plan,
        planner_options=dict(pregrasp_height_m=.01, travel_height_m=.05, feedback_approach=True))
    assert result['status'] == 'estimated'
    assert result['seed_source'] == 'entry_plan_numeric_only'
    assert any(kind == 'grasp' and np.array_equal(q, seed) for kind, q in seen)
    assert all(np.array_equal(q, [start[n] for n in model.joint_names])
               for kind, q in seen if kind == 'command')
    assert plan == before
    assert result['collision_checked'] is result['execution_allowed'] is False
    assert 'plan' not in result and 'approach_joint_path' not in result
    model._apply.assert_not_called(); model._cad.assert_not_called()


@pytest.mark.parametrize('fails', [False, True])
def test_timing_probe_restores_first_use_waist_bindings_even_on_error(monkeypatch, fails):
    model, start, candidates = model_fixture(True)
    model.waist_reference = model._held_waist_command = None
    def resolve(positions):
        model.waist_reference = {'torso_Joint': .7}
        return dict(positions)
    def command(positions):
        model._held_waist_command = {'torso_Joint': .8}
        if fails:
            raise ValueError('bad current command')
        return dict(positions)
    model._resolve, model._command = resolve, command
    result = module.current_start_intercept_guess(model, start, start, candidates, [0.,0.,0.],
        planning_guess_s=2., approach_guess_s=9.)
    assert result['status'] == ('unavailable' if fails else 'estimated')
    assert model.waist_reference is model._held_waist_command is None


@pytest.mark.parametrize('field,value', [
    ('status', 'search_failed'), ('candidate_id', 99), ('joint_names', []),
    ('grasp_joint_positions', [float('nan')]*8),
    ('grasp_joint_positions', [3.]*8),
])
def test_invalid_entry_seed_cannot_silently_supply_a_different_timing_branch(field, value):
    model, start, candidates = model_fixture(True)
    seed = dict(status='planned', candidate_id=7, joint_names=list(model.joint_names),
                grasp_joint_positions=[.3,.1,.815,0.,0.,0.,0.,.15])
    seed[field] = value
    result = module.current_start_intercept_guess(model, start, start, candidates, [0.,-.014,0.],
        planning_guess_s=2., approach_guess_s=9., candidate_id=7, seed_plan=seed)
    assert result['status'] == 'unavailable'
    assert 'approach_guess_s' not in result
    model._apply.assert_not_called(); model._cad.assert_not_called()
