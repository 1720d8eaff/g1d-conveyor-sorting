"""Offline whole-stage search and execution seams, no device transport."""
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from g1_move.conveyor_grasp_planner import GraspStagePlanner, JointPathFollower, SearchBudgetExceeded
from g1_move.joints import LEFT_JOINTS


@pytest.mark.parametrize('blocked_closure', [False, True])
def test_pose_only_queries_preserve_complete_plan_and_every_cad_sample(monkeypatch, blocked_closure):
    """Drop unused Jacobians, not path points or closed-hand collision checks."""
    def run():
        names = list(LEFT_JOINTS)
        fk_queries, cad_queries = [], []
        model = SimpleNamespace(joint_names=names, control_mode='fixed',
            lower=np.full(7, -2.), upper=np.full(7, 2.), _closure_fraction=0.,
            data=SimpleNamespace(qpos=np.zeros(7)), _resolve=lambda values: dict(values),
            _tcp_chain=None, sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda: None)))
        def fk(chain, values, jacobian=False):
            q = np.array([values[name] for name in names])
            fk_queries.append((q.copy(), jacobian))
            pose = np.eye(4)
            pose[:3, 3] = q[:3]
            if not jacobian:
                return pose
            jac = np.zeros((6, 7))
            jac[:3, :3] = np.eye(3)
            return pose, jac
        model._fk = fk
        model._apply = lambda values: model.data.qpos.__setitem__(slice(None),
            [values[name] for name in names])
        def cad():
            cad_queries.append((model.data.qpos.copy(), model._closure_fraction))
            passed = not (blocked_closure and model._closure_fraction == 1.)
            return dict(passed=passed, minimum_distance_m=.02 if passed else -.01), [], []
        model._cad = cad
        model.set_hand_closure = lambda value: setattr(model, '_closure_fraction', value)
        planner = GraspStagePlanner(model, budget_s=2., seed_count=1, feedback_approach=True)
        start = dict(zip(names, [.1, 0., .8, 0., 0., 0., 0.]))
        result = planner.plan(start, start,
            [dict(id=7, position_m=[.3, .1, .815], rotation=np.eye(3))])
        result.pop('elapsed_s')
        for attempt in result['attempts']:
            attempt.pop('elapsed_s')
        return result, fk_queries, cad_queries

    actual, actual_fk, actual_cad = run()
    with monkeypatch.context() as previous:
        previous.setattr(GraspStagePlanner, '_pose_only', lambda self, q: self._pose(q)[0])
        expected, expected_fk, expected_cad = run()
    assert actual == expected
    assert actual['status'] == ('search_exhausted' if blocked_closure else 'planned')
    assert 0 < sum(jacobian for _, jacobian in actual_fk) < len(expected_fk)
    assert all(jacobian for _, jacobian in expected_fk)
    assert len(actual_fk) == len(expected_fk)
    for (actual_q, _), (expected_q, _) in zip(actual_fk, expected_fk):
        np.testing.assert_array_equal(actual_q, expected_q)
    assert len(actual_cad) == len(expected_cad)
    for (actual_q, actual_hand), (expected_q, expected_hand) in zip(actual_cad, expected_cad):
        np.testing.assert_array_equal(actual_q, expected_q)
        assert actual_hand == expected_hand
    assert any(hand == 1. for _, hand in actual_cad)


def test_cartesian_rejects_branch_jump_even_when_endpoints_and_cad_pass():
    planner = GraspStagePlanner(None)
    planner._ik = Mock(return_value=np.array([.11, 0, 0, 0, 0, 0, 0]))
    planner._edge = Mock(return_value=True)
    assert planner._cartesian(np.zeros(7), np.zeros(3), np.array([0, 0, .003]), np.eye(3)) is None
    planner._edge.assert_not_called()


def test_cartesian_rejects_joint_interpolation_that_leaves_tcp_corridor():
    planner = GraspStagePlanner(None)
    planner._ik = Mock(return_value=np.full(7, .04))
    planner._edge = Mock(return_value=True)
    pose = np.eye(4)
    pose[0, 3] = .02
    planner._pose_only = Mock(return_value=pose)
    assert planner._cartesian(np.zeros(7), np.zeros(3), np.array([0, 0, .003]), np.eye(3)) is None


@pytest.mark.parametrize('endpoint_bias', [0., .0015])
def test_cartesian_compaction_keeps_bend_that_leaves_original_corridor(endpoint_bias):
    planner = GraspStagePlanner(None)
    planner._check_budget = lambda: None
    planner._edge = Mock(return_value=True)
    def pose(q):
        p = np.eye(4)
        p[:3, 3] = [q[0], q[1]+q[0]*q[0], 0.]
        return p, None
    planner._pose_only = lambda q: pose(q)[0]
    path = [np.array([x, -x*x-endpoint_bias, 0, 0, 0, 0, 0.]) for x in np.linspace(0., .3, 31)]
    result = planner._compact_cartesian(path, np.eye(3), np.zeros(3), np.array([.3, 0., 0.]))
    assert 2 < len(result) < len(path)
    assert np.array_equal(result[0], path[0])
    assert np.array_equal(result[-1], path[-1])
    for a, b in zip(result, result[1:]):
        for s in np.linspace(0., 1., 30):
            assert abs(pose(a+(b-a)*s)[0][1, 3]) <= .003


def test_raised_connection_retains_original_four_cm_pregrasp_endpoint():
    planner = GraspStagePlanner(None)
    planner._check_budget = lambda: None
    planner._edge = Mock(return_value=True)
    def pose(q):
        p = np.eye(4)
        p[:3, 3] = q[:3]
        return p, None
    planner._pose_only = lambda q: pose(q)[0]
    def cartesian(q, start, end, rotation):
        end_q = q.copy()
        end_q[:3] = end
        return [q.copy(), end_q]
    planner._cartesian = cartesian
    start = np.array([0., 0., .8, 0, 0, 0, 0])
    grasp = np.array([.3, .1, .7, 0, 0, 0, 0])
    original_pregrasp = grasp.copy(); original_pregrasp[2] += .04
    result = planner._raised_connection(start, original_pregrasp, grasp[:3], np.eye(3))
    assert result['status'] == 'exact'
    path = np.array(result['path'])
    assert np.array_equal(path[0], start)
    assert np.array_equal(path[-1], original_pregrasp)
    assert path[1, 2] == pytest.approx(.88)
    assert path[-2, 2] == pytest.approx(.78)


def test_late_cad_result_is_budget_failure_not_collision_or_planned():
    model = SimpleNamespace(lower=np.full(7, -2), upper=np.full(7, 2), _apply=lambda q: None)
    planner = GraspStagePlanner(model)
    planner.fixed, planner.cache = {}, {}
    planner.deadline = time.monotonic()+10
    def cad():
        planner.deadline = time.monotonic()-1
        return {'passed': True, 'minimum_distance_m': .01}, [], []
    model._cad = cad
    with pytest.raises(SearchBudgetExceeded):
        planner._valid(np.zeros(7))
    assert planner.cache == {}


@pytest.mark.parametrize('candidate_count,seed_count,ik_cost_s,expected_status,attempt_count', [
    (2, 1, 1., 'search_budget', 1),
    (1, 2, 1., 'search_budget', 1),
    (2, 2, .01, 'search_exhausted', 4),
])
def test_deadline_between_branches_remains_undecided_not_search_exhausted(
        monkeypatch, candidate_count, seed_count, ik_cost_s, expected_status, attempt_count):
    import g1_move.conveyor_grasp_planner as module
    clock = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    model = SimpleNamespace(lower=np.full(7, -2.), upper=np.full(7, 2.),
        _closure_fraction=0., data=SimpleNamespace(qpos=np.zeros(7)),
        _resolve=lambda values: dict(values), _apply=lambda values: None,
        _cad=lambda: ({'passed': True, 'minimum_distance_m': .1}, [], []),
        sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda: None)))
    model.set_hand_closure = lambda fraction: setattr(model, '_closure_fraction', fraction)
    planner = GraspStagePlanner(model, budget_s=1., seed_count=seed_count)
    def failed_ik(*args):
        # The current branch finishes without a solution just as its budget
        # expires. Other candidates or seeds have not yet been checked.
        clock[0] += ik_cost_s
        return None
    planner._ik = failed_ik
    positions = dict.fromkeys(LEFT_JOINTS, 0.)
    result = planner.plan(positions, positions,
        [dict(id=i, position_m=[.3, .1, .7], rotation=np.eye(3))
         for i in range(candidate_count)])
    assert result['status'] == expected_status
    assert len(result['attempts']) == attempt_count
    assert all(row['reason'] == 'ik_search_failed' for row in result['attempts'])
    if expected_status == 'search_budget':
        assert result['reason'] == 'whole_stage_search_budget'
        assert result['elapsed_s'] == 1.


def test_path_follower_advances_on_writer_progress_despite_measured_static_bias():
    plan = dict(status='planned', approach_joint_path=[np.zeros(7), np.ones(7)*.1], target_position_m=[.4, 0, .8])
    follower = JointPathFollower(plan)
    model = SimpleNamespace(propose_joint_step=Mock(return_value={'blocked': False}))
    measured = dict(zip(LEFT_JOINTS, np.zeros(7)))
    command = dict(zip(LEFT_JOINTS, np.ones(7)*.1))
    with pytest.raises(RuntimeError, match='移动'):
        follower.step(model, measured, command, .05, [.42, 0, .8])
    # Real writer integration oscillates by about 0.0003 rad at its target.
    # The coarse global path must hand off to actual-pose visual servoing,
    # rather than waiting for a precision the current PD hardware cannot hold.
    command[LEFT_JOINTS[0]] += .0003
    assert follower.step(model, measured, command, .05, [.4, 0, .8]) is None
    assert follower.finished


def test_path_follower_still_waits_for_command_path_progress():
    follower = JointPathFollower(dict(status='planned', approach_joint_path=[[0.]*7, [.1]*7],
        target_position_m=[.4, 0, .8]))
    model = SimpleNamespace(propose_joint_step=Mock(return_value={'blocked': False}))
    measured = dict.fromkeys(LEFT_JOINTS, .1)
    command = dict.fromkeys(LEFT_JOINTS, .05)
    assert follower.step(model, measured, command, .05, [.4, 0, .8]) is not None
    assert not follower.finished


def test_reject_malformed_or_incomplete_path_before_motion():
    for status, path in [('search_exhausted', [[0]*7]*2), ('planned', [[0]*7]),
                         ('planned', [[float('nan')]*7]*2)]:
        with pytest.raises(ValueError):
            JointPathFollower(dict(status=status, approach_joint_path=path, target_position_m=[0, 0, 0]))


def test_whole_stage_search_can_use_waist_when_arm_jacobian_has_no_solution():
    """Synthetic kinematic counterexample: only waist can satisfy target x."""
    names = LEFT_JOINTS+['torso_Joint']
    model = SimpleNamespace(joint_names=names, control_mode='coordinated',
        lower=np.full(8, -.5), upper=np.full(8, .5), _closure_fraction=0.,
        data=SimpleNamespace(qpos=np.zeros(8)), _resolve=lambda p: dict(p),
        _tcp_chain=None, sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda: None)))
    def fk(chain, values, jacobian=False):
        pose, jac = np.eye(4), np.zeros((6, 8))
        pose[:3, 3] = [values[names[7]], values[names[0]], values[names[1]]]
        jac[0, 7], jac[1, 0], jac[2, 1] = 1., 1., 1.
        return (pose, jac) if jacobian else pose
    model._fk = fk
    model._apply = lambda values: None
    model._cad = lambda: ({'passed': True, 'minimum_distance_m': .1}, [], [])
    model.set_hand_closure = lambda fraction: setattr(model, '_closure_fraction', fraction)
    positions = dict.fromkeys(names, 0.)
    result = GraspStagePlanner(model, budget_s=2.).plan(positions, positions,
        [dict(id=0, position_m=[.1, 0., 0.], rotation=np.eye(3))])
    assert result['status'] == 'planned', result
    assert result['joint_names'] == names
    assert not result['waist_held']
    assert result['grasp_joint_positions'][-1] == pytest.approx(.1, abs=.0015)
    assert len(result['approach_joint_path'][0]) == 8
    follower = JointPathFollower(result)
    model.propose_joint_step = Mock(return_value={'blocked': False})
    # Traverse every command waypoint. Physical position is checked by the
    # model's per-step seam and by the following visual servo, not an exact
    # joint-arrival gate at each coarse path waypoint.
    for q in result['approach_joint_path'][1:]:
        endpoint = dict(zip(names, q))
        measured = dict(endpoint, torso_Joint=0.)
        follower.step(model, measured, endpoint, .05, [.1, 0., 0.])
    assert follower.finished


def test_path_joint_order_must_match_current_control_mode():
    follower = JointPathFollower(dict(status='planned',
        joint_names=LEFT_JOINTS+['torso_Joint'], approach_joint_path=[[0.]*8, [.1]*8],
        target_position_m=[0., 0., 0.]))
    with pytest.raises(ValueError, match='different controlled joints'):
        follower.step(SimpleNamespace(joint_names=LEFT_JOINTS), {}, {}, .05, [0., 0., 0.])


def wrist_branch_search(bad_stage, wrist_joint, **planner_options):
    """Two complete kinematic branches; only the first brushes a wrist limit."""
    model = SimpleNamespace(lower=np.full(7, -2.), upper=np.full(7, 2.),
        _closure_fraction=0., data=SimpleNamespace(qpos=np.zeros(7)),
        _resolve=lambda values: dict(values), _apply=lambda values: None,
        _cad=lambda: ({'passed': True, 'minimum_distance_m': .1}, [], []),
        sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda: None)))
    model.set_hand_closure = lambda fraction: setattr(model, '_closure_fraction', fraction)
    planner = GraspStagePlanner(model, budget_s=2., seed_count=2, **planner_options)
    wrist_index = LEFT_JOINTS.index(wrist_joint)
    def ik(seed, position, rotation):
        result = np.zeros(7)
        result[0] = .4 if seed[1] > .2 else .1
        return result
    def stage_path(q, stage):
        middle, endpoint = q.copy(), q.copy()
        middle[2], endpoint[2] = .02, .04
        if q[0] < .2 and stage == bad_stage:
            middle[wrist_index] = 2.-1e-5
        return [q.copy(), middle, endpoint]
    planner._ik = ik
    planner._cartesian = lambda q, start, end, rotation: stage_path(
        q, 'descent' if np.isclose(end[2]-start[2], .04) else 'lift')
    planner._raised_connection = lambda command, overhead, point, rotation: dict(
        status='exact', path=[command.tolist()]+[q.tolist() for q in stage_path(overhead, 'approach')])
    positions = dict.fromkeys(LEFT_JOINTS, 0.)
    return planner.plan(positions, positions,
        [dict(id=10, position_m=[.3, .1, .7], rotation=np.eye(3))])


@pytest.mark.parametrize('stage', ['descent', 'lift', 'approach'])
@pytest.mark.parametrize('wrist_joint', ['left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint'])
def test_all_wrist_margin_rejects_limit_branch_and_uses_next_seed(stage, wrist_joint):
    result = wrist_branch_search(stage, wrist_joint, min_wrist_margin_rad=.05)
    assert result['status'] == 'planned', result
    assert result['candidate_id'] == 10
    assert result['grasp_joint_positions'][0] == pytest.approx(.4)
    assert result['attempts'][0]['reason'] == 'wrist_limit_margin'
    assert result['attempts'][0]['wrist_margin_rad'] == pytest.approx(1e-5)
    assert result['attempts'][1]['reason'] == 'complete_stages'
    assert result['attempts'][1]['wrist_margin_rad'] == pytest.approx(2.)


@pytest.mark.parametrize('options', [{}, {'min_wrist_yaw_margin_rad': .05}])
def test_default_and_yaw_only_margin_keep_previous_pitch_branch(options):
    result = wrist_branch_search('lift', 'left_wrist_pitch_joint', **options)
    assert result['status'] == 'planned', result
    assert result['grasp_joint_positions'][0] == pytest.approx(.1)
    assert len(result['attempts']) == 1


def test_existing_yaw_margin_still_rejects_yaw_limit_branch():
    result = wrist_branch_search('approach', 'left_wrist_yaw_joint', min_wrist_yaw_margin_rad=.05)
    assert result['status'] == 'planned', result
    assert result['grasp_joint_positions'][0] == pytest.approx(.4)
    assert result['attempts'][0]['reason'] == 'wrist_yaw_limit_margin'


def validator_search_fixture(*, seed_count=3, waist=False, budget_s=2.):
    """Complete stub paths isolate candidate/branch acceptance and budgets."""
    names = list(LEFT_JOINTS)+(['torso_Joint'] if waist else [])
    model = SimpleNamespace(joint_names=names, lower=np.full(len(names), -2.),
        upper=np.full(len(names), 2.), _closure_fraction=.3,
        data=SimpleNamespace(qpos=np.full(len(names), .15)),
        waist_reference={'Yaw_Joint': .01}, _held_waist_command={'Yaw_Joint': 0.},
        _resolve=lambda values: dict(values),
        sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda: None)))
    model._apply = lambda values: model.data.qpos.__setitem__(slice(None), [values[n] for n in names])
    model._cad = lambda: ({'passed': True, 'minimum_distance_m': .1}, [], [])
    model.set_hand_closure = lambda fraction: setattr(model, '_closure_fraction', fraction)
    planner = GraspStagePlanner(model, budget_s=budget_s, seed_count=seed_count)
    def ik(seed, position, rotation):
        q = np.zeros(len(names))
        q[:3] = position
        if waist:
            q[-1] = seed[-1]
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
    candidates = [dict(id=i, position_m=[.3+i*.03, .1, .7], rotation=np.eye(3)) for i in range(2)]
    return planner, model, positions, candidates


def test_rejected_future_suffix_continues_next_candidate_and_restores_probe_state():
    planner, model, positions, candidates = validator_search_fixture()
    calls = []
    def validate(plan, *, budget_s):
        assert 0. < budget_s <= planner.budget_s
        assert plan['pregrasp_height_over_grasp_tcp_m'] == .04
        assert plan['travel_height_over_grasp_tcp_m'] == .08
        assert model._closure_fraction == 0.
        assert model.waist_reference == {'Yaw_Joint': .01}
        assert model._held_waist_command == {'Yaw_Joint': 0.}
        calls.append(plan['candidate_id'])
        model.data.qpos[:] = 9.
        model.set_hand_closure(.9)
        model.waist_reference = model._held_waist_command = {'Yaw_Joint': 9.}
        return dict(status='checked' if plan['candidate_id'] == 1 else 'search_failed',
                    reason='future_lift_cad_or_joint_limit', evidence=dict(pair=['torso', 'wrist']))
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'planned' and out['candidate_id'] == 1
    assert calls == [0, 1]
    assert out['attempts'][0]['reason'] == 'plan_validation_future_lift_cad_or_joint_limit'
    assert out['attempts'][0]['plan_validation']['evidence']['pair'] == ['torso', 'wrist']
    assert out['attempts'][1]['reason'] == 'complete_stages'
    assert out['plan_validation']['status'] == 'checked'
    assert model.data.qpos == pytest.approx(np.full(7, .15))
    assert model._closure_fraction == .3
    assert model.waist_reference == {'Yaw_Joint': .01}
    assert model._held_waist_command == {'Yaw_Joint': 0.}


def test_rejected_suffix_can_select_another_waist_branch_of_same_candidate():
    planner, _, positions, candidates = validator_search_fixture(waist=True)
    calls = []
    def validate(plan, *, budget_s):
        waist = plan['grasp_joint_positions'][-1]
        calls.append(waist)
        return dict(status='checked' if waist > .2 else 'search_failed', reason='future_lift_cad')
    out = planner.plan(positions, positions, candidates[:1], plan_validator=validate)
    assert out['status'] == 'planned'
    assert out['candidate_id'] == 0
    assert calls == [0., .25]
    assert out['attempts'][-1]['seed_index'] == 1


def test_rejected_ik_solution_is_not_revalidated_for_duplicate_seeds():
    planner, _, positions, candidates = validator_search_fixture()
    calls = []
    def validate(plan, *, budget_s):
        calls.append(plan['candidate_id'])
        return dict(status='search_failed', reason='future_lift_cad')
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert out['status'] == 'search_exhausted'
    assert calls == [0, 1]
    assert sum(a['reason'] == 'duplicate_branch' for a in out['attempts']) == 4


@pytest.mark.parametrize('status', ['checked', 'search_failed'])
def test_validator_cost_is_inside_global_budget_and_late_acceptance_is_rejected(monkeypatch, status):
    import g1_move.conveyor_grasp_planner as module
    clock = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    planner, model, positions, candidates = validator_search_fixture(budget_s=1.)
    calls = []
    def validate(plan, *, budget_s):
        calls.append(budget_s)
        clock[0] += 1.1
        model.set_hand_closure(1.)
        return dict(status=status, reason='future_lift_cad')
    out = planner.plan(positions, positions, candidates, plan_validator=validate)
    assert calls == [1.]
    assert out['status'] == 'search_budget'
    assert out['elapsed_s'] == 1.1
    assert len(out['attempts']) == 1
    assert out['attempts'][0]['plan_validation']['status'] == status
    assert model._closure_fraction == .3
