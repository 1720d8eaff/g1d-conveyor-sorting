"""Configurable terminal approach heights without moving the local lift."""
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_grasp_planner import GraspStagePlanner
from g1_move.joints import LEFT_JOINTS


def linear_model():
    model = SimpleNamespace(joint_names=list(LEFT_JOINTS), control_mode='fixed',
        lower=np.full(7, -2.), upper=np.full(7, 2.), _closure_fraction=0.,
        data=SimpleNamespace(qpos=np.zeros(7)), _resolve=lambda values: dict(values),
        _tcp_chain=None, sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda: None)))
    def fk(chain, values, jacobian=False):
        pose, jac = np.eye(4), np.zeros((6, 7))
        pose[:3, 3] = [values[name] for name in LEFT_JOINTS[:3]]
        jac[:3, :3] = np.eye(3)
        return (pose, jac) if jacobian else pose
    model._fk = fk
    model._apply = lambda values: None
    model._cad = lambda: ({'passed': True, 'minimum_distance_m': .1}, [], [])
    model.set_hand_closure = lambda fraction: setattr(model, '_closure_fraction', fraction)
    return model


def planned(grasp_z, **options):
    model = linear_model()
    planner = GraspStagePlanner(model, budget_s=2., seed_count=1, **options)
    cartesian = planner._cartesian
    calls = []
    def observe(q, start, end, rotation):
        calls.append((np.asarray(start).copy(), np.asarray(end).copy()))
        return cartesian(q, start, end, rotation)
    planner._cartesian = observe
    initial = dict(zip(LEFT_JOINTS, [.1, 0., .8, 0., 0., 0., 0.]))
    result = planner.plan(initial, initial,
        [dict(id='height', position_m=[.3, .1, grasp_z], rotation=np.eye(3))])
    assert result['status'] == 'planned', result
    return result, calls


def test_new_terminal_height_preserves_absolute_pregrasp_travel_and_initial_lift():
    old, old_calls = planned(.785)
    new, new_calls = planned(.815, pregrasp_height_m=.01, travel_height_m=.05)
    assert old['pregrasp_height_over_grasp_tcp_m'] == .04
    assert old['travel_height_over_grasp_tcp_m'] == .08
    assert new['pregrasp_height_over_grasp_tcp_m'] == .01
    assert new['travel_height_over_grasp_tcp_m'] == .05
    assert old['pregrasp_target_position_m'][2] == pytest.approx(.825)
    assert new['pregrasp_target_position_m'][2] == pytest.approx(.825)
    assert old['travel_target_position_m'][2] == pytest.approx(.865)
    assert new['travel_target_position_m'][2] == pytest.approx(.865)
    # Actual calls, not just report metadata: descend is 1 cm, lift still 5 cm,
    # start-local lift still 8 cm, and the raised traverse stays at the old Z.
    assert [v[1][2]-v[0][2] for v in new_calls] == pytest.approx([.01, .05, .08, .04])
    assert old_calls[2][1][2] == pytest.approx(.88)
    assert new_calls[2][1][2] == pytest.approx(.88)
    assert new_calls[3][0][2] == pytest.approx(.825)
    assert new_calls[3][1][2] == pytest.approx(.865)
    assert new['descent_joint_path'][0][2] == pytest.approx(.825, abs=.0015)
    assert new['descent_joint_path'][-1][2] == pytest.approx(.815, abs=.0015)
    assert new['lift_joint_path'][-1][2] == pytest.approx(.865, abs=.0015)
    connector = new['attempts'][0]['connector']
    assert connector['local_lift_height_m'] == .08
    assert connector['pregrasp_height_over_grasp_tcp_m'] == .01
    assert connector['travel_height_over_grasp_tcp_m'] == .05


@pytest.mark.parametrize('pregrasp,travel', [(0., .08), (-.01, .08), (.04, .03),
    (.04, float('nan')), (float('inf'), .08), (True, .08), (.04, False), ('0.01', .08)])
def test_invalid_heights_are_rejected_before_search(pregrasp, travel):
    with pytest.raises(ValueError, match='height'):
        GraspStagePlanner(None, pregrasp_height_m=pregrasp, travel_height_m=travel)


def test_nondefault_heights_are_reported_for_blocked_start_too():
    model = linear_model()
    model._cad = lambda: ({'passed': False, 'minimum_distance_m': -.01}, [], [])
    planner = GraspStagePlanner(model, pregrasp_height_m=.01, travel_height_m=.05)
    initial = dict.fromkeys(LEFT_JOINTS, 0.)
    result = planner.plan(initial, initial, [])
    assert result['status'] == 'blocked_start'
    assert result['pregrasp_height_over_grasp_tcp_m'] == .01
    assert result['travel_height_over_grasp_tcp_m'] == .05


def test_feedback_approach_hands_off_at_traverse_without_changing_checked_geometry():
    legacy, old_calls = planned(.815, pregrasp_height_m=.01, travel_height_m=.05)
    feedback, new_calls = planned(.815, pregrasp_height_m=.01, travel_height_m=.05,
                                 feedback_approach=True)
    assert legacy['feedback_approach'] is False
    assert feedback['feedback_approach'] is True
    coarse = np.asarray(feedback['approach_joint_path'])
    remaining = np.asarray(feedback['feedback_pregrasp_joint_path'])
    assert coarse[-1, 2] == pytest.approx(.865, abs=.0015)
    assert remaining[-1, 2] == pytest.approx(.825, abs=.0015)
    assert np.array_equal(coarse[-1], remaining[0])
    assert np.array_equal(np.vstack((coarse, remaining[1:])), legacy['approach_joint_path'])
    assert feedback['feedback_handoff_position_m'] == pytest.approx([.3, .1, .865])
    # The same local lift, final descent, hand closure and lift remain checked.
    assert np.array_equal(old_calls, new_calls)
    for name in ('descent_joint_path', 'lift_joint_path', 'grasp_joint_positions'):
        assert np.array_equal(feedback[name], legacy[name])
    assert coarse[1, 2] == pytest.approx(.88, abs=.0015)
    assert feedback['cad_queries'] == legacy['cad_queries']


def test_feedback_approach_cannot_skip_infeasible_remaining_cartesian_path():
    model = linear_model()
    planner = GraspStagePlanner(model, budget_s=2., seed_count=1,
        pregrasp_height_m=.01, travel_height_m=.05, feedback_approach=True)
    cartesian = planner._cartesian
    def reject_remaining(q, start, end, rotation):
        if np.isclose(start[2], .825) and np.isclose(end[2], .865):
            return None
        return cartesian(q, start, end, rotation)
    planner._cartesian = reject_remaining
    initial = dict(zip(LEFT_JOINTS, [.1, 0., .8, 0., 0., 0., 0.]))
    result = planner.plan(initial, initial,
        [dict(id='height', position_m=[.3, .1, .815], rotation=np.eye(3))])
    assert result['status'] == 'search_exhausted'
    assert result['attempts'][0]['reason'] == 'connector_raised_cartesian_failed'


def test_feedback_approach_checks_wrist_margin_in_excluded_nominal_descent():
    model = linear_model()
    planner = GraspStagePlanner(model, budget_s=2., seed_count=1,
        pregrasp_height_m=.01, travel_height_m=.05, feedback_approach=True,
        min_wrist_margin_rad=.05)
    raised_connection = planner._raised_connection
    def near_wrist_limit(*args):
        result = raised_connection(*args)
        # A connector with a narrow wrist margin only after the coarse handoff.
        # Candidate and coarse prefix have generous margins.
        result['path'][-1][-1] = model.upper[-1]-.01
        return result
    planner._raised_connection = near_wrist_limit
    initial = dict(zip(LEFT_JOINTS, [.1, 0., .8, 0., 0., 0., 0.]))
    result = planner.plan(initial, initial,
        [dict(id='height', position_m=[.3, .1, .815], rotation=np.eye(3))])
    assert result['status'] == 'search_exhausted'
    assert result['attempts'][0]['reason'] == 'wrist_limit_margin'


def test_feedback_approach_handoff_precedes_same_persistent_tcp_bias():
    from g1_move.conveyor_grasp_planner import JointPathFollower
    legacy, _ = planned(.815, pregrasp_height_m=.01, travel_height_m=.05)
    feedback, _ = planned(.815, pregrasp_height_m=.01, travel_height_m=.05,
                          feedback_approach=True)
    handoff_z = []
    for plan in (legacy, feedback):
        follower = JointPathFollower(plan)
        model = linear_model()
        model.propose_joint_step = lambda *args: {'blocked': False}
        for q in plan['approach_joint_path'][1:]:
            writer = dict(zip(LEFT_JOINTS, q))
            measured = dict(writer)
            # Counterfactual replay of the saved run's ~4 cm measured TCP sag.
            measured[LEFT_JOINTS[2]] -= .04
            follower.step(model, measured, writer, .05, plan['target_position_m'])
        assert follower.finished
        handoff_z.append(measured[LEFT_JOINTS[2]])
    assert handoff_z == pytest.approx([.785, .825], abs=.0015)
