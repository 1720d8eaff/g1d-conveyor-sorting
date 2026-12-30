"""Pure kinematic counterexamples; no camera, web service or robot IO."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_moving_reachability import check_moving_reachability
from g1_move.joints import LEFT_JOINTS


def setup_model(*, upper_x=1., collision=None, caps=2.):
    names = list(LEFT_JOINTS)
    visits = []
    model = SimpleNamespace(joint_names=names, lower=np.full(7, -2.), upper=np.full(7, 2.),
        speed_caps=np.full(7, caps), motion_speed_scale=3., _tcp_chain=None,
        _closure_fraction=.3, data=SimpleNamespace(qpos=np.arange(7.)/10.),
        waist_reference={'held': 1.}, _held_waist_command=None,
        sequence=SimpleNamespace(core=SimpleNamespace(_forward=lambda: None)))
    model.upper[0] = upper_x
    def fk(chain, values, jacobian=False):
        pose, jac = np.eye(4), np.zeros((6, 7))
        pose[:3, 3] = [values[n] for n in names[:3]]
        jac[:3, :3] = np.eye(3)
        return (pose, jac) if jacobian else pose
    model._fk = fk
    model._resolve = lambda values: dict(values)
    model._apply = lambda values: model.data.qpos.__setitem__(slice(None), [values[n] for n in names])
    def cad():
        q = model.data.qpos.copy()
        visits.append((q.copy(), model._closure_fraction))
        passed = not collision(q, model._closure_fraction) if collision else True
        return dict(passed=passed, minimum_distance_m=.02 if passed else -.01), [], []
    model._cad = cad
    model.set_hand_closure = lambda value: setattr(model, '_closure_fraction', value)
    q = np.array([.3, .1, .865, 0., 0., 0., 0.])
    plan = dict(status='planned', joint_names=names, frame_id='AGV_link', candidate_id=7,
        approach_joint_path=[q.tolist(), q.tolist()], target_position_m=[.3, .1, .815],
        target_rotation=np.eye(3).tolist(), start_positions=dict(zip(names, q)))
    return model, plan, visits


@pytest.mark.parametrize('blocked_high_follow', [False, True])
def test_pose_only_future_checks_preserve_samples_and_failure_reasons(monkeypatch, blocked_high_follow):
    from g1_move.conveyor_grasp_planner import GraspStagePlanner
    def run():
        collision = (lambda q, closure: .395 < q[0] < .405 and q[2] > .8645
                     and closure == 0.) if blocked_high_follow else None
        model, plan, visits = setup_model(collision=collision)
        fk = model._fk
        queries = []
        def counted(chain, values, jacobian=False):
            queries.append(([values[name] for name in LEFT_JOINTS], jacobian))
            return fk(chain, values, jacobian=jacobian)
        model._fk = counted
        result = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5,
                                           estimated_high_follow_s=.8)
        result.pop('elapsed_s')
        return result, queries, visits

    actual, actual_fk, actual_cad = run()
    with monkeypatch.context() as previous:
        previous.setattr(GraspStagePlanner, '_pose_only', lambda self, q: self._pose(q)[0])
        expected, expected_fk, expected_cad = run()
    assert actual == expected
    assert actual['status'] == ('search_failed' if blocked_high_follow else 'checked')
    assert 0 < sum(jacobian for _, jacobian in actual_fk) < len(expected_fk)
    assert all(jacobian for _, jacobian in expected_fk)
    assert len(actual_fk) == len(expected_fk)
    for (actual_q, _), (expected_q, _) in zip(actual_fk, expected_fk):
        np.testing.assert_array_equal(actual_q, expected_q)
    assert len(actual_cad) == len(expected_cad)
    for (actual_q, actual_hand), (expected_q, expected_hand) in zip(actual_cad, expected_cad):
        np.testing.assert_array_equal(actual_q, expected_q)
        assert actual_hand == expected_hand


def test_future_descent_moves_with_belt_then_closes_and_lifts_with_deceleration():
    model, plan, visits = setup_model()
    before_q, before_closure, before_plan = model.data.qpos.copy(), model._closure_fraction, deepcopy(plan)
    out = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5)
    assert out['status'] == 'checked', out
    assert out['future_close_tcp_m'] == pytest.approx([.68, .1, .815])
    assert out['future_lift_tcp_m'][0] > .70
    assert out['future_lift_tcp_m'][2] == pytest.approx(.865)
    assert any(.40 < q[0] < .65 and .822 < q[2] < .855 and closure == 0. for q, closure in visits)
    assert any(.68 <= q[0] <= .701 and 0. < closure < 1. for q, closure in visits)
    assert any(q[0] > .70 and q[2] > .83 and closure == 1. for q, closure in visits)
    assert out['physical_grasp_verified'] is False and out['timing_estimate_only'] is True
    assert model.data.qpos == pytest.approx(before_q)
    assert model._closure_fraction == before_closure
    assert plan == before_plan


def test_static_handoff_reachable_but_future_close_outside_joint_limits():
    model, plan, _ = setup_model(upper_x=.5)
    before = model.data.qpos.copy()
    out = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5)
    assert out['status'] == 'search_failed'
    assert out['reason'] == 'future_descent_ik_search_failed'
    assert out['physical_grasp_verified'] is False
    assert model.data.qpos == pytest.approx(before)


def test_intermediate_moving_descent_collision_is_checked_not_only_endpoints():
    model, plan, _ = setup_model(collision=lambda q, closure: .49 < q[0] < .51 and q[2] < .86)
    out = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5)
    assert out['status'] == 'search_failed'
    assert out['reason'] == 'future_descent_cad_or_joint_limit'


def test_closed_hand_lift_failure_is_not_reported_as_valid_approach():
    model, plan, _ = setup_model(collision=lambda q, closure: closure == 1. and q[0] > .70 and q[2] > .83)
    out = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5)
    assert out['status'] == 'search_failed'
    assert out['reason'] == 'future_lift_cad_or_joint_limit'


def test_future_lift_cad_failure_reports_exact_pair_pose_and_closed_hand():
    model, plan, _ = setup_model(collision=lambda q, closure: closure == 1. and q[0] > .70 and q[2] > .83)
    original_cad = model._cad
    def cad():
        report, gradients, rates = original_cad()
        report.update(minimum_pair=['torso_link', 'left_wrist_pitch_link'], margin_m=.002,
                      hand_closure_fraction=model._closure_fraction,
                      failures=[] if report['passed'] else [dict(
                          links=['torso_link', 'left_wrist_pitch_link'], distance_m=-.01)])
        return report, gradients, rates
    model._cad = cad
    before_q, before_closure = model.data.qpos.copy(), model._closure_fraction
    out = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5)
    assert out['reason'] == 'future_lift_cad_or_joint_limit'
    assert out['failure_kind'] == 'cad'
    assert out['minimum_pair'] == ['torso_link', 'left_wrist_pitch_link']
    assert out['failed_cad_report']['minimum_pair'] == out['minimum_pair']
    assert out['failed_cad_report']['minimum_distance_m'] == -.01
    assert out['failed_cad_report']['margin_m'] == .002
    assert out['failed_cad_report']['hand_closure_fraction'] == 1.
    assert out['failed_joint_names'] == list(LEFT_JOINTS)
    assert out['failed_joint_positions_rad'][0] > .70
    assert out['failed_joint_positions_rad'][2] > .83
    assert model.data.qpos == pytest.approx(before_q)
    assert model._closure_fraction == before_closure


def test_estimated_timing_never_expands_joint_speed_caps():
    model, plan, _ = setup_model(caps=.005)
    before_caps = model.speed_caps.copy()
    out = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5)
    assert out['status'] == 'search_failed'
    assert out['reason'] == 'future_alignment_joint_speed_limit'
    assert model.speed_caps == pytest.approx(before_caps)


@pytest.mark.parametrize('velocity, delay', [([float('nan'), 0, 0], 9.5), ([.04, 0, .01], 9.5),
    ([.04, 0, 0], 0), ([.04, 0, 0], True)])
def test_invalid_future_check_arguments_do_not_mutate_model(velocity, delay):
    model, plan, visits = setup_model()
    with pytest.raises(ValueError):
        check_moving_reachability(model, plan, velocity, delay)
    assert visits == []


def test_budget_exhaustion_reports_estimate_limit_and_restores_model(monkeypatch):
    model, plan, _ = setup_model()
    before = model.data.qpos.copy()
    from g1_move.conveyor_grasp_planner import SearchBudgetExceeded
    def timeout(*args, **kwargs):
        raise SearchBudgetExceeded('offline_test_budget')
    monkeypatch.setattr('g1_move.conveyor_grasp_planner.GraspStagePlanner._edge', timeout)
    out = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5)
    assert out['status'] == 'search_budget'
    assert out['reason'] == 'future_reachability_search_budget'
    assert model.data.qpos == pytest.approx(before)
    assert model._closure_fraction == .3


@pytest.mark.parametrize('velocity', [(.01, 0., 0.), (-.02, 0., 0.),
                                      (0., .04, 0.), (0., -.04, 0.)])
def test_high_follow_translates_in_belt_direction_and_extends_close_and_lift(velocity):
    baseline_model, baseline_plan, _ = setup_model()
    baseline = check_moving_reachability(baseline_model, baseline_plan, velocity, 9.5)
    model, plan, visits = setup_model()
    original_plan = deepcopy(plan)
    out = check_moving_reachability(model, plan, velocity, 9.5,
                                   estimated_high_follow_s=.8)
    assert out['status'] == baseline['status'] == 'checked', out
    assert out['base_estimated_closure_delay_s'] == 9.5
    assert out['estimated_closure_delay_s'] == pytest.approx(10.3)
    assert out['estimated_alignment_delay_s'] == baseline['estimated_alignment_delay_s']
    assert out['estimated_high_follow_s'] == .8
    displacement = np.asarray(velocity)*.8
    assert np.asarray(out['future_close_tcp_m'])-baseline['future_close_tcp_m'] == pytest.approx(displacement)
    assert np.asarray(out['future_lift_tcp_m'])-baseline['future_lift_tcp_m'] == pytest.approx(displacement)
    # Halfway through the added segment the hand is still open and high,
    # while its XY has already moved beyond the old alignment endpoint.
    midpoint = np.array([.3, .1, .865])+np.asarray(velocity)*2.4
    assert any(np.linalg.norm(q[:3]-midpoint) < .001 and closure == 0.
               for q, closure in visits)
    assert plan == original_plan


def test_obstacle_only_in_high_follow_segment_is_checked_before_descent():
    collision = lambda q, closure: .395 < q[0] < .405 and q[2] > .8645 and closure == 0.
    baseline_model, baseline_plan, _ = setup_model(collision=collision)
    baseline = check_moving_reachability(baseline_model, baseline_plan, [.04, 0., 0.], 9.5)
    assert baseline['status'] == 'checked', baseline
    model, plan, _ = setup_model(collision=collision)
    before = model.data.qpos.copy()
    out = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5,
                                   estimated_high_follow_s=.8)
    assert out['status'] == 'search_failed'
    assert out['reason'] == 'future_high_follow_cad_or_joint_limit'
    assert out['stage'] == 'high_follow'
    assert model.data.qpos == pytest.approx(before)
    assert model._closure_fraction == .3


@pytest.mark.parametrize('handoff_z, travel_height, expected_z', [
    (.845, .05, .865), (.885, .05, .885), (.865, .08, .895),
    (.845, .03, .865), (.845, None, .865)])
def test_high_follow_height_covers_planned_travel_and_actual_handoff(handoff_z, travel_height, expected_z):
    model, plan, visits = setup_model()
    for row in plan['approach_joint_path']:
        row[2] = handoff_z
    plan['start_positions'][plan['joint_names'][2]] = handoff_z
    if travel_height is not None:
        plan['travel_height_over_grasp_tcp_m'] = travel_height
    out = check_moving_reachability(model, plan, [.04, 0., 0.], 9.5,
                                   estimated_high_follow_s=.8)
    assert out['status'] == 'checked', out
    assert out['high_follow_height_agv_m'] == pytest.approx(expected_z)
    assert any(abs(q[0]-.396) < .001 and abs(q[2]-expected_z) < .001 and closure == 0.
               for q, closure in visits)


def test_zero_follow_preserves_original_path_and_static_belt_skips_added_segment():
    for velocity in ([.04, 0., 0.], [0., 0., 0.]):
        model, plan, visits = setup_model()
        baseline = check_moving_reachability(model, plan, velocity, 9.5)
        expected_visits = [(q.copy(), closure) for q, closure in visits]
        visits.clear()
        requested = 0. if any(velocity) else .8
        out = check_moving_reachability(model, plan, velocity, 9.5,
                                       estimated_high_follow_s=requested)
        assert out['status'] == baseline['status'] == 'checked'
        assert out['estimated_high_follow_s'] == 0.
        assert out['requested_high_follow_s'] == requested
        assert out['estimated_closure_delay_s'] == 9.5
        assert out['future_close_tcp_m'] == baseline['future_close_tcp_m']
        assert out['checked_samples'] == baseline['checked_samples']
        assert len(visits) == len(expected_visits)
        for actual, expected in zip(visits, expected_visits):
            assert actual[0] == pytest.approx(expected[0])
            assert actual[1] == expected[1]


@pytest.mark.parametrize('duration', [-.1, 5.01, float('nan'), float('inf'), True, '0.8'])
def test_invalid_high_follow_duration_is_rejected_before_model_mutation(duration):
    model, plan, visits = setup_model()
    before = model.data.qpos.copy()
    with pytest.raises(ValueError, match='high follow duration'):
        check_moving_reachability(model, plan, [.04, 0., 0.], 9.5,
                                  estimated_high_follow_s=duration)
    assert visits == []
    assert model.data.qpos == pytest.approx(before)
