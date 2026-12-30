"""Stopped-belt checks preserve the taught top-down clearance and close band.

Pure policy replay only: no device connection, planner or robot model.
"""
from dataclasses import asdict
import math

import numpy as np
import pytest

from g1_move.conveyor_dynamic_grasp import DynamicGraspConfig, DynamicGraspPolicy
from g1_move.conveyor_predictive_grasp import predictive_grasp_config


def target(now=0., speed=0.):
    point = np.array([.4 + speed*now, .1, .815])
    return dict(ready=True, tcp_m=point, center_m=point.copy(),
                velocity_m_s=np.array([speed, 0., 0.]))


def taught_policy(moving=False):
    return DynamicGraspPolicy(predictive_grasp_config(
        taught_height=True, moving_target=moving, overhead_height_m=.08))


def descend_policy(moving=False, height=0.):
    policy = taught_policy(moving)
    policy.stage, policy.height = 'descending', height
    policy._overhead_pending = False
    policy._moving_follow_complete = True
    return policy


def step(policy, now, *, speed=0., height=0., rotation=0.):
    observed = target(now, speed)
    measured = observed['tcp_m'] + [0., 0., height]
    if policy.last_tick is None:
        policy.last_tick = now-.05
        policy.last_tcp = measured-observed['velocity_m_s']*.05
    return policy.step(now, measured, rotation, observed)


def test_stopped_belt_keeps_eight_cm_clearance_before_xy_alignment_and_descent():
    policy = taught_policy()
    policy.begin_feedback_approach(0., [.36, .1, .827], target()['tcp_m'])
    # This height satisfied the former forced 5 cm static clearance. It must
    # now recover the requested 8 cm before making the lateral correction.
    action = policy.step(.05, [.36, .1, .867], 0., target())
    assert action['overhead_alignment_phase'] == 'raising'
    assert action['position_m'] == pytest.approx([.36, .1, .895])
    assert not action['close_now']
    action = policy.step(.10, [.36, .1, .895], 0., target())
    assert action['overhead_alignment_phase'] == 'aligning_xy'
    assert action['position_m'] == pytest.approx([.4, .1, .895])
    # A settled high pose completes alignment; only a subsequent cycle may
    # lower the reference. The preceding lateral jump is not settled speed.
    policy.step(.15, [.4, .1, .895], 0., target())
    aligned = policy.step(.20, [.4, .1, .895], 0., target())
    assert aligned['position_m'][2] == pytest.approx(.895)
    down = policy.step(.25, [.4, .1, .895], 0., target())
    assert down['position_m'][2] < .895
    assert not down['close_now']


@pytest.mark.parametrize('moving', [False, True])
def test_recorded_high_close_is_rejected_but_four_mm_residual_can_close(moving):
    policy = descend_policy(moving)
    speed = .015 if moving else 0.
    for tick in range(1, 7):
        action = step(policy, tick*.05, speed=speed, height=.0077)
        assert not action['close_now']
        assert action['close_block_reason'] == 'measured_height_too_high'
        assert action['position_m'][2] == pytest.approx(.815)
    # Keep the final reference fixed, and let real measured height converge.
    for tick in range(7, 11):
        action = step(policy, tick*.05, speed=speed, height=.004)
        if action['close_now']:
            break
    assert action['close_now']
    assert action['position_m'][2] == pytest.approx(.815)


@pytest.mark.parametrize('moving', [False, True])
@pytest.mark.parametrize('phase', ['feedback_transition', 'final_descent'])
def test_orientation_error_pauses_lowering_then_recovers(moving, phase):
    speed = .015 if moving else 0.
    if phase == 'feedback_transition':
        policy = taught_policy(moving)
        policy.begin_feedback_approach(0., target()['tcp_m']+[0., 0., .08], target()['tcp_m'])
        # Replay after high alignment/follow has completed, with attitude
        # subsequently disturbed during the height transition.
        policy._overhead_pending = False
        policy._moving_follow_complete = True
        height = .08
    else:
        policy = descend_policy(moving, .01)
        height = .01
    for tick in range(1, 5):
        action = step(policy, tick*.05, speed=speed, height=height,
                      rotation=math.radians(10.1))
        assert action['position_m'][2] == pytest.approx(.815+height)
        assert action['vertical_descent_paused']
        assert not action['close_now']
    action = step(policy, .25, speed=speed, height=height, rotation=math.radians(1.))
    assert action['position_m'][2] < .815+height
    assert not action['vertical_descent_paused']


@pytest.mark.parametrize('moving', [False, True])
def test_orientation_error_prevents_close_at_final_height_then_recovers(moving):
    policy = descend_policy(moving)
    speed = .015 if moving else 0.
    for tick in range(1, 5):
        action = step(policy, tick*.05, speed=speed, height=.004,
                      rotation=math.radians(10.1))
        assert not action['close_now']
        assert action['close_block_reason'] == 'orientation_error'
        assert action['position_m'][2] == pytest.approx(.815)
    for tick in range(5, 10):
        action = step(policy, tick*.05, speed=speed, height=.004, rotation=math.radians(1.))
        if action['close_now']:
            break
    assert action['close_now']


def test_moving_success_profile_is_unchanged_and_motion_only_terms_stay_disabled_at_rest():
    expected = DynamicGraspConfig(
        close_position_tolerance_m=.02, pregrasp_height_m=.01, close_height_m=0.,
        descent_speed_m_s=.175, lift_duration_s=2.5/3.5, alignment_s=.05,
        horizontal_alignment_only=True, vertical_approach=True,
        overhead_alignment_height_m=.08, descent_reference_lead_m=.01,
        max_close_height_above_target_m=.005, moving_follow_s=1.,
        moving_descent_catchup_gain_s_inv=1.5, moving_descent_catchup_max_m_s=.005,
        moving_close_along_tolerance_m=.005, moving_close_relative_speed_ratio=None,
        moving_close_alignment_s=.05, moving_capture_lead_s=.3,
        moving_capture_lead_max_m=.006, moving_descent_xy_tolerance_m=.02,
        moving_descent_cross_tolerance_m=.01, moving_capture_timeout_s=15.,
        hold_position_during_close=True, hold_planned_height_during_close=True, hold_s=0.)
    actual = predictive_grasp_config(True, speed_scale=3.5, moving_target=True,
                                    overhead_height_m=.08)
    assert asdict(actual) == pytest.approx(asdict(expected))
    static = predictive_grasp_config(True, speed_scale=3.5, moving_target=False,
                                    overhead_height_m=.08)
    assert static.moving_follow_s == static.moving_capture_lead_s == 0.
    assert static.moving_descent_catchup_gain_s_inv == 0.
    assert static.moving_close_along_tolerance_m is None
    assert static.moving_descent_xy_tolerance_m is None
    assert static.moving_capture_timeout_s is None


def test_legacy_non_taught_configuration_is_unchanged():
    expected = DynamicGraspConfig(close_position_tolerance_m=.02,
        pregrasp_height_m=.04, close_height_m=.01, descent_speed_m_s=.025,
        lift_duration_s=2.5, alignment_s=.15, hold_position_during_close=True, hold_s=0.)
    for moving in (False, True):
        assert asdict(predictive_grasp_config(False, moving_target=moving,
                      overhead_height_m=.08)) == asdict(expected)
