"""Measured moving-target descent must catch up before the hand closes."""

from dataclasses import replace

import numpy as np
import pytest

from g1_move.conveyor_dynamic_grasp import DynamicGraspConfig, DynamicGraspPolicy


PERIOD_S = .05
BELT_SPEED_M_S = .015


def target(now, speed=BELT_SPEED_M_S):
    position = np.array([.38 + speed * now, .12, .815])
    velocity = np.array([speed, 0., 0.])
    return dict(ready=True, tcp_m=position, center_m=position.copy(),
                velocity_m_s=velocity)


def config():
    return DynamicGraspConfig(
        period_s=PERIOD_S,
        pregrasp_height_m=.01,
        descent_speed_m_s=.05,
        position_tolerance_m=.02,
        close_position_tolerance_m=.02,
        relative_speed_tolerance_m_s=.02,
        alignment_s=.05,
        horizontal_alignment_only=True,
        vertical_approach=True,
        hold_position_during_close=True,
        overhead_alignment_height_m=.08,
        moving_follow_s=1.,
    )


def tracked_config():
    return replace(config(),
        max_close_height_above_target_m=.015,
        moving_descent_catchup_gain_s_inv=2.,
        moving_descent_catchup_max_m_s=.006,
        moving_close_along_tolerance_m=.005,
        moving_close_relative_speed_ratio=None,
        moving_close_alignment_s=.05,
        moving_capture_lead_s=.3,
        moving_capture_lead_max_m=.006,
        moving_capture_ramp_s=.5,
        moving_descent_xy_tolerance_m=.02,
        moving_descent_cross_tolerance_m=.01,
        moving_capture_timeout_s=15.)


def descending_policy(cfg, *, height=0.):
    policy = DynamicGraspPolicy(cfg)
    policy.stage = 'descending'
    policy.height = height
    policy._overhead_pending = False
    policy._moving_follow_complete = True
    return policy


def step_with_error(policy, now, speed, along_error_m, *, measured_speed=None,
                    height=0.):
    """Positive along_error_m means the measured TCP is ahead of the cube."""
    moving = target(now, speed)
    direction = np.sign(speed)
    measured = moving['tcp_m'].copy()
    measured[0] += direction * along_error_m
    measured[2] += height
    if measured_speed is None:
        measured_speed = speed
    if policy.last_tick is None:
        policy.last_tick = now - PERIOD_S
        policy.last_tcp = measured - np.array([measured_speed * PERIOD_S, 0., 0.])
    return policy.step(now, measured, 0., moving)


@pytest.mark.parametrize('speed', [BELT_SPEED_M_S, -BELT_SPEED_M_S])
def test_behind_error_adds_bounded_monotone_feedforward_in_both_directions(speed):
    # Isolate the catch-up term from the separately bounded lead-ramp rate.
    cfg = replace(tracked_config(), moving_capture_lead_s=0.,
                  moving_capture_lead_max_m=0., moving_capture_timeout_s=None)
    extras = []
    for behind_m in (.001, .002, .004, .012):
        policy = descending_policy(cfg, height=.01)
        action = step_with_error(policy, .05, speed, -behind_m, height=.01)
        extra = np.sign(speed) * (action['velocity_m_s'][0] - speed)
        extras.append(extra)
        assert 0. < extra <= cfg.moving_descent_catchup_max_m_s + 1e-12
        assert action['velocity_m_s'][1] == pytest.approx(0.)
    assert extras == sorted(extras)
    assert extras[0] < extras[-1]
    assert extras[-1] < cfg.moving_descent_catchup_max_m_s
    # The first tick is deliberately smoothed; sustained lag approaches the
    # configured ceiling without ever commanding more than it.
    policy = descending_policy(cfg, height=.01)
    for tick in range(1, 31):
        action = step_with_error(policy, tick * PERIOD_S, speed, -.012, height=.01)
        extra = np.sign(speed) * (action['velocity_m_s'][0] - speed)
        assert 0. < extra <= cfg.moving_descent_catchup_max_m_s + 1e-12
    assert extra > .95 * cfg.moving_descent_catchup_max_m_s


@pytest.mark.parametrize('speed', [BELT_SPEED_M_S, -BELT_SPEED_M_S])
def test_ahead_of_target_does_not_accelerate_along_belt(speed):
    policy = descending_policy(tracked_config(), height=.01)
    action = step_with_error(policy, .05, speed, .004, height=.01)
    extra = np.sign(speed) * (action['velocity_m_s'][0] - speed)
    assert extra <= 1e-12


def test_catchup_starts_during_measured_height_transition_not_only_final_centimeter():
    policy = DynamicGraspPolicy(tracked_config())
    policy.begin_feedback_approach(0., target(0.)['tcp_m'] + [0., 0., .08], target(0.)['tcp_m'])
    # The high follow has finished; the actual run spent six seconds in this
    # approaching/height-transition state before entering descending.
    policy._overhead_pending = False
    policy._moving_follow_complete = True
    moving = target(.05)
    measured = moving['tcp_m'] + [-.01, 0., .08]
    action = policy.step(.05, measured, 0., moving)
    assert action['stage'] == 'approaching'
    assert action['moving_descent_catchup_m_s'] > 0.
    assert action['velocity_m_s'][0] > BELT_SPEED_M_S


def test_committed_descent_uses_position_and_orientation_without_noisy_speed_gate():
    cfg = replace(tracked_config(), relative_speed_tolerance_m_s=.004)
    policy = DynamicGraspPolicy(cfg)
    start = target(0.)['tcp_m'] + [0., 0., .08]
    policy.begin_feedback_approach(0., start, target(0.)['tcp_m'])
    policy._overhead_pending = False
    policy._moving_follow_complete = True
    moving = target(.05)
    measured = moving['tcp_m'] + [-.006, 0., .08]
    policy.last_tcp = measured.copy()  # Zero measured XY speed: old speed gate fails.
    action = policy.step(.05, measured, 0., moving)
    assert action['stage'] == 'approaching'
    assert action['position_m'][2] < moving['tcp_m'][2]+.08
    assert not action['vertical_descent_paused']

    blocked = DynamicGraspPolicy(cfg)
    blocked.begin_feedback_approach(0., start, target(0.)['tcp_m'])
    blocked._overhead_pending = False
    blocked._moving_follow_complete = True
    cross = moving['tcp_m'] + [0., .011, .08]
    blocked.last_tcp = cross.copy()
    action = blocked.step(.05, cross, 0., moving)
    assert action['position_m'][2] == pytest.approx(moving['tcp_m'][2]+.08)
    assert action['vertical_descent_paused']


def test_one_long_tick_does_not_satisfy_moving_close_stability():
    policy = descending_policy(tracked_config())
    first = step_with_error(policy, .20, BELT_SPEED_M_S, -.002)
    assert first['stage'] == 'descending'
    assert not first['close_now']


@pytest.mark.parametrize('speed', [BELT_SPEED_M_S, -BELT_SPEED_M_S,
                                    .04, -.04])
def test_capture_lead_points_forward_in_both_directions_and_is_distance_capped(speed):
    policy = descending_policy(tracked_config(), height=.01)
    policy._moving_capture_started_at = 0.
    action = step_with_error(policy, .5, speed, 0., height=.01)
    expected = min(abs(speed)*.3, .006)
    assert action['moving_capture_lead_m'] == pytest.approx(expected)
    assert action['position_m'][0] - target(.5, speed)['tcp_m'][0] == pytest.approx(
        np.sign(speed)*expected)
    assert action['velocity_m_s'][0] == pytest.approx(speed)


def test_capture_lead_ramps_without_target_or_velocity_step():
    policy = descending_policy(tracked_config(), height=.01)
    goal = BELT_SPEED_M_S*.3
    samples = []
    for tick in range(1, 12):
        now = tick*PERIOD_S
        action = step_with_error(policy, now, BELT_SPEED_M_S, 0., height=.03)
        assert not action['close_now']  # Still 30 mm above the enclosure.
        samples.append(action)
    leads = [a['moving_capture_lead_m'] for a in samples]
    assert leads[0] == pytest.approx(0.)
    assert leads[-1] == pytest.approx(goal)
    assert all(0. <= a <= b <= goal+1e-12 for a, b in zip(leads, leads[1:]))
    # Smoothstep starts and ends at the belt feedforward velocity.
    assert samples[0]['velocity_m_s'][0] == pytest.approx(BELT_SPEED_M_S)
    assert samples[-1]['velocity_m_s'][0] == pytest.approx(BELT_SPEED_M_S)
    assert max(a['velocity_m_s'][0] for a in samples) < BELT_SPEED_M_S+.014


def test_stationary_descent_keeps_the_existing_reference_and_close_sequence():
    baseline = descending_policy(config())
    tracked = descending_policy(tracked_config())
    for now in (.05, .10, .15, .20):
        old = step_with_error(baseline, now, 0., 0.)
        new = step_with_error(tracked, now, 0., 0.)
        assert new['stage'] == old['stage']
        assert new['close_now'] == old['close_now']
        assert new['position_m'] == pytest.approx(old['position_m'])
        assert new['velocity_m_s'] == pytest.approx(old['velocity_m_s'])
        if old['close_now']:
            break
    assert old['close_now']


@pytest.mark.parametrize('speed', [BELT_SPEED_M_S, -BELT_SPEED_M_S])
@pytest.mark.parametrize('along_error_m', [-.012, .012])
def test_moving_close_rejects_excessive_behind_or_ahead_of_capture_point(
        speed, along_error_m):
    policy = descending_policy(tracked_config())
    for now in (.05, .10, .15, .20, .25):
        action = step_with_error(policy, now, speed, along_error_m)
        assert action['stage'] == 'descending'
        assert not action['close_now']


@pytest.mark.parametrize('speed', [BELT_SPEED_M_S, -BELT_SPEED_M_S])
def test_measured_speed_mismatch_is_diagnostic_and_does_not_block_capture(speed):
    policy = descending_policy(tracked_config())
    measured_speed = speed * .2
    for tick in range(1, 6):
        now = tick * PERIOD_S
        moving = target(now, speed)
        measured = moving['tcp_m'].copy()
        measured[0] -= (speed-measured_speed)*now
        if tick <= 3:
            measured[2] += .02  # No early close while above the height gate.
        if policy.last_tick is None:
            policy.last_tick = 0.
            policy.last_tcp = target(0., speed)['tcp_m'].copy()
        action = policy.step(now, measured, 0., moving)
        if tick <= 3:
            assert not action['close_now']
    assert action['moving_close_relative_speed_m_s'] > (
        abs(speed) * .5)
    assert action['close_now']
    assert action['stage'] == 'closing'


@pytest.mark.parametrize('speed', [BELT_SPEED_M_S, -BELT_SPEED_M_S])
def test_moving_close_needs_only_short_position_alignment_after_final_z_command(speed):
    policy = descending_policy(tracked_config())
    first = step_with_error(policy, .05, speed, 0.)
    assert first['stage'] == 'descending'
    assert not first['close_now']
    action = step_with_error(policy, .10, speed, 0.)
    assert action['close_now']
    assert action['stage'] == 'closing'


@pytest.mark.parametrize('speed', [BELT_SPEED_M_S, -BELT_SPEED_M_S])
def test_cross_belt_drift_blocks_capture_even_when_along_belt_is_aligned(speed):
    policy = descending_policy(tracked_config())
    for now in (.05, .10, .15, .20, .25):
        moving = target(now, speed)
        measured = moving['tcp_m'].copy()
        measured[1] += .011
        action = policy.step(now, measured, 0., moving)
        assert action['moving_capture_cross_error_m'] == pytest.approx(.011)
        assert action['stage'] == 'descending'
        assert not action['close_now']


def test_capture_timeout_is_bounded_and_reports_position_errors():
    cfg = tracked_config()
    policy = descending_policy(cfg, height=.01)
    first = step_with_error(policy, .05, BELT_SPEED_M_S, -.012, height=.08)
    assert first['stage'] == 'descending'
    assert not first['close_now']
    policy.last_tick = .05+cfg.moving_capture_timeout_s
    policy.last_tcp = target(policy.last_tick)['tcp_m'] + [-.012, 0., .08]
    with pytest.raises(RuntimeError, match='随带下降/抓取窗口超时.*沿带误差.*横向误差.*高度差'):
        policy.step(policy.last_tick+.05,
            target(policy.last_tick+.05)['tcp_m']+[-.012, 0., .08],
            0., target(policy.last_tick+.05))
