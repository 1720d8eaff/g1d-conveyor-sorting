"""Moving capture must visibly pursue and follow above the block before descent."""
from dataclasses import asdict, replace
import numpy as np
import pytest

from g1_move.conveyor_dynamic_grasp import DynamicGraspConfig, DynamicGraspPolicy
from g1_move.conveyor_predictive_grasp import predictive_grasp_config


ORIGIN = np.array([.3, .1, .815])


def target(now=0., velocity=(0., -.0132, 0.)):
    velocity = np.asarray(velocity, dtype=float)
    point = ORIGIN + velocity*now
    return dict(ready=True, tcp_m=point, center_m=point.copy(), velocity_m_s=velocity)


def controller(velocity=(0., -.0132, 0.), *, speed_scale=3., moving=True):
    policy = DynamicGraspPolicy(predictive_grasp_config(
        taught_height=True, speed_scale=speed_scale, moving_target=moving))
    policy.begin_feedback_approach(0., ORIGIN+[0., 0., .05], ORIGIN)
    return policy


def run_ideal(moving, velocity, speed_scale=3.):
    policy = controller(velocity, speed_scale=speed_scale, moving=moving)
    position = ORIGIN+[0., 0., .05]
    events = []
    closed = False
    for tick in range(1, 160):
        now = tick*.05
        position = position+np.asarray(velocity)*.05
        action = policy.step(now, position, 0., target(now, velocity), closure_ready=closed)
        events.append((now, action))
        position = action['position_m'].copy()
        closed |= action['close_now']
        if action['stage'] == 'lifting':
            return events
    pytest.fail('Ideal follower did not reach lift')


def test_moving_follow_is_explicit_taught_only_and_unscaled_wall_clock():
    for taught in (False, True):
        implicit = predictive_grasp_config(taught_height=taught)
        explicit = predictive_grasp_config(taught_height=taught, moving_target=False)
        assert asdict(implicit) == asdict(explicit)
        assert implicit.moving_follow_s == 0.
    assert predictive_grasp_config(moving_target=True).moving_follow_s == 0.
    for speed in (1., 2., 3.):
        config = predictive_grasp_config(taught_height=True, speed_scale=speed, moving_target=True)
        baseline = predictive_grasp_config(taught_height=True, speed_scale=speed)
        assert config.moving_follow_s == 1.
        assert config.moving_follow_relative_speed_ratio == .35
        assert config.moving_descent_catchup_gain_s_inv == 1.5
        assert config.moving_descent_catchup_max_m_s == .005
        assert config.moving_close_along_tolerance_m == .005
        assert config.moving_close_relative_speed_ratio is None
        assert config.moving_close_alignment_s == .05
        assert config.moving_capture_lead_s == .3
        assert config.moving_capture_lead_max_m == .006
        assert config.moving_capture_ramp_s == .5
        assert config.moving_descent_xy_tolerance_m == .02
        assert config.moving_descent_cross_tolerance_m == .01
        assert config.moving_capture_timeout_s == 15.
        assert config.max_close_height_above_target_m == .005
        assert asdict(replace(config, moving_follow_s=0.,
            moving_descent_catchup_gain_s_inv=0., moving_descent_catchup_max_m_s=0.,
            moving_close_along_tolerance_m=None, moving_close_relative_speed_ratio=None,
            moving_close_alignment_s=None, moving_capture_lead_s=0.,
            moving_capture_lead_max_m=0., moving_descent_xy_tolerance_m=None,
            moving_descent_cross_tolerance_m=None,
            moving_capture_timeout_s=None,
            max_close_height_above_target_m=.015)) == asdict(baseline)


@pytest.mark.parametrize('height_residual_m', [.0003, -.0001, .005])
def test_moving_taught_height_waits_at_fixed_endpoint_until_measured_close_height(height_residual_m):
    config = predictive_grasp_config(taught_height=True, moving_target=True)
    assert config.max_close_height_above_target_m == .005
    assert config.moving_capture_timeout_s == 15.
    assert predictive_grasp_config(taught_height=True).max_close_height_above_target_m == .015
    assert predictive_grasp_config(taught_height=False, moving_target=True).max_close_height_above_target_m is None

    policy = DynamicGraspPolicy(config)
    policy.stage, policy.height = 'descending', 0.
    policy._overhead_pending = False
    policy._moving_follow_complete = True
    policy._moving_capture_started_at = 0.
    capture_lead_m = abs(target()['velocity_m_s'][1]) * config.moving_capture_lead_s

    def step(now, z_residual_m):
        moving = target(now)
        measured = moving['tcp_m'].copy()
        measured[1] -= capture_lead_m
        measured[2] += z_residual_m
        return policy.step(now, measured, 0., moving)

    # The missed 10:11 trial closed 6 mm high. The fixed terminal Z remains
    # commanded while fresh measured feedback is still above the 5 mm window.
    for tick in range(1, 5):
        action = step(1. + tick * .05, .006)
        assert not action['close_now']
        assert action['stage'] == 'descending'
        assert action['close_block_reason'] == 'measured_height_too_high'
        assert action['position_m'][2] == pytest.approx(ORIGIN[2])

    # Both user-confirmed successful heights (0.3 mm high and 0.1 mm low),
    # plus the new inclusive 5 mm boundary, remain eligible to close.
    for tick in range(5, 10):
        action = step(1. + tick * .05, height_residual_m)
        assert action['position_m'][2] == pytest.approx(ORIGIN[2])
        if action['close_now']:
            break
    assert action['close_now']
    assert action['close_vertical_error_m'] == pytest.approx(height_residual_m)


@pytest.mark.parametrize('velocity', [(0., -.0132, 0.), (0., .0132, 0.), (.0132, 0., 0.)])
def test_high_follow_lasts_one_second_before_descent(velocity):
    policy = controller(velocity)
    for tick in range(1, 22):
        now = tick*.05
        moving = target(now, velocity)
        action = policy.step(now, moving['tcp_m']+[0., 0., .05], 0., moving)
        assert action['position_m'] == pytest.approx(moving['tcp_m']+[0., 0., .05])
        assert action['velocity_m_s'] == pytest.approx(velocity)
        assert action['overhead_alignment_phase'] == 'following_target'
        assert action['stage'] == 'approaching'
        assert not action['close_now']
        if tick < 21:
            assert not action['moving_follow_complete']
            assert action['moving_follow_elapsed_s'] < 1.
    assert action['moving_follow_complete']
    assert action['moving_follow_elapsed_s'] == 1.
    assert action['moving_follow_speed_matched']
    moving = target(1.1, velocity)
    action = policy.step(1.1, moving['tcp_m']+[0., 0., .05], 0., moving)
    assert action['position_m'][2] < .865
    assert action['velocity_m_s'][2] < 0.
    assert action['moving_follow_complete']
    assert not action['moving_follow_active']


@pytest.mark.parametrize('speed_ratio', [0., -.4, 1.8])
def test_speed_mismatch_is_diagnostic_and_cannot_restart_the_timer(speed_ratio):
    velocity = np.array([0., -.0132, 0.])
    policy = controller(velocity)
    # All three relative speeds are below the old 2 cm/s acceptance bound.
    assert np.linalg.norm(velocity*(speed_ratio-1)) < .02
    for tick in range(1, 22):
        now = tick*.05
        measured = ORIGIN+velocity*speed_ratio*now+[0., 0., .05]
        action = policy.step(now, measured, 0., target(now, velocity))
        assert action['moving_follow_elapsed_s'] == pytest.approx(min(1., now-.05))
        assert action['moving_follow_complete'] == (tick == 21)
        assert action['position_m'][2] == pytest.approx(.865)
        assert not action['close_now']
    assert action['moving_follow_speed_matched'] is False
    # The expired timer does not bypass XY alignment. Rejoin the moving
    # target; descent then starts without another one-second dwell.
    for now in (1.1, 1.15, 1.2):
        moving = target(now, velocity)
        action = policy.step(now, moving['tcp_m']+[0., 0., .05], 0., moving)
    assert action['moving_follow_complete']
    assert action['position_m'][2] < .865


@pytest.mark.parametrize('fault', ['unavailable', 'pause', 'handoff'])
def test_explicit_interruption_restarts_the_one_second_segment(fault):
    policy = controller()
    for tick in range(1, 12):
        now = tick*.05
        moving = target(now)
        action = policy.step(now, moving['tcp_m']+[0., 0., .05], 0., moving)
    assert action['moving_follow_elapsed_s'] == pytest.approx(.5)
    now = .6
    moving = target(now)
    measured = moving['tcp_m']+[0., 0., .05]
    rotation = 0.
    if fault == 'unavailable': moving = dict(ready=False, reason='no_target')
    elif fault == 'pause': policy.pause_approach(now, measured)
    elif fault == 'handoff': policy.begin_feedback_approach(now, measured, moving['tcp_m'])
    if fault not in ('pause', 'handoff'):
        action = policy.step(now, measured, rotation, moving)
        assert action['moving_follow_elapsed_s'] == 0.
        assert not action['moving_follow_complete']
    for tick in range(13, 25):
        now = tick*.05
        moving = target(now)
        action = policy.step(now, moving['tcp_m']+[0., 0., .05], 0., moving)
        assert not action['moving_follow_complete']
        assert action['position_m'][2] == pytest.approx(.865)


@pytest.mark.parametrize('fault', ['xy', 'orientation', 'height'])
def test_pose_fluctuation_keeps_elapsed_time_but_cannot_force_misaligned_descent(fault):
    policy = controller()
    for tick in range(1, 23):
        now = tick*.05
        moving = target(now)
        measured = moving['tcp_m']+[0., 0., .05]
        rotation = 0.
        if tick >= 12:
            if fault == 'xy': measured[0] += .02
            elif fault == 'orientation': rotation = .3
            else: measured[2] -= .02
        action = policy.step(now, measured, rotation, moving)
        assert action['moving_follow_elapsed_s'] == pytest.approx(min(1., now-.05))
        assert action['position_m'][2] == pytest.approx(.865)
        assert not action['close_now']
    assert action['moving_follow_complete']
    for now in (1.15, 1.2, 1.25):
        moving = target(now)
        action = policy.step(now, moving['tcp_m']+[0., 0., .05], 0., moving)
    assert action['moving_follow_complete']
    assert action['position_m'][2] < .865


@pytest.mark.parametrize('periods', [[.2]*8, [.3]*6, [.05, .3, .15, .25, .05, .2, .1, .2]])
def test_slow_or_variable_samples_use_elapsed_time_without_waiting_forever(periods):
    policy = controller()
    now = 0.
    first = None
    completed_at = None
    for period in periods:
        now += period
        moving = target(now)
        action = policy.step(now, moving['tcp_m']+[0., 0., .05], 0., moving)
        first = now if first is None else first
        if action['moving_follow_complete']:
            completed_at = now
            assert 1.-1e-9 <= now-first <= 1.+max(periods)
            assert action['moving_follow_elapsed_s'] == 1.
            break
        assert action['position_m'][2] == pytest.approx(.865)
    assert completed_at is not None


def test_stalled_tick_cannot_satisfy_follow_by_time_alone():
    policy = controller()
    moving = target(.05)
    policy.step(.05, moving['tcp_m']+[0., 0., .05], 0., moving)
    with pytest.raises(ValueError, match='stalled'):
        policy.step(1., target(1.)['tcp_m']+[0., 0., .05], 0., target(1.))
    assert not policy._moving_follow_complete
    assert policy._moving_follow_elapsed_s == 0.


@pytest.mark.parametrize('value', [-1., 5.01, float('nan'), float('inf'), True, '0.8'])
def test_invalid_follow_duration_is_rejected(value):
    with pytest.raises(ValueError, match='duration'):
        DynamicGraspPolicy(replace(predictive_grasp_config(True), moving_follow_s=value))


@pytest.mark.parametrize('value', [0., 1., -.1, float('nan'), float('inf'), True])
def test_invalid_relative_speed_ratio_is_rejected(value):
    with pytest.raises(ValueError, match='speed ratio'):
        DynamicGraspPolicy(replace(predictive_grasp_config(True), moving_follow_relative_speed_ratio=value))


def test_follow_requires_high_vertical_mode_and_boolean_selection():
    with pytest.raises(ValueError, match='overhead'):
        DynamicGraspPolicy(DynamicGraspConfig(moving_follow_s=.8))
    for value in (None, 1, 'moving'):
        with pytest.raises(ValueError, match='boolean'):
            predictive_grasp_config(True, moving_target=value)


@pytest.mark.parametrize('speed_scale', [1., 3.])
def test_follow_adds_only_precontact_time_and_keeps_close_then_lift(speed_scale):
    velocity = [0., -.0132, 0.]
    old = run_ideal(False, velocity, speed_scale)
    new = run_ideal(True, velocity, speed_scale)
    old_close = next(now for now, action in old if action['close_now'])
    new_close = next(now for now, action in new if action['close_now'])
    # High follow adds one second. A short lead ramp may add one or two
    # control ticks, but the old 0.2 s speed-matching dwell is gone.
    assert 1.-.05-1e-9 <= new_close-old_close <= 1.1+.05+1e-9
    assert abs((new[-1][0]-new_close)-(old[-1][0]-old_close)) <= .05+1e-9
    assert .25-1e-9 <= new[-1][0]-new_close <= .3+1e-9
    for _, action in new:
        if action['stage'] == 'closing':
            assert action['position_m'][2] == pytest.approx(.815)
            assert action['velocity_m_s'] == pytest.approx(velocity)
            assert action['moving_follow_complete']
    assert new[-1][1]['stage'] == 'lifting'


def test_static_sequence_remains_identical_even_with_explicit_moving_option():
    # A stopped conveyor does not need to demonstrate nonexistent co-motion.
    old = run_ideal(False, [0., 0., 0.])
    new = run_ideal(True, [0., 0., 0.])
    assert len(old) == len(new)
    for (old_time, old_action), (new_time, new_action) in zip(old, new):
        assert old_time == new_time
        for key in ('stage', 'close_now', 'position_m', 'velocity_m_s'):
            if isinstance(old_action[key], np.ndarray):
                assert new_action[key] == pytest.approx(old_action[key])
            else:
                assert new_action[key] == old_action[key]


def test_encoder_tick_noise_does_not_extend_the_one_second_follow_phase():
    policy = controller()
    completed = False
    for tick in range(1, 24):
        now = tick*.05
        moving = target(now)
        # Alternating 0.6 mm position noise gives 2.4 cm/s instantaneous
        # relative velocity. It can pause actual descent but not the timer.
        measured = moving['tcp_m']+[.0006*(-1)**tick, 0., .05]
        action = policy.step(now, measured, 0., moving)
        completed |= action['moving_follow_complete']
        if completed:
            break
    assert completed
    assert now == pytest.approx(1.05)


@pytest.mark.parametrize('interruption', ['unavailable', 'pause'])
def test_interruption_after_follow_completes_rearms_follow_before_descending(interruption):
    policy = controller()
    for tick in range(1, 22):
        moving = target(tick*.05)
        action = policy.step(tick*.05, moving['tcp_m']+[0., 0., .05], 0., moving)
    assert action['moving_follow_complete']
    position = target(1.1)['tcp_m']+[0., 0., .05]
    if interruption == 'pause':
        policy.pause_approach(1.1, position)
    else:
        policy.step(1.1, position, 0., dict(ready=False, reason='interrupted'))
    moving = target(1.15)
    action = policy.step(1.15, moving['tcp_m']+[0., 0., .05], 0., moving)
    assert not action['moving_follow_complete']
    assert action['moving_follow_elapsed_s'] == 0.
    assert action['position_m'][2] == pytest.approx(.865)
    assert action['overhead_alignment_phase'] == 'following_target'


def test_direct_step_cannot_bypass_required_high_follow_without_explicit_handoff():
    policy = DynamicGraspPolicy(predictive_grasp_config(True, moving_target=True))
    for tick in range(1, 7):
        now = tick*.05
        moving = target(now)
        # A direct user of the pure policy may omit the Cartesian handoff.
        # Even with measured XY at the target, it cannot close near the block
        # without first completing the required high follow.
        action = policy.step(now, moving['tcp_m']+[0., 0., .01], 0., moving)
        assert action['overhead_alignment_phase'] == 'raising'
        assert action['position_m'][2] == pytest.approx(.865)
        assert not action['close_now']
        assert action['stage'] == 'approaching'
        assert not action['moving_follow_complete']
