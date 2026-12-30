"""Top-down reference motion must not descend during lateral correction."""
from dataclasses import replace
import numpy as np
import pytest

from g1_move.conveyor_dynamic_grasp import DynamicGraspConfig, DynamicGraspPolicy
from g1_move.conveyor_predictive_grasp import predictive_grasp_config


def target(time=0., velocity=(0., 0., 0.)):
    velocity = np.array(velocity)
    point = np.array([.3, .1, .815]) + velocity*time
    return dict(ready=True, tcp_m=point, center_m=point.copy(), velocity_m_s=velocity)


def policy():
    return DynamicGraspPolicy(predictive_grasp_config(taught_height=True))


def test_current_predictive_mode_holds_height_until_xy_alignment():
    controller = policy()
    measured = np.array([.4, .1, .865])
    controller.begin_feedback_approach(0., measured, target()['tcp_m'])
    for i in range(1, 21):
        action = controller.step(i*.05, measured, 0., target())
        assert action['position_m'] == pytest.approx([.3, .1, .865])
        assert action['velocity_m_s'] == pytest.approx([0., 0., 0.])
        assert action['stage'] == 'approaching'
        assert not action['close_now']


@pytest.mark.parametrize('stage,height', [('approaching', .05), ('descending', .01)])
def test_alignment_resumes_descent_and_new_lateral_error_pauses_it(stage, height):
    # Exercise the already-entered descent in isolation; overhead preparation
    # is covered through the complete real config in overhead_alignment tests.
    controller = DynamicGraspPolicy(replace(predictive_grasp_config(taught_height=True),
                                            overhead_alignment_height_m=None))
    controller.begin_feedback_approach(0., [.3, .1, .815+height], target()['tcp_m'])
    controller.stage = stage
    first = controller.step(.05, [.3, .1, .815+height], 0., target())
    assert first['position_m'][2] < .815+height
    held_z = first['position_m'][2]
    # 15 mm is inside the old 25 mm descent window, but outside the existing
    # 10 mm alignment tolerance. Do not sweep down while correcting this.
    for t in [.1, .15]:
        action = controller.step(t, [.315, .1, held_z], 0., target())
        assert action['position_m'][2] == pytest.approx(held_z)
        assert action['velocity_m_s'][2] == 0.
        assert not action['close_now']
    controller.step(.2, [.3, .1, held_z], 0., target())
    action = controller.step(.25, [.3, .1, held_z], 0., target())
    assert action['position_m'][2] < held_z


@pytest.mark.parametrize('velocity', [(0., .04, 0.), (0., -.04, 0.), (.04, 0., 0.)])
def test_vertical_approach_is_relative_to_moving_target_and_preserves_belt_feedforward(velocity):
    controller = policy()
    controller.begin_feedback_approach(0., [.3, .1, .865], target()['tcp_m'])
    moving = target(.05, velocity)
    measured = moving['tcp_m'] + [0., 0., .05]
    action = controller.step(.05, measured, 0., moving)
    assert action['position_m'][2] == pytest.approx(.865)
    assert action['velocity_m_s'] == pytest.approx(velocity)
    moving = target(.1, velocity)
    measured = moving['tcp_m'] + [0., 0., .05]
    action = controller.step(.1, measured, 0., moving)
    assert action['position_m'][:2] == pytest.approx(moving['tcp_m'][:2])
    assert action['position_m'][2] == pytest.approx(.8625)
    assert action['velocity_m_s'] == pytest.approx([velocity[0], velocity[1], -.05])
    assert moving['velocity_m_s'] == pytest.approx(velocity)


def test_large_orientation_error_or_lateral_catchup_does_not_lower_reference():
    controller = policy()
    controller.begin_feedback_approach(0., [.3, .1, .865], target()['tcp_m'])
    action = controller.step(.05, [.3, .1, .865], .3, target())
    assert action['position_m'][2] == pytest.approx(.865)
    action = controller.step(.1, [.305, .1, .865], 0., target())
    assert action['position_m'][2] == pytest.approx(.865)


@pytest.mark.parametrize('measured_z', [.80, .83])
def test_xy_aligned_close_keeps_original_z_residual_policy(measured_z):
    controller = policy()
    controller.stage = 'descending'
    controller.height = 0.
    measured = [.3, .1, measured_z]
    controller.last_tick = 0.
    controller.last_tcp = np.array(measured)
    action = controller.step(.05, measured, 0., target())
    assert action['close_now']
    assert action['position_m'][2] == pytest.approx(.815)


def test_legacy_mode_keeps_previous_concurrent_transition():
    controller = DynamicGraspPolicy(DynamicGraspConfig(pregrasp_height_m=.01,
        descent_speed_m_s=.05, horizontal_alignment_only=True))
    controller.begin_feedback_approach(0., [.4, .1, .865], target()['tcp_m'])
    action = controller.step(.05, [.4, .1, .865], 0., target())
    assert action['position_m'][2] == pytest.approx(.8625)


@pytest.mark.parametrize('stage', ['approaching', 'descending'])
@pytest.mark.parametrize('speed_scale', [1., 3.])
@pytest.mark.parametrize('velocity', [(0., 0., 0.), (.01, -.01, .006)])
def test_terminal_descent_tick_stops_relative_z_feedforward_without_delaying_close(
        stage, speed_scale, velocity):
    cfg = replace(predictive_grasp_config(taught_height=True, speed_scale=speed_scale),
                  overhead_alignment_height_m=None)
    controller = DynamicGraspPolicy(cfg)
    floor = cfg.pregrasp_height_m if stage == 'approaching' else cfg.close_height_m
    dt = .0625
    controller.stage = stage
    controller.height = floor+1.5*cfg.descent_speed_m_s*dt
    controller._feedback_approach_active = stage == 'approaching'
    controller.last_tick = 0.
    controller.last_tcp = target()['tcp_m']+[0., 0., controller.height]

    for tick in (1, 2):
        moving = target(tick*dt, velocity)
        # Follow the preceding position command, including the target's
        # current translation; do not bypass the policy's descent scheduling.
        measured = moving['tcp_m']+[0., 0., controller.height]
        action = controller.step(tick*dt, measured, 0., moving)
        assert action['position_m'][:2] == pytest.approx(moving['tcp_m'][:2])
        assert action['velocity_m_s'][:2] == pytest.approx(velocity[:2])
        assert not action['close_now']
        if tick == 1:
            assert controller.height > floor
            assert action['velocity_m_s'][2] == pytest.approx(
                velocity[2]-cfg.descent_speed_m_s)
        else:
            assert controller.height == floor
            assert action['position_m'][2] == pytest.approx(moving['tcp_m'][2]+floor)
            # At the floor, a stale negative ramp velocity would command
            # motion below the just-issued position endpoint.
            assert action['velocity_m_s'][2] == pytest.approx(velocity[2])

    moving = target(3*dt, velocity)
    action = controller.step(3*dt, moving['tcp_m']+[0., 0., floor], 0., moving)
    if stage == 'descending':
        # Preserve the existing first-endpoint-command rule, with closure on
        # the very next eligible tick and no newly introduced settling wait.
        assert action['close_now']
        assert action['stage'] == 'closing'
        assert action['velocity_m_s'] == pytest.approx(velocity)
    else:
        assert action['stage'] == 'descending'
        assert action['position_m'][2] < moving['tcp_m'][2]+floor
        assert action['velocity_m_s'][2] < velocity[2]


def test_legacy_transition_terminal_tick_keeps_existing_feedforward():
    cfg = DynamicGraspConfig(pregrasp_height_m=.01, descent_speed_m_s=.05,
                             horizontal_alignment_only=True)
    controller = DynamicGraspPolicy(cfg)
    dt = .0625
    initial = target()['tcp_m']+[0., 0., cfg.pregrasp_height_m+.5*cfg.descent_speed_m_s*dt]
    controller.begin_feedback_approach(0., initial, target()['tcp_m'])
    action = controller.step(dt, initial, 0., target())
    assert controller.height == cfg.pregrasp_height_m
    assert action['velocity_m_s'][2] == pytest.approx(-.5*cfg.descent_speed_m_s)


@pytest.mark.parametrize('velocity', [(0., 0., 0.), (.04, 0., 0.), (0., -.04, 0.)])
def test_top_down_sequence_closes_with_only_belt_velocity_then_lifts(velocity):
    controller = policy()
    position = np.array([.3, .1, .865])
    controller.begin_feedback_approach(0., position, target()['tcp_m'])
    closed = False
    for i in range(1, 100):
        # An ideal follower plus this cycle's moving-belt translation. The
        # controller itself must schedule the descent, closure and lift.
        position = position + np.asarray(velocity)*.05
        action = controller.step(i*.05, position, 0., target(i*.05, velocity),
                                 closure_ready=closed)
        position = np.asarray(action['position_m']).copy()
        if action['close_now']:
            closed = True
        if action['stage'] == 'closing':
            assert action['velocity_m_s'] == pytest.approx(velocity)
            assert action['position_m'][2] == pytest.approx(.815)
        if action['stage'] == 'lifting':
            assert closed
            break
    assert closed and action['stage'] == 'lifting'
