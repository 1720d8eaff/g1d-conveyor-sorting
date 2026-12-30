"""Keep lateral correction above the block despite measured path bias."""
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
from g1_move.conveyor_grasp_planner import JointPathFollower
from g1_move.conveyor_predictive_grasp import predictive_grasp_config
from g1_move.joints import LEFT_JOINTS


def target(t=0., velocity=(0., 0., 0.)):
    v = np.asarray(velocity)
    p = np.array([.4, .1, .815])+v*t
    return dict(ready=True, tcp_m=p, center_m=p.copy(), velocity_m_s=v)


def follower_inputs():
    path = [[.3, .1, .90, 0., 0., 0., 0.],
            [.3, .1, .98, 0., 0., 0., 0.],
            [.4, .1, .865, 0., 0., 0., 0.]]
    plan = dict(status='planned', approach_joint_path=path,
                target_position_m=[.4, .1, .815], joint_names=list(LEFT_JOINTS),
                feedback_approach=True, feedback_handoff_position_m=[.4, .1, .865])
    model = SimpleNamespace(joint_names=list(LEFT_JOINTS),
        observe=lambda p: dict(position_m=np.array([p[n] for n in LEFT_JOINTS[:3]])),
        propose_joint_step=lambda p, waypoint, dt, command: dict(blocked=False, positions=waypoint))
    return plan, model


def joints(x, z):
    return dict(zip(LEFT_JOINTS, [x, .1, z, 0., 0., 0., 0.]))


def test_coarse_path_hands_off_before_four_cm_bias_reaches_low_endpoint():
    plan, model = follower_inputs()
    follower = JointPathFollower(plan, overhead_handoff_margin_m=.01)
    # The initial local raise still follows its complete checked path.
    assert follower.step(model, joints(.3, .86), joints(.3, .90), .05, plan['target_position_m']) is not None
    assert not follower.finished
    assert follower.step(model, joints(.3, .94), joints(.3, .98), .05, plan['target_position_m']) is not None
    # During the final traverse the physical TCP nears the overhead height,
    # while the nominal writer still has 5 cm of its path left to run.
    assert follower.step(model, joints(.35, .875), joints(.35, .915), .05, plan['target_position_m']) is None
    assert follower.finished
    assert follower.handoff_reason == 'measured_overhead_height'


def test_legacy_follower_still_finishes_nominal_path():
    plan, model = follower_inputs()
    follower = JointPathFollower(plan)
    follower.step(model, joints(.3, .94), joints(.3, .98), .05, plan['target_position_m'])
    assert follower.step(model, joints(.35, .875), joints(.35, .915), .05, plan['target_position_m']) is not None
    assert not follower.finished


def test_moving_handoff_waits_for_measured_xy_and_hand_orientation():
    plan, model = follower_inputs()
    plan['target_rotation'] = np.eye(3).tolist()
    measured_rotation = [np.eye(3)]
    model.observe = lambda p: dict(
        position_m=np.array([p[n] for n in LEFT_JOINTS[:3]]),
        rotation=measured_rotation[0])
    follower = JointPathFollower(plan, overhead_handoff_margin_m=.01)
    moving_target = [.4, .1, .865]
    follower.step(model, joints(.3, .94), joints(.3, .98), .05,
                  plan['target_position_m'], moving_handoff_target_m=moving_target)
    # The old height-only rule switched here, with the real hand 10 cm short.
    assert follower.step(model, joints(.3, .875), joints(.35, .915), .05,
                         plan['target_position_m'], moving_handoff_target_m=moving_target) is not None
    assert not follower.finished
    measured_rotation[0] = np.diag([1., -1., -1.])
    assert follower.step(model, joints(.37, .875), joints(.37, .91), .05,
                         plan['target_position_m'], moving_handoff_target_m=moving_target) is not None
    assert not follower.finished
    measured_rotation[0] = np.eye(3)
    assert follower.step(model, joints(.37, .875), joints(.37, .91), .05,
                         plan['target_position_m'], moving_handoff_target_m=moving_target) is None
    assert follower.handoff_reason == 'measured_overhead_height'


def test_finished_command_hands_off_to_measured_feedback_recovery():
    plan, model = follower_inputs()
    plan['target_rotation'] = np.eye(3).tolist()
    model.observe = lambda p: dict(
        position_m=np.array([p[n] for n in LEFT_JOINTS[:3]]), rotation=np.eye(3))
    follower = JointPathFollower(plan, overhead_handoff_margin_m=.01)
    moving_target = [.4, .1, .865]
    follower.index = len(follower.path)-1
    endpoint = dict(zip(LEFT_JOINTS, follower.path[-1]))
    assert follower.step(model, joints(.3, .835), endpoint, .05,
                         plan['target_position_m'], moving_handoff_target_m=moving_target) is None
    assert follower.finished
    assert follower.handoff_reason == 'checked_path_finished_feedback_recovery'


def test_moving_handoff_does_not_switch_below_high_traverse():
    plan, model = follower_inputs()
    follower = JointPathFollower(plan, overhead_handoff_margin_m=.01)
    follower.index = len(follower.path)-1
    target_xy = [.4, .1, .865]
    command = joints(.37, .91)
    # XY is already close, but the hand is 3 cm below the high traverse.
    assert follower.step(model, joints(.37, .835), command, .05,
                         plan['target_position_m'], moving_handoff_target_m=target_xy) is not None
    assert not follower.finished
    assert follower.step(model, joints(.37, .855), command, .05,
                         plan['target_position_m'], moving_handoff_target_m=target_xy) is None


def test_low_handoff_raises_in_place_before_lateral_alignment():
    p = DynamicGraspPolicy(predictive_grasp_config(taught_height=True))
    p.begin_feedback_approach(0., [.36, .1, .822], target()['tcp_m'])
    for i in range(1, 5):
        a = p.step(i*.05, [.36, .1, .822], 0., target())
        assert a['position_m'] == pytest.approx([.36, .1, .865])
        assert not a['close_now']
    a = p.step(.25, [.36, .1, .86], 0., target())
    assert a['position_m'] == pytest.approx([.4, .1, .865])
    assert a['overhead_alignment_phase'] == 'aligning_xy'


def test_high_entry_keeps_height_during_xy_alignment_then_descends():
    p = DynamicGraspPolicy(predictive_grasp_config(taught_height=True))
    p.begin_feedback_approach(0., [.36, .1, .875], target()['tcp_m'])
    for i in range(1, 11):
        a = p.step(i*.05, [.36, .1, .875], 0., target())
        assert a['position_m'] == pytest.approx([.4, .1, .875])
        assert not a['close_now']
    p.step(.55, [.4, .1, .875], 0., target())
    aligned = p.step(.6, [.4, .1, .875], 0., target())
    assert aligned['position_m'][2] == pytest.approx(.875)
    down = p.step(.65, [.4, .1, .875], 0., target())
    assert down['position_m'][2] < .875


@pytest.mark.parametrize('speed', [0., .04])
def test_height_loss_freezes_current_xy_instead_of_returning_to_old_entry(speed):
    p = DynamicGraspPolicy(predictive_grasp_config(taught_height=True))
    p.begin_feedback_approach(0., [.35, .1, .875], target()['tcp_m'])
    p.step(.05, [.35+speed*.05, .1, .875], 0., target(.05, (speed, 0., 0.)))
    # During the high alignment the hand has moved laterally, then drops.
    # Recover vertically at that new place, without a backwards sweep.
    a = p.step(.1, [.375+speed*.1, .1, .845], 0., target(.1, (speed, 0., 0.)))
    assert a['position_m'] == pytest.approx([.375+speed*.1, .1, .875])
    assert a['overhead_alignment_phase'] == 'raising'
    assert not a['close_now']
    a = p.step(.15, [.375+speed*.15, .1, .845], 0., target(.15, (speed, 0., 0.)))
    assert a['position_m'] == pytest.approx([.375+speed*.15, .1, .875])


def test_height_recovery_follows_belt_without_chasing_target_sideways():
    p = DynamicGraspPolicy(predictive_grasp_config(taught_height=True))
    p.begin_feedback_approach(0., [.36, .1, .822], target()['tcp_m'])
    for i in range(1, 5):
        t = i*.05
        moving = target(t, (0., -.04, 0.))
        measured = moving['tcp_m']+[-.04, 0., .007]
        a = p.step(t, measured, 0., moving)
        assert a['position_m'] == pytest.approx([.36, .1-.04*t, .865])
        assert a['velocity_m_s'] == pytest.approx([0., -.04, 0.])
        assert not a['close_now']


def test_intermediate_connector_detour_is_not_cut_short():
    plan, model = follower_inputs()
    plan['approach_joint_path'].insert(2, [.32, .1, .97, 0., 0., 0., 0.])
    p = JointPathFollower(plan, overhead_handoff_margin_m=.01)
    p.step(model, joints(.3, .94), joints(.3, .98), .05, plan['target_position_m'])
    assert p.step(model, joints(.31, .86), joints(.31, .975), .05, plan['target_position_m']) is not None
    assert not p.finished


@pytest.mark.parametrize('velocity', [(0., 0., 0.), (.04, 0., 0.), (0., -.04, 0.)])
def test_overhead_sequence_retains_belt_motion_close_feedback_and_five_cm_lift(velocity):
    p = DynamicGraspPolicy(predictive_grasp_config(taught_height=True))
    position = np.array([.36, .1, .822])
    p.begin_feedback_approach(0., position, target()['tcp_m'])
    close_t = None
    for i in range(1, 240):
        t = i*.05
        position += np.asarray(velocity)*.05
        a = p.step(t, position, 0., target(t, velocity),
                   closure_ready=close_t is not None and t-close_t >= .5)
        if a['close_now']:
            close_t = t
            assert a['position_m'][2] == pytest.approx(.815)
        if a['stage'] == 'closing':
            assert a['velocity_m_s'] == pytest.approx(velocity)
        position = np.asarray(a['position_m']).copy()
        if a['stage'] == 'completed':
            assert close_t is not None
            assert position[2] == pytest.approx(.865)
            break
    assert a['stage'] == 'completed'
