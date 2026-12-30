"""A finished reference ramp must not close a hand still above the block."""
import numpy as np
import pytest

from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
from g1_move.conveyor_predictive_grasp import predictive_grasp_config


def target(t=0., velocity=(0., 0., 0.)):
    v = np.array(velocity)
    p = np.array([.4, .1, .815])+v*t
    return dict(ready=True, tcp_m=p, center_m=p.copy(), velocity_m_s=v)


@pytest.mark.parametrize('measured_z', [.8702131290634443, .8586920681110234])
def test_recorded_high_hand_cannot_close_just_because_time_passes(measured_z):
    policy = DynamicGraspPolicy(predictive_grasp_config(taught_height=True))
    measured = np.array([.4, .1, measured_z])
    policy.begin_feedback_approach(0., measured, target()['tcp_m'])
    previous = .875  # Both recorded samples are below this entry reference.
    for i in range(1, 61):
        action = policy.step(i*.05, measured, 0., target())
        assert not action['close_now'], 'real November 2 failure: CLOSE 4–5 cm too high'
        assert measured_z-action['position_m'][2] <= .010000001
        assert action['position_m'][2] <= previous+1e-12
        previous = action['position_m'][2]
    assert action['velocity_m_s'][2] == pytest.approx(0.)


def test_height_feedback_rebound_pauses_without_upward_reference_or_premature_close():
    policy = DynamicGraspPolicy(predictive_grasp_config(taught_height=True))
    policy.stage, policy.height = 'descending', 0.
    policy.last_tick, policy.last_tcp = 0., np.array([.4, .1, .85])
    for i in range(1, 6):
        action = policy.step(i*.05, [.4, .1, .85], 0., target())
        assert not action['close_now']
        assert action['position_m'][2] == pytest.approx(.815)
        assert action['velocity_m_s'][2] == pytest.approx(0.)
    # Stopped-belt checks use the same 5 mm upper band as moving taught
    # grasps. A 12 mm residual cannot close, and the target does not rebound.
    for now in (.3, .35):
        action = policy.step(now, [.4, .1, .827], 0., target())
        assert not action['close_now']
        assert action['position_m'][2] == pytest.approx(.815)
    # A small residual is still accepted; this is not an exact-Z gate.
    action = policy.step(.4, [.4, .1, .819], 0., target())
    if not action['close_now']:
        action = policy.step(.45, [.4, .1, .819], 0., target())
    assert action['close_now']
    assert action['position_m'][2] == pytest.approx(.815)


@pytest.mark.parametrize('velocity', [(0., 0., 0.), (.04, 0., 0.), (0., -.04, 0.)])
def test_lagged_descent_reaches_grasp_band_before_close_then_lifts(velocity):
    policy = DynamicGraspPolicy(predictive_grasp_config(taught_height=True))
    measured = np.array([.4, .1, .874])
    command = measured.copy()
    policy.begin_feedback_approach(0., measured, target()['tcp_m'])
    close_t = None
    close_z = None
    capture_z = None
    for i in range(1, 801):
        now = i*.05
        # Explicit slow plant, not the instantaneous follower used previously.
        if close_t is None:
            measured[:2] = target(now, velocity)['tcp_m'][:2]
        else:
            measured[:2] += (command[:2]-measured[:2])*.05/1.2
        measured[2] += (command[2]-measured[2])*.05/1.2
        action = policy.step(now, measured, 0., target(now, velocity),
                             closure_ready=close_t is not None and now-close_t >= .55)
        command = np.array(action['position_m'])
        if action['close_now']:
            assert close_t is None
            close_t, close_z = now, measured[2]
            assert .805 <= close_z <= .830
        if action['stage'] == 'closing':
            assert action['velocity_m_s'] == pytest.approx(velocity)
        if action['stage'] == 'lifting' and capture_z is None:
            capture_z = measured[2]
        if action['stage'] == 'completed':
            break
    assert action['stage'] == 'completed'
    assert close_t is not None and capture_z is not None
    assert command[2] == pytest.approx(capture_z+.05)
    assert abs(measured[2]-command[2]) <= .01
