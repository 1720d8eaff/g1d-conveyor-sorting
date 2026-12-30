"""Second-step speed scaling must accelerate correction, not the moving belt."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_dynamic_model import DynamicRobotModel
from g1_move.conveyor_grasp_planner import JointPathFollower
from g1_move.joints import LEFT_JOINTS
from test_conveyor_dynamic_model import prepared_fixture


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def model():
    plan, q = prepared_fixture()
    instance = DynamicRobotModel(ROOT, plan, {})
    yield instance, q
    instance.close()


def servo_velocity(model, q, scale, offset, rotation_offset, feedforward):
    model.motion_speed_scale = scale
    observed = model.observe(q)
    c, s = np.cos(rotation_offset), np.sin(rotation_offset)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])@observed['rotation']
    result = model.propose(q, observed['position_m']+offset, rotation,
                           feedforward, .05, q, captured=True)
    assert not result['blocked'], result
    assert result['report']['cad']['passed']
    return np.asarray([result['positions'][name]-q[name] for name in model.joint_names])/.05


@pytest.mark.parametrize('scale', [2., 3., 4.])
def test_profile_scales_position_and_orientation_correction(model, scale):
    instance, q = model
    baseline = servo_velocity(instance, q, 1., [.001, -.002, .001], .01, [0., 0., 0.])
    faster = servo_velocity(instance, q, scale, [.001, -.002, .001], .01, [0., 0., 0.])
    np.testing.assert_allclose(faster, scale*baseline, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize('feedforward', [[0., -.04, 0.], [.04, 0., 0.]])
@pytest.mark.parametrize('scale', [2., 3., 4.])
def test_belt_feedforward_does_not_scale_with_robot_motion_speed(model, feedforward, scale):
    instance, q = model
    baseline = servo_velocity(instance, q, 1., [0., 0., 0.], 0., feedforward)
    faster = servo_velocity(instance, q, scale, [0., 0., 0.], 0., feedforward)
    np.testing.assert_allclose(faster, baseline, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize('scale', [2., 3., 4.])
def test_mixed_motion_scales_only_correction_above_belt_velocity(model, scale):
    instance, q = model
    belt = [0., -.04, 0.]
    feedforward_only = servo_velocity(instance, q, 1., [0., 0., 0.], 0., belt)
    baseline = servo_velocity(instance, q, 1., [.001, -.002, .001], .01, belt)
    faster = servo_velocity(instance, q, scale, [.001, -.002, .001], .01, belt)
    np.testing.assert_allclose(faster-feedforward_only, scale*(baseline-feedforward_only),
                               rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize('scale', [2., 3., 4.])
def test_waist_heading_correction_scales_without_scaling_angular_feedforward(model, scale):
    instance, q = model
    observed = instance.observe(q)
    base_caps = instance.speed_caps.copy()
    def preference(scale, feedforward):
        instance.motion_speed_scale = scale
        instance.speed_caps = base_caps*scale
        result = instance.propose(q, observed['position_m'], observed['rotation'],
                                  feedforward, .05, q)
        assert not result['blocked'], result
        return result['report']['attempts'][0]['solver']['waist_preference_rad_s']
    base = preference(1., [0., 0., 0.])
    faster = preference(scale, [0., 0., 0.])
    assert faster == pytest.approx(scale*base)
    base_moving = preference(1., [0., -.04, 0.])
    faster_moving = preference(scale, [0., -.04, 0.])
    assert faster_moving-faster == pytest.approx(base_moving-base)


@pytest.mark.parametrize('name,expected_scale,expected_speed', [
    ('legacy', 1., .15), ('simulation_aligned', 1., .75), ('grasp_2x', 2., 1.5),
    ('grasp_3x', 3., 2.25), ('grasp_3_5x', 3.5, 2.625), ('grasp_4x', 4., 3.),
])
def test_model_binds_motion_scale_to_the_selected_profile(name, expected_scale, expected_speed):
    plan, _q = prepared_fixture()
    instance = DynamicRobotModel(ROOT, plan, {'conveyor_tracking_speed_profile': name})
    try:
        assert instance.motion_speed_scale == expected_scale
        assert instance.arm_speed == expected_speed
    finally:
        instance.close()


@pytest.mark.parametrize('motion_scale,expected_advance', [(None, .02), (1., .02), (2., .04), (3., .06), (3.5, .07), (4., .08)])
def test_follower_scales_common_lookahead_and_retains_joint_path(motion_scale, expected_advance):
    origin = np.zeros(7)
    endpoint = np.array([.4, -.8, .2, 0., 0., 0., 0.])
    plan = dict(status='planned', joint_names=list(LEFT_JOINTS),
                approach_joint_path=[origin.tolist(), endpoint.tolist()],
                target_position_m=[.4, .1, .815])
    checked = []
    def propose(positions, waypoint, dt, command):
        checked.append((positions, waypoint.copy(), dt, command))
        return dict(blocked=False, positions=waypoint)
    fake = SimpleNamespace(joint_names=list(LEFT_JOINTS), propose_joint_step=propose)
    if motion_scale is not None:
        fake.motion_speed_scale = motion_scale
    command = dict(zip(LEFT_JOINTS, origin))
    follower = JointPathFollower(plan)
    result = follower.step(fake, command, command, .05, plan['target_position_m'])
    expected = endpoint*(expected_advance/.8)
    np.testing.assert_allclose(result['positions'], expected, atol=1e-12)
    assert len(checked) == 1  # Original model step/CAD remains in the loop.
    assert not follower.finished
