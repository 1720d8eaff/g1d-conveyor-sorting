"""Timing-only legacy integration checks; no ROS node or hardware access."""
import copy
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def motion(monkeypatch, tmp_path):
    pytest.importorskip("rclpy", reason="source /opt/ros/humble/setup.bash")
    monkeypatch.setenv("G1D_RUN_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "laptop/pipeline"))
    for key in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY", "RMW_IMPLEMENTATION", "CYCLONEDDS_URI"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    return importlib.import_module("execute_full_taught_to_anygrasp_continuous")


def make_trajectory(motion, count=2):
    from moveit_msgs.msg import RobotTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    from rclpy.duration import Duration
    result = RobotTrajectory()
    result.joint_trajectory.joint_names = list(motion.pipeline.base.LEFT_ARM_JOINTS)
    for index in range(count):
        point = JointTrajectoryPoint()
        point.positions = [.1 + index * .001] * 7
        point.velocities = [.4] * 7
        point.accelerations = [.8] * 7
        point.time_from_start = Duration(seconds=float(index)).to_msg()
        result.joint_trajectory.points.append(point)
    return result


def test_generated_segment_scaling_preserves_positions_and_transforms_derivatives(motion):
    from left_taught_segment import scale_trajectory_time
    trajectory = make_trajectory(motion)
    positions = [list(point.positions) for point in trajectory.joint_trajectory.points]
    assert scale_trajectory_time(trajectory, .5) is trajectory
    assert [list(point.positions) for point in trajectory.joint_trajectory.points] == positions
    assert motion.duration_sec(trajectory.joint_trajectory.points[-1].time_from_start) == .5
    for point in trajectory.joint_trajectory.points:
        assert list(point.velocities) == pytest.approx([.8] * 7)
        assert list(point.accelerations) == pytest.approx([3.2] * 7)


@pytest.mark.parametrize("factor", [0., -1., float("nan"), float("inf")])
def test_invalid_time_factor_is_rejected_before_mutation(motion, factor):
    from left_taught_segment import scale_trajectory_time
    trajectory = make_trajectory(motion)
    original = copy.deepcopy(trajectory)
    with pytest.raises(RuntimeError):
        scale_trajectory_time(trajectory, factor)
    assert trajectory == original


def test_alignment_scaling_leaves_245_taught_points_and_their_relative_timing_unchanged(motion):
    from left_taught_segment import plan_left_taught_segment
    alignment = make_trajectory(motion)
    taught = make_trajectory(motion, count=245).joint_trajectory
    original = copy.deepcopy(taught)
    noop = lambda *a, **kw: None
    node = SimpleNamespace(validate_path_shape=noop, validate_taught_collisions=noop,
                           validate_path_collisions=noop, densify_trajectory=lambda trajectory, label: trajectory,
                           plan_alignment=lambda *a: (alignment, object(), .1))
    node.combine_alignment_and_taught = lambda a, t: motion.pipeline.base.TaughtReplay.combine_alignment_and_taught(node, a, t)
    result = plan_left_taught_segment(node, taught, {"taught_start_positions_rad": [.1] * 7},
                                     object(), alignment_time_scale=.95)
    points = result["trajectory"].joint_trajectory.points
    assert motion.duration_sec(points[1].time_from_start) == pytest.approx(.95)
    assert taught == original
    assert len(points[2:]) == 245
    for actual, expected in zip(points[2:], original.points):
        assert list(actual.positions) == list(expected.positions)
        assert list(actual.velocities) == list(expected.velocities)
        assert list(actual.accelerations) == list(expected.accelerations)
        assert motion.duration_sec(actual.time_from_start) == pytest.approx(
            .99 + motion.duration_sec(expected.time_from_start), abs=1e-8)


def test_first_real_execution_wrapper_still_rejects_speedup(motion):
    trajectory = make_trajectory(motion)
    original = copy.deepcopy(trajectory)
    with pytest.raises(RuntimeError, match="不能小于1.0"):
        motion.slow_trajectory_for_first_real_execution(trajectory, .95)
    assert trajectory == original
    motion.slow_trajectory_for_first_real_execution(trajectory, 2.)
    assert motion.duration_sec(trajectory.joint_trajectory.points[-1].time_from_start) == 2.
    assert list(trajectory.joint_trajectory.points[-1].velocities) == pytest.approx([.2] * 7)
    assert list(trajectory.joint_trajectory.points[-1].accelerations) == pytest.approx([.2] * 7)
