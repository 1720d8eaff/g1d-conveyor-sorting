"""Offline planner-boundary checks; no ROS node or service is created."""
import copy
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def planner(monkeypatch, tmp_path):
    pytest.importorskip("rclpy", reason="source /opt/ros/humble/setup.bash")
    monkeypatch.setenv("G1D_RUN_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "laptop/pipeline"))
    module = importlib.import_module("anygrasp_segment")
    monkeypatch.setattr(module, "MAX_OVERHEAD_PATH_ATTEMPTS", 1)
    return module


def pose(x=.4, y=.2, z=.1):
    from geometry_msgs.msg import PoseStamped
    result = PoseStamped()
    result.header.frame_id = "torso_link"
    result.pose.position.x, result.pose.position.y, result.pose.position.z = x, y, z
    result.pose.orientation.w = 1.
    return result


def trajectory(planner, first, last):
    from moveit_msgs.msg import RobotTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    result = RobotTrajectory()
    result.joint_trajectory.joint_names = list(planner.pipeline.base.LEFT_ARM_JOINTS)
    for index, values in enumerate((first, last)):
        point = JointTrajectoryPoint(positions=list(values))
        point.time_from_start.sec = index
        result.joint_trajectory.points.append(point)
    return result


def planning_boundary(planner, monkeypatch, *, changed_ik=None):
    """Encode requested Cartesian positions in a deterministic seven-joint path."""
    requests = []

    def ik(node, measured, target, *args, **kwargs):
        requests.append((copy.deepcopy(target), kwargs))
        selected = copy.deepcopy(target)
        if changed_ik == len(requests):
            selected.pose.orientation.x = .1
            selected.pose.orientation.w = (1. - .1**2)**.5
        p = selected.pose.position
        return [((0., 0.), [p.x, p.y, p.z, 0., 0., 0., 0.])], selected, 0.

    def plan(start, target, **kwargs):
        return trajectory(planner, [0.]*7, kwargs["precomputed_ik"]), start, .1, None, None

    def straight(node, context, overhead, target):
        p = target.pose.position
        end = [p.x, p.y, p.z, 0., 0., 0., 0.]
        return trajectory(planner, overhead.joint_trajectory.points[-1].positions, end), 1., (0., 0.), 0.

    monkeypatch.setattr(planner, "collision_free_ik_candidates", ik)
    monkeypatch.setattr(planner, "plan_vertical_descent", straight)
    node = SimpleNamespace(plan_grasp=plan, get_logger=lambda: SimpleNamespace(info=lambda _: None))
    return node, requests


def test_explicit_side_pregrasp_is_kept_instead_of_becoming_vertical(planner, monkeypatch):
    node, requests = planning_boundary(planner, monkeypatch)
    grasp, pregrasp = pose(), pose(x=.35)
    result = planner.plan_low_detour_top_down(node, None, None, grasp, pregrasp_target=pregrasp)
    points = result[0].joint_trajectory.points
    assert list(points[1].positions[:3]) == [.35, .2, .1]
    assert list(points[-1].positions[:3]) == [.4, .2, .1]
    assert result[3] == grasp and pregrasp == pose(x=.35)
    assert all(options["roll_relaxations"] == (0.,) for _, options in requests)


def test_omitted_pregrasp_keeps_existing_vertical_clearance(planner, monkeypatch):
    node, _ = planning_boundary(planner, monkeypatch)
    result = planner.plan_low_detour_top_down(node, None, None, pose())
    assert list(result[0].joint_trajectory.points[1].positions[:3]) == pytest.approx([.4, .2, .15])


@pytest.mark.parametrize("fault", ["frame", "orientation", "nonfinite", "zero_quaternion", "same_position"])
def test_inconsistent_explicit_pregrasp_is_rejected_before_ik(planner, monkeypatch, fault):
    node, requests = planning_boundary(planner, monkeypatch)
    grasp, pregrasp = pose(), pose(x=.35)
    if fault == "frame": pregrasp.header.frame_id = "camera"
    elif fault == "orientation": pregrasp.pose.orientation.z, pregrasp.pose.orientation.w = 1., 0.
    elif fault == "nonfinite": pregrasp.pose.position.x = float("nan")
    elif fault == "zero_quaternion": pregrasp.pose.orientation.w = 0.
    else: pregrasp = copy.deepcopy(grasp)
    with pytest.raises(RuntimeError):
        planner.plan_low_detour_top_down(node, None, None, grasp, pregrasp_target=pregrasp)
    assert not requests


@pytest.mark.parametrize("changed_ik", [1, 2])
def test_explicit_candidate_orientation_cannot_be_rewritten_by_ik(planner, monkeypatch, changed_ik):
    node, _ = planning_boundary(planner, monkeypatch, changed_ik=changed_ik)
    with pytest.raises(RuntimeError):
        planner.plan_low_detour_top_down(node, None, None, pose(), pregrasp_target=pose(x=.35))


@pytest.mark.parametrize('duplicate_extra', [False, True])
def test_final_seed_branch_survives_nominal_distance_shortlist(planner, monkeypatch, duplicate_extra):
    """A farther overhead solution may be the only one with a valid descent."""
    from sensor_msgs.msg import JointState
    names = list(planner.pipeline.base.LEFT_ARM_JOINTS)
    nominal = JointState(name=names, position=[-.59146, 1.52080, -.89656, -.47355, -.02738, .29691, -.11595])
    near = [-.88950, .51332, -1.32818, .20787, -.41574, 1.09467, .50224]
    farther = [-.54031, .31664, -.84895, .23392, .66607, 1.03802, -.16970]
    ordinary = []
    for offset in (0., .01, .02, .03):
        values = list(near); values[0] += offset
        ordinary.append(JointState(name=names, position=values))
    extra = copy.deepcopy(ordinary[0]) if duplicate_extra else JointState(name=names, position=farther)
    monkeypatch.setattr(planner, 'add_final_approach_wrist_yaw_seeds', lambda seeds, measured: list(seeds))
    monkeypatch.setattr(planner.pipeline, 'left_thumb_direction_components', lambda target: (1., 1., None))
    calls = []
    def solve(seed, target, avoid_collisions):
        calls.append((seed, avoid_collisions))
        return 1, copy.deepcopy(seed)
    node = SimpleNamespace(make_ik_seed_states=lambda measured: ordinary, call_position_ik=solve,
                           get_logger=lambda: SimpleNamespace(info=lambda _: None))
    candidates, _, _ = planner.collision_free_ik_candidates(
        node, nominal, pose(), planner.FINAL_APPROACH_WRIST_YAW_MIN_RAD,
        planner.FINAL_APPROACH_WRIST_YAW_MAX_RAD, 'test', 'test', extra_seeds=[extra], roll_relaxations=(0.,))
    assert len(calls) == 5 and all(collision for _, collision in calls)
    assert len(candidates) == (4 if duplicate_extra else 5)
    if not duplicate_extra:
        assert candidates[-1][1].position == extra.position
        assert all(score < candidates[-1][0] for score, _ in candidates[:4])
