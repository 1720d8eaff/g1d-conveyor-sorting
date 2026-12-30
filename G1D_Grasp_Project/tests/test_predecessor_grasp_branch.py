"""Regressions for the actual predecessor planner; no ROS node or robot I/O."""

import copy
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


PIPELINE = (Path(__file__).resolve().parents[1]
            / "tracks/predecessor_anygrasp/runtime/laptop/pipeline")


def load_module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def planner(monkeypatch, tmp_path):
    pytest.importorskip("rclpy", reason="source /opt/ros/humble/setup.bash")
    monkeypatch.setenv("G1D_RUN_DIR", str(tmp_path))
    # Legacy imports set these variables. Restore them after this test and
    # never initialise rclpy, create a ROS node, or contact a service.
    for key in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY", "RMW_IMPLEMENTATION", "CYCLONEDDS_URI"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    paths = load_module("predecessor_paths_under_test", PIPELINE / "g1d_project_paths.py")
    monkeypatch.setitem(sys.modules, "g1d_project_paths", paths)
    pipeline = load_module("predecessor_pipeline_under_test", PIPELINE / "execute_left_taught_then_anygrasp.py")
    monkeypatch.setitem(sys.modules, "execute_left_taught_then_anygrasp", pipeline)
    module = load_module("predecessor_segment_under_test", PIPELINE / "anygrasp_segment.py")
    assert Path(module.pipeline.__file__).resolve().parent == PIPELINE
    monkeypatch.setattr(module, "MAX_OVERHEAD_PATH_ATTEMPTS", 1)
    monkeypatch.setattr(module, "MAX_OVERHEAD_IK_CANDIDATES", 4)
    monkeypatch.setattr(module, "FINAL_APPROACH_IK_ROLL_RELAXATIONS_DEG", (0.,))
    monkeypatch.setattr(module, "add_final_approach_wrist_yaw_seeds", lambda seeds, measured: list(seeds))
    monkeypatch.setattr(module.pipeline, "left_thumb_direction_components", lambda target: (1., 1., None))
    return module


def inputs(planner):
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import JointState

    names = list(planner.pipeline.base.LEFT_ARM_JOINTS)
    nominal = JointState(name=names, position=[-.59146, 1.52080, -.89656, -.47355, -.02738, .29691, -.11595])
    near = [-.88950, .51332, -1.32818, .20787, -.41574, 1.09467, .50224]
    farther = [-.54031, .31664, -.84895, .23392, .66607, 1.03802, -.16970]
    ordinary = []
    for offset in (0., .01, .02, .03):
        values = list(near)
        values[0] += offset
        ordinary.append(JointState(name=names, position=values))
    extra = JointState(name=names, position=farther)
    target = PoseStamped()
    target.header.frame_id = "torso_link"
    target.pose.position.x, target.pose.position.y, target.pose.position.z = .3777197913406449, .0682506362510604, -.10821925330804553
    target.pose.orientation.w = 1.
    return nominal, ordinary, extra, target


def candidate_node(ordinary, *, solve=None):
    calls, logs = [], []

    def ik(seed, target, avoid_collisions):
        calls.append((copy.deepcopy(seed), avoid_collisions))
        return (1, copy.deepcopy(seed)) if solve is None else solve(seed)

    node = SimpleNamespace(make_ik_seed_states=lambda measured: ordinary,
                           call_position_ik=ik,
                           get_logger=lambda: SimpleNamespace(info=logs.append))
    return node, calls, logs


def candidates(planner, node, nominal, target, extra):
    return planner.collision_free_ik_candidates(
        node, nominal, target, planner.FINAL_APPROACH_WRIST_YAW_MIN_RAD,
        planner.FINAL_APPROACH_WRIST_YAW_MAX_RAD, "regression", "TOP_DOWN_OVERHEAD",
        extra_seeds=extra,
    )[0]


@pytest.mark.parametrize("duplicate", [False, True])
def test_valid_final_seed_survives_distance_shortlist_without_duplicates(planner, duplicate):
    nominal, ordinary, extra, target = inputs(planner)
    if duplicate:
        extra = copy.deepcopy(ordinary[0])
    node, calls, logs = candidate_node(ordinary)
    # The public parameter accepts iterables; exhausting a generator must not
    # accidentally lose knowledge of which seeds originated at the grasp.
    result = candidates(planner, node, nominal, target, (state for state in [extra, extra]))
    assert len(calls) == 6 and all(check for _, check in calls)
    assert len(result) == (4 if duplicate else 5)
    assert "retained_final_seed_branches=" + ("0" if duplicate else "1") in logs[0]
    if not duplicate:
        assert result[-1][1].position == extra.position
        assert all(score < result[-1][0] for score, _ in result[:4])


@pytest.mark.parametrize("fault", ["collision", "joint_limit", "missing_joint"])
def test_invalid_final_seed_cannot_bypass_ik_or_joint_checks(planner, fault):
    nominal, ordinary, extra, target = inputs(planner)
    if fault == "joint_limit":
        extra.position[0] = planner.pipeline.base.LEFT_ARM_LIMITS[extra.name[0]][0]
    elif fault == "missing_joint":
        extra.name = list(extra.name[:-1])
        extra.position = list(extra.position[:-1])

    def solve(seed):
        return (-12, seed) if fault == "collision" and seed is extra else (1, copy.deepcopy(seed))

    node, calls, _ = candidate_node(ordinary, solve=solve)
    result = candidates(planner, node, nominal, target, [extra])
    assert len(result) == 4
    assert all(state.position != extra.position for _, state in result)
    assert all(check for _, check in calls)


def test_out_of_wrist_range_ik_is_still_rejected(planner):
    nominal, ordinary, extra, target = inputs(planner)
    extra.position[-1] = planner.FINAL_APPROACH_WRIST_YAW_MAX_RAD + .01
    node, _, _ = candidate_node(ordinary)
    with pytest.raises(RuntimeError, match="IK解违反"):
        candidates(planner, node, nominal, target, [extra])


def test_retained_branch_is_tried_after_nearer_branches_fail_descent(planner, monkeypatch):
    """Reproduce legal final IK -> rejected near descents -> valid farther one."""
    from moveit_msgs.msg import RobotTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint

    nominal, ordinary, extra, target = inputs(planner)
    node, _, logs = candidate_node(ordinary)
    overhead = candidates(planner, node, nominal, target, [extra])
    final = copy.deepcopy(extra)
    final.position[-1] = .038078  # Legal final wrist in observation_0027.
    selections = iter(([((0., 0.), final)], overhead))
    monkeypatch.setattr(planner, "collision_free_ik_candidates",
                        lambda node, measured, target, *a, **kw: (next(selections), target, 0.))

    def trajectory(first, last):
        result = RobotTrajectory()
        result.joint_trajectory.joint_names = list(planner.pipeline.base.LEFT_ARM_JOINTS)
        for index, values in enumerate((first, last)):
            point = JointTrajectoryPoint(positions=list(values))
            point.time_from_start.sec = index
            result.joint_trajectory.points.append(point)
        return result

    connected = []

    def connect(start, target, **kw):
        connected.append(list(kw["precomputed_ik"].position))
        return trajectory(start.position, kw["precomputed_ik"].position), start, .1, None, None

    node.plan_grasp = connect
    tried = []

    def descent(node, context, transfer, target):
        start = list(transfer.joint_trajectory.points[-1].positions)
        tried.append(start)
        end = list(start)
        end[-1] = .516925 if start[-1] > .1 else final.position[-1]
        result = trajectory(start, end)
        wrist = planner.validate_endpoint_wrist_yaw(
            result, "最终抓取点", planner.FINAL_GRASP_WRIST_YAW_MIN_RAD,
            planner.FINAL_GRASP_WRIST_YAW_MAX_RAD)
        return result, 1., (min(start[-1], end[-1]), max(start[-1], end[-1])), wrist

    monkeypatch.setattr(planner, "plan_vertical_descent", descent)
    result = planner.plan_low_detour_top_down(node, nominal, nominal, target)
    assert len(tried) == 5
    assert connected == [list(extra.position)]
    assert list(result[0].joint_trajectory.points[-1].positions) == list(final.position)
    assert any("ik_candidate=5/5" in message for message in logs)


def staged_candidates(planner, monkeypatch):
    """Two legal IK branches with observable Cartesian and connector calls."""
    from moveit_msgs.msg import RobotTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint

    nominal, _, first, target = inputs(planner)
    first.position[-1] = .03
    second = copy.deepcopy(first)
    second.position[0] += .05
    selections = iter(([((0., 0.), first)], [((0., 0.), first), ((1., 0.), second)]))
    monkeypatch.setattr(planner, "collision_free_ik_candidates",
                        lambda *a, **kw: (next(selections), target, 0.))
    node, _, logs = candidate_node([])
    connected = []

    def trajectory(start, end):
        result = RobotTrajectory()
        result.joint_trajectory.joint_names = list(planner.pipeline.base.LEFT_ARM_JOINTS)
        for index, values in enumerate((start, end)):
            point = JointTrajectoryPoint(positions=list(values))
            point.time_from_start.sec = index
            result.joint_trajectory.points.append(point)
        return result

    def connect(start, target, **kw):
        end = list(kw['precomputed_ik'].position)
        connected.append(end)
        return trajectory(start.position, end), start, .1, None, None

    node.plan_grasp = connect
    return nominal, first, second, target, node, connected, trajectory


def test_infeasible_lift_backtracks_before_connecting_another_branch(planner, monkeypatch):
    nominal, first, second, target, node, connected, trajectory = staged_candidates(planner, monkeypatch)
    lifted = []

    def descent(node, context, overhead, target):
        start = list(overhead.joint_trajectory.points[-1].positions)
        return trajectory(start, start), 1., (.03, .03), .03

    def lift(descent, selected_target):
        end = list(descent.joint_trajectory.points[-1].positions)
        lifted.append(end)
        assert selected_target.header.frame_id == 'torso_link'
        if end == list(first.position):
            raise RuntimeError('抓取后5厘米Cartesian抬升不可行')

    monkeypatch.setattr(planner, 'plan_vertical_descent', descent)
    result = planner.plan_low_detour_top_down(
        node, nominal, nominal, target, continuation_validator=lift)
    assert lifted == [list(first.position), list(second.position)]
    assert connected == [list(second.position)]
    assert len(result) == 11  # The public caller contract stays unchanged.
    assert list(result[0].joint_trajectory.points[-1].positions) == list(second.position)


def test_invalid_cartesian_suffix_never_calls_connector(planner, monkeypatch):
    nominal, _, _, target, node, connected, _ = staged_candidates(planner, monkeypatch)

    def incomplete_descent(*args):
        raise RuntimeError('垂直接近Cartesian路径不完整：fraction=0.5')

    monkeypatch.setattr(planner, 'plan_vertical_descent', incomplete_descent)
    with pytest.raises(RuntimeError, match='stage=cartesian_suffix.*fraction=0.5'):
        planner.plan_low_detour_top_down(node, nominal, nominal, target)
    assert connected == []


def test_connector_endpoint_drift_rechecks_lift_and_backtracks(planner, monkeypatch):
    nominal, first, second, target, node, connected, trajectory = staged_candidates(planner, monkeypatch)
    lifted = []
    connector = node.plan_grasp
    shifted_first = list(first.position)
    shifted_first[0] += .001

    def shifted_connector(start, pose, **kw):
        result = connector(start, pose, **kw)
        if list(kw['precomputed_ik'].position) == list(first.position):
            result[0].joint_trajectory.points[-1].positions = shifted_first
        return result

    def descent(node, context, overhead, target):
        start = list(overhead.joint_trajectory.points[-1].positions)
        return trajectory(start, start), 1., (.03, .03), .03

    def lift(descent, target):
        end = list(descent.joint_trajectory.points[-1].positions)
        lifted.append(end)
        if end == shifted_first:
            raise RuntimeError('实际接缝的抬升不可行')

    node.plan_grasp = shifted_connector
    monkeypatch.setattr(planner, 'plan_vertical_descent', descent)
    result = planner.plan_low_detour_top_down(
        node, nominal, nominal, target, continuation_validator=lift)
    assert lifted == [list(first.position), shifted_first, list(second.position)]
    assert connected == [list(first.position), list(second.position)]
    assert list(result[0].joint_trajectory.points[-1].positions) == list(second.position)
