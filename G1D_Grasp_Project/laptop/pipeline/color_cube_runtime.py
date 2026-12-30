#!/usr/bin/env python3
"""Cube-only ROS adapter. Invocation is through g1d-cube.

observe/register/plan are read-only with respect to robot motion. Only the
explicit execute command sends hand commands and ExecuteTrajectory goals.
"""
import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

# A legacy preview override must never relax the new cube execution policy.
os.environ.pop("G1D_PREVIOUS_PLANNER_PREVIEW", None)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cube_grasp.core import (StableScene, candidates, check_hand_width, compare_scenes,
    create_template, digest, file_digest, finite, read_json)
from cube_grasp.adaptive import (AdaptiveStableScene, compare_adaptive_scenes,
    decode_adaptive_packet, load_adaptive_settings)

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import RobotState, RobotTrajectory
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath, GetStateValidity
from rcl_interfaces.srv import GetParameters
from rclpy.serialization import deserialize_message, serialize_message
from std_msgs.msg import String

import execute_full_taught_to_anygrasp_continuous as motion
import execute_left_taught_then_anygrasp as pipeline
import anygrasp_segment as approach
from cube_scene import CubeScene, pose
from endpoint_diagnostics import EndpointDiagnostics
from left_taught_segment import plan_left_taught_segment
from rh56h1_gripper_stage import RH56H1GripperStage

POLICY = "color_cube_adaptive_v2.0"


def write_json(path, value):
    pipeline.base.atomic_write(Path(path), json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def source_fingerprints():
    paths = set()
    for directory in ("cube_grasp", "laptop/pipeline", "hand", "onboard/trajectory_bridge", "laptop/ros_packages"):
        paths.update(p for p in (ROOT/directory).rglob("*") if p.is_file() and p.suffix in (".py", ".urdf", ".srdf", ".yaml", ".json"))
    paths.update((ROOT/"config").glob("*.json"))
    paths.update((ROOT/"data/references").glob("*.json"))
    paths.update((ROOT/"data/taught").glob("g1_left_taught_motion.*"))
    paths.add(ROOT/"tools/cube_cli.py")
    return {str(p.relative_to(ROOT)): file_digest(p) for p in sorted(paths)}


def stamped_pose(candidate):
    result = PoseStamped()
    result.header.frame_id = "torso_link"
    result.pose = pose(candidate["position_m"], candidate["quaternion_xyzw"])
    return result


def pose_data(value):
    p, q = value.pose.position, value.pose.orientation
    if value.header.frame_id != "torso_link":
        raise RuntimeError("FK returned unexpected frame")
    return {"position_m": [p.x, p.y, p.z], "quaternion_xyzw": [q.x, q.y, q.z, q.w]}


class CubeNode(pipeline.TaughtThenAnyGrasp):
    def __init__(self, config, calibration, settings_hash, run):
        super().__init__()
        self.destroy_subscription(self.target_sub)
        self.allow_verified_orientation_fallback = False
        self.config, self.calibration, self.settings_hash = config, calibration, settings_hash
        self.tracker, self.last_observation_error = AdaptiveStableScene(config), "no camera data"
        self.cube_sub = self.create_subscription(String, "/color_cube/observations", self.on_cube, 10)
        self.fk = EndpointDiagnostics(self, pipeline.base.LEFT_ARM_JOINTS, run/"fk_diagnostics.json")
        self.attached_cube = None

    def model_fingerprint(self):
        client = self.create_client(GetParameters, "/move_group/get_parameters")
        if not client.wait_for_service(timeout_sec=5.):
            raise RuntimeError("cannot read MoveIt's actual robot model")
        req = GetParameters.Request()
        req.names = ["robot_description", "robot_description_semantic"]
        future = client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.)
        result = future.result()
        self.destroy_client(client)
        if result is None or len(result.values) != 2 or any(v.type != 4 or not v.string_value for v in result.values):
            raise RuntimeError("MoveIt robot model parameters unavailable")
        return digest([v.string_value for v in result.values])

    def validate_scene(self, observed_scene):
        CubeScene(self, self.config).verify_table(observed_scene)

    def execute_trajectory(self, trajectory, label):
        timing = check_trajectory(trajectory)
        if not self.execute_client.wait_for_server(timeout_sec=5.):
            raise RuntimeError("/execute_trajectory unavailable")
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory
        self.get_logger().warn(f"REAL MOTION: {label}")
        accepted = self.execute_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, accepted, timeout_sec=10.)
        if not accepted.done() or accepted.result() is None or not accepted.result().accepted:
            # If the acknowledgement is delayed, sending another goal is unsafe.
            raise RuntimeError("trajectory goal acceptance unknown/rejected; inspect controller before retrying")
        handle = accepted.result()
        try:
            result_future = handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future, timeout_sec=timing[2]+15.)
            if not result_future.done():
                raise RuntimeError("trajectory result timed out")
            result = result_future.result()
            if result is None or result.status != 4 or result.result.error_code.val != 1:
                raise RuntimeError("trajectory execution failed or was canceled")
        except BaseException:
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel, timeout_sec=3.)
            self.get_logger().error("Cancellation requested; confirm the physical arm has stopped.")
            raise

    def on_cube(self, message):
        try:
            p = decode_adaptive_packet(message.data.encode(), self.config, self.calibration,
                                       self.settings_hash, time.time())
            self.tracker.push(p, time.monotonic())
            self.last_observation_error = str(p["rejected"]) if p["rejected"] else "waiting for stability"
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.tracker.reset()
            self.last_observation_error = str(exc)

    def acquire_scene(self, color):
        self.tracker.select_color(color)
        deadline = time.monotonic()+self.config["tracking"]["acquire_timeout_s"]
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.03)
            try:
                result = self.tracker.snapshot(color, time.monotonic())
                # End-to-end freshness, even if the ROS receive queue was delayed.
                decode_adaptive_packet(json.dumps(result).encode(), self.config, self.calibration,
                                       self.settings_hash, time.time())
                return result
            except ValueError as exc:
                reason = str(exc)
        raise RuntimeError(f"cube scene unavailable: {self.last_observation_error}; {locals().get('reason', '')}")

    def validate_path_collisions(self, trajectory, measured, label):
        # Explicitly retain the payload in each complete RobotState. The old
        # arm-only validator has no attached object and cannot validate a lift.
        if not self.validity_client.wait_for_service(timeout_sec=5.):
            raise RuntimeError("/check_state_validity unavailable")
        index = {name: i for i, name in enumerate(measured.name)}
        for i, point in enumerate(trajectory.points):
            req = GetStateValidity.Request()
            req.robot_state.joint_state = copy.deepcopy(measured)
            values = list(measured.position)
            for name, value in zip(trajectory.joint_names, point.positions):
                values[index[name]] = float(value)
            req.robot_state.joint_state.position = values
            req.robot_state.is_diff = False
            if self.attached_cube is not None:
                req.robot_state.attached_collision_objects = [copy.deepcopy(self.attached_cube)]
            req.group_name = pipeline.base.GROUP_NAME
            future = self.validity_client.call_async(req)
            rclpy.spin_until_future_complete(self, future, timeout_sec=2.)
            response = future.result()
            if response is None or not response.valid:
                raise RuntimeError(f"{label}: collision or validity timeout at point {i}")


def check_trajectory(trajectory):
    jt = trajectory.joint_trajectory
    if list(jt.joint_names) != pipeline.base.LEFT_ARM_JOINTS or len(jt.points) < 2:
        raise RuntimeError("invalid cube trajectory joints/length")
    if trajectory.multi_dof_joint_trajectory.points:
        raise RuntimeError("cube trajectory must be arm-only")
    for p in jt.points:
        finite(p.positions, (7,))
        for values in (p.velocities, p.accelerations, p.effort):
            if values:
                finite(values, (7,))
    if motion.duration_sec(jt.points[0].time_from_start) < 0:
        raise RuntimeError("negative trajectory time")
    return motion.audit_relay_timing(trajectory)


def check_tcp(actual, intended, config):
    distance, angle = pipeline.pose_distance(actual, intended)
    if (distance > config["grasp"]["tcp_position_tolerance_m"] or
        angle > config["grasp"]["tcp_orientation_tolerance_rad"]):
        raise RuntimeError(f"TCP mismatch: {distance:.5f}m, {angle:.4f}rad")


def plan_lift(node, scene, cube, measured, main):
    start = motion.joint_state_at_arm_positions(measured, main.joint_trajectory.points[-1].positions)
    tcp = node.fk.compute_fk(start)
    attached = scene.attach(cube, tcp)
    target = copy.deepcopy(tcp)
    target.pose.position.z += .05
    client = node.create_client(GetCartesianPath, approach.CARTESIAN_PATH_SERVICE)
    if not client.wait_for_service(timeout_sec=5.):
        raise RuntimeError("Cartesian path service unavailable")
    req = GetCartesianPath.Request()
    req.header = copy.deepcopy(target.header)
    req.start_state.joint_state = copy.deepcopy(start)
    req.start_state.attached_collision_objects = [copy.deepcopy(attached)]
    req.start_state.is_diff = False
    req.group_name, req.link_name = pipeline.base.GROUP_NAME, pipeline.EE_LINK
    req.waypoints = [target.pose]
    req.max_step = approach.CARTESIAN_MAX_STEP_M
    req.jump_threshold = 0.
    req.revolute_jump_threshold = approach.CARTESIAN_REVOLUTE_JUMP_THRESHOLD_RAD
    req.avoid_collisions = True
    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future, timeout_sec=15.)
    response = future.result()
    if response is None or response.error_code.val != 1 or response.fraction < approach.CARTESIAN_MIN_FRACTION:
        raise RuntimeError("5 cm lift is not completely collision-free")
    lift = node.densify_trajectory(approach.parameterize_cartesian_trajectory(response.solution), "cube payload lift")
    approach.validate_final_approach_wrist_yaw(lift, "cube lift")
    node.validate_path_shape(lift.joint_trajectory, "cube lift")
    node.validate_path_collisions(lift.joint_trajectory, start, "cube payload lift")
    check_trajectory(lift)
    return lift


def load_target_options(run, metadata, config, settings_hash, *, scene_calibration=None,
                        require_fresh_source=False):
    """Rebuild targets from the saved inputs, retaining each source's geometry."""
    observation = metadata["observation"]
    cube = next(c for c in observation["cubes"] if c["color"] == observation["selected_color"])
    source = metadata.get("target_source", "template")
    if source == "template":
        template = read_json(run/"template.json")
        if digest(template) != metadata["template_sha256"]:
            raise RuntimeError("template hash mismatch")
        if template.get("robot_model_sha256") != metadata["robot_model_sha256"]:
            raise RuntimeError("template does not match MoveIt's actual robot model")
        return cube, candidates(cube, template, settings_hash, config)
    if source != "graspnet":
        raise RuntimeError("unknown cube target source; replan")
    from cube_grasp.graspnet_targets import graspnet_options
    if scene_calibration is None:
        scene_calibration = read_json(ROOT/"config/cube_scene_calibration.json")
    return cube, graspnet_options(read_json(run/"graspnet_candidates.json"),
        read_json(run/"grasp_calibration.json"), observation, config,
        scene_camera_serial=scene_calibration.get("camera_serial"),
        require_fresh_source=require_fresh_source)


def plan(node, args, config, settings_hash, run):
    robot_model_hash = node.model_fingerprint()
    observation = node.acquire_scene(args.color)
    source_metadata = {"observation": observation, "robot_model_sha256": robot_model_hash}
    if getattr(args, "graspnet_candidates", None) is not None:
        source_metadata["target_source"] = "graspnet"
        write_json(run/"graspnet_candidates.json", read_json(args.graspnet_candidates))
        write_json(run/"grasp_calibration.json", read_json(args.grasp_calibration))
    else:
        template = read_json(args.template)
        source_metadata.update(target_source="template", template_sha256=digest(template))
        write_json(run/"template.json", template)
    write_json(run/"observation.json", observation)
    cube, options = load_target_options(run, source_metadata, config, settings_hash,
        scene_calibration=node.calibration, require_fresh_source=True)
    scene = CubeScene(node, config)
    scene.install_tables(observation["scene"])
    node.validate_scene(observation["scene"])
    scene.install(observation)
    taught, taught_metadata = pipeline.load_local_taught_artifacts()
    measured = node.wait_fresh_state(clear=True)
    first = plan_left_taught_segment(node, taught, taught_metadata, measured)
    nominal = approach.make_taught_end_joint_state(measured, taught_metadata["taught_end_positions_rad"])
    failures = []
    # Preserve the registered contact orientation. No old roll relaxations or
    # AnyGrasp position biases may silently modify a cube-specific template.
    approach.FINAL_APPROACH_IK_ROLL_RELAXATIONS_DEG = (0.,)
    for option in options:
        try:
            target = stamped_pose(option)
            if source_metadata["target_source"] == "graspnet":
                width = option["object_width_m"]
                result = approach.plan_low_detour_top_down(node, nominal, measured, target,
                    pregrasp_target=stamped_pose(option["pregrasp"]))
            else:
                width = check_hand_width(cube["edge_m"], config)
                result = approach.plan_low_detour_top_down(node, nominal, measured, target)
            if result[8] > config["grasp"]["max_approach_reversal_rad"]:
                raise RuntimeError("approach joint reversal exceeds cube v1 limit")
            second = node.densify_trajectory(result[0], "cube approach")
            main = copy.deepcopy(first["trajectory"])
            motion.append_segment(main, second, "cube approach")
            node.validate_path_shape(main.joint_trajectory, "cube full path")
            node.validate_path_collisions(main.joint_trajectory, measured, "cube full path")
            timing = check_trajectory(main)
            endpoint = motion.joint_state_at_arm_positions(measured, main.joint_trajectory.points[-1].positions)
            check_tcp(node.fk.compute_fk(endpoint), target, config)
            try:
                lift = plan_lift(node, scene, cube, measured, main)
            finally:
                scene.restore_world(cube)
            break
        except RuntimeError as exc:
            failures.append({"branch": option["branch"], "reason": str(exc)})
            write_json(run/"candidate_failures.json", failures)
            node.get_logger().warn(f"Cube candidate {option['branch']} rejected: {exc}")
    else:
        raise RuntimeError("no feasible registered cube grasp; see candidate_failures.json")
    compare_adaptive_scenes(observation, node.acquire_scene(args.color), config)
    artifacts = {}
    for name, trajectory in (("main", main), ("lift", lift)):
        pipeline.base.atomic_write(run/f"{name}.cdr", serialize_message(trajectory), binary=True)
        artifacts[name] = {"sha256": file_digest(run/f"{name}.cdr"), "points": len(trajectory.joint_trajectory.points)}
    metadata = {"policy": POLICY, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "settings_sha256": settings_hash, "sources": source_fingerprints(), **source_metadata,
        "observed_scene_sha256": observation["scene_sha256"],
        "target": option, "object_width_m": width, "artifacts": artifacts,
        "approach_reversal_rad": result[8], "relay_timing": list(timing),
        "start_joint_names": list(measured.name), "start_joint_positions": list(measured.position),
        "execution_status": "planned_only", "physical_grasp_success": "unassessed"}
    write_json(run/"plan.json", metadata)
    (run/"plan.sha256").write_text(file_digest(run/"plan.json")+"\n")
    node.publish_planned_target_frames(target)
    motion.publish_saved_grasp_cycle_preview(node, first["start_state"], main, lift)
    print(f"CUBE PLAN ONLY COMPLETE: {run}", flush=True)


def load_plan(run, config, settings_hash, *, scene_calibration=None):
    if file_digest(run/"plan.json") != (run/"plan.sha256").read_text().strip():
        raise RuntimeError("plan metadata hash mismatch")
    metadata = read_json(run/"plan.json")
    if metadata.get("policy") != POLICY or metadata["settings_sha256"] != settings_hash:
        raise RuntimeError("cube plan policy/settings changed; replan")
    if metadata["sources"] != source_fingerprints():
        raise RuntimeError("source/calibration changed since planning; replan")
    if (metadata.get("observed_scene_sha256") !=
            digest(metadata["observation"]["scene"])):
        raise RuntimeError("saved observed tabletop scene changed; replan")
    cube, options = load_target_options(run, metadata, config, settings_hash,
        scene_calibration=scene_calibration)
    if metadata["target"] not in options:
        raise RuntimeError("saved target does not follow its reviewed candidate source")
    width = (metadata["target"]["object_width_m"] if metadata.get("target_source") == "graspnet"
             else check_hand_width(cube["edge_m"], config))
    if abs(width-float(finite(metadata["object_width_m"], ()))) > 1e-9:
        raise RuntimeError("saved hand width mismatch")
    trajectories = []
    for name in ("main", "lift"):
        if file_digest(run/f"{name}.cdr") != metadata["artifacts"][name]["sha256"]:
            raise RuntimeError(f"{name} CDR hash mismatch")
        trajectory = deserialize_message((run/f"{name}.cdr").read_bytes(), RobotTrajectory)
        check_trajectory(trajectory)
        if len(trajectory.joint_trajectory.points) != metadata["artifacts"][name]["points"]:
            raise RuntimeError("saved trajectory point count mismatch")
        trajectories.append(trajectory)
    if max(abs(a-b) for a, b in zip(trajectories[0].joint_trajectory.points[-1].positions,
                                    trajectories[1].joint_trajectory.points[0].positions)) > pipeline.base.PLAN_START_BIND_TOLERANCE_RAD:
        raise RuntimeError("main/lift seam mismatch")
    return metadata, cube, trajectories


def execute(node, args, config, settings_hash, run):
    metadata, cube, (main, lift) = load_plan(run, config, settings_hash,
        scene_calibration=getattr(node, "calibration", None))
    state_path = run/"execution.json"
    # An attempt is single-use, including interrupted/failed attempts.
    with state_path.open("x", encoding="utf-8") as stream:
        json.dump({"status": "review_pending", "physical_grasp_success": "unassessed"}, stream)
    events = []

    def event(status, **extra):
        events.append({"status": status, "utc": dt.datetime.now(dt.timezone.utc).isoformat(), **extra})
        write_json(state_path, {"status": status, "events": events, "physical_grasp_success": "unassessed"})

    scene = CubeScene(node, config)
    observation = metadata["observation"]
    target = stamped_pose(metadata["target"])
    try:
        if node.model_fingerprint() != metadata["robot_model_sha256"]:
            raise RuntimeError("MoveIt robot model changed since planning")
        measured = motion.require_saved_start(node, main)
        compare_adaptive_scenes(observation, node.acquire_scene(cube["color"]), config)
        scene.install_tables(observation["scene"])
        node.validate_scene(observation["scene"])
        scene.install(observation)
        state = RobotState()
        state.joint_state = copy.deepcopy(measured)
        motion.publish_saved_grasp_cycle_preview(node, state, main, lift)
        phrase = f"EXECUTE CUBE {run.name} {file_digest(run/'plan.json')[:12]}"
        print("RViz审核完整接近和抬升轨迹，现场按原流程外部ARM；本程序不负责ARM。", flush=True)
        if input(f"确认执行请输入：{phrase}\n> ").strip() != phrase:
            raise RuntimeError("confirmation did not match")
        # Re-check everything that can change while the user reviews the preview.
        load_plan(run, config, settings_hash, scene_calibration=getattr(node, "calibration", None))
        if node.model_fingerprint() != metadata["robot_model_sha256"]:
            raise RuntimeError("MoveIt robot model changed during review")
        node.validate_scene(observation["scene"])
        measured = motion.require_saved_start(node, main)
        # The opposite arm/waist also affect path collision and FK.
        previous = dict(zip(metadata["start_joint_names"], metadata["start_joint_positions"]))
        for name, value in zip(measured.name, measured.position):
            if name in previous and name not in pipeline.base.LEFT_ARM_JOINTS and abs(value-previous[name]) > .015:
                raise RuntimeError(f"non-left-arm joint changed: {name}; replan")
        compare_adaptive_scenes(observation, node.acquire_scene(cube["color"]), config)
        scene.install_tables(observation["scene"])
        scene.install(observation)
        node.validate_path_shape(main.joint_trajectory, "saved cube main")
        node.validate_path_collisions(main.joint_trajectory, measured, "saved cube main")
        endpoint = motion.joint_state_at_arm_positions(measured, main.joint_trajectory.points[-1].positions)
        tcp = node.fk.compute_fk(endpoint)
        check_tcp(tcp, target, config)
        # Validate the saved lift with the payload before sending any command.
        try:
            scene.attach(cube, tcp)
            node.validate_path_shape(lift.joint_trajectory, "saved payload lift")
            node.validate_path_collisions(lift.joint_trajectory, endpoint, "saved payload lift")
        finally:
            scene.restore_world(cube)
        gripper = RH56H1GripperStage(node, metadata["object_width_m"])
        event("preopen_command_pending")
        gripper.preopen()
        settle(node, config["grasp"]["hand_settle_s"])
        motion.require_saved_start(node, main)
        compare_adaptive_scenes(observation, node.acquire_scene(cube["color"]), config)
        event("main_motion_started")
        node.execute_trajectory(main, "reviewed cube main")
        measured_end = node.check_measured_target(main.joint_trajectory.points[-1].positions,
                                                  pipeline.GRASP_ENDPOINT_TOLERANCE_RAD, "cube grasp endpoint")
        stable_end, _ = node.sample_stable_endpoint()
        error, _ = node.measured_target_error(stable_end, main.joint_trajectory.points[-1].positions, "stable cube endpoint")
        if error > pipeline.GRASP_ENDPOINT_TOLERANCE_RAD:
            raise RuntimeError("stable endpoint outside joint tolerance; CLOSE not sent")
        check_tcp(node.fk.compute_fk(stable_end), target, config)
        event("close_command_pending")
        gripper.close()
        event("close_command_acknowledged")
        settle(node, config["grasp"]["hand_settle_s"])
        node.check_measured_target(lift.joint_trajectory.points[0].positions,
                                  pipeline.base.PRE_EXECUTE_START_TOLERANCE_RAD, "cube lift start")
        scene.attach(cube, tcp)
        event("lift_motion_started")
        node.execute_trajectory(lift, "reviewed cube payload lift 5cm")
        node.check_measured_target(lift.joint_trajectory.points[-1].positions,
                                  pipeline.GRASP_ENDPOINT_TOLERANCE_RAD, "cube lift endpoint")
        event("motion_completed")
        print("动作完成；物理抓取结果尚未判断。请用 g1d-cube result 记录肉眼结果。")
    except BaseException as exc:
        event("failed_or_interrupted", error=str(exc))
        raise


def settle(node, seconds):
    until = time.monotonic()+seconds
    while rclpy.ok() and time.monotonic() < until:
        rclpy.spin_once(node, timeout_sec=.02)


def register(node, args, config, settings_hash, run):
    saved = read_json(args.observation)
    decode_adaptive_packet(json.dumps(saved).encode(), config, node.calibration,
                           settings_hash, saved["capture_unix_s"])
    age = time.time()-saved["capture_unix_s"]
    if not 0 <= age <= 300:
        raise RuntimeError("registration observation must be captured within the last 5 minutes")
    cube = next(c for c in saved["cubes"] if c["color"] == args.color)
    measured, ranges = node.sample_stable_endpoint()
    tcp = pose_data(node.fk.compute_fk(measured))
    template = create_template(cube, tcp["position_m"], tcp["quaternion_xyzw"], settings_hash,
        {"observation_file": str(Path(args.observation).resolve()),
         "observation_sha256": file_digest(args.observation), "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
         "joint_names": list(measured.name), "joint_positions": list(measured.position), "stability_ranges_rad": ranges,
         "operator_cube_unmoved": True, "note": args.note})
    template["robot_model_sha256"] = node.model_fingerprint()
    if Path(args.output).exists():
        raise RuntimeError("refusing to overwrite a grasp template")
    write_json(args.output, template)
    print(f"Captured unreviewed template: {args.output}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["observe", "preview-scene", "register", "plan", "execute", "clear-scene"])
    parser.add_argument("--color")
    parser.add_argument("--run", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--template", type=Path)
    source.add_argument("--graspnet-candidates", type=Path)
    parser.add_argument("--grasp-calibration", type=Path)
    parser.add_argument("--observation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--note", default="")
    parser.add_argument("--confirm-cube-unmoved", action="store_true")
    parser.add_argument("--confirm-object-released", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "plan":
        if not (args.template or args.graspnet_candidates):
            parser.error("plan requires --template or --graspnet-candidates")
        if bool(args.graspnet_candidates) != bool(args.grasp_calibration):
            parser.error("--graspnet-candidates and --grasp-calibration must be supplied together")
    return parser, args


def main():
    parser, args = parse_args()
    config, calibration, settings_hash = load_adaptive_settings(
        ROOT, require_verified=args.command in ("register", "plan", "execute"))
    if args.command not in ("execute", "clear-scene") and args.color not in config["colors"]:
        parser.error("select a configured cube color")
    if args.command == "register" and not (args.observation and args.output and args.confirm_cube_unmoved):
        parser.error("register requires --observation, --output and --confirm-cube-unmoved")
    if args.command == "clear-scene" and not args.confirm_object_released:
        parser.error("clear-scene requires --confirm-object-released")
    pipeline.base.VELOCITY_SCALE = pipeline.GRASP_PLANNING_VELOCITY_SCALE = motion.MOVEIT_PLAN_VELOCITY_SCALE
    pipeline.base.ACCELERATION_SCALE = pipeline.GRASP_PLANNING_ACCELERATION_SCALE = motion.MOVEIT_PLAN_ACCELERATION_SCALE
    rclpy.init()
    node = CubeNode(config, calibration, settings_hash, args.run)
    try:
        if args.command == "observe":
            snapshot = node.acquire_scene(args.color)
            write_json(args.run/"observation.json", snapshot)
            print(json.dumps(snapshot, ensure_ascii=False, indent=2))
        elif args.command == "preview-scene":
            snapshot = node.acquire_scene(args.color)
            write_json(args.run/"observation.json", snapshot)
            scene = CubeScene(node, config)
            scene.install_tables(snapshot["scene"])
            scene.install(snapshot)
            print(f"ADAPTIVE SCENE PREVIEW ONLY: {args.run}; no trajectory or motion command sent", flush=True)
        elif args.command == "register":
            register(node, args, config, settings_hash, args.run)
        elif args.command == "plan":
            plan(node, args, config, settings_hash, args.run)
        elif args.command == "clear-scene":
            CubeScene(node, config).clear_after_release()
            print("Cube scene cleared; no physical release or robot motion was commanded.")
        else:
            execute(node, args, config, settings_hash, args.run)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
