"""Isolated ROS 2 replay: JointState + visual markers only, never motion commands."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(Path(path).read_text())


def preview_initial_joints(model, artifact, state):
    if artifact is None:
        return {**model.get("fixed_joint_defaults", {}), **state["joint_positions"]}
    if (artifact.get("model_id") != model.get("model_id") or not artifact.get("model_signature")
            or artifact["model_signature"] != model.get("model_signature")):
        raise ValueError("模型与规划记录不一致，拒绝使用当前模型回放旧记录；请重新规划")
    recorded = artifact.get("fixed_joints", {})
    required = set(model.get("fixed_joint_defaults", {})) | set(model.get("observed_fixed_joint_names", []))
    if required - set(recorded):
        raise ValueError("规划记录缺少固定关节，不能用当前默认值补齐回放")
    if artifact.get("trajectory", {}).get("joint_names") != model["joint_names"]:
        raise ValueError("回放轨迹关节与模型不一致")
    positions = {**artifact["source_state"]["joint_positions"], **recorded}
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in positions.values()):
        raise ValueError("回放关节位置必须是有限数值")
    return positions


def sample_positions(trajectory, elapsed):
    points = trajectory.get("points", [])
    if not points:
        return {}
    right = next((i for i, p in enumerate(points) if p["time_from_start"] >= elapsed), len(points) - 1)
    b, a = points[right], points[max(0, right - 1)]
    dt = b["time_from_start"] - a["time_from_start"]
    alpha = max(0., min(1., (elapsed - a["time_from_start"]) / dt)) if dt > 0 else 0.
    return dict(zip(trajectory["joint_names"], [v + (w - v) * alpha for v, w in zip(a["positions"], b["positions"])]))


def local_robot_description(path, model=None):
    """RViz resource retrieval needs URI mesh paths instead of cwd-relative paths."""
    path = Path(path)
    if model is None:
        tree = ET.parse(path)
    else:
        from .model import _tree
        tree = ET.ElementTree(_tree(model))
    for mesh in tree.iter("mesh"):
        filename = mesh.get("filename", "")
        if filename and "://" not in filename:
            mesh.set("filename", (path.parent / filename).resolve().as_uri())
    return ET.tostring(tree.getroot(), encoding="unicode")


def main(argv=None):
    parser = argparse.ArgumentParser(description="隔离 RViz 预览；仅发布显示数据")
    parser.add_argument("artifact", nargs="?", type=Path, help="同一规划记录的 JSON 路径；省略则显示离线参考姿态")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--loop", action="store_true", help="循环画面回放，不执行硬件")
    parser.add_argument("--headless", action="store_true", help="仅发布隔离显示话题，不打开 RViz")
    parser.add_argument("--duration", type=float, default=0., help="预览进程运行秒数；0 表示直到退出")
    args = parser.parse_args(argv)
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("speed must be finite and positive")
    # These values cannot be overridden to accidentally join the robot domain.
    os.environ["ROS_DOMAIN_ID"] = "92"
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from sensor_msgs.msg import JointState
    from visualization_msgs.msg import Marker, MarkerArray

    root = args.root.resolve()
    from .model import load_model
    artifact = read_json(args.artifact) if args.artifact else None
    if artifact and artifact.get('context'):
        from .service import ProjectService
        model = ProjectService(root).model_for_context(artifact['context'])
    else:
        model = load_model(root)
    state = artifact["source_state"] if artifact else read_json(root / "config/offline_state.json")
    scene = artifact["scene"] if artifact else read_json(root / "config/scene.json")
    trajectory = artifact.get("trajectory", {}) if artifact else {}
    if artifact and not trajectory.get("points"):
        parser.error("该记录没有轨迹，不能回放")
    urdf_path = root / model["urdf_path"]
    description = local_robot_description(urdf_path, model)
    initial = preview_initial_joints(model, artifact, state)
    children = []
    rclpy.init()
    node = Node("g1_move_preview")
    joints_pub = node.create_publisher(JointState, "/g1_move_preview/joint_states", 10)
    markers_pub = node.create_publisher(MarkerArray, "/g1_move_preview/markers", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
    started = time.monotonic()
    def markers():
        result = MarkerArray()
        for index, box in enumerate(scene.get("boxes", [])):
            marker = Marker()
            marker.header.frame_id = scene["frame"]
            marker.header.stamp = node.get_clock().now().to_msg()
            marker.ns, marker.id, marker.type, marker.action = "scene", index, Marker.CUBE, Marker.ADD
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, box["position"])
            q = box.get("quaternion_xyzw", [0, 0, 0, 1])
            marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w = map(float, q)
            marker.scale.x, marker.scale.y, marker.scale.z = map(float, box["size"])
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = .48, .59, .52, .45
            result.markers.append(marker)
        label = Marker()
        label.header.frame_id = model["base_link"]
        label.header.stamp = node.get_clock().now().to_msg()
        label.ns, label.id, label.type, label.action = "label", 0, Marker.TEXT_VIEW_FACING, Marker.ADD
        label.pose.position.z = .65
        label.pose.orientation.w = 1.
        label.scale.z = .04
        label.color.r, label.color.g, label.color.b, label.color.a = .3, .7, .7, 1.
        label.text = "DISPLAY ONLY | domain 92 | UNVERIFIED MODEL"
        if artifact:
            label.text += f"\n{artifact.get('provenance', 'unknown')} | {artifact.get('plan_id', '')}"
        result.markers.append(label)
        if artifact and artifact["goal"].get("type") != "joint":
            goal = Marker()
            goal.header = label.header
            goal.ns, goal.id, goal.type, goal.action = "goal", 0, Marker.SPHERE, Marker.ADD
            goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = map(float, artifact["goal"]["position"])
            goal.pose.orientation.w = 1.
            goal.scale.x = goal.scale.y = goal.scale.z = .035
            goal.color.r, goal.color.g, goal.color.b, goal.color.a = .93, .57, .28, 1.
            result.markers.append(goal)
        return result
    def publish():
        elapsed = max(0., (time.monotonic() - started - 2.) * args.speed)
        duration = trajectory.get("points", [{}])[-1].get("time_from_start", 0.) if trajectory.get("points") else 0.
        if args.loop and duration > 0: elapsed %= duration
        positions = {**initial, **sample_positions(trajectory, elapsed)}
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name, msg.position = list(positions), [float(v) for v in positions.values()]
        joints_pub.publish(msg)
        markers_pub.publish(markers())
    node.create_timer(.033, publish)
    try:
        with tempfile.TemporaryDirectory(prefix="g1move-rviz-") as work:
            params = Path(work) / "robot_params.yaml"
            params.write_text(json.dumps({"robot_state_publisher": {"ros__parameters": {"robot_description": description}}}))
            children.append(subprocess.Popen(["/opt/ros/humble/lib/robot_state_publisher/robot_state_publisher", "--ros-args", "--params-file", str(params), "-r", "joint_states:=/g1_move_preview/joint_states"], stdout=subprocess.DEVNULL))
            if not args.headless:
                rviz_config=Path(work)/'preview.rviz'
                rviz_config.write_text((root/'config/preview.rviz').read_text().replace('Fixed Frame: torso_link','Fixed Frame: '+model['base_link']))
                children.append(subprocess.Popen(["/opt/ros/humble/lib/rviz2/rviz2", "-d", str(rviz_config)]))
            print("RViz DISPLAY ONLY · ROS_DOMAIN_ID=92 · ROS_LOCALHOST_ONLY=1", flush=True)
            print("Topics: /g1_move_preview/joint_states, /g1_move_preview/markers, /tf, /tf_static, /robot_description", flush=True)
            while rclpy.ok() and (not args.duration or time.monotonic() - started < args.duration):
                rclpy.spin_once(node, timeout_sec=.1)
    except KeyboardInterrupt:
        pass
    finally:
        for process in reversed(children):
            process.terminate()
            try: process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
