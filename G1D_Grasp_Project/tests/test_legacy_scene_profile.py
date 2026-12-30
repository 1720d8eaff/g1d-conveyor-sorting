"""Exercise the real legacy scene validator with ROS messages, never ROS nodes."""
import importlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
ROS_ENV = ("RMW_IMPLEMENTATION", "CYCLONEDDS_URI", "ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY")


@pytest.fixture
def executor(monkeypatch, tmp_path):
    pytest.importorskip("rclpy", reason="source /opt/ros/humble/setup.bash")
    monkeypatch.setenv("G1D_RUN_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT / "laptop/pipeline"))
    # The existing executor sets live ROS defaults on import. This test never
    # initializes ROS and restores its caller's environment even on failure.
    for key in ROS_ENV:
        monkeypatch.setenv(key, os.environ.get(key, ""))
    module = importlib.import_module("execute_left_taught_with_auto_start")
    monkeypatch.setattr(module.rclpy, "spin_until_future_complete", lambda *a, **kw: None)
    monkeypatch.setattr(module.rclpy, "spin_once", lambda *a, **kw: None)
    monkeypatch.setattr(module.rclpy, "ok", lambda: True)
    return module


def scene_boundary(tmp_path, monkeypatch, *, verified=True):
    from moveit_msgs.msg import CollisionObject, PlanningScene
    from geometry_msgs.msg import Pose
    from shape_msgs.msg import SolidPrimitive

    profile = {
        "profile_id": "offline_test_fixture", "verified": verified,
        "work_table": {"id": "work_table", "frame_id": "torso_link",
                       "size_xyz_m": [.20, 1., .07], "center_xyz_m": [.364, 0., -.169],
                       "yaw_rad": .116, "top_z_m": -.134},
        "support_table": {"id": "support_table", "frame_id": "torso_link",
                          "size_xyz_m": [.70, 1., .10], "center_xyz_m": [.565, 0., -.254],
                          "yaw_rad": .116, "top_z_m": -.204},
    }
    path = tmp_path / "geometry.json"
    path.write_text(json.dumps(profile))
    monkeypatch.setenv("G1D_GEOMETRY_PROFILE", str(path))
    scene = PlanningScene()
    # Literal expected scene, independent of the production profile builder.
    for name, dimensions, center in (
        ("work_table", [.20, 1., .07], [.364, 0., -.169]),
        ("support_table", [.70, 1., .10], [.565, 0., -.254]),
    ):
        obj = CollisionObject(id=name)
        obj.header.frame_id = "torso_link"
        obj.pose.orientation.w = 1.
        obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=dimensions)]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = center
        pose.orientation.z, pose.orientation.w = math.sin(.058), math.cos(.058)
        obj.primitive_poses = [pose]
        scene.world.collision_objects.append(obj)
    client = SimpleNamespace(
        wait_for_service=lambda **kw: True,
        call_async=lambda request: SimpleNamespace(result=lambda: SimpleNamespace(scene=scene)),
    )
    node = SimpleNamespace(scene_client=client, tf_buffer=None,
                           get_logger=lambda: SimpleNamespace(info=lambda message: None))
    return node, scene


def test_selected_two_table_profile_accepts_matching_scene_without_switching_ros_domain(
    executor, tmp_path, monkeypatch,
):
    node, _ = scene_boundary(tmp_path, monkeypatch)
    expected_env = {"ROS_DOMAIN_ID": "91", "ROS_LOCALHOST_ONLY": "1",
                    "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"}
    for key, value in expected_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("CYCLONEDDS_URI", raising=False)
    executor.TaughtReplay.validate_scene(node)
    assert {key: os.environ[key] for key in expected_env} == expected_env
    assert "CYCLONEDDS_URI" not in os.environ


@pytest.mark.parametrize("fault", ["missing_support", "dimensions", "position", "orientation"])
def test_selected_profile_rejects_changed_support_table(executor, tmp_path, monkeypatch, fault):
    node, scene = scene_boundary(tmp_path, monkeypatch)
    executor.TaughtReplay.validate_scene(node)
    support = scene.world.collision_objects[1]
    if fault == "missing_support":
        scene.world.collision_objects.pop()
    elif fault == "dimensions":
        support.primitives[0].dimensions[0] += .01
    elif fault == "position":
        support.primitive_poses[0].position.x += .01
    else:
        support.primitive_poses[0].orientation.z = 0.
        support.primitive_poses[0].orientation.w = 1.
    with pytest.raises(RuntimeError, match="support_table|尺寸|位置|姿态"):
        executor.TaughtReplay.validate_scene(node)


def test_unverified_profile_is_rejected_before_contacting_scene(executor, tmp_path, monkeypatch):
    node, _ = scene_boundary(tmp_path, monkeypatch, verified=False)
    node.scene_client.wait_for_service = lambda **kw: pytest.fail("must reject before ROS access")
    with pytest.raises(RuntimeError, match="尚未现场确认"):
        executor.TaughtReplay.validate_scene(node)


def test_missing_profile_override_uses_default_profile(executor, tmp_path, monkeypatch):
    node, _ = scene_boundary(tmp_path, monkeypatch, verified=False)
    monkeypatch.setattr(executor, "DEFAULT_GEOMETRY_PROFILE", tmp_path / "geometry.json", raising=False)
    monkeypatch.delenv("G1D_GEOMETRY_PROFILE", raising=False)
    node.scene_client.wait_for_service = lambda **kw: pytest.fail("must reject before ROS access")
    with pytest.raises(RuntimeError, match="尚未现场确认"):
        executor.TaughtReplay.validate_scene(node)


def test_scene_normalized_to_other_frame_and_object_pose_is_resolved(executor, tmp_path, monkeypatch):
    from geometry_msgs.msg import TransformStamped
    node, scene = scene_boundary(tmp_path, monkeypatch)
    transform = TransformStamped()
    transform.transform.translation.x = .5
    transform.transform.rotation.w = 1.
    node.tf_buffer = SimpleNamespace(can_transform=lambda *a: True,
                                    lookup_transform=lambda *a: transform)
    for obj in scene.world.collision_objects:
        obj.header.frame_id = "world"
        obj.pose.position.x = .5
    executor.TaughtReplay.validate_scene(node)
    scene.world.collision_objects[0].pose.position.x += .01
    with pytest.raises(RuntimeError, match="位置"):
        executor.TaughtReplay.validate_scene(node)
