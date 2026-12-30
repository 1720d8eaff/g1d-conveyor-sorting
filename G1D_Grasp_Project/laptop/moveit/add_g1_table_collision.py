#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Add the configured physical work table to MoveIt's PlanningScene.

This node only updates collision geometry. It never plans or executes motion.
It refuses unverified geometry profiles, including the initial 15 cm profile.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# Match the laptop's existing G1-D ROS graph before importing rclpy.
os.environ["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
os.environ["CYCLONEDDS_URI"] = "/home/user/cyclonedds_ws/cyclonedds.xml"
os.environ["ROS_DOMAIN_ID"] = "0"
os.environ["ROS_LOCALHOST_ONLY"] = "0"

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    CollisionObject,
    ObjectColor,
    PlanningScene,
    PlanningSceneComponents,
)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from shape_msgs.msg import SolidPrimitive
from tf2_ros import Buffer, TransformListener


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = PROJECT_ROOT / "config" / "active_geometry.json"
POSITION_VERIFY_TOLERANCE_M = 0.002
ORIENTATION_VERIFY_TOLERANCE_RAD = 0.01


def normalized_quaternion(value):
    result = (
        float(value.x),
        float(value.y),
        float(value.z),
        float(value.w),
    )
    norm = math.sqrt(sum(component * component for component in result))
    if norm < 1e-12:
        raise RuntimeError("PlanningScene返回了无效的零四元数")
    return tuple(component / norm for component in result)


def multiply_quaternions(left, right):
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return (
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    )


def rotate_vector(quaternion, vector):
    x, y, z, w = quaternion
    vx, vy, vz = vector
    # Rotation matrix generated from a normalized xyzw quaternion.
    return (
        (1 - 2 * (y * y + z * z)) * vx
        + 2 * (x * y - z * w) * vy
        + 2 * (x * z + y * w) * vz,
        2 * (x * y + z * w) * vx
        + (1 - 2 * (x * x + z * z)) * vy
        + 2 * (y * z - x * w) * vz,
        2 * (x * z - y * w) * vx
        + 2 * (y * z + x * w) * vy
        + (1 - 2 * (x * x + y * y)) * vz,
    )


def compose_pose(parent_position, parent_orientation, child_pose):
    child_position = (
        float(child_pose.position.x),
        float(child_pose.position.y),
        float(child_pose.position.z),
    )
    rotated = rotate_vector(parent_orientation, child_position)
    position = tuple(
        float(parent_position[index]) + rotated[index]
        for index in range(3)
    )
    orientation = multiply_quaternions(
        parent_orientation,
        normalized_quaternion(child_pose.orientation),
    )
    return position, orientation


def orientation_distance(left, right):
    dot = abs(sum(a * b for a, b in zip(left, right)))
    return 2.0 * math.acos(max(-1.0, min(1.0, dot)))


def load_profile(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data.get("verified", False):
        raise RuntimeError(
            "几何配置尚未现场确认，拒绝加入桌面碰撞体："
            f"{data.get('profile_id', path)}"
        )
    surfaces = []
    for key in ("work_table", "support_table"):
        if key not in data:
            if key == "work_table":
                raise RuntimeError("几何配置缺少 work_table")
            continue
        table = data[key]
        required = ("id", "frame_id", "size_xyz_m", "center_xyz_m", "top_z_m")
        missing = [field for field in required if field not in table]
        if missing:
            raise RuntimeError(f"{key} 几何配置缺少字段：{missing}")
        if table["id"] != key or table["frame_id"] != "torso_link":
            raise RuntimeError(f"{key} 必须位于 torso_link 且使用对应 ID")
        size = tuple(float(value) for value in table["size_xyz_m"])
        center = tuple(float(value) for value in table["center_xyz_m"])
        if (len(size) != 3 or len(center) != 3 or
                not all(math.isfinite(value) for value in size + center) or
                any(value <= 0.0 for value in size)):
            raise RuntimeError(f"{key} 尺寸和中心必须是有限的三维数值，尺寸均大于零")
        top = float(table["top_z_m"])
        if not math.isfinite(top) or abs(center[2] + size[2] / 2 - top) > 1e-6:
            raise RuntimeError(f"{key} 顶面高度与碰撞盒不一致")
        yaw = float(table.get("yaw_rad", 0.0))
        if not math.isfinite(yaw) or abs(yaw) > math.pi:
            raise RuntimeError(f"{key} 朝向无效")
        surfaces.append((table, size, center))
    return data, surfaces


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", type=Path, default=DEFAULT_PROFILE,
        help="经过现场确认的几何JSON配置",
    )
    return parser.parse_args()


class AddTableCollision(Node):
    def __init__(self, profile, surfaces):
        super().__init__("add_g1_table_collision")
        self.profile = profile
        self.surfaces = surfaces
        self.apply_client = self.create_client(
            ApplyPlanningScene, "/apply_planning_scene"
        )
        self.get_client = self.create_client(
            GetPlanningScene, "/get_planning_scene"
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer, self, spin_thread=False
        )

    def make_scene(self):
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        for surface, size, center in self.surfaces:
            box = SolidPrimitive()
            box.type = SolidPrimitive.BOX
            box.dimensions = list(size)
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = center
            yaw = float(surface.get("yaw_rad", 0.0))
            pose.orientation.z = math.sin(yaw / 2)
            pose.orientation.w = math.cos(yaw / 2)
            table = CollisionObject()
            table.id = surface["id"]
            table.header.frame_id = surface["frame_id"]
            table.primitives.append(box)
            table.primitive_poses.append(pose)
            table.operation = CollisionObject.ADD
            color = ObjectColor()
            color.id = surface["id"]
            color.color.r, color.color.g, color.color.b = (
                (0.1, 0.5, 0.2) if surface["id"] == "work_table"
                else (0.65, 0.65, 0.65)
            )
            color.color.a = 0.75
            scene.world.collision_objects.append(table)
            scene.object_colors.append(color)
        return scene

    def apply(self):
        if not self.apply_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(
                "/apply_planning_scene 不可用；请先启动笔记本 start_g1_control"
            )

        request = ApplyPlanningScene.Request()
        request.scene = self.make_scene()
        future = self.apply_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError("MoveIt 拒绝添加桌面碰撞体")

    def verify(self):
        if not self.get_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(
                "桌面已提交，但 /get_planning_scene 不可用，无法回读验证"
            )

        request = GetPlanningScene.Request()
        request.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_NAMES
            | PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        )
        future = self.get_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        response = future.result()
        if response is None:
            raise RuntimeError("无法回读 PlanningScene")

        objects = {
            obj.id: obj for obj in response.scene.world.collision_objects
        }
        return [self.verify_surface(objects, table, size, center)
                for table, size, center in self.surfaces]

    def verify_surface(self, objects, surface, surface_size, surface_center):
        actual = objects.get(surface["id"])
        if actual is None:
            raise RuntimeError(
                "PlanningScene 回读中没有 "
                f"{surface['id']!r}；当前对象: {sorted(objects)}"
            )
        if not actual.primitives or not actual.primitive_poses:
            raise RuntimeError("PlanningScene桌面没有完整几何")
        if actual.primitives[0].type != SolidPrimitive.BOX:
            raise RuntimeError("PlanningScene桌面不是BOX几何")
        dimensions = tuple(float(v) for v in actual.primitives[0].dimensions)
        if len(dimensions) != 3 or any(abs(a - b) > 1e-6 for a, b in zip(dimensions, surface_size)):
            raise RuntimeError("PlanningScene桌面尺寸与配置不一致")

        actual_position, actual_orientation = compose_pose(
            (
                float(actual.pose.position.x),
                float(actual.pose.position.y),
                float(actual.pose.position.z),
            ),
            normalized_quaternion(actual.pose.orientation),
            actual.primitive_poses[0],
        )

        expected_pose = Pose()
        expected_pose.position.x = surface_center[0]
        expected_pose.position.y = surface_center[1]
        expected_pose.position.z = surface_center[2]
        yaw = float(surface.get("yaw_rad", 0.0))
        expected_pose.orientation.z = math.sin(yaw / 2)
        expected_pose.orientation.w = math.cos(yaw / 2)
        storage_frame = actual.header.frame_id
        configured_frame = surface["frame_id"]
        if storage_frame == configured_frame:
            expected_position = surface_center
            expected_orientation = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        else:
            deadline = time.monotonic() + 3.0
            transform_stamped = None
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.1)
                if self.tf_buffer.can_transform(
                    storage_frame, configured_frame, Time()
                ):
                    transform_stamped = self.tf_buffer.lookup_transform(
                        storage_frame, configured_frame, Time()
                    )
                    break
            if transform_stamped is None:
                raise RuntimeError(
                    "PlanningScene将桌面规范化到"
                    f"{storage_frame!r}，但3秒内无法读取"
                    f"{configured_frame!r}到该坐标系的TF"
                )
            try:
                transform = transform_stamped.transform
            except Exception as exc:
                raise RuntimeError(
                    "PlanningScene将桌面规范化到"
                    f"{storage_frame!r}，但无法读取"
                    f"{configured_frame!r}到该坐标系的TF：{exc}"
                ) from exc
            expected_position, expected_orientation = compose_pose(
                (
                    float(transform.translation.x),
                    float(transform.translation.y),
                    float(transform.translation.z),
                ),
                normalized_quaternion(transform.rotation),
                expected_pose,
            )

        position_error = math.sqrt(sum(
            (actual - expected) ** 2
            for actual, expected in zip(actual_position, expected_position)
        ))
        orientation_error = orientation_distance(
            actual_orientation, expected_orientation
        )
        if position_error > POSITION_VERIFY_TOLERANCE_M:
            raise RuntimeError(
                "PlanningScene桌面空间位置与配置不一致："
                f"storage_frame={storage_frame}, "
                f"position_error={position_error:.6f}m"
            )
        if orientation_error > ORIENTATION_VERIFY_TOLERANCE_RAD:
            raise RuntimeError(
                "PlanningScene桌面空间姿态与配置不一致："
                f"storage_frame={storage_frame}, "
                f"orientation_error={orientation_error:.6f}rad"
            )
        return storage_frame, position_error, orientation_error


def main():
    args = parse_args()
    profile, surfaces = load_profile(args.profile)
    rclpy.init()
    node = AddTableCollision(profile, surfaces)
    try:
        node.apply()
        verified = node.verify()
        print("TABLE_COLLISION_READY")
        print(f"profile_id={profile['profile_id']}")
        for (table, table_size, table_center), (storage_frame, position_error, orientation_error) in zip(surfaces, verified):
            print(f"id={table['id']}")
            print(f"frame={table['frame_id']}")
            print(f"size_xyz_m={list(table_size)}")
            print(f"center_xyz_m={list(table_center)}")
            print(f"planning_scene_storage_frame={storage_frame}")
            print(f"position_verify_error_m={position_error:.6f}")
            print(f"orientation_verify_error_rad={orientation_error:.6f}")
        return_code = 0
    except Exception as exc:
        node.get_logger().error(str(exc))
        return_code = 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    raise SystemExit(return_code)


if __name__ == "__main__":
    main()
