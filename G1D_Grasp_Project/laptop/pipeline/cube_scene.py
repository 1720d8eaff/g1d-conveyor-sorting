"""Collision scene for separated cubes, including the object during lift."""
import copy
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (AllowedCollisionEntry, AttachedCollisionObject,
                             CollisionObject, PlanningScene, PlanningSceneComponents)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from shape_msgs.msg import SolidPrimitive
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from cube_grasp.core import FRAME, qmatrix

PREFIX = "color_cube_"


def pose(position, quaternion):
    p = Pose()
    p.position.x, p.position.y, p.position.z = [float(x) for x in position]
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = [float(x) for x in quaternion]
    return p


def box(cube):
    result = CollisionObject()
    result.id = PREFIX+cube["color"]
    result.header.frame_id = FRAME
    result.pose.orientation.w = 1.0
    primitive = SolidPrimitive()
    primitive.type = SolidPrimitive.BOX
    primitive.dimensions = [float(cube["edge_m"])]*3
    result.primitives = [primitive]
    result.primitive_poses = [pose(cube["center_m"], [0, 0, math.sin(cube["yaw_rad"]/2), math.cos(cube["yaw_rad"]/2)])]
    result.operation = CollisionObject.ADD
    return result


def table_box(table):
    """A measured tabletop solid, including observed pitch/roll and padding."""
    result = CollisionObject()
    result.id = table["id"]
    result.header.frame_id = FRAME
    result.pose.orientation.w = 1.0
    primitive = SolidPrimitive()
    primitive.type = SolidPrimitive.BOX
    primitive.dimensions = [float(v) for v in table["size_xyz_m"]]
    result.primitives = [primitive]
    result.primitive_poses = [pose(table["center_xyz_m"], table["quaternion_xyzw"])]
    result.operation = CollisionObject.ADD
    return result


def pose_matrix(value):
    p, q = value.position, value.orientation
    matrix = np.eye(4)
    matrix[:3, :3] = qmatrix([q.x, q.y, q.z, q.w])
    matrix[:3, 3] = [p.x, p.y, p.z]
    if not np.isfinite(matrix).all():
        raise RuntimeError("non-finite collision geometry")
    return matrix


class CubeScene:
    def __init__(self, node, config):
        self.node, self.config = node, config
        self.apply_client = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.get_client = node.create_client(GetPlanningScene, "/get_planning_scene")
        if not hasattr(node, "cube_tf_buffer"):
            node.cube_tf_buffer = Buffer()
            node.cube_tf_listener = TransformListener(node.cube_tf_buffer, node, spin_thread=False)
        self.tf_buffer = node.cube_tf_buffer
        self.attached = None

    def verify_object(self, actual, dimensions, expected_pose):
        if (len(actual.primitives) != 1 or len(actual.primitive_poses) != 1 or
            actual.primitives[0].type != SolidPrimitive.BOX or actual.meshes or actual.planes or
            len(actual.primitives[0].dimensions) != 3 or
            not np.allclose(actual.primitives[0].dimensions, dimensions, atol=1e-6, rtol=0)):
            raise RuntimeError(f"{actual.id}: collision dimensions/type mismatch")
        matrix = pose_matrix(actual.pose) @ pose_matrix(actual.primitive_poses[0])
        storage_frame = actual.header.frame_id
        if not storage_frame:
            raise RuntimeError("collision object has no frame")
        if storage_frame != FRAME:
            deadline = time.monotonic()+3.
            while not self.tf_buffer.can_transform(FRAME, storage_frame, Time()):
                if time.monotonic() >= deadline or not rclpy.ok():
                    raise RuntimeError("collision scene TF unavailable")
                rclpy.spin_once(self.node, timeout_sec=.05)
            tf = self.tf_buffer.lookup_transform(FRAME, storage_frame, Time()).transform
            transform = pose([tf.translation.x, tf.translation.y, tf.translation.z],
                             [tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w])
            matrix = pose_matrix(transform) @ matrix
        expected = pose_matrix(expected_pose)
        translation_error = np.linalg.norm(matrix[:3, 3]-expected[:3, 3])
        angle = math.acos(float(np.clip((np.trace(matrix[:3,:3].T@expected[:3,:3])-1)/2, -1, 1)))
        if translation_error > .002 or angle > .01:
            raise RuntimeError(f"{actual.id}: collision pose readback mismatch")

    def verify_table(self, geometry):
        objects = {o.id: o for o in self.get().world.collision_objects}
        for key in ("work_table", "support_table"):
            if key not in geometry:
                continue
            table = geometry[key]
            if table["id"] not in objects:
                raise RuntimeError(f"{key} missing from planning scene")
            yaw = float(table.get("yaw_rad", 0.0))
            self.verify_object(objects[table["id"]], table["size_xyz_m"],
                               pose(table["center_xyz_m"],
                                    table.get("quaternion_xyzw", [0,0,math.sin(yaw/2),math.cos(yaw/2)])))

    def install_tables(self, observed_scene):
        existing = self.get()
        if existing.robot_state.attached_collision_objects:
            raise RuntimeError("cannot replace tables while an object is attached")
        scene = PlanningScene()
        scene.is_diff = scene.robot_state.is_diff = True
        scene.world.collision_objects = [table_box(observed_scene[key])
                                         for key in ("work_table", "support_table")]
        self.apply(scene)
        self.verify_table(observed_scene)

    def call(self, client, request):
        if not client.wait_for_service(timeout_sec=5.):
            raise RuntimeError("MoveIt planning-scene service unavailable")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.)
        result = future.result()
        if result is None:
            raise RuntimeError("planning-scene service timed out")
        return result

    def get(self):
        req = GetPlanningScene.Request()
        req.components.components = (PlanningSceneComponents.WORLD_OBJECT_GEOMETRY |
                                     PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS |
                                     PlanningSceneComponents.ALLOWED_COLLISION_MATRIX)
        return self.call(self.get_client, req).scene

    def apply(self, scene):
        req = ApplyPlanningScene.Request()
        req.scene = scene
        if not self.call(self.apply_client, req).success:
            raise RuntimeError("MoveIt rejected cube scene")

    def install(self, observation):
        existing = self.get()
        if existing.robot_state.attached_collision_objects:
            raise RuntimeError("MoveIt has an attached object; finish/reconcile that grasp before a new cube plan")
        # Removing an old cube and setting its ACM permissions in the same
        # PlanningScene diff loses the new cube's ACM row in MoveIt. Finish the
        # removal first, then build the new contact policy from that readback.
        old_cubes = [old for old in existing.world.collision_objects if old.id.startswith(PREFIX)]
        if old_cubes:
            removal_scene = PlanningScene()
            removal_scene.is_diff = removal_scene.robot_state.is_diff = True
            for old in old_cubes:
                removal = CollisionObject()
                removal.id, removal.operation = old.id, CollisionObject.REMOVE
                removal_scene.world.collision_objects.append(removal)
            self.apply(removal_scene)
            existing = self.get()
            if any(old.id.startswith(PREFIX) for old in existing.world.collision_objects):
                raise RuntimeError("old cube removal readback failed")
        scene = PlanningScene()
        scene.is_diff = scene.robot_state.is_diff = True
        scene.world.collision_objects.extend(box(c) for c in observation["cubes"])
        # Keep all pre-existing unrelated ACM entries. Reset old cube exceptions.
        acm = copy.deepcopy(existing.allowed_collision_matrix)
        names = list(acm.entry_names)
        added = [PREFIX+c["color"] for c in observation["cubes"]] + self.config["grasp"]["touch_links"] + ["work_table"]
        for name in added:
            if name not in names:
                names.append(name)
        old_names = list(acm.entry_names)
        enabled = [[False]*len(names) for _ in names]
        for i, a in enumerate(old_names):
            for j, b in enumerate(old_names):
                if not a.startswith(PREFIX) and not b.startswith(PREFIX):
                    enabled[i][j] = bool(acm.entry_values[i].enabled[j])
        target = PREFIX+observation["selected_color"]
        for link in self.config["grasp"]["touch_links"]+["work_table"]:
            i, j = names.index(target), names.index(link)
            enabled[i][j] = enabled[j][i] = True
        acm.entry_names = names
        acm.entry_values = []
        for row in enabled:
            entry = AllowedCollisionEntry()
            entry.enabled = row
            acm.entry_values.append(entry)
        # Stale default allow entries must not override a newly installed cube.
        defaults = [(n, v) for n, v in zip(acm.default_entry_names, acm.default_entry_values) if not n.startswith(PREFIX)]
        acm.default_entry_names = [x[0] for x in defaults]
        acm.default_entry_values = [x[1] for x in defaults]
        scene.allowed_collision_matrix = acm
        self.apply(scene)
        received = self.get()
        ids = {o.id for o in received.world.collision_objects}
        if not {PREFIX+c["color"] for c in observation["cubes"]}.issubset(ids):
            raise RuntimeError("cube scene readback missing objects")
        by_id = {o.id: o for o in received.world.collision_objects}
        for cube in observation["cubes"]:
            expected = box(cube)
            self.verify_object(by_id[expected.id], [cube["edge_m"]]*3, expected.primitive_poses[0])
        actual = received.allowed_collision_matrix
        # MoveIt sorts ACM entry_names when applying a PlanningScene diff.
        # Compare permissions by object/link identity, not by row order.
        actual_names = list(actual.entry_names)
        if (len(actual_names) != len(names) or set(actual_names) != set(names) or
                len(actual.entry_values) != len(names) or
                any(len(row.enabled) != len(names) for row in actual.entry_values)):
            raise RuntimeError(
                "cube contact permissions readback mismatch: "
                f"expected={len(names)} actual={len(actual_names)} "
                f"missing={sorted(set(names)-set(actual_names))} "
                f"extra={sorted(set(actual_names)-set(names))}")
        actual_index = {name: i for i, name in enumerate(actual_names)}
        for i, row_name in enumerate(names):
            for j, column_name in enumerate(names):
                if (bool(actual.entry_values[actual_index[row_name]].enabled[actual_index[column_name]])
                        != enabled[i][j]):
                    raise RuntimeError("cube contact permissions readback mismatch")

    def attach(self, cube, tcp_pose):
        obj = box(cube)
        q = tcp_pose.pose.orientation
        q = [q.x, q.y, q.z, q.w]
        p = tcp_pose.pose.position
        local = qmatrix(q).T @ (np.array(cube["center_m"])-[p.x, p.y, p.z])
        # q_tcp^-1 * q_cube. Convert the transpose rotation using quaternion algebra.
        x, y, z, w = [-q[0], -q[1], -q[2], q[3]]
        s, c = math.sin(cube["yaw_rad"]/2), math.cos(cube["yaw_rad"]/2)
        local_q = [c*x+s*y, c*y-s*x, c*z+s*w, c*w-s*z]
        obj.header.frame_id = "left_grasp_tcp"
        obj.primitive_poses = [pose(local, local_q)]
        attached = AttachedCollisionObject()
        attached.link_name = "left_grasp_tcp"
        attached.object = obj
        attached.touch_links = list(self.config["grasp"]["touch_links"])
        scene = PlanningScene()
        scene.is_diff = scene.robot_state.is_diff = True
        remove = CollisionObject()
        remove.id, remove.operation = obj.id, CollisionObject.REMOVE
        scene.world.collision_objects = [remove]
        scene.robot_state.attached_collision_objects = [attached]
        self.apply(scene)
        if obj.id not in {o.object.id for o in self.get().robot_state.attached_collision_objects}:
            raise RuntimeError("attached cube readback failed")
        self.attached = attached
        self.node.attached_cube = attached
        return attached

    def restore_world(self, cube):
        if self.attached is None:
            return
        scene = PlanningScene()
        scene.is_diff = scene.robot_state.is_diff = True
        remove = copy.deepcopy(self.attached)
        remove.object.operation = CollisionObject.REMOVE
        scene.robot_state.attached_collision_objects = [remove]
        scene.world.collision_objects = [box(cube)]
        self.apply(scene)
        self.attached = self.node.attached_cube = None

    def clear_after_release(self):
        """Called only after the operator confirms the real object is released."""
        current = self.get()
        scene = PlanningScene()
        scene.is_diff = scene.robot_state.is_diff = True
        for obj in current.world.collision_objects:
            if obj.id.startswith(PREFIX):
                removal = CollisionObject()
                removal.id, removal.operation = obj.id, CollisionObject.REMOVE
                scene.world.collision_objects.append(removal)
        for obj in current.robot_state.attached_collision_objects:
            if obj.object.id.startswith(PREFIX):
                removal = copy.deepcopy(obj)
                removal.object.operation = CollisionObject.REMOVE
                scene.robot_state.attached_collision_objects.append(removal)
        # Remove only cube rows/columns and defaults, preserving all other ACM entries.
        acm = copy.deepcopy(current.allowed_collision_matrix)
        keep = [i for i, name in enumerate(acm.entry_names) if not name.startswith(PREFIX)]
        acm.entry_names = [acm.entry_names[i] for i in keep]
        rows = []
        for i in keep:
            entry = AllowedCollisionEntry()
            entry.enabled = [acm.entry_values[i].enabled[j] for j in keep]
            rows.append(entry)
        acm.entry_values = rows
        defaults = [(n, v) for n, v in zip(acm.default_entry_names, acm.default_entry_values) if not n.startswith(PREFIX)]
        acm.default_entry_names = [n for n, _ in defaults]
        acm.default_entry_values = [v for _, v in defaults]
        scene.allowed_collision_matrix = acm
        self.apply(scene)
        after = self.get()
        if (any(o.id.startswith(PREFIX) for o in after.world.collision_objects) or
            any(o.object.id.startswith(PREFIX) for o in after.robot_state.attached_collision_objects)):
            raise RuntimeError("cube scene cleanup readback failed")
        self.attached = self.node.attached_cube = None
