"""ROS message and execution state-machine tests using fakes, NEVER a ROS node."""
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from cube_grasp.core import load_settings, qmatrix, rz

ROOT = Path(__file__).resolve().parents[1]
HAS_ROS = importlib.util.find_spec("rclpy") is not None


@unittest.skipUnless(HAS_ROS, "source /opt/ros/humble/setup.bash to test ROS messages offline")
class CubeRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        # Import-time legacy output directory creation is isolated from real runs.
        os.environ["G1D_RUN_DIR"] = cls.scratch.name
        sys.path.insert(0, str(ROOT/"laptop/pipeline"))
        import color_cube_runtime
        import cube_scene
        cls.runtime = color_cube_runtime
        cls.scene_module = cube_scene

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def setUp(self):
        self.config, self.geometry, self.settings_hash = load_settings(ROOT, require_verified=False)
        self.geometry = copy.deepcopy(self.geometry)
        self.geometry["work_table"]["top_z_m"] = -.12
        self.geometry["work_table"]["center_xyz_m"][2] = -.18
        self.cube = {"color":"red", "center_m":[.45,.15,-.095], "edge_m":.05, "yaw_rad":.3}
        self.scene = {"work_table":copy.deepcopy(self.geometry["work_table"]),
                      "support_table":{"center_xyz_m":[.6,0.,-.25],"yaw_rad":0.}}
        self.scene["work_table"]["yaw_rad"] = 0.
        self.observation = {"selected_color":"red", "cubes":[self.cube],
                            "settings_sha256":self.settings_hash, "scene":self.scene}

    def test_two_layer_collision_scene_requires_and_checks_both_surfaces(self):
        spec = importlib.util.spec_from_file_location(
            "add_g1_table_collision_test", ROOT/"laptop/moveit/add_g1_table_collision.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        candidate = json.loads((ROOT/"config/geometry/onsite_20261012_two_layer_candidate_unverified.json").read_text())
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch)/"geometry.json"
            path.write_text(json.dumps(candidate))
            with self.assertRaisesRegex(RuntimeError, "尚未现场确认"):
                module.load_profile(path)
            candidate["verified"] = True  # offline fixture only; does not change the real profile
            path.write_text(json.dumps(candidate))
            _, surfaces = module.load_profile(path)
            fake = types.SimpleNamespace(surfaces=surfaces)
            scene = module.AddTableCollision.make_scene(fake)
            self.assertEqual([obj.id for obj in scene.world.collision_objects],
                             ["work_table", "support_table"])
            for obj in scene.world.collision_objects:
                self.assertAlmostEqual(obj.primitive_poses[0].orientation.z,
                                       math.sin(.116/2), places=6)
            verifier = types.SimpleNamespace(
                get=lambda:types.SimpleNamespace(world=types.SimpleNamespace(
                    collision_objects=scene.world.collision_objects)),
                verify_object=lambda obj, size, expected:None)
            self.scene_module.CubeScene.verify_table(verifier, candidate)
            scene.world.collision_objects.pop()
            with self.assertRaisesRegex(RuntimeError, "support_table missing"):
                self.scene_module.CubeScene.verify_table(verifier, candidate)

    def test_dynamic_table_scene_uses_observed_full_orientation(self):
        from cube_grasp.adaptive import load_adaptive_settings, estimate_scene
        from test_adaptive_cube import SNAPSHOT, replay_cloud
        if not SNAPSHOT.is_dir():
            self.skipTest("onsite snapshot unavailable")
        config, calibration, _ = load_adaptive_settings(ROOT)
        image, cloud, pixels = replay_cloud(SNAPSHOT)
        observed, _ = estimate_scene(image, cloud, pixels, config, calibration)
        objects = [self.scene_module.table_box(observed[key])
                   for key in ("work_table", "support_table")]
        fake = types.SimpleNamespace(
            get=lambda:types.SimpleNamespace(world=types.SimpleNamespace(collision_objects=objects)))
        fake.verify_object = lambda actual, dimensions, expected: self.scene_module.CubeScene.verify_object(
            fake, actual, dimensions, expected)
        # The fixture intentionally remains in torso_link, so no TF node is needed.
        self.scene_module.CubeScene.verify_table(fake, observed)
        objects[0].primitive_poses[0].position.x += .01
        with self.assertRaisesRegex(RuntimeError, "pose readback mismatch"):
            self.scene_module.CubeScene.verify_table(fake, observed)

    def trajectory(self, end=.001):
        from moveit_msgs.msg import RobotTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        t=RobotTrajectory()
        t.joint_trajectory.joint_names=list(self.runtime.pipeline.base.LEFT_ARM_JOINTS)
        for i,value in enumerate((0.,end)):
            p=JointTrajectoryPoint()
            p.positions=[value]*7
            p.time_from_start.sec=i
            t.joint_trajectory.points.append(p)
        return t

    def test_trajectory_rejects_nan_jumps_wrong_joints_and_nonincreasing_time(self):
        self.runtime.check_trajectory(self.trajectory())
        for mode in ("nan","speed","joints","time"):
            t=self.trajectory()
            if mode=="nan":t.joint_trajectory.points[1].positions[0]=float("nan")
            if mode=="speed":t.joint_trajectory.points[1].positions[0]=5.
            if mode=="joints":t.joint_trajectory.joint_names[0]="waist"
            if mode=="time":t.joint_trajectory.points[1].time_from_start.sec=0
            with self.assertRaises((ValueError,RuntimeError)):self.runtime.check_trajectory(t)

    def test_attached_cube_transform_round_trip_includes_payload(self):
        from geometry_msgs.msg import PoseStamped
        scene=object.__new__(self.scene_module.CubeScene)
        scene.node=types.SimpleNamespace(attached_cube=None)
        scene.config=self.config
        scene.attached=None
        calls=[]
        scene.apply=lambda value:calls.append(value)
        scene.get=lambda:types.SimpleNamespace(robot_state=types.SimpleNamespace(attached_collision_objects=calls[-1].robot_state.attached_collision_objects))
        tcp=PoseStamped();tcp.header.frame_id="torso_link"
        q=[.2,.3,.4,.8426149773176358]
        tcp.pose=self.scene_module.pose([.47,.14,-.1],q)
        attached=scene.attach(self.cube,tcp)
        p=attached.object.primitive_poses[0]
        local=[p.position.x,p.position.y,p.position.z]
        np.testing.assert_allclose(qmatrix(q)@local+[.47,.14,-.1],self.cube["center_m"],atol=1e-10)
        local_q=[p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]
        np.testing.assert_allclose(qmatrix(q)@qmatrix(local_q),rz(.3),atol=1e-10)
        self.assertEqual(attached.object.header.frame_id,"left_grasp_tcp")
        self.assertEqual(attached.object.pose.orientation.w,1.)
        self.assertIsNotNone(scene.node.attached_cube)
        scene.restore_world(self.cube)
        self.assertIsNone(scene.node.attached_cube)

    def test_scene_preserves_unrelated_collision_policy_and_only_target_contact(self):
        from moveit_msgs.msg import PlanningScene, AllowedCollisionEntry
        existing=PlanningScene()
        acm=existing.allowed_collision_matrix
        acm.entry_names=["arm_a","arm_b","color_cube_stale"]
        for row in ([False,True,False],[True,False,False],[False,False,False]):
            e=AllowedCollisionEntry();e.enabled=row;acm.entry_values.append(e)
        stale=copy.deepcopy(self.cube);stale["color"]="stale"
        existing.world.collision_objects=[self.scene_module.box(stale)]
        scene=object.__new__(self.scene_module.CubeScene)
        scene.config=self.config;scene.attached=None
        current=existing
        scene.get=lambda:current
        def moveit_sorted_apply(value):
            nonlocal current
            if any(obj.operation==self.scene_module.CollisionObject.REMOVE
                   for obj in value.world.collision_objects):
                current=copy.deepcopy(current)
                current.world.collision_objects=[]
                # MoveIt removes an object's ACM row with the old object.
                matrix=current.allowed_collision_matrix
                matrix.entry_names=["arm_a","arm_b"]
                matrix.entry_values=matrix.entry_values[:2]
                for entry in matrix.entry_values:entry.enabled=entry.enabled[:2]
                return
            matrix=value.allowed_collision_matrix
            original=list(matrix.entry_names)
            order=sorted(range(len(original)),key=lambda i:original[i])
            rows=[list(e.enabled) for e in matrix.entry_values]
            matrix.entry_names=[original[i] for i in order]
            matrix.entry_values=[]
            for i in order:
                e=AllowedCollisionEntry();e.enabled=[rows[i][j] for j in order]
                matrix.entry_values.append(e)
            current=value
        scene.apply=moveit_sorted_apply
        obs=copy.deepcopy(self.observation)
        blue=copy.deepcopy(self.cube);blue.update(color="blue",center_m=[.45,-.15,-.095]);obs["cubes"].append(blue)
        scene.install(obs)
        matrix=scene.get().allowed_collision_matrix
        def allowed(a,b):return matrix.entry_values[matrix.entry_names.index(a)].enabled[matrix.entry_names.index(b)]
        self.assertTrue(allowed("arm_a","arm_b"))
        self.assertTrue(allowed("color_cube_red","left_hand_palm"))
        self.assertTrue(allowed("color_cube_red","work_table"))
        self.assertFalse(allowed("color_cube_blue","left_hand_palm"))
        self.assertFalse(allowed("color_cube_red","arm_a"))
        self.assertNotIn("color_cube_stale",[o.id for o in scene.get().world.collision_objects])

    def test_scene_verifies_composed_geometry_and_rejects_shifted_table(self):
        scene=object.__new__(self.scene_module.CubeScene)
        obj=self.scene_module.box(self.cube)
        expected=copy.deepcopy(obj.primitive_poses[0])
        # MoveIt may put part of the translation in the object pose.
        obj.pose.position.x=.1
        obj.primitive_poses[0].position.x-=.1
        scene.verify_object(obj,[.05]*3,expected)
        obj.pose.position.x+=.03
        with self.assertRaises(RuntimeError):scene.verify_object(obj,[.05]*3,expected)
        obj.pose.position.x-=.03
        obj.primitives[0].dimensions=[.04,.05,.05]
        with self.assertRaises(RuntimeError):scene.verify_object(obj,[.05]*3,expected)

    def fake_execution(self, failure=None):
        from sensor_msgs.msg import JointState
        from contextlib import ExitStack
        runtime=self.runtime
        calls=[]
        main=self.trajectory();lift=self.trajectory()
        target={"position_m":[.47,.14,-.1],"quaternion_xyzw":[0.,0.,0.,1.]}
        state=JointState();state.name=list(runtime.pipeline.base.LEFT_ARM_JOINTS);state.position=[0.]*7
        metadata={"robot_model_sha256":"robot", "observation":self.observation,"target":target,
                  "object_width_m":.05,"start_joint_names":list(state.name),"start_joint_positions":list(state.position)}
        class FakeNode:
            def model_fingerprint(inner):return "robot"
            def validate_scene(inner,*a):pass
            def acquire_scene(inner,color):
                if failure=="drift":raise RuntimeError("cube moved")
                observation=copy.deepcopy(self.observation)
                if failure=="table_drift":observation["scene"]["work_table"]["center_xyz_m"][0]+=.02
                return observation
            def validate_path_shape(inner,*a):pass
            def validate_path_collisions(inner,*a):
                if failure=="collision":raise RuntimeError("collision")
            def execute_trajectory(inner,trajectory,label):calls.append("main" if "main" in label else "lift")
            def check_measured_target(inner,*a):
                if failure=="endpoint" and "main" in calls:raise RuntimeError("endpoint error")
                return state
            def sample_stable_endpoint(inner):return state,[]
            def measured_target_error(inner,*a):return (.1 if failure=="unstable_endpoint" else 0.),"joint"
        node=FakeNode()
        node.fk=types.SimpleNamespace(compute_fk=lambda _:runtime.stamped_pose(target))
        class FakeHand:
            def __init__(inner,*a):pass
            def preopen(inner):calls.append("preopen")
            def close(inner):
                calls.append("close")
                if failure=="hand":raise RuntimeError("no close acknowledgement")
        class FakeScene:
            def __init__(inner,*a):pass
            def install_tables(inner,*a):pass
            def install(inner,*a):pass
            def attach(inner,*a):calls.append("attach")
            def restore_world(inner,*a):calls.append("restore")
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            run=Path(folder);(run/"plan.json").write_text("{}")
            args=types.SimpleNamespace()
            stack.enter_context(patch.object(runtime,"load_plan",return_value=(metadata,self.cube,(main,lift))))
            stack.enter_context(patch.object(runtime,"CubeScene",FakeScene))
            stack.enter_context(patch.object(runtime,"RH56H1GripperStage",FakeHand))
            stack.enter_context(patch.object(runtime,"settle"))
            stack.enter_context(patch.object(runtime.motion,"require_saved_start",return_value=state))
            stack.enter_context(patch.object(runtime.motion,"publish_saved_grasp_cycle_preview"))
            phrase=f"EXECUTE CUBE {run.name} {runtime.file_digest(run/'plan.json')[:12]}"
            stack.enter_context(patch("builtins.input",return_value="wrong" if failure=="approval" else phrase))
            if failure:
                with self.assertRaises((RuntimeError,ValueError)):runtime.execute(node,args,self.config,self.settings_hash,run)
            else:
                runtime.execute(node,args,self.config,self.settings_hash,run)
            record=json.loads((run/"execution.json").read_text())
            self.assertEqual(record["physical_grasp_success"],"unassessed")
            self.assertEqual(record["status"],"failed_or_interrupted" if failure else "motion_completed")
            with self.assertRaises(FileExistsError):runtime.execute(node,args,self.config,self.settings_hash,run)
        return [c for c in calls if c in ("preopen","main","close","lift")]

    def test_grasp_order_and_manual_success_separation(self):
        self.assertEqual(self.fake_execution(),["preopen","main","close","lift"])

    def test_no_motion_on_stale_scene_collision_or_bad_confirmation(self):
        for failure in ("drift","table_drift","collision","approval"):
            self.assertEqual(self.fake_execution(failure),[])

    def test_no_close_or_lift_when_endpoint_bad(self):
        for failure in ("endpoint","unstable_endpoint"):
            self.assertEqual(self.fake_execution(failure),["preopen","main"])

    def test_no_lift_when_close_acknowledgement_fails(self):
        self.assertEqual(self.fake_execution("hand"),["preopen","main","close"])


if __name__=="__main__":
    unittest.main()
