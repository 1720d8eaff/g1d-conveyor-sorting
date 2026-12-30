"""Saved RGB-D replay and adaptive-scene safety checks; never uses ROS/robot."""
import copy
import json
import math
from pathlib import Path
import unittest

import cv2
import numpy as np

from cube_grasp.adaptive import (ADAPTIVE_SCHEMA, AdaptiveStableScene,
    compare_adaptive_scenes, decode_adaptive_packet, estimate_scene,
    load_adaptive_settings, validate_adaptive_cube)
from cube_grasp.calibration import solve_camera_to_torso
from cube_grasp.core import digest, rz
from cube_grasp.perception import detect_cubes

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT/"runs/g1d_d435_snapshot_20261012_120125"


def replay_cloud(snapshot):
    meta = json.loads((snapshot/"metadata.json").read_text())
    image = cv2.imread(str(snapshot/"color.png"))
    depth = cv2.imread(str(snapshot/"depth_raw.png"), cv2.IMREAD_UNCHANGED).astype(float)
    depth *= meta["depth_scale_m_per_unit"]
    intr = meta["color_intrinsics"]
    u, v = np.meshgrid(np.arange(depth.shape[1]), np.arange(depth.shape[0]))
    points = np.stack(((u-intr["ppx"])*depth/intr["fx"],
                       (v-intr["ppy"])*depth/intr["fy"], depth), axis=-1).reshape(-1,3)
    pixels = np.c_[u.ravel(), v.ravel()]
    good = depth.ravel() > .2
    return image, points[good][::2], pixels[good][::2]


class AdaptiveCubeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.calibration, cls.settings_hash = load_adaptive_settings(ROOT)
        cls.image, cls.points, cls.pixels = replay_cloud(SNAPSHOT)

    def scene_and_cube(self, points=None):
        scene, tabletop = estimate_scene(self.image, self.points if points is None else points,
                                         self.pixels, self.config, self.calibration)
        cubes, rejected = detect_cubes(self.image, self.points if points is None else points,
                                       self.pixels, self.config, scene)
        cube = next(c for c in cubes if c["color"] == "yellow")
        validate_adaptive_cube(cube, scene, self.config, self.calibration, tabletop)
        return scene, cube

    def packet(self, scene, cube, seq=1):
        return {"schema": ADAPTIVE_SCHEMA, "frame_id": "torso_link", "session": "saved-replay",
                "seq":seq, "capture_unix_s":100.+seq*.04,
                "settings_sha256":self.settings_hash, "scene":scene,
                "scene_sha256":digest(scene), "cubes":[cube], "rejected":{}}

    def test_unverified_one_time_calibration_blocks_motion(self):
        self.assertFalse(self.calibration["verified"])
        with self.assertRaisesRegex(ValueError, "not verified"):
            load_adaptive_settings(ROOT, require_verified=True)

    @unittest.skipUnless(SNAPSHOT.is_dir(), "onsite snapshot unavailable")
    def test_saved_snapshot_fits_table_and_yellow_cube(self):
        scene, cube = self.scene_and_cube()
        self.assertAlmostEqual(scene["work_table"]["yaw_rad"], .1, delta=.04)
        self.assertAlmostEqual(scene["work_table"]["top_z_m"], -.13, delta=.008)
        self.assertGreater(scene["quality"]["plane_points"], 10000)
        self.assertAlmostEqual(cube["edge_m"], .0495)
        self.assertAlmostEqual(cube["center_m"][0], .367, delta=.008)
        packet = self.packet(scene,cube)
        decode_adaptive_packet(json.dumps(packet).encode(),self.config,self.calibration,
                               self.settings_hash,100.04)
        packet["scene"]["work_table"]["center_xyz_m"][0]+=.01
        with self.assertRaisesRegex(ValueError,"digest mismatch"):
            decode_adaptive_packet(json.dumps(packet).encode(),self.config,self.calibration,
                                   self.settings_hash,100.04)
        # A sender can recompute the per-frame digest. The physical table
        # dimensions and support relationship must still be checked.
        packet["scene_sha256"] = digest(packet["scene"])
        with self.assertRaisesRegex(ValueError,"calibrated construction"):
            decode_adaptive_packet(json.dumps(packet).encode(),self.config,self.calibration,
                                   self.settings_hash,100.04)
        packet["scene"]["work_table"]["center_xyz_m"][0]-=.01
        packet["scene"]["support_table"]["size_xyz_m"][0]+=.1
        packet["scene_sha256"] = digest(packet["scene"])
        with self.assertRaisesRegex(ValueError,"dimensions differ"):
            decode_adaptive_packet(json.dumps(packet).encode(),self.config,self.calibration,
                                   self.settings_hash,100.04)

    @unittest.skipUnless(SNAPSHOT.is_dir(), "onsite snapshot unavailable")
    def test_relaxed_depth_evidence_is_observation_only(self):
        scene, cube = self.scene_and_cube()
        cube["table_ring_hits"] = 6
        diagnostic = self.packet(scene, cube)
        decode_adaptive_packet(json.dumps(diagnostic).encode(), self.config, self.calibration,
                               self.settings_hash, 100.04)
        approved = copy.deepcopy(self.calibration)
        approved["verified"] = True
        approved["camera_to_torso_status"] = "verified"
        approved_hash = digest({"config": self.config, "calibration": approved})
        diagnostic["settings_sha256"] = approved_hash
        with self.assertRaisesRegex(ValueError, "requires 8/8"):
            decode_adaptive_packet(json.dumps(diagnostic).encode(), self.config, approved,
                                   approved_hash, 100.04)

    @unittest.skipUnless(SNAPSHOT.is_dir(), "onsite snapshot unavailable")
    def test_scene_tracks_robot_relative_translation_including_column_height(self):
        first, cube = self.scene_and_cube()
        rotation = np.array(self.config["T_torso_color_optical"])[:3,:3]
        delta = np.array([.04,-.06,.12])
        moved_points = self.points+delta@rotation
        second, moved_cube = self.scene_and_cube(moved_points)
        np.testing.assert_allclose(
            np.array(second["work_table"]["center_xyz_m"])-first["work_table"]["center_xyz_m"],
            delta, atol=.003)
        np.testing.assert_allclose(np.array(moved_cube["center_m"])-cube["center_m"],
                                   delta, atol=.003)
        old, new = self.packet(first,cube), self.packet(second,moved_cube)
        old["selected_color"] = new["selected_color"] = "yellow"
        with self.assertRaisesRegex(ValueError,"moved"):
            compare_adaptive_scenes(old,new,self.config)

    @unittest.skipUnless(SNAPSHOT.is_dir(), "onsite snapshot unavailable")
    def test_missing_depth_and_unknown_table_edge_fail_closed(self):
        with self.assertRaisesRegex(ValueError,"too few green"):
            estimate_scene(self.image,self.points[:100],self.pixels[:100],self.config,self.calibration)
        scene, cube = self.scene_and_cube()
        unsafe = copy.deepcopy(cube)
        unsafe["center_m"][0] = scene["quality"]["inferred_near_x_m"]+.02
        with self.assertRaisesRegex(ValueError,"boundary"):
            validate_adaptive_cube(unsafe,scene,self.config,self.calibration)

    def test_hand_eye_solver_recovers_rigid_transform_and_rejects_bad_input(self):
        camera = np.array([[.0,.0,.4],[.1,.0,.4],[.0,.1,.4],[.1,.1,.4],
                           [.0,.0,.6],[.1,.0,.6],[.0,.1,.6],[.1,.1,.6]])
        rotation = rz(.2)
        torso = camera@rotation.T+[.08,.03,.35]
        matrix, report = solve_camera_to_torso(camera,torso)
        np.testing.assert_allclose(matrix[:3,:3],rotation,atol=1e-12)
        np.testing.assert_allclose(matrix[:3,3],[.08,.03,.35],atol=1e-12)
        self.assertLess(report["rms_m"],1e-12)
        with self.assertRaises(ValueError):
            solve_camera_to_torso(camera[:4],torso[:4])

    @unittest.skipUnless(SNAPSHOT.is_dir(), "onsite snapshot unavailable")
    def test_stability_requires_stationary_table_not_just_stationary_cube(self):
        scene, cube = self.scene_and_cube()
        tracker = AdaptiveStableScene(self.config)
        tracker.select_color("yellow")
        for i in range(10):
            packet = self.packet(copy.deepcopy(scene),copy.deepcopy(cube),seq=i)
            packet["scene"]["work_table"]["center_xyz_m"][0] += i*.002
            tracker.push(packet,i*.04)
        with self.assertRaisesRegex(ValueError,"tabletop scene not stable"):
            tracker.snapshot("yellow",.4)

    @unittest.skipUnless(SNAPSHOT.is_dir(), "onsite snapshot unavailable")
    def test_adaptive_tracking_tolerates_camera_processing_jitter_but_not_stale_gap(self):
        scene, cube = self.scene_and_cube()
        tracker = AdaptiveStableScene(self.config)
        tracker.select_color("yellow")
        for i in range(10):
            tracker.push(self.packet(copy.deepcopy(scene), copy.deepcopy(cube), seq=i), i*.34)
        self.assertEqual(tracker.snapshot("yellow", 3.06)["sample_count"], 10)
        tracker.push(self.packet(copy.deepcopy(scene), copy.deepcopy(cube), seq=11), 3.7)
        with self.assertRaisesRegex(ValueError, "waiting for fresh"):
            tracker.snapshot("yellow", 3.7)


if __name__ == "__main__":
    unittest.main()
