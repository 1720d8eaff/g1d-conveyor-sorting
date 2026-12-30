"""Offline hand adaptation contracts: no device libraries or hardware fixtures."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def candidate_result(backend="graspnet", width=0.05):
    return {
        "schema_version": 1, "backend": backend, "frame": "color_optical_frame",
        "grasp_frame": "graspnet_parallel_jaw" if backend == "graspnet" else "graspgenx_inspire",
        "convention": {"approach_axis": "+X" if backend == "graspnet" else "+Z",
                       "closing_axis": "+Y" if backend == "graspnet" else "+X"},
        "candidates": [{"id": "candidate-1", "T_camera_grasp": np.eye(4).tolist(),
                        "width_m": width, "score": 0.8}],
        "execution_allowed": False, "provenance": "offline_inference",
    }


def calibration():
    return {"T_torso_camera": np.eye(4).tolist(), "camera_status": "verified",
            "T_grasp_tcp": np.eye(4).tolist(), "tcp_status": "verified",
            "tcp_source_frame": "graspnet_parallel_jaw", "pregrasp_distance_m": 0.06,
            "retreat_distance_m": 0.08, "allow_inferred_preview": False}


class GraspHandContracts(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("g1_move.grasp_hand"),
                             "offline hand adapter is not implemented")
        from g1_move import grasp_hand
        self.api = grasp_hand
        self.profiles = self.api.load_profiles(ROOT / "config/grasp_hand_profiles.json")

    def test_legacy_cube_close_keeps_uncontrolled_fingers_unchanged(self):
        command = self.api.legacy_commands(0.05, profiles=self.profiles)
        self.assertEqual(command["finger_ids"], [3, 4, 5, 6])
        self.assertEqual(command["angles"], [1307, 1307, 1350, 880])
        self.assertEqual(command["angle_unit"], "0.1_degree")
        self.assertEqual([c["state"] for c in command["channels"][:2]], ["unchanged", "unchanged"])
        self.assertTrue(all(c["angle"] is None for c in command["channels"][:2]))
        self.assertFalse(command["execution_allowed"])

    def test_legacy_preopen_release_and_narrow_close_use_recorded_rules(self):
        for width, phase, expected in [(0.05, "preopen", 1491), (0.05, "release", 1570),
                                       (0.025, "close", 1194)]:
            command = self.api.legacy_commands(width, phase, profiles=self.profiles)
            self.assertEqual(command["angles"][:2], [expected, expected])

    def test_nonfinite_outside_calibrated_aperture_and_unknown_phase_rejected(self):
        for width in [float("nan"), float("inf"), 0.024, 0.079, True]:
            with self.assertRaises(ValueError):
                self.api.legacy_commands(width, profiles=self.profiles)
        with self.assertRaises(ValueError):
            self.api.legacy_commands(0.05, "squeeze", profiles=self.profiles)

    def test_inactive_anydex_profile_never_becomes_current_hand_commands(self):
        with self.assertRaisesRegex(ValueError, "inactive"):
            self.api.legacy_commands(0.05, profile_id="anydex_ring", profiles=self.profiles)

    def test_left_calibration_is_not_silently_relabelled_for_right_hand(self):
        profiles = copy.deepcopy(self.profiles); profiles["hand"] = "right_RH56H1"
        with self.assertRaisesRegex(ValueError, "left"):
            self.api.legacy_commands(0.05, profiles=profiles)

    def test_profile_cannot_enable_execution_or_exceed_documented_intersection(self):
        altered = copy.deepcopy(self.profiles)
        altered["profiles"]["legacy_two_finger"]["thumb_abduction"] = 680
        with self.assertRaisesRegex(ValueError, "range"):
            self.api.legacy_commands(0.05, profiles=altered)
        altered = copy.deepcopy(self.profiles)
        altered["execution_allowed"] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "execution"):
                self.api.load_profiles(path)

    def test_missing_tcp_does_not_invent_robot_goal(self):
        cal = calibration(); cal["T_grasp_tcp"] = None; cal["tcp_status"] = "missing"
        adapted = self.api.adapt_candidates(candidate_result(), cal, self.profiles)
        item = adapted["candidates"][0]
        self.assertIsNone(item["T_torso_tcp"])
        self.assertIsNone(item["grasp_goal"])
        self.assertIn("tcp_missing", item["blockers"])
        self.assertEqual(item["hand_command"]["angles"], [1307, 1307, 1350, 880])

    def test_source_axes_and_tcp_binding_mismatch_block_composition(self):
        source = candidate_result(); source["convention"]["approach_axis"] = "+Z"
        item = self.api.adapt_candidates(source, calibration(), self.profiles)["candidates"][0]
        self.assertIn("source_convention_mismatch", item["blockers"])
        self.assertIsNone(item["T_torso_tcp"])
        source = candidate_result("graspgenx")
        item = self.api.adapt_candidates(source, calibration(), self.profiles)["candidates"][0]
        self.assertIn("tcp_source_frame_mismatch", item["blockers"])
        self.assertIsNone(item["T_torso_tcp"])

    def test_composition_and_pregrasp_follow_native_approach_in_torso(self):
        source = candidate_result()
        source["candidates"][0]["T_camera_grasp"] = [[0, -1, 0, .1], [1, 0, 0, .2],
                                                          [0, 0, 1, .3], [0, 0, 0, 1]]
        cal = calibration(); cal["T_torso_camera"][0][3] = 1.0; cal["T_grasp_tcp"][0][3] = .02
        result = self.api.adapt_candidates(source, cal, self.profiles)
        item = result["candidates"][0]
        np.testing.assert_allclose(item["grasp_goal"]["position"], [1.1, .22, .3])
        np.testing.assert_allclose(item["pregrasp_goal"]["position"], [1.1, .16, .3])
        np.testing.assert_allclose(item["retreat_goal"]["position"], [1.1, .14, .3])
        np.testing.assert_allclose(item["grasp_goal"]["quaternion_xyzw"], [0, 0, 2**-.5, 2**-.5])
        self.assertEqual(item["grasp_goal"]["frame"], "torso_link")
        self.assertFalse(result["execution_allowed"])
        self.assertFalse(item["execution_allowed"])

    def test_inferred_transform_requires_explicit_preview_opt_in(self):
        cal = calibration(); cal["tcp_status"] = "inferred"
        item = self.api.adapt_candidates(candidate_result(), cal, self.profiles)["candidates"][0]
        self.assertIsNone(item["T_torso_tcp"])
        cal["allow_inferred_preview"] = True
        item = self.api.adapt_candidates(candidate_result(), cal, self.profiles)["candidates"][0]
        self.assertIsNotNone(item["T_torso_tcp"])
        self.assertIn("tcp_unverified", item["blockers"])
        self.assertFalse(item["execution_allowed"])

    def test_graspgenx_missing_width_kept_missing_and_approach_is_z(self):
        source = candidate_result("graspgenx", width=None)
        cal = calibration(); cal["tcp_source_frame"] = "graspgenx_inspire"
        item = self.api.adapt_candidates(source, cal, self.profiles)["candidates"][0]
        self.assertIn("width_missing", item["blockers"])
        self.assertIsNone(item["hand_command"])
        np.testing.assert_allclose(item["pregrasp_goal"]["position"], [0, 0, -.06])

    def test_invalid_rigid_transform_is_blocked_without_mutating_input(self):
        source = candidate_result(); source["candidates"][0]["T_camera_grasp"][0][0] = 2
        before = copy.deepcopy(source)
        item = self.api.adapt_candidates(source, calibration(), self.profiles)["candidates"][0]
        self.assertIn("invalid_candidate_transform", item["blockers"])
        self.assertIsNone(item["T_torso_tcp"])
        self.assertEqual(source, before)

    def test_execution_flag_in_input_is_rejected(self):
        source = candidate_result(); source["execution_allowed"] = True
        with self.assertRaisesRegex(ValueError, "execution"):
            self.api.adapt_candidates(source, calibration(), self.profiles)

    def test_invalid_numeric_candidate_still_returns_strict_json_review(self):
        source = candidate_result(width=float("nan"))
        source["candidates"][0]["T_camera_grasp"][0][0] = float("nan")
        result = self.api.adapt_candidates(source, calibration(), self.profiles)
        json.dumps(result, allow_nan=False)
        self.assertIsNone(result["candidates"][0]["hand_command"])

    def test_numeric_string_width_is_normalized_before_preopen_check(self):
        source = candidate_result(width="0.075")
        item = self.api.adapt_candidates(source, calibration(), self.profiles)["candidates"][0]
        self.assertIn("legacy_preopen_narrower_than_object", item["blockers"])
        self.assertEqual(item["width_m"], .075)


if __name__ == "__main__":
    unittest.main()
