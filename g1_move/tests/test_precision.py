import copy
import importlib.util
import unittest

from precision_fixtures import attempt, catalog, external, pose


class PrecisionContracts(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("g1_move.precision"), "independent precision module is not implemented")
        from g1_move.precision import score_attempt, validate_external_measurement
        self.score = score_attempt
        self.validate = validate_external_measurement

    def test_holdout_cannot_reuse_fit_point_or_fk(self):
        data = external()
        data["checks"][0]["point_id"] = "fit-1"
        self.assertFalse(self.validate(data)["passed"])
        data = external(); data["source"]["robot_fk_used"] = True
        self.assertFalse(self.validate(data)["passed"])

    def test_holdout_rejects_over_3mm_or_one_degree_and_missing_orientation(self):
        for replacement in (pose(x=.0031), pose(degrees=1.01), {"position_m": [0, 0, 0]}):
            data = external(); data["checks"][0]["measured_pose"] = replacement
            self.assertFalse(self.validate(data)["passed"])

    def test_synthetic_validation_never_becomes_hardware_eligible(self):
        result = self.validate(external())
        self.assertTrue(result["passed"])
        self.assertFalse(result["hardware_eligible"])

    def test_scoring_uses_3d_reference_point_not_each_axis(self):
        a = attempt(); a["observation"]["pose"] = pose(.108, .008)
        result = self.score(a, catalog(), external_validation=external())
        self.assertFalse(result["precision_pass"])
        self.assertAlmostEqual(result["position_error_m"], .0113137085)

    def test_orientation_symmetry_must_be_declared_before_run(self):
        cat = catalog(); cat["objects"][0]["symmetry"] = {"type": "cyclic", "axis": [0, 0, 1], "order": 4, "declared_before_run": True}
        a = attempt(); a["observation"]["pose"] = pose(.1, degrees=90)
        self.assertTrue(self.score(a, cat, external_validation=external())["precision_pass"])
        cat["objects"][0]["symmetry"]["declared_before_run"] = False
        self.assertFalse(self.score(a, cat, external_validation=external())["precision_pass"])

    def test_rotated_offset_reference_point_is_measured(self):
        cat = catalog(); cat["objects"][0]["reference_point_m"] = [.02, 0, 0]
        a = attempt(); a["observation"]["pose"] = pose(.1, degrees=180)
        result = self.score(a, cat, external_validation=external())
        self.assertAlmostEqual(result["position_error_m"], .04)

    def test_missing_measurement_and_ack_only_are_failures(self):
        a = attempt(); a.pop("observation")
        self.assertFalse(self.score(a, catalog(), external_validation=external())["precision_pass"])
        a = attempt(); a["grasp_verified"] = False; a["gripper_closed_ack"] = True
        self.assertFalse(self.score(a, catalog(), external_validation=external())["task_pass"])

    def test_synthetic_attempt_cannot_pass_hardware(self):
        result = self.score(attempt(), catalog(), external_validation=external())
        self.assertTrue(result["task_pass"])
        self.assertFalse(result["hardware_pass"])

    def test_frame_or_validation_identity_mismatch_rejected(self):
        for key, value in (("frame_id", "other"), ("validation_id", "other"), ("robot_fk_used", True)):
            a = attempt(); a["observation"][key] = value
            self.assertFalse(self.score(a, catalog(), external_validation=external())["precision_pass"])

    def test_limits_cannot_be_relaxed(self):
        self.assertFalse(self.validate(external(), {"external_position_limit_m": .1})["passed"])

    def test_hardware_observation_must_bind_source_and_recorded_time_window(self):
        for key, value in (("source_verified", False), ("device_id", "other"), ("calibration_id", "other"),
                           ("captured_at", "2000-01-01T00:00:00+00:00")):
            a = attempt(provenance="hardware"); a["observation"][key] = value
            self.assertFalse(self.score(a, catalog(True), external_validation=external("hardware"))["hardware_pass"])

    def test_historical_bound_hardware_record_is_evaluated_in_its_recorded_window(self):
        result = self.score(attempt(provenance="hardware"), catalog(True), external_validation=external("hardware"))
        self.assertTrue(result["hardware_pass"], result)

    def test_hardware_ack_or_stale_hold_evidence_cannot_prove_grasp(self):
        for patch in ({"source_kind": "gripper_ack"}, {"captured_at": "2000-01-01T00:00:00+00:00"}, {"trial_id": "other"}):
            a = attempt(provenance="hardware"); a["grasp_evidence"].update(patch)
            self.assertFalse(self.score(a, catalog(True), external_validation=external("hardware"))["hardware_pass"])

    def test_hardware_release_summary_cannot_override_external_release_evidence(self):
        for patch in ({"released": False}, {"captured_at": "2026-10-19T00:00:03+00:00"}):
            a = attempt(provenance="hardware"); a["settle_evidence"].update(patch)
            self.assertFalse(self.score(a, catalog(True), external_validation=external("hardware"))["hardware_pass"])

    def test_table_yaw_is_acceptance_full_so3_is_diagnostic(self):
        import math
        a = attempt(); a["observation"]["pose"]["quaternion_xyzw"] = [math.sin(math.radians(5)), 0., 0., math.cos(math.radians(5))]
        result = self.score(a, catalog(), external_validation=external())
        self.assertTrue(result["precision_pass"])
        self.assertAlmostEqual(result["yaw_error_deg"], 0.)
        self.assertAlmostEqual(result["orientation_error_deg"], 10.)

    def test_undefined_symmetry_is_not_silently_asymmetric(self):
        cat = catalog(); cat["objects"][0]["symmetry"] = None
        self.assertFalse(self.score(attempt(), cat, external_validation=external())["precision_pass"])
