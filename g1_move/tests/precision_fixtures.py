"""Declared synthetic inputs; these are never hardware evidence."""
import copy
import math


def yaw(degrees):
    a = math.radians(degrees) / 2
    return [0.0, 0.0, math.sin(a), math.cos(a)]


def pose(x=0., y=0., z=0., degrees=0.):
    return {"position_m": [x, y, z], "quaternion_xyzw": yaw(degrees)}


def catalog(verified=False):
    return {"schema_version": 1, "catalog_id": "test-catalog", "objects": [
        {"id": f"object_{i:02}", "label": f"Test object {i}", "verified": verified,
         "reference_point_id": "center", "reference_point_m": [0., 0., 0.],
         "symmetry": {"type": "none", "declared_before_run": True},
         "geometry_measured": verified, "payload_id": None}
        for i in range(1, 5)],
        "regions": [{"id": f"region_{i}", "frame_id": "measurement_world", "verified": verified,
                     "table_frame_quaternion_xyzw": [0., 0., 0., 1.],
                     "target_pose": pose(x=i / 10)} for i in range(1, 4)],
        "payloads": {"empty": None}, "stations": {"default": {"verified": False}},
        "waist_postures": [{"id": f"waist_pose_{i}", "verified": verified,
                             "joint_positions": {"torso_Joint": (i-1)*.05, "Yaw_Joint": 0.}}
                            for i in (1, 2)], "lift_status": "pending_native_interface"}


def external(provenance="synthetic"):
    return {"schema_version": 1, "validation_id": "metrology-check-1", "provenance": provenance,
            "frame_id": "measurement_world", "independent_of_robot_fk": True,
            "valid_from_utc": "2026-10-19T00:00:00+00:00", "valid_until_utc": "2026-10-19T23:59:59+00:00",
            "source": {"kind": "external_metrology", "device_id": "test-device",
                       "calibration_id": "test-calibration", "verified": provenance == "hardware", "robot_fk_used": False},
            "fit_point_ids": ["fit-1", "fit-2", "fit-3"],
            "checks": [{"point_id": f"holdout-{i}", "used_in_fit": False,
                        "reference_pose": pose(*xyz), "measured_pose": pose(*xyz)}
                       for i, xyz in enumerate(([0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]))]}


def attempt(trial=None, provenance="synthetic", index=1, previous=None):
    trial = trial or {"trial_id": "left-object_01-region_1-r01", "arm": "left", "object_id": "object_01", "region_id": "region_1", "repeat": 1}
    result = {"schema_version": 1, "attempt_id": trial["trial_id"] + f"-a{index:02}",
            "trial_id": trial["trial_id"], "arm": trial["arm"], "object_id": trial["object_id"],
            "region_id": trial["region_id"], "attempt_index": index, "previous_attempt_id": previous,
            "provenance": provenance, "terminal_state": "completed", "grasp_verified": True,
            "waist_posture_id": trial.get("waist_posture_id", "waist_pose_1"),
            "started_monotonic": 100., "finished_monotonic": 110., "duration_s": 10.,
            "started_at_utc": "2026-10-19T00:00:00+00:00", "settled_at_utc": "2026-10-19T00:00:04+00:00", "finished_at_utc": "2026-10-19T00:00:10+00:00",
            "released": True, "settled": True,
            "observation": {"schema_version": 1, "provenance": provenance, "object_id": trial["object_id"],
                            "reference_point_id": "center", "frame_id": "measurement_world",
                            "validation_id": "metrology-check-1", "source_kind": "external_metrology",
                            "evidence_id": "synthetic-observation-" + trial["trial_id"] + str(index),
                            "captured_at": "2026-10-19T00:00:05+00:00", "robot_fk_used": False,
                            "source_verified": provenance == "hardware", "device_id": "test-device", "calibration_id": "test-calibration",
                            "pose": pose(x=int(trial["region_id"][-1]) / 10)}}
    if provenance == "hardware":
        for name, stage, timestamp in (("grasp_evidence", "hold", "2026-10-19T00:00:02+00:00"),
                                       ("settle_evidence", "settle", "2026-10-19T00:00:04+00:00")):
            result[name] = {"stage": stage, "trial_id": trial["trial_id"], "object_id": trial["object_id"],
                            "provenance": "hardware", "source_kind": "external_metrology", "source_verified": True,
                            "evidence_id": result["attempt_id"] + "-" + stage, "captured_at": timestamp,
                            "grasp_verified": True, "settled": True, "released": True}
    return result


def ledger(attempts):
    return {"schema_version": 1, "closed": True, "expected_attempt_count": len(attempts),
            "started_attempts": [{k: a.get(k) for k in ("attempt_id", "trial_id", "attempt_index", "previous_attempt_id")}
                                 for a in attempts],
            "completed_attempt_ids": [a["attempt_id"] for a in attempts]}
