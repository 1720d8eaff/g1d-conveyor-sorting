"""Independent object-pose metrology. No robot, network, FK or SDK I/O.

Evidence labels are supplied by the observation source, not authenticated by this
module. Synthetic/replay inputs are useful for checking arithmetic and can never
produce hardware_pass. Reference points are in the object's declared local frame.
"""
from __future__ import annotations

import copy
import json
import math
from datetime import datetime
from pathlib import Path

DEFAULT_PRECISION = {
    "schema_version": 1,
    "position_limit_m": 0.010,
    "orientation_limit_deg": 5.0,
    "orientation_metric": "table_yaw",
    "external_position_limit_m": 0.003,
    "external_orientation_limit_deg": 1.0,
    "minimum_holdout_points": 3,
    "minimum_success_rate": 0.95,
    "max_corrections": 1,
    "max_correction_position_m": 0.010,
    "max_correction_orientation_deg": 5.0,
    "live_enabled": False,
    "max_observation_age_s": 0.5,
    "waist_posture_tolerance_rad": 0.015,
    "phase_speed_scales": {"approach": 0.5, "grasp": 0.2, "transport": 0.6, "preplace": 0.2, "correction": 0.15},
}


def number(value, label="value"):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def vector(value, length, label):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label} must contain {length} numbers")
    return [number(x, label) for x in value]


def quaternion(value):
    q = vector(value, 4, "quaternion_xyzw")
    norm = math.sqrt(sum(x*x for x in q))
    if abs(norm - 1.) > 1e-4:
        raise ValueError("quaternion_xyzw must be unit length")
    return [x / norm for x in q]


def pose_components(pose):
    if not isinstance(pose, dict):
        raise ValueError("pose is missing")
    return vector(pose.get("position_m"), 3, "position_m"), quaternion(pose.get("quaternion_xyzw"))


def _multiply(a, b):
    x, y, z, w = a; X, Y, Z, W = b
    return [w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
            w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z]


def _rotate(q, p):
    return _multiply(_multiply(q, [*p, 0.]), [-q[0], -q[1], -q[2], q[3]])[:3]


def validate_symmetry(symmetry, reference_point=None):
    if not isinstance(symmetry, dict) or symmetry.get("declared_before_run") is not True:
        raise ValueError("object symmetry must be declared before the run")
    kind = symmetry.get("type")
    if kind == "none":
        return {"type": "none", "declared_before_run": True}
    if kind not in {"cyclic", "continuous_axial"}:
        raise ValueError("supported symmetry types: none, cyclic, continuous_axial")
    axis = vector(symmetry.get("axis"), 3, "symmetry axis")
    norm = math.sqrt(sum(x*x for x in axis))
    if abs(norm - 1.) > 1e-4:
        raise ValueError("symmetry axis must be unit length")
    axis = [x / norm for x in axis]
    if reference_point is not None:
        point = vector(reference_point, 3, "reference_point_m")
        projected = sum(x*y for x, y in zip(point, axis))
        if math.sqrt(sum((x-projected*y)**2 for x, y in zip(point, axis))) > 1e-8:
            raise ValueError("reference point must be invariant under the declared axial symmetry")
    result = {"type": kind, "axis": axis, "declared_before_run": True}
    if kind == "cyclic":
        order = symmetry.get("order")
        if isinstance(order, bool) or not isinstance(order, int) or not 2 <= order <= 360:
            raise ValueError("cyclic symmetry order must be an integer from 2 to 360")
        result["order"] = order
    return result


def orientation_error_deg(actual, target, symmetry=None):
    actual = quaternion(actual); target = quaternion(target)
    symmetry = validate_symmetry(symmetry or {"type": "none", "declared_before_run": True})
    if symmetry["type"] == "continuous_axial":
        a = _rotate(actual, symmetry["axis"]); b = _rotate(target, symmetry["axis"])
        return math.degrees(math.acos(max(-1., min(1., sum(x*y for x, y in zip(a, b))))))
    candidates = [target]
    if symmetry["type"] == "cyclic":
        candidates = [_multiply(target, [*(x*math.sin(math.pi*k/symmetry["order"]) for x in symmetry["axis"]),
                                         math.cos(math.pi*k/symmetry["order"])])
                      for k in range(symmetry["order"])]
    return min(math.degrees(2*math.acos(min(1., abs(sum(a*b for a, b in zip(actual, q)))))) for q in candidates)


def pose_errors(actual, target, reference_point=(0., 0., 0.), symmetry=None):
    ap, aq = pose_components(actual); tp, tq = pose_components(target)
    point = vector(reference_point, 3, "reference_point_m")
    symmetry = validate_symmetry(symmetry or {"type": "none", "declared_before_run": True}, point)
    ar = [x+y for x, y in zip(ap, _rotate(aq, point))]
    tr = [x+y for x, y in zip(tp, _rotate(tq, point))]
    return math.sqrt(sum((a-b)**2 for a, b in zip(ar, tr))), orientation_error_deg(aq, tq, symmetry)


def utc_stamp(value, label="timestamp"):
    if not isinstance(value, str): raise ValueError(f"{label} is missing")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None: raise ValueError(f"{label} must include timezone")
    return stamp


def table_yaw_error_deg(actual, target, table_orientation, symmetry):
    """Heading of object local +X projected into the declared table XY plane."""
    aq = quaternion(actual); tq = quaternion(target); table = quaternion(table_orientation)
    inverse = [-table[0], -table[1], -table[2], table[3]]
    symmetry = validate_symmetry(symmetry)
    def heading(q):
        axis = _rotate(_multiply(inverse, q), [1., 0., 0.])
        if math.hypot(axis[0], axis[1]) < 1e-8: raise ValueError("table yaw is undefined because the declared heading axis is vertical")
        return math.atan2(axis[1], axis[0])
    if symmetry["type"] == "continuous_axial":
        # Free yaw is justified only when this continuous symmetry is actually
        # around the table normal; a tilted cylinder cannot silently waive yaw.
        for q in (aq, tq):
            axis = _rotate(_multiply(inverse, q), symmetry["axis"])
            if math.hypot(axis[0], axis[1]) > 1e-6: raise ValueError("continuous yaw symmetry axis is not aligned with the table normal")
        return 0.
    candidates = [tq]
    if symmetry["type"] == "cyclic":
        candidates = [_multiply(tq, [*(x*math.sin(math.pi*k/symmetry["order"]) for x in symmetry["axis"]), math.cos(math.pi*k/symmetry["order"])]) for k in range(symmetry["order"])]
    actual_yaw = heading(aq)
    return min(abs(math.degrees(math.atan2(math.sin(actual_yaw-heading(q)), math.cos(actual_yaw-heading(q))))) for q in candidates)


def load_precision_config(root_or_json_path=None):
    config = copy.deepcopy(DEFAULT_PRECISION)
    if root_or_json_path is not None:
        if isinstance(root_or_json_path, dict):
            incoming = root_or_json_path
        else:
            path = Path(root_or_json_path)
            if path.is_dir(): path = path / "config" / "precision.json"
            incoming = json.loads(path.read_text())
        if not isinstance(incoming, dict): raise ValueError("precision config must be an object")
        config.update(incoming)
    for key in ("position_limit_m", "orientation_limit_deg", "external_position_limit_m", "external_orientation_limit_deg",
                "max_correction_position_m", "max_correction_orientation_deg"):
        value = number(config[key], key)
        if not 0 < value <= DEFAULT_PRECISION[key]:
            raise ValueError(f"{key} cannot relax the agreed bound {DEFAULT_PRECISION[key]}")
    if not .95 <= number(config["minimum_success_rate"]) <= 1.:
        raise ValueError("minimum_success_rate must be at least 0.95")
    if type(config["minimum_holdout_points"]) is not int or config["minimum_holdout_points"] < 3:
        raise ValueError("at least three independent holdout points are required")
    if type(config["max_corrections"]) is not int or not 0 <= config["max_corrections"] <= 1:
        raise ValueError("at most one correction is allowed")
    if type(config["live_enabled"]) is not bool: raise ValueError("live_enabled must be boolean")
    if config["orientation_metric"] not in {"table_yaw", "full_so3"}: raise ValueError("unknown orientation acceptance metric")
    for key in ("max_observation_age_s", "waist_posture_tolerance_rad"):
        if not 0 < number(config[key], key) <= DEFAULT_PRECISION[key]: raise ValueError(f"{key} cannot relax the established bound")
    scales = config["phase_speed_scales"]
    if not isinstance(scales, dict) or set(scales) != set(DEFAULT_PRECISION["phase_speed_scales"]): raise ValueError("phase speed scales must cover each motion phase")
    if any(not 0 < number(v, "phase speed scale") <= 1 for v in scales.values()): raise ValueError("phase speed scale must be in (0, 1]")
    if scales["preplace"] >= scales["transport"] or scales["correction"] >= scales["transport"]: raise ValueError("preplacement and correction must be slower than transport")
    return config


def validate_external_measurement(data, config=None):
    """Check untouched physical holdout points; never fit/repair their transform.

    Returns a failed report for malformed or incomplete evidence. Source identity
    declarations are retained; this function cannot authenticate sensor hardware.
    """
    result = {"schema_version": 1, "passed": False, "hardware_eligible": False,
              "validation_id": data.get("validation_id") if isinstance(data, dict) else None,
              "frame_id": data.get("frame_id") if isinstance(data, dict) else None,
              "checks": [], "issues": []}
    try:
        policy = load_precision_config(config)
        if not isinstance(data, dict) or data.get("schema_version") != 1: raise ValueError("invalid external measurement schema")
        for key in ("validation_id", "frame_id"):
            if not isinstance(data.get(key), str) or not data[key].strip(): raise ValueError(f"missing {key}")
        source = data.get("source", {})
        if source.get("kind") != "external_metrology" or source.get("robot_fk_used") is not False or data.get("independent_of_robot_fk") is not True:
            raise ValueError("independent external metrology is required; FK cannot validate itself")
        if not source.get("device_id") or not source.get("calibration_id"):
            raise ValueError("external device and calibration identities are required")
        if data.get("provenance") not in {"hardware", "synthetic", "replay"}: raise ValueError("unknown evidence provenance")
        fit = data.get("fit_point_ids")
        if not isinstance(fit, list) or not fit or any(not isinstance(x, str) or not x for x in fit) or len(set(fit)) != len(fit):
            raise ValueError("the points used for fitting must be explicitly listed")
        checks = data.get("checks")
        if not isinstance(checks, list) or len(checks) < policy["minimum_holdout_points"]:
            raise ValueError("insufficient independent holdout points")
        seen = set(); reference_points = []
        for check in checks:
            point_id = check.get("point_id")
            if not isinstance(point_id, str) or not point_id or point_id in seen or point_id in fit or check.get("used_in_fit") is not False:
                raise ValueError("holdout point is duplicated, was fitted, or lacks an explicit held-out identity")
            seen.add(point_id)
            reference_points.append(pose_components(check.get("reference_pose"))[0])
            position, orientation = pose_errors(check.get("measured_pose"), check.get("reference_pose"))
            passed = position <= policy["external_position_limit_m"] + 1e-12 and orientation <= policy["external_orientation_limit_deg"] + 1e-9
            result["checks"].append({"point_id": point_id, "position_error_m": position, "orientation_error_deg": orientation, "passed": passed})
        origin = reference_points[0]
        vectors = [[x-y for x, y in zip(p, origin)] for p in reference_points[1:]]
        independent = any(sum(c*c for c in [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]) > 1e-16
                          for a in vectors for b in vectors)
        if not independent: raise ValueError("holdout reference points must be physically distinct and noncollinear")
        result["passed"] = all(x["passed"] for x in result["checks"])
        if not result["passed"]: result["issues"].append("holdout residual exceeds 3 mm / 1 degree policy")
        result["provenance"] = data["provenance"]
        result["source"] = copy.deepcopy(source)
        result["hardware_eligible"] = result["passed"] and data["provenance"] == "hardware" and source.get("verified") is True
        if data["provenance"] == "hardware":
            try:
                start = utc_stamp(data.get("valid_from_utc"), "validation valid_from_utc")
                end = utc_stamp(data.get("valid_until_utc"), "validation valid_until_utc")
                if end <= start: raise ValueError("external validation validity window is empty")
                result.update(valid_from_utc=data["valid_from_utc"], valid_until_utc=data["valid_until_utc"])
            except ValueError as exc:
                result["hardware_eligible"] = False
                result["issues"].append(str(exc))
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        result["issues"].append(str(exc))
    result["evidence_limit"] = "Source metadata is declared by the input; this arithmetic check does not authenticate an instrument."
    return result


def score_attempt(attempt, catalog, config=None, external_validation=None):
    """Score one retained attempt, never replace a failed attempt with a retry."""
    result = {"schema_version": 1, "attempt_id": attempt.get("attempt_id") if isinstance(attempt, dict) else None,
              "precision_pass": False, "task_pass": False, "hardware_pass": False,
              "measurement_complete": False, "position_error_m": None, "yaw_error_deg": None, "orientation_error_deg": None, "issues": []}
    try:
        policy = load_precision_config(config)
        if not isinstance(attempt, dict) or attempt.get("schema_version") != 1: raise ValueError("invalid attempt schema")
        obj = next((x for x in catalog["objects"] if x["id"] == attempt.get("object_id")), None)
        region = next((x for x in catalog["regions"] if x["id"] == attempt.get("region_id")), None)
        if obj is None or region is None: raise ValueError("attempt references an unregistered object or region")
        observation = attempt.get("observation")
        if not isinstance(observation, dict) or observation.get("schema_version") != 1: raise ValueError("independent object pose observation is missing")
        if observation.get("source_kind") != "external_metrology" or observation.get("robot_fk_used") is not False:
            raise ValueError("object measurement must be independent of robot FK")
        if observation.get("provenance") not in {"hardware", "synthetic", "replay"}: raise ValueError("unknown observation provenance")
        for key, expected in (("object_id", obj["id"]), ("reference_point_id", obj.get("reference_point_id")), ("frame_id", region.get("frame_id"))):
            if not expected or observation.get(key) != expected: raise ValueError(f"observation {key} does not match the declared task")
        if not observation.get("evidence_id"): raise ValueError("measurement evidence identity is missing")
        stamp = utc_stamp(observation.get("captured_at"), "measurement timestamp")
        validation = validate_external_measurement(external_validation, policy)
        result["external_validation"] = validation
        if not validation["passed"]: raise ValueError("independent holdout validation did not pass")
        if observation.get("validation_id") != validation["validation_id"] or observation["frame_id"] != validation["frame_id"]:
            raise ValueError("observation does not match the validated external frame/calibration")
        symmetry = validate_symmetry(obj.get("symmetry"), obj.get("reference_point_m"))
        position, orientation = pose_errors(observation.get("pose"), region.get("target_pose"), obj.get("reference_point_m"), symmetry)
        yaw = table_yaw_error_deg(observation["pose"]["quaternion_xyzw"], region["target_pose"]["quaternion_xyzw"], region.get("table_frame_quaternion_xyzw"), symmetry)
        result.update(measurement_complete=True, position_error_m=position, orientation_error_deg=orientation,
                      yaw_error_deg=yaw, orientation_metric=policy["orientation_metric"],
                      reference_point_id=obj["reference_point_id"], symmetry=copy.deepcopy(obj["symmetry"]))
        angular = yaw if policy["orientation_metric"] == "table_yaw" else orientation
        result["precision_pass"] = position <= policy["position_limit_m"] + 1e-12 and angular <= policy["orientation_limit_deg"] + 1e-9
        result["task_pass"] = result["precision_pass"] and attempt.get("terminal_state") == "completed" and all(attempt.get(k) is True for k in ("grasp_verified", "released", "settled"))
        if not result["precision_pass"]: result["issues"].append("object reference-point or orientation error exceeds the acceptance bound")
        if not result["task_pass"]: result["issues"].append("successful grasp, release, settling and precision are all required; close ACK is insufficient")
        hardware_issues = []
        if attempt.get("provenance") == "hardware":
            try:
                if observation.get("source_verified") is not True: raise ValueError("measurement source is unverified")
                if any(observation.get(k) != validation.get("source", {}).get(k) for k in ("device_id", "calibration_id")):
                    raise ValueError("measurement device/calibration does not match independent validation")
                start = utc_stamp(attempt.get("started_at_utc"), "attempt start")
                settled = utc_stamp(attempt.get("settled_at_utc"), "attempt settling")
                finish = utc_stamp(attempt.get("finished_at_utc"), "attempt finish")
                if not start <= settled <= stamp <= finish: raise ValueError("measurement falls outside the recorded attempt/settling window")
                if not utc_stamp(validation.get("valid_from_utc")) <= stamp <= utc_stamp(validation.get("valid_until_utc")):
                    raise ValueError("measurement falls outside the external calibration validity window")
                for field, stage, flag in (("grasp_evidence", "hold", "grasp_verified"), ("settle_evidence", "settle", "settled")):
                    evidence = attempt.get(field, {})
                    if evidence.get("provenance") != "hardware" or evidence.get("source_verified") is not True or evidence.get("source_kind") not in {"external_observation", "external_metrology", "tactile_sensor"} or not evidence.get("evidence_id") or evidence.get(flag) is not True:
                        raise ValueError(f"{field} is not independently verified")
                    if evidence.get("stage") != stage or evidence.get("trial_id") != attempt.get("trial_id") or evidence.get("object_id") != obj["id"]:
                        raise ValueError(f"{field} is not bound to this stage/trial/object")
                    captured = utc_stamp(evidence.get("captured_at"))
                    if not start <= captured <= stamp: raise ValueError(f"{field} is outside this attempt")
                    if stage == "hold" and captured > settled: raise ValueError("grasp evidence was captured after settling")
                    if stage == "settle" and (evidence.get("released") is not True or captured != settled):
                        raise ValueError("settle evidence must confirm release and match the recorded settling time")
            except (ValueError, AttributeError) as exc:
                hardware_issues.append(str(exc))
        result["hardware_evidence_issues"] = hardware_issues
        result["hardware_pass"] = (result["task_pass"] and not hardware_issues and validation["hardware_eligible"] and
                                   attempt.get("provenance") == "hardware" and observation["provenance"] == "hardware" and
                                   obj.get("verified") is True and obj.get("geometry_measured") is True and region.get("verified") is True)
    except (ValueError, TypeError, KeyError, AttributeError, StopIteration) as exc:
        result["issues"].append(str(exc))
    return result
