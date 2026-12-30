#!/usr/bin/env python3
"""Fit an OFFLINE, posture-specific equivalent shoulder support candidate.

Input schema: shoulder_support_holds/v1, posture_id, holds[]. Each hold has
pose_id, repeat_id, direction (up/down), q_rad (measured hold angle), support_nm
(measured equivalent support), duration_s, command_span_rad, position_span_rad,
and max_abs_dq. Optional per-hold posture_id must match the root posture_id.

posture_id declares fixed other joints, hand shape, mounting and payload. Repeat
IDs declare independent approaches; this summary-only tool cannot independently
verify those declarations. A low instantaneous velocity during a moving command
is not a hold. Window duration AND both spans AND peak velocity are required.
All thresholds here are diagnostic data-quality settings, NOT robot safety limits.
No ROS, DDS, live controller configuration or deployment is used.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

INPUT_SCHEMA = "shoulder_support_holds/v1"
OUTPUT_SCHEMA = "shoulder_support_model/v1"
DEFAULT_QUALITY = {
    "min_duration_s": 2.0,
    "max_command_span_rad": 0.002,
    "max_position_span_rad": 0.005,
    "max_abs_dq": 0.01,
    "min_angle_span_rad": 0.6,
    "min_pose_separation_rad": 0.05,
    "max_pose_angle_span_rad": 0.04,
    "max_condition_number": 300.0,
}
DIRECTION = {"up": 1.0, "down": -1.0}


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _direction(value):
    if not isinstance(value, str) or value not in DIRECTION:
        raise ValueError("direction must be up or down")
    return DIRECTION[value]


def _design(angles, directions):
    return np.column_stack((np.sin(angles), np.cos(angles), np.ones(len(angles)), directions))


def _solve(matrix, support, condition_limit):
    condition = float(np.linalg.cond(matrix))
    if not math.isfinite(condition) or condition > condition_limit:
        raise ValueError(f"ill-conditioned fit: condition_number={condition:g}")
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, support, rcond=None)
    if rank != 4:
        raise ValueError("underdetermined fit: need four independent columns")
    if not np.isfinite(coefficients).all():
        raise ValueError("fit coefficients must be finite")
    return coefficients, condition


def _errors(errors):
    return {"rmse_nm": float(np.sqrt(np.mean(np.square(errors)))),
            "max_abs_error_nm": float(np.max(np.abs(errors))),
            "mean_error_nm": float(np.mean(errors))}


def fit_holds(data, **quality_overrides):
    """Return a candidate model and leave-one-pose-out diagnostics, never approval.

    source_sha256 hashes canonical JSON of the entire input object. The CLI also
    adds source_file_sha256 for the exact file bytes. Residual sign is predicted
    minus observed support. Changing any input changes its canonical source hash.
    """
    unknown = set(quality_overrides) - set(DEFAULT_QUALITY)
    if unknown:
        raise ValueError(f"unknown quality settings: {sorted(unknown)}")
    quality = dict(DEFAULT_QUALITY, **quality_overrides)
    for key, value in quality.items():
        quality[key] = _number(value, key)
        if quality[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if not isinstance(data, dict) or data.get("schema") != INPUT_SCHEMA:
        raise ValueError(f"schema must be {INPUT_SCHEMA}")
    posture = _label(data.get("posture_id"), "posture_id")
    holds = data.get("holds")
    if not isinstance(holds, list) or not holds:
        raise ValueError("holds must be a nonempty array")
    rows = []
    seen = set()
    by_pose = {}
    for hold in holds:
        if not isinstance(hold, dict):
            raise ValueError("each hold must be an object")
        if hold.get("posture_id", posture) != posture:
            raise ValueError("mixed posture_id values are not supported")
        pose = _label(hold.get("pose_id"), "pose_id")
        repeat = _label(hold.get("repeat_id"), "repeat_id")
        direction = hold.get("direction")
        sign = _direction(direction)
        identity = (pose, direction, repeat)
        if identity in seen:
            raise ValueError(f"duplicate hold identity: {identity}")
        seen.add(identity)
        values = {key: _number(hold.get(key), key) for key in (
            "q_rad", "support_nm", "duration_s", "command_span_rad", "position_span_rad", "max_abs_dq")}
        for key in ("duration_s", "command_span_rad", "position_span_rad", "max_abs_dq"):
            if values[key] < 0:
                raise ValueError(f"{key} must be nonnegative")
        if values["duration_s"] < quality["min_duration_s"]:
            raise ValueError(f"{identity}: duration_s is too short")
        for key, limit in (("command_span_rad", "max_command_span_rad"),
                           ("position_span_rad", "max_position_span_rad"),
                           ("max_abs_dq", "max_abs_dq")):
            if values[key] > quality[limit]:
                raise ValueError(f"{identity}: {key} exceeds data-quality threshold")
        row = dict(values, pose_id=pose, repeat_id=repeat, direction=direction, sign=sign)
        rows.append(row)
        by_pose.setdefault(pose, []).append(row)
    if len(by_pose) < 4:
        raise ValueError("need at least four distinct pose groups")
    centers = []
    for pose, group in by_pose.items():
        for direction in DIRECTION:
            repeats = {r["repeat_id"] for r in group if r["direction"] == direction}
            if len(repeats) < 2:
                raise ValueError(f"pose {pose}: direction {direction} needs at least two independent repeats")
        angles = [r["q_rad"] for r in group]
        if max(angles) - min(angles) > quality["max_pose_angle_span_rad"]:
            raise ValueError(f"pose {pose}: repeat angles do not describe the same pose")
        centers.append(float(np.median(angles)))
    centers.sort()
    if any(b - a < quality["min_pose_separation_rad"] for a, b in zip(centers, centers[1:])):
        raise ValueError("pose angle separation is too small")
    if centers[-1] - centers[0] < quality["min_angle_span_rad"]:
        raise ValueError("angle range is too narrow for identification")
    q = np.array([r["q_rad"] for r in rows])
    support = np.array([r["support_nm"] for r in rows])
    matrix = _design(q, np.array([r["sign"] for r in rows]))
    coefficients, condition = _solve(matrix, support, quality["max_condition_number"])
    prediction = matrix @ coefficients
    errors = prediction - support
    folds = []
    cv_errors = []
    poses = sorted(by_pose)
    for pose in poses:
        validation = np.array([r["pose_id"] == pose for r in rows])
        training = ~validation
        fold_coefficients, fold_condition = _solve(matrix[training], support[training], quality["max_condition_number"])
        fold_errors = matrix[validation] @ fold_coefficients - support[validation]
        cv_errors.extend(fold_errors.tolist())
        folds.append(dict(_errors(fold_errors), held_out_pose_id=pose,
                          training_pose_ids=[p for p in poses if p != pose],
                          training_count=int(training.sum()), validation_count=int(validation.sum()),
                          condition_number=fold_condition,
                          training_angle_range_rad=[float(q[training].min()), float(q[training].max())]))
    # Reject nonfinite metadata too: the hash represents valid, portable JSON.
    try:
        source = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("input must be finite JSON data") from error
    return {
        "schema": OUTPUT_SCHEMA,
        "status": "candidate_only",
        "live_execution_allowed": False,
        "posture_id": posture,
        "scope_basis": "input declares fixed other joints, hand shape, mounting and payload; not independently verified",
        "repeat_basis": "independent approach repeats declared by input; not independently verified",
        "support_semantics": "equivalent support including direction-dependent effects, not pure gravity",
        "equation": "support_nm = sin*sin(q_rad) + cos*cos(q_rad) + constant + direction*approach_sign",
        "approach_sign": DIRECTION.copy(),
        "coefficients_nm": dict(zip(("sin", "cos", "constant", "direction"), map(float, coefficients))),
        "angle_range_rad": [float(q.min()), float(q.max())],
        "extrapolation_allowed": False,
        "condition_number": condition,
        "quality_settings": quality,
        "quality_settings_scope": "diagnostic data quality only; not robot safety limits",
        "hold_count": len(rows),
        "pose_count": len(by_pose),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_hash_encoding": "sorted compact UTF-8 JSON, ensure_ascii=True",
        "residuals": dict(_errors(errors), rows=[
            dict(pose_id=r["pose_id"], repeat_id=r["repeat_id"], direction=r["direction"],
                 q_rad=r["q_rad"], observed_nm=r["support_nm"], predicted_nm=float(p), error_nm=float(e))
            for r, p, e in zip(rows, prediction, errors)]),
        "cross_validation": dict(_errors(np.array(cv_errors)), method="leave_one_pose_out", folds=folds,
                                 note="endpoint folds intentionally test beyond their training range; model evaluation still prohibits extrapolation"),
    }


def evaluate(model, q_rad, *, direction, posture_id):
    """Offline prediction only; metadata checks do not validate calibration quality."""
    if not isinstance(model, dict) or model.get("schema") != OUTPUT_SCHEMA:
        raise ValueError("unsupported model schema")
    if (model.get("status") != "candidate_only"
            or model.get("live_execution_allowed") is not False
            or model.get("extrapolation_allowed") is not False):
        raise ValueError("model must declare candidate_only, no live execution and no extrapolation")
    model_posture = _label(model.get("posture_id"), "model posture_id")
    if _label(posture_id, "posture_id") != model_posture:
        raise ValueError("posture_id does not match model")
    approach = model.get("approach_sign")
    if not isinstance(approach, dict) or set(approach) != set(DIRECTION):
        raise ValueError("model approach_sign must contain up and down")
    for key, expected in DIRECTION.items():
        if _number(approach[key], f"approach_sign.{key}") != expected:
            raise ValueError("model approach_sign does not match this schema")
    angle_range = model.get("angle_range_rad")
    if not isinstance(angle_range, list) or len(angle_range) != 2:
        raise ValueError("angle_range_rad must contain two finite numbers")
    low, high = [_number(value, "angle_range_rad") for value in angle_range]
    if low >= high:
        raise ValueError("angle_range_rad must have increasing bounds")
    coefficient = model.get("coefficients_nm")
    names = ("sin", "cos", "constant", "direction")
    if not isinstance(coefficient, dict) or set(coefficient) != set(names):
        raise ValueError("coefficients_nm must contain sin, cos, constant and direction")
    values = [_number(coefficient[k], k) for k in names]
    q = _number(q_rad, "q_rad")
    sign = _direction(direction)
    if not low <= q <= high:
        raise ValueError("angle outside measured range; extrapolation is not allowed")
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = float(np.array([math.sin(q), math.cos(q), 1.0, sign]) @ values)
    return _number(prediction, "predicted support")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON hold summaries; no automatic segmentation of moving traces")
    parser.add_argument("--output", type=Path, required=True)
    for key, default in DEFAULT_QUALITY.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=default,
                            help=f"diagnostic data-quality setting (default {default:g}); not a safety limit")
    args = parser.parse_args(argv)
    try:
        raw = args.input.read_bytes()
        data = json.loads(raw)
        result = fit_holds(data, **{key: getattr(args, key) for key in DEFAULT_QUALITY})
        result["source_file_sha256"] = hashlib.sha256(raw).hexdigest()
        result["source_file"] = str(args.input.resolve())
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload)
    except (OSError, ValueError) as error:
        parser.exit(2, f"support fit rejected: {error}\n")
    print(f"candidate_only: {result['hold_count']} holds, {result['pose_count']} poses; "
          f"CV RMSE {result['cross_validation']['rmse_nm']:.6g} N*m; live_execution_allowed=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
