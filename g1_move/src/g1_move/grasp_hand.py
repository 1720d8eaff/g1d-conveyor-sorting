"""Pure offline RH56H1 hand previews and source-bound grasp/TCP composition.

This module never imports serial, ROS, DDS, or a robot transport. A pose and an
angle preview are review artifacts; every public result disables execution.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_PROFILES = Path(__file__).resolve().parents[2] / "config/grasp_hand_profiles.json"
CHANNEL_ORDER = ["pinky", "ring", "middle", "index", "thumb_flexion", "thumb_abduction"]
# Intersection of the preserved driver and RH56H1 User Manual V1.2, PDF p. 28.
# These are deci-degrees, NOT AnyDex's 0..1000 normalized command domain.
ANGLE_LIMITS = [(870, 1600)] * 4 + [(950, 1350), (700, 1700)]
SOURCE_CONVENTIONS = {
    "graspnet": ("graspnet_parallel_jaw", "+X", "+Y", 0),
    "graspgenx": ("graspgenx_inspire", "+Z", "+X", 2),
}


def _offline_only(value: dict, label: str) -> None:
    if value.get("execution_allowed", False) is not False:
        raise ValueError(f"{label}: execution must remain disabled")


def _validate_profiles(profiles: dict) -> None:
    _offline_only(profiles, "profiles")
    if profiles.get("schema_version") != 1:
        raise ValueError("unsupported hand profile schema_version")
    if profiles.get("hand") != "left_RH56H1":
        raise ValueError("the inherited calibration is for left_RH56H1 only")
    if profiles.get("angle_unit") != "0.1_degree":
        raise ValueError("RH56H1 profiles require 0.1_degree; normalized AnyDex values cannot be converted")
    if profiles.get("channel_order") != CHANNEL_ORDER:
        raise ValueError("hand profile channel order does not match the preserved RH56H1 driver")
    if not isinstance(profiles.get("profiles"), dict):
        raise ValueError("profiles must contain a profile mapping")
    for profile in profiles["profiles"].values():
        _offline_only(profile, "profile")


def load_profiles(path: str | Path = DEFAULT_PROFILES) -> dict:
    """Read an offline catalog without loading a hand driver or changing files."""
    profiles = json.loads(Path(path).read_text(encoding="utf-8"))
    _validate_profiles(profiles)
    return profiles


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def legacy_commands(width_m: float, phase: str = "close", profile_id: str = "legacy_two_finger",
                    *, profiles: dict | None = None) -> dict:
    """Preview the inherited four-channel mapping; width_m is OBJECT width.

    The close target is object width minus the recorded 5 mm margin. Channels
    1 and 2 remain explicitly unknown/unchanged; they are never filled in.
    """
    profiles = load_profiles() if profiles is None else profiles
    _validate_profiles(profiles)
    profile = profiles["profiles"].get(profile_id)
    if profile is None:
        raise ValueError(f"unknown hand profile: {profile_id}")
    if profile.get("active_for_offline_preview") is not True:
        raise ValueError(f"inactive hand profile: {profile_id}; no RH56H1 command mapping")
    if profile_id != "legacy_two_finger" or profile.get("command_domain") != "rh56h1_angle_0_1_degree":
        raise ValueError("only the inherited RH56H1 command domain has a preview implementation")
    if phase not in {"close", "preopen", "release"}:
        raise ValueError("phase must be close, preopen or release")
    width = _number(width_m, "object width_m")
    lo, hi = [_number(x, "width bound") for x in profile["object_width_range_m"]]
    if not (0.025 <= lo <= width <= hi <= 0.078):
        raise ValueError("object width outside calibrated range 0.025..0.078 m")
    target = {"preopen": profile["preopen_width_m"], "release": profile["release_width_m"],
              "close": max(lo, width - _number(profile["close_margin_m"], "close margin"))}[phase]
    target = _number(target, "target width")
    if not lo <= target <= hi:
        raise ValueError("target width outside profile range")
    xs = np.asarray(profile["sample_widths_m"], dtype=float)
    index_samples = np.asarray(profile["index_commands"], dtype=float)
    middle_samples = np.asarray(profile["middle_raw_commands"], dtype=float)
    if (xs.ndim != 1 or xs.size < 2 or index_samples.shape != xs.shape or middle_samples.shape != xs.shape
            or not all(np.isfinite(a).all() for a in (xs, index_samples, middle_samples))
            or not (np.diff(xs) > 0).all() or not xs[0] <= target <= xs[-1]):
        raise ValueError("invalid recorded width/angle samples")
    index = round(float(np.interp(target, xs, index_samples)))
    middle = round(float(np.interp(target, xs, middle_samples))) + _number(profile["middle_contact_offset"], "middle offset")
    values = [middle, index, profile["thumb_flexion"], profile["thumb_abduction"]]
    angles = []
    for channel, value in zip([3, 4, 5, 6], values):
        value = _number(value, "angle")
        lower, upper = ANGLE_LIMITS[channel - 1]
        if value != int(value) or not lower <= value <= upper:
            raise ValueError(f"channel {channel} angle outside documented intersection range [{lower}, {upper}]")
        angles.append(int(value))
    channels = [{"finger_id": i + 1, "name": name, "state": "unchanged" if i < 2 else "target",
                 "angle": None if i < 2 else angles[i - 2], "limits": list(ANGLE_LIMITS[i])}
                for i, name in enumerate(CHANNEL_ORDER)]
    return {"schema_version": 1, "hand": "left_RH56H1", "profile_id": profile_id, "phase": phase,
            "object_width_m": width, "target_width_m": target, "finger_ids": [3, 4, 5, 6],
            "angles": angles, "angle_unit": "0.1_degree", "channels": channels,
            "validation": "within_legacy_and_manual_intersection",
            "source": copy.deepcopy(profiles.get("sources", {})),
            "evidence_status": profile.get("evidence_status"),
            "execution_allowed": False}


def _rigid(value: Any, label: str) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label}: expected a finite rigid 4x4 matrix") from exc
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5, rtol=0)):
        raise ValueError(f"{label}: expected a finite rigid 4x4 matrix")
    return matrix


def _quaternion(rotation: np.ndarray) -> list[float]:
    """Stable xyzw quaternion, including rotations of pi (no SciPy required)."""
    r = rotation
    k = np.array([[r[0, 0] - r[1, 1] - r[2, 2], r[1, 0] + r[0, 1], r[2, 0] + r[0, 2], r[2, 1] - r[1, 2]],
                  [r[1, 0] + r[0, 1], r[1, 1] - r[0, 0] - r[2, 2], r[2, 1] + r[1, 2], r[0, 2] - r[2, 0]],
                  [r[2, 0] + r[0, 2], r[2, 1] + r[1, 2], r[2, 2] - r[0, 0] - r[1, 1], r[1, 0] - r[0, 1]],
                  [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)]]) / 3
    _, vectors = np.linalg.eigh(k)
    q = vectors[:, -1]
    if q[3] < 0:
        q = -q
    return q.tolist()


def _goal(matrix: np.ndarray) -> dict:
    return {"frame": "torso_link", "position": matrix[:3, 3].tolist(),
            "quaternion_xyzw": _quaternion(matrix[:3, :3]), "execution_allowed": False}


def adapt_candidates(candidate_result: dict, calibration: dict, profiles: dict,
                     profile_id: str = "legacy_two_finger") -> dict:
    """Compose source-specific offline goals when explicitly permitted by evidence.

    T_A_B maps B coordinates into A. A missing TCP remains null. Inferred or
    inherited transforms need allow_inferred_preview=True and retain blockers.
    Retreat here means withdrawal along -approach; it is not a vertical lift.
    """
    _offline_only(candidate_result, "candidate input")
    _offline_only(calibration, "calibration")
    _validate_profiles(profiles)
    common = ["offline_only", "hand_geometry_unverified", "hardware_grasp_unverified",
              "candidate_width_semantics_unverified"]
    transform_ok = True
    convention = SOURCE_CONVENTIONS.get(candidate_result.get("backend"))
    declared = candidate_result.get("convention", {})
    if (convention is None or candidate_result.get("grasp_frame") != convention[0]
            or declared.get("approach_axis") != convention[1] or declared.get("closing_axis") != convention[2]):
        common.append("source_convention_mismatch"); transform_ok = False
    if candidate_result.get("frame") != "color_optical_frame":
        common.append("camera_frame_mismatch"); transform_ok = False
    if calibration.get("tcp_source_frame") != candidate_result.get("grasp_frame"):
        common.append("tcp_source_frame_mismatch"); transform_ok = False
    matrices = {}
    for prefix, key in [("camera", "T_torso_camera"), ("tcp", "T_grasp_tcp")]:
        status = calibration.get(prefix + "_status", "missing")
        if calibration.get(key) is None or status == "missing":
            common.append(prefix + "_missing"); transform_ok = False
            continue
        if status != "verified":
            common.append(prefix + "_unverified")
            if status not in {"inferred", "inherited_unverified"} or calibration.get("allow_inferred_preview") is not True:
                common.append("inferred_preview_not_allowed"); transform_ok = False
        try:
            matrices[prefix] = _rigid(calibration[key], key)
        except ValueError:
            common.append("invalid_" + prefix + "_transform"); transform_ok = False
    pregrasp_distance = _number(calibration.get("pregrasp_distance_m", 0.06), "pregrasp distance")
    retreat_distance = _number(calibration.get("retreat_distance_m", 0.06), "retreat distance")
    if min(pregrasp_distance, retreat_distance) < 0:
        raise ValueError("pregrasp/retreat distances must be nonnegative")
    items = []
    for index, candidate in enumerate(candidate_result.get("candidates", [])):
        blockers = common.copy()
        item = {"id": candidate.get("id", index), "score": candidate.get("score"),
                "width_m": candidate.get("width_m"), "depth_m": candidate.get("depth_m"),
                "source_grasp_frame": candidate_result.get("grasp_frame"),
                "width_interpretation": "candidate_opening_as_legacy_object_width_proxy",
                "T_camera_grasp": copy.deepcopy(candidate.get("T_camera_grasp")),
                "T_torso_tcp": None, "grasp_goal": None, "pregrasp_goal": None, "retreat_goal": None,
                "hand_command": None, "hand_commands": {}, "blockers": blockers, "execution_allowed": False}
        if candidate.get("width_m") is None:
            blockers.append("width_missing")
        else:
            try:
                item["width_m"] = _number(candidate["width_m"], "width_m")
                item["hand_commands"] = {phase: legacy_commands(item["width_m"], phase, profile_id, profiles=profiles)
                                         for phase in ["preopen", "close", "release"]}
                item["hand_command"] = item["hand_commands"]["close"]
                if item["width_m"] > item["hand_commands"]["preopen"]["target_width_m"]:
                    blockers.append("legacy_preopen_narrower_than_object")
            except ValueError as exc:
                blockers.append("hand_profile_or_width_invalid")
                item["hand_error"] = str(exc)
                try:
                    item["width_m"] = _number(candidate["width_m"], "width_m")
                except ValueError:
                    item["width_m"] = None
        try:
            camera_grasp = _rigid(candidate.get("T_camera_grasp"), "T_camera_grasp")
        except ValueError:
            camera_grasp = None
            item["T_camera_grasp"] = None
            blockers.append("invalid_candidate_transform")
        if transform_ok and camera_grasp is not None:
            torso_grasp = matrices["camera"] @ camera_grasp
            torso_tcp = torso_grasp @ matrices["tcp"]
            direction = torso_grasp[:3, convention[3]]
            pregrasp = torso_tcp.copy(); pregrasp[:3, 3] -= pregrasp_distance * direction
            retreat = torso_tcp.copy(); retreat[:3, 3] -= retreat_distance * direction
            item.update(T_torso_tcp=torso_tcp.tolist(), grasp_goal=_goal(torso_tcp),
                        pregrasp_goal=_goal(pregrasp), retreat_goal=_goal(retreat),
                        approach_direction_torso=direction.tolist())
        item["pose_preview_available"] = item["T_torso_tcp"] is not None
        item["hand_preview_available"] = item["hand_command"] is not None
        item["blockers"] = list(dict.fromkeys(blockers))
        items.append(item)
    return {"schema_version": 1, "kind": "offline_rh56h1_adaptation", "hand": "left_RH56H1", "profile_id": profile_id,
            "backend": candidate_result.get("backend"), "frame": "torso_link",
            "grasp_frame": candidate_result.get("grasp_frame"), "convention": copy.deepcopy(declared),
            "calibration_status": {key: calibration.get(key) for key in ["camera_status", "tcp_status", "tcp_source_frame"]},
            "candidates": items, "execution_allowed": False,
            "provenance": "offline_candidate_review", "retreat_definition": "withdraw_along_negative_source_approach"}
