"""Provenance-bound, file-only object evaluation using sequential model workers.

Candidate coverage is a software measurement, never a physical grasp rate.
This module opens no sensors, robot transports or planning services.
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from .core import load_json, save_json, utc_now
from .grasp_hand import adapt_candidates, load_profiles, SOURCE_CONVENTIONS
from .grasp_pipeline import infer, reserve_output, validate_candidate_observation
from .perception_io import load_observation, read_calibration, validate_transform

SOURCE_KINDS = {"recorded_local", "public_recorded_geometry", "synthetic"}


def validate_manifest(payload):
    if payload.get("schema_version") != 1 or payload.get("execution_allowed") is not False:
        raise ValueError("manifest schema_version=1 and execution_allowed=false required")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("manifest requires nonempty cases")
    seen = set()
    for case in cases:
        identifier = case.get("id", "")
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", identifier) or identifier in seen:
            raise ValueError("case id must be a unique filename-safe identifier")
        seen.add(identifier)
        if case.get("source_kind") not in SOURCE_KINDS:
            raise ValueError("unsupported source_kind; physical outcomes are not input provenance")
        if case.get("input_mode") not in {"object", "scene"}:
            raise ValueError("input_mode must be object or scene")
        if not isinstance(case.get("source"), str) or not case["source"]:
            raise ValueError("case source path required")
        if not isinstance(case.get("geometry_family"), str) or not case["geometry_family"]:
            raise ValueError("geometry_family required; use unknown when unlabelled")
        provenance = case.get("provenance", {})
        if (not isinstance(provenance, dict) or not provenance.get("origin") or not provenance.get("selection")
                or not isinstance(provenance.get("transformations"), list)
                or type(provenance.get("partial_geometry")) is not bool):
            raise ValueError("provenance requires origin, selection, transformations and partial_geometry")
        budget = case.get("max_inference_objects", 3)
        if type(budget) is not int or not 1 <= budget <= 16:
            raise ValueError("max_inference_objects must be 1..16")
    return copy.deepcopy(payload)


def candidate_metrics(result, points, calibration_path, profiles_path):
    """Count candidate and width evidence; do not invent missing model widths."""
    if result.get("execution_allowed") is not False:
        raise ValueError("candidate execution must be disabled")
    backend = result.get("backend")
    if backend not in SOURCE_CONVENTIONS:
        raise ValueError("unsupported candidate backend")
    expected = SOURCE_CONVENTIONS[backend]
    declared = result.get("convention", {})
    if (result.get("frame") != "color_optical_frame" or result.get("grasp_frame") != expected[0]
            or declared.get("approach_axis") != expected[1] or declared.get("closing_axis") != expected[2]):
        raise ValueError("candidate frame/convention differs from backend contract")
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("candidate geometry must be finite nonempty Nx3")
    valid, invalid = [], []
    for index, candidate in enumerate(result.get("candidates", [])):
        try:
            validate_transform(candidate.get("T_camera_grasp"))
            if isinstance(candidate.get("score"), bool) or not math.isfinite(float(candidate["score"])):
                raise ValueError("score must be finite")
            for key in ("width_m", "depth_m"):
                if candidate.get(key) is not None:
                    value = candidate[key]
                    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
                        raise ValueError(key + " must be finite and nonnegative")
            valid.append(candidate)
        except (ValueError, TypeError, KeyError) as exc:
            invalid.append({"index": index, "reason": str(exc)})
    calibration = read_calibration(calibration_path)
    observation = validate_candidate_observation(result, calibration)
    # Binding the missing source-specific TCP does not supply a transform.
    if calibration.get("T_grasp_tcp") is None:
        calibration["tcp_source_frame"] = SOURCE_CONVENTIONS[backend][0]
    adapted = adapt_candidates({**result, "candidates": valid}, calibration, load_profiles(profiles_path))
    if not observation.get("camera_serial") or not calibration.get("camera_serial"):
        for candidate in adapted["candidates"]:
            candidate["blockers"].append("camera_serial_unverified")
    adapted.update(input_observation=observation, calibration_source=str(Path(calibration_path).resolve()))
    widths = [float(item["width_m"]) for item in valid if item.get("width_m") is not None]
    dimensions = []
    closing_index = 1 if backend == "graspnet" else 0
    for candidate in valid:
        axis = np.asarray(candidate["T_camera_grasp"])[:3, closing_index]
        span = float(np.ptp(points @ axis))
        width = candidate.get("width_m")
        dimensions.append({"id": candidate.get("id"), "observed_closing_axis_span_m": span,
                           "candidate_width_m": width,
                           "observed_span_fits_opening": None if width is None else bool(span <= float(width))})
    blockers = sorted({reason for item in adapted["candidates"] for reason in item["blockers"]})
    if calibration.get("T_grasp_tcp") is None:
        blockers = sorted(set(blockers) | {"tcp_missing"})
    return {
        "candidate_count": len(result.get("candidates", [])), "valid_candidate_count": len(valid),
        "invalid_candidate_count": len(invalid), "invalid_candidates": invalid,
        "width_known_count": len(widths), "width_unknown_count": len(valid) - len(widths),
        "width_m": {"min": min(widths) if widths else None, "max": max(widths) if widths else None},
        "hand_preview_count": sum(item["hand_preview_available"] for item in adapted["candidates"]),
        "hand_preopen_compatible_count": sum(item["hand_preview_available"] and
            "legacy_preopen_narrower_than_object" not in item["blockers"] for item in adapted["candidates"]),
        "pose_preview_count": sum(item["pose_preview_available"] for item in adapted["candidates"]),
        "observed_span_fits_opening_count": sum(item["observed_span_fits_opening"] is True for item in dimensions),
        "observed_span_unknown_count": sum(item["observed_span_fits_opening"] is None for item in dimensions),
        "geometry_screen": dimensions, "geometry_screen_scope": "observed span only; not contact or collision validation",
        "reachability": {"status": "blocked" if "tcp_missing" in blockers else "unknown", "blockers": blockers,
                         "planner_invoked": False},
        "adapted_candidates": adapted, "execution_allowed": False,
    }


def aggregate_results(rows, backends):
    def group(items):
        stats = {"case_count": len(items), "rejected_case_count": sum(r["status"] == "rejected" for r in items),
                 "backends": {}}
        for backend in backends:
            attempts = [o["backends"][backend] for row in items for o in row.get("objects", [])
                        if backend in o.get("backends", {})]
            timings = [a.get("timing") or {} for a in attempts]
            resources = [a.get("resources") or {} for a in attempts]
            times = [float(value["inference_s"]) for value in timings if value.get("inference_s") is not None]
            memory = [float(value["peak_allocated_mib"]) for value in resources if value.get("peak_allocated_mib") is not None]
            stats["backends"][backend] = {
                "case_denominator": len(items),
                "cases_with_candidates": sum(any(o.get("backends", {}).get(backend, {}).get("valid_candidate_count",
                                                  o.get("backends", {}).get(backend, {}).get("candidate_count", 0)) > 0
                                                  for o in row.get("objects", [])) for row in items),
                "object_attempt_count": len(attempts),
                "inference_error_count": sum(a["status"] == "error" for a in attempts),
                "inference_skipped_count": sum(a["status"] == "skipped" for a in attempts),
                "empty_candidate_attempt_count": sum(a["status"] == "ok" and not a.get("candidate_count", 0) for a in attempts),
                "candidate_count": sum(a.get("candidate_count", 0) for a in attempts),
                "valid_candidate_count": sum(a.get("valid_candidate_count", 0) for a in attempts),
                "hand_preview_count": sum(a.get("hand_preview_count", 0) for a in attempts),
                "hand_preopen_compatible_count": sum(a.get("hand_preopen_compatible_count", 0) for a in attempts),
                "observed_span_fits_opening_count": sum(a.get("observed_span_fits_opening_count", 0) for a in attempts),
                "width_unknown_count": sum(a.get("width_unknown_count", 0) for a in attempts),
                "pose_preview_count": sum(a.get("pose_preview_count", 0) for a in attempts),
                "inference_timing_s": {"sample_count": len(times), "min": min(times) if times else None,
                                       "median": float(np.median(times)) if times else None,
                                       "max": max(times) if times else None},
                "wall_s_including_failures": sum(a.get("wall_s", 0) for a in attempts),
                "peak_allocated_mib": max(memory) if memory else None,
                "gpus": sorted({value["gpu"] for value in resources if value.get("gpu")}),
            }
        return stats
    result = group(rows)
    result["by_source_kind"] = {kind: group([r for r in rows if r["source_kind"] == kind])
                                for kind in sorted(SOURCE_KINDS)}
    result.update(physical_success_rate=None, reachability="unknown",
                  metric_definition="candidate availability over ALL submitted cases, including rejection and inference failure",
                  execution_allowed=False)
    return result


def _absolute(value, base):
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _segment(root, source, output, calibration, scene_config):
    env = os.environ.copy(); env.pop("PYTHONHOME", None)
    env.update(PYTHONPATH=str(root / "src"), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONNOUSERSITE="1")
    command = [str(root / ".venv-perception/bin/python"), "-m", "g1_move.grasp_cli", "--root", str(root),
               "prepare", "--input", str(source), "--output", str(output), "--calibration", str(calibration)]
    if scene_config:
        command.extend(["--scene-config", str(scene_config)])
    with output.with_suffix(".log").open("x") as log:
        completed = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    if completed.returncode:
        raise RuntimeError(f"segmentation failed, see {output.with_suffix('.log')}")
    return load_json(output / "manifest.json"), load_json(output / "scene_report.json")


def evaluate_objects(root, manifest_path, output, *, runtime_config=None,
                     backends=("graspnet", "graspgenx"), num_grasps=16, seed=0, run_models=True):
    """Evaluate file inputs and retain per-case failures in a new run directory.

    Segmentation uses .venv-perception; existing model workers are called in
    sequence. run_models=False explicitly reports skipped inference, not success.
    """
    root = Path(root).resolve(); manifest_path = Path(manifest_path).resolve()
    spec = validate_manifest(load_json(manifest_path)); base = manifest_path.parent
    if not backends or len(set(backends)) != len(backends) or set(backends) - set(SOURCE_CONVENTIONS):
        raise ValueError("backends must be a nonempty unique supported list")
    if type(num_grasps) is not int or not 1 <= num_grasps <= 256 or type(seed) is not int or seed < 0:
        raise ValueError("invalid num_grasps or seed")
    if type(run_models) is not bool:
        raise ValueError("run_models must be bool")
    output = reserve_output(output); output.mkdir()
    runtime_config = Path(runtime_config or root / "config/grasp_backends.local.json").resolve()
    report = {"schema_version": 1, "kind": "offline_multiobject_evaluation", "created_at": utc_now(),
              "manifest": str(manifest_path), "run_models": run_models, "backends": list(backends),
              "num_grasps": num_grasps, "seed": seed, "cases": [], "completed": False,
              "execution_allowed": False, "physical_success_rate": None,
              "limitations": ["partial observed surfaces", "model scores have different scales",
                              "missing calibrated TCP prevents reachability evidence", "no hardware execution"]}
    save_json(output / "manifest_snapshot.json", spec)
    for case in spec["cases"]:
        started = time.monotonic(); directory = output / case["id"]; directory.mkdir()
        row = {**case, "status": "rejected", "objects": [], "execution_allowed": False}
        report["cases"].append(row)
        try:
            source = _absolute(case["source"], base)
            observation = load_observation(source)
            metadata = observation["metadata"]
            if (metadata.get("source_kind") != case["source_kind"] or metadata.get("case_id") != case["id"]
                    or metadata.get("provenance") != case["provenance"] or metadata.get("execution_allowed") is not False):
                raise ValueError("cloud provenance disagrees with manifest")
            row["input_point_count"] = len(observation["points_camera"])
            calibration = _absolute(case.get("calibration", str(root / "config/grasp_calibration.json")), base)
            if case["input_mode"] == "scene":
                scene_config = _absolute(case["scene_config"], base) if case.get("scene_config") else None
                manifest, scene = _segment(root, source, directory / "segmentation", calibration, scene_config)
                selected = sorted(manifest["objects"], key=lambda item: (-item["point_count"], item["id"]))
                row["segmentation"] = {"method": "open3d_support_plane_dbscan", "cluster_count": len(selected),
                    "eligible_cluster_count": sum(obj["inference_available"] for obj in selected),
                    "diagnostics": scene["diagnostics"], "blockers": manifest["blockers"],
                    "scene_report": manifest["scene_report"],
                    "cluster_point_counts": [obj["point_count"] for obj in selected]}
            else:
                selected = [{"id": case["id"], "point_count": len(observation["points_camera"]),
                             "cloud_file": str(source), "inference_available": len(observation["points_camera"]) >= 100}]
                row["segmentation"] = {"method": case["provenance"]["selection"], "cluster_count": None,
                    "provided_object_count": 1, "eligible_cluster_count": int(selected[0]["inference_available"]),
                    "not_automatically_segmented": True}
            eligible = [obj for obj in selected if obj["inference_available"]]
            row["segmentation"]["ineligible_object_count"] = len(selected) - len(eligible)
            budget = case.get("max_inference_objects", 3)
            row["segmentation"]["inference_budget_omitted_object_count"] = max(0, len(eligible) - budget)
            row["segmentation"]["selection_policy"] = "largest point count, then object id; bounded explicitly"
            if not eligible:
                row["error"] = "no eligible object with at least 100 points"
            else:
                row["status"] = "evaluated"
            for obj in eligible[:budget]:
                object_row = {**obj, "backends": {}}
                row["objects"].append(object_row)
                points = load_observation(obj["cloud_file"])["points_camera"]
                for backend in backends:
                    attempt = {"status": "skipped", "candidate_count": 0, "execution_allowed": False}
                    object_row["backends"][backend] = attempt
                    if not run_models:
                        attempt["reason"] = "inference explicitly disabled"; continue
                    clock = time.monotonic()
                    try:
                        result_path = directory / (obj["id"] + "_" + backend + ".json")
                        raw = infer(root, obj["cloud_file"], result_path, backend, runtime_config,
                                    num_grasps=num_grasps, seed=seed)
                        metrics = candidate_metrics(raw, points, calibration, root / "config/grasp_hand_profiles.json")
                        adaptation = metrics.pop("adapted_candidates")
                        save_json(result_path.with_name(result_path.stem + "_adapted.json"), adaptation)
                        attempt.update(metrics, status="ok", result_file=str(result_path),
                                       timing=raw.get("timing"), resources=raw.get("resources"), runtime=raw.get("runtime"))
                    except (ValueError, KeyError, TypeError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                        attempt.update(status="error", error=str(exc))
                    attempt["wall_s"] = time.monotonic() - clock
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            row["error"] = str(exc)
        row["wall_s"] = time.monotonic() - started
        report["summary"] = aggregate_results(report["cases"], backends)
        save_json(output / "report.json", report)
    report["completed"] = True
    save_json(output / "report.json", report)
    return report
