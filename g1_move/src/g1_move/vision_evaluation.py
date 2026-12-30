"""Descriptive repeatability of unique processed RGB-D samples, not accuracy.

Missing/failed frames remain in the denominator. Track availability is not a
ground-truth detection recall: an ID may enter, leave, or be retired mid-recording.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from .vision_tracking import GEOMETRY_METHOD, raw_geometry_position


def _finite_number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def summarize_samples(samples):
    """Summarize samples containing sample_id, elapsed_s, localizations, processing_ms.

    First occurrence wins for repeated IDs. Sigma uses sample standard deviation
    (ddof=1); P95 is radius about the coordinate-wise median. Drift compares the
    first and last 20% of valid timed observations, not ground-truth displacement.
    ``total_samples`` for every track includes all unique processed samples, even
    before that ID first appeared; availability must not be called detection recall.
    """
    unique, seen, duplicates = [], set(), 0
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("统计输入必须是逐帧对象。")
        identifier = sample.get("sample_id")
        if isinstance(identifier, bool) or not isinstance(identifier, (str, int)) or identifier == "":
            raise ValueError("每帧统计必须有非空 sample_id，不能将未知帧身份计为新样本。")
        key = (type(identifier), identifier)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        unique.append(sample)
    tracks = defaultdict(dict)
    uncertain_observations = processing_failures = invalid_time_samples = 0
    times, processing_times = [], []
    for frame_index, sample in enumerate(unique):
        elapsed = _finite_number(sample.get("elapsed_s"))
        if elapsed is None or elapsed < 0:
            elapsed = None
            invalid_time_samples += 1
        else:
            times.append(elapsed)
        processing_ms = _finite_number(sample.get("processing_ms"))
        if processing_ms is not None and processing_ms >= 0:
            processing_times.append(processing_ms)
        failed = bool(sample.get("error"))
        processing_failures += int(failed)
        localizations = sample.get("localizations", [])
        if not isinstance(localizations, (list, tuple)):
            localizations = []
        grouped = defaultdict(list)
        for location in localizations:
            if not isinstance(location, dict):
                continue
            track_id = location.get("track_id")
            if location.get("state", location.get("tracking_state")) == "uncertain":
                uncertain_observations += 1
            if isinstance(track_id, (str, int)) and not isinstance(track_id, bool) and track_id != "":
                grouped[str(track_id)].append(location)
        for track_id, rows in grouped.items():
            position, state = None, "missing"
            if not failed:
                if len(rows) != 1:
                    state = "uncertain"
                else:
                    state = rows[0].get("state", rows[0].get("tracking_state", "uncertain"))
                    position = raw_geometry_position(rows[0]) if state == "observed" else None
                    if state != "missing" and position is None:
                        state = "uncertain"
            tracks[track_id][frame_index] = {"state": state, "position": position, "t": elapsed}
    result_tracks = []
    for track_id, frames in sorted(tracks.items()):
        valid = [record for record in frames.values() if record["state"] == "observed"
                 and record["position"] is not None]
        n_valid = len(valid)
        uncertain = sum(record["state"] == "uncertain" for record in frames.values())
        timed = sorted((record for record in valid if record["t"] is not None), key=lambda record: record["t"])
        points_mm = np.array([record["position"] for record in valid]).reshape(-1, 3) * 1000
        sigma = p95 = drift = None
        median = np.median(points_mm, axis=0).tolist() if n_valid else None
        if n_valid >= 2:
            sigma = np.std(points_mm, axis=0, ddof=1).tolist()
            p95 = float(np.percentile(np.linalg.norm(points_mm - np.array(median), axis=1), 95))
        if len(timed) >= 2:
            width = max(1, len(timed) // 5)
            first = np.median([record["position"] for record in timed[:width]], axis=0)
            last = np.median([record["position"] for record in timed[-width:]], axis=0)
            drift = float(np.linalg.norm(last - first) * 1000)
        history = []
        for index, sample in list(enumerate(unique))[-150:]:
            record = frames.get(index)
            value = record["position"] if record and record["state"] == "observed" else None
            elapsed = _finite_number(sample.get("elapsed_s"))
            history.append({"t": elapsed if elapsed is not None and elapsed >= 0 else None,
                            "xyz_mm": (value * 1000).tolist() if value is not None else None})
        missing = len(unique) - n_valid - uncertain
        result_tracks.append({
            "track_id": track_id, "n_valid": n_valid, "total_samples": len(unique),
            "missing_count": missing, "uncertain_count": uncertain,
            "n_missing": missing, "n_uncertain": uncertain,
            "valid_rate": n_valid / len(unique) if unique else None,
            "sigma_xyz_mm": sigma, "median_xyz_mm": median,
            "p95_radius_mm": p95, "drift_mm": drift,
            "history": history,
            "position_method": GEOMETRY_METHOD,
        })
    return {
        "schema": "g1_move_vision_repeatability/v1", "total_samples": len(unique),
        "duplicate_samples": duplicates, "failed_samples": processing_failures,
        "invalid_time_samples": invalid_time_samples,
        "uncertain_observations": uncertain_observations, "tracks": result_tracks,
        "duration_s": max(times) - min(times) if len(times) >= 2 else 0.0,
        "processing_ms": {"n": len(processing_times),
                          "p50": float(np.median(processing_times)) if processing_times else None,
                          "p95": float(np.percentile(processing_times, 95)) if processing_times else None},
        "measurement_source": "current_raw_geometry_only", "absolute_accuracy_evaluated": False,
        "denominator_scope": "all_unique_processed_samples_not_ground_truth_presence",
        "drift_definition": "distance_between_first_and_last_20_percent_medians",
        "execution_allowed": False,
    }
