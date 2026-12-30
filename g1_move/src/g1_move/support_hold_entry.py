"""Feedback-only entry evidence for bounded support transfer, never authority.

Consumes the existing complete raw-interval aggregate. It neither estimates
velocity, filters samples, creates an observer, nor changes the strict static
identification gate. The owner separately verifies unchanged command history.
"""
import math

from .joints import UPPER_JOINTS
from .precision_feedback import (
    MAX_RAW_GAP_S, MAX_SAMPLE_AGE_S, REQUIRED_STATIC_S,
    RAW_HISTORY_CAPACITY, RAW_HISTORY_BLOCK_SIZE,
)


def _number(value, label):
    if type(value) not in (int, float):
        raise ValueError(label + " must be a finite number, not bool")
    try:
        value = float(value)
    except (ValueError, OverflowError):
        raise ValueError(label + " must be finite")
    if not math.isfinite(value):
        raise ValueError(label + " must be finite")
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(label + " must be an integer in range")
    return value


def _mapping(value, label):
    if not isinstance(value, dict) or set(value) != set(UPPER_JOINTS):
        raise ValueError(label + " requires exactly all sixteen joints")
    return value


def _required(value, fields, label):
    if not isinstance(value, dict) or not set(fields) <= set(value):
        raise ValueError(label + " is missing required fields")


def _empty_reasons(value, label):
    if not isinstance(value, list) or value:
        raise ValueError(label + " must be an explicitly empty reason list")


def evaluate_support_hold_entry(raw, *, now_monotonic, q_span_budget_rad, raw_speed_limits):
    """Check a full >=3 s raw window against explicit joint-space budgets.

    ``raw`` is the single result of ``precision_snapshot(since_sequence=...,
    cache_instance=...)``. Its interval includes the requested first sample and
    the current sample. Limits are proposals, never inferred or approved here.
    Missing/malformed evidence returns a denied report rather than filling data.
    """
    result = dict(schema_version=1, criterion="bounded_support_transfer_entry/v1",
        feedback_window_ok=False, reasons=[], required_duration_s=REQUIRED_STATIC_S,
        window=None, q_span_budget_rad=None,
        joints={name: dict(feedback_window_ok=False, q_span_rad=None,
                           raw_dq_peak_abs_rad_s=None, raw_speed_limit_rad_s=None, reasons=[])
                for name in UPPER_JOINTS},
        execution_allowed=False, physical_stop_verified=False,
        identification_verified=False, compensation_enabled=False,
        command_history_verified=False, owner_epoch_verified=False,
        velocity_position_consistency="not_established_by_this_check")
    try:
        now = _number(now_monotonic, "now_monotonic")
        budget = _number(q_span_budget_rad, "q_span_budget_rad")
        if now < 0 or budget <= 0:
            raise ValueError("time must be nonnegative and q span budget must be positive")
        result["q_span_budget_rad"] = budget
        _mapping(raw_speed_limits, "raw_speed_limits")
        speeds = {}
        for name in UPPER_JOINTS:
            speed = _number(raw_speed_limits[name], name + " raw speed limit")
            if not 0 < speed <= .25:
                raise ValueError(name + " raw speed limit must not relax the existing 0.25 rad/s guard")
            speeds[name] = speed
            result["joints"][name]["raw_speed_limit_rad_s"] = speed
        _required(raw, ("schema_version", "source", "cache_instance", "sample_sequence",
            "sample_monotonic", "now_monotonic", "age_s", "max_sample_age_s", "tick",
            "mode_machine", "mode_pr", "positions", "velocities", "motor_flags",
            "valid", "reasons", "invalid_generation", "raw_interval"), "raw feedback")
        if (type(raw["schema_version"]) is not int or raw["schema_version"] != 1
                or raw["source"] != "in_process_raw_lowstate_callback" or raw["valid"] is not True):
            raise ValueError("current raw feedback is invalid or has the wrong provenance")
        instance = raw["cache_instance"]
        if not isinstance(instance, str) or not instance:
            raise ValueError("raw cache identity is unavailable")
        sequence = _integer(raw["sample_sequence"], "raw sequence", 1)
        _integer(raw["tick"], "raw tick")
        _integer(raw["invalid_generation"], "invalid generation")
        if (type(raw["mode_machine"]) is not int or raw["mode_machine"] != 5
                or type(raw["mode_pr"]) is not int or raw["mode_pr"] != 0):
            raise ValueError("raw operating mode is invalid")
        _empty_reasons(raw["reasons"], "current raw reasons")
        stamp = _number(raw["sample_monotonic"], "raw sample time")
        reported_now = _number(raw["now_monotonic"], "raw evaluation time")
        age = _number(raw["age_s"], "raw age")
        age_limit = _number(raw["max_sample_age_s"], "raw age limit")
        if (not 0 < age_limit <= MAX_SAMPLE_AGE_S or not 0 <= stamp <= reported_now <= now
                or not 0 <= age <= age_limit or now-stamp > age_limit
                or not math.isclose(age, reported_now-stamp, rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError("raw age or clock is inconsistent, stale or from the future")
        for field in ("positions", "velocities", "motor_flags"):
            _mapping(raw[field], "raw " + field)
        interval = raw["raw_interval"]
        _required(interval, ("cache_instance", "requested_cache_instance", "requested_since_sequence",
            "first_sequence", "last_sequence", "complete", "valid", "statistics_complete", "reasons",
            "sample_count", "start_monotonic", "end_monotonic", "invalid_samples",
            "retained_first_sequence", "retained_last_sequence", "capacity", "block_size",
            "interval_semantics", "q_min", "q_max", "max_abs_dq"), "raw interval")
        if any(interval[field] is not True for field in ("complete", "valid", "statistics_complete")):
            raise ValueError("raw interval is incomplete or contains invalid samples")
        _empty_reasons(interval["reasons"], "raw interval reasons")
        if interval["cache_instance"] != instance or interval["requested_cache_instance"] != instance:
            raise ValueError("raw interval cache identity does not match the current sample")
        if interval["interval_semantics"] != "inclusive_since_through_current":
            raise ValueError("raw interval must include both its requested first and current samples")
        first = _integer(interval["first_sequence"], "first sequence", 1)
        last = _integer(interval["last_sequence"], "last sequence", 1)
        requested = _integer(interval["requested_since_sequence"], "requested first sequence", 1)
        retained_first = _integer(interval["retained_first_sequence"], "retained first sequence", 1)
        retained_last = _integer(interval["retained_last_sequence"], "retained last sequence", 1)
        count = _integer(interval["sample_count"], "interval sample count", 2)
        capacity = _integer(interval["capacity"], "history capacity", 2)
        block_size = _integer(interval["block_size"], "history block size", 1)
        if (not retained_first <= first == requested <= last == sequence == retained_last
                or count != last-first+1 or count > capacity or block_size > capacity
                or capacity != RAW_HISTORY_CAPACITY or block_size != RAW_HISTORY_BLOCK_SIZE
                or retained_first != max(1, retained_last-capacity+1)
                or _integer(interval["invalid_samples"], "invalid sample count") != 0):
            raise ValueError("raw interval sequence coverage or health summary is inconsistent")
        start = _number(interval["start_monotonic"], "interval start")
        end = _number(interval["end_monotonic"], "interval end")
        if not 0 <= start <= end == stamp:
            raise ValueError("raw interval time bounds do not match the current sample")
        duration = end-start
        if duration < REQUIRED_STATIC_S:
            raise ValueError("raw feedback window is shorter than three seconds")
        if duration > (count-1)*MAX_RAW_GAP_S + 1e-9:
            raise ValueError("raw interval count cannot cover its duration within the maximum sample gap")
        for field in ("q_min", "q_max", "max_abs_dq"):
            _mapping(interval[field], "raw interval " + field)
        result["window"] = dict(cache_instance=instance, first_sequence=first, last_sequence=last,
            sample_count=count, start_monotonic=start, end_monotonic=end, duration_s=duration,
            current_age_s=now-stamp, interval_semantics=interval["interval_semantics"])
        for name in UPPER_JOINTS:
            item = result["joints"][name]
            try:
                q = _number(raw["positions"][name], name + " current q")
                dq = _number(raw["velocities"][name], name + " current dq")
                if type(raw["motor_flags"][name]) is not int or raw["motor_flags"][name] != 0:
                    raise ValueError("current motor flags are missing or nonzero")
                lo = _number(interval["q_min"][name], name + " q minimum")
                hi = _number(interval["q_max"][name], name + " q maximum")
                peak = _number(interval["max_abs_dq"][name], name + " raw dq peak")
                if not lo <= q <= hi or peak < 0 or abs(dq) > peak:
                    raise ValueError("interval extrema are inconsistent with the current sample")
                span = hi-lo
                if not math.isfinite(span):
                    raise ValueError("nonfinite derived q span")
                item.update(q_span_rad=span, raw_dq_peak_abs_rad_s=peak)
                if span > budget:
                    item["reasons"].append("encoder_position_span_exceeds_budget")
                if peak > speeds[name]:
                    item["reasons"].append("raw_speed_peak_exceeds_declared_limit")
                item["feedback_window_ok"] = not item["reasons"]
            except (ValueError, TypeError, OverflowError) as exc:
                item["reasons"].append(str(exc))
        result["feedback_window_ok"] = all(item["feedback_window_ok"] for item in result["joints"].values())
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        result["reasons"].append(str(exc))
        for item in result["joints"].values():
            item["feedback_window_ok"] = False
            item["reasons"].append("feedback_window_invalid")
    return result
