#!/usr/bin/env python3
"""Identify left-roll reference plateaus in a completed, local passive trace.

Angle proximity only names candidates. All 16-axis diagnostics reuse the
unchanged strict passive analyzer; no hardware pass is inferred.
"""
import argparse
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_upper_hold_trace import analyze, rows, finite, MAX_COMMAND_AGE_S

LEFT_ROLL = "left_shoulder_roll_joint"
CONSTANT_TARGET_EPS_RAD = 1e-9


def identify_platforms(path):
    path = Path(path)
    before = path.stat()
    commands, complete, invalid_time = [], False, 0
    for row in rows(path, False):
        if row.get("kind") in ("summary", "capture_summary"):
            complete = True
        if row.get("kind") != "command":
            continue
        if not finite(row.get("received")):
            invalid_time += 1
            continue
        motors = row.get("motors")
        motor = motors[16] if isinstance(motors, list) and len(motors)>16 else None
        valid = (isinstance(motor, dict) and finite(*(motor.get(k) for k in ("q", "dq", "kp", "kd", "tau", "mode")))
                 and row.get("mode_machine") == 5 and row.get("mode_pr") == 0
                 and motor["mode"] == 1 and motor["kp"]>0 and motor["kd"]>=0
                 and abs(motor["dq"]) <= 1e-6)
        commands.append((row["received"], motor["q"] if valid else None))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Trace changed during identification; wait for a completed snapshot")
    commands.sort(key=lambda item: item[0])
    platforms, segment = [], []
    def flush():
        if segment and segment[-1][0]-segment[0][0] >= 1.:
            platforms.append(dict(start_received=segment[0][0], end_received=segment[-1][0],
                                  command_sample_count=len(segment), target_rad=segment[0][1],
                                  target_deg=math.degrees(segment[0][1]),
                                  duration_s=segment[-1][0]-segment[0][0]))
        segment.clear()
    initial = next((q for _, q in commands if q is not None), None)
    for t, q in commands:
        if q is None:
            flush()
            continue
        if segment and (t-segment[-1][0] > MAX_COMMAND_AGE_S
                        or abs(q-segment[0][1]) > CONSTANT_TARGET_EPS_RAD):
            flush()
        segment.append((t,q))
    flush()
    outbound = False
    for index, platform in enumerate(platforms):
        target = platform["target_rad"]
        degrees = platform["target_deg"]
        near_initial = initial is not None and abs(math.degrees(target-initial)) <= .5
        if near_initial:
            role = "return_candidate" if outbound else "initial"
            nominal = math.degrees(initial)
        elif abs(degrees-10.) <= .5:
            role, nominal, outbound = "nominal_10_candidate", 10., True
        elif abs(degrees-20.) <= .5:
            role, nominal, outbound = "nominal_20_candidate", 20., True
        else:
            role, nominal = "other_constant_target", None
        platform.update(id=f"platform_{index+1:02}", role=role,
                        nominal_target_deg=nominal,
                        nominal_target_difference_deg=degrees-nominal if nominal is not None else None,
                        requested_ten_second_hold_observed=platform["duration_s"] >= 10.)
    order = [p["role"] for p in platforms]
    expected = ["initial", "nominal_10_candidate", "nominal_20_candidate", "return_candidate"]
    cursor = 0
    for role in order:
        if cursor < len(expected) and role == expected[cursor]:
            cursor += 1
    return dict(capture_complete_marker=complete, invalid_command_timestamps=invalid_time,
                initial_command_target_rad=initial, platforms=platforms,
                expected_sequence_observed=cursor == len(expected),
                missing_roles=[role for role in expected if role not in order],
                identification_rules=dict(constant_target_tolerance_rad=CONSTANT_TARGET_EPS_RAD,
                    maximum_command_gap_s=MAX_COMMAND_AGE_S, minimum_candidate_duration_s=1.,
                    nominal_label_tolerance_deg=.5, requested_nominal_hold_duration_s=10.,
                    note="Labels use proximity only. One-second candidates and near-10/20 labels are not static or ten-second hold acceptance."))


def build_report(path):
    path = Path(path)
    before = path.stat()
    report = identify_platforms(path)
    if not report["capture_complete_marker"]:
        raise ValueError("A complete capture summary is required; do not analyze the live stream")
    report.update(schema="upper_left_roll_stages/v1", trace=str(path.resolve()),
                  hardware_precision_verified=False, physical_stop_verified=False,
                  control_release_inferred=False, compensation_verified=False)
    for platform in report["platforms"]:
        if platform["role"] == "other_constant_target":
            continue
        result = analyze(path, start=platform["start_received"], end=platform["end_received"])
        platform["analysis"] = {key: result[key] for key in (
            "window", "pairing", "static_quality_gates", "per_joint", "evidence_limits",
            "invalid_received_records", "reception_intervals_s")}
        left = result["per_joint"][LEFT_ROLL]
        platform["left_roll_has_static_window"] = left["static_support"] is not None
        platform["ten_second_static_window_observed"] = any(
            window["duration_s"] >= 10. for window in (left["static_support"] or {}).get("windows", []))
    initial = [p for p in report["platforms"] if p["role"] == "initial" and p.get("analysis")]
    returns = [p for p in report["platforms"] if p["role"] == "return_candidate" and p.get("analysis")]
    report["return_comparison"] = dict(available=False, reason="initial_or_return_platform_missing")
    if initial and returns:
        initial = max(initial, key=lambda p:p["duration_s"])
        returned = returns[-1]
        first_stats = initial["analysis"]["per_joint"][LEFT_ROLL]["static_support"]
        last_stats = returned["analysis"]["per_joint"][LEFT_ROLL]["static_support"]
        delta = returned["target_rad"]-initial["target_rad"]
        same_target = abs(delta) <= 1e-6
        comparison = dict(available=False, initial_platform_id=initial["id"], return_platform_id=returned["id"],
                          commanded_target_difference_deg=math.degrees(delta), same_command_target=same_target,
                          reason="static_window_missing" if not first_stats or not last_stats else
                                 "command_targets_differ" if not same_target else None)
        if first_stats and last_stats:
            initial_error = first_stats["tracking_error_deg"]["mean"]
            return_error = last_stats["tracking_error_deg"]["mean"]
            comparison.update(available=same_target, initial_static_mean_error_deg=initial_error,
                              return_static_mean_error_deg=return_error,
                              actual_return_minus_initial_deg=math.degrees(delta)+initial_error-return_error,
                              error_change_deg=return_error-initial_error,
                              interpretation="Repeated-pose observed offset only; not calibrated mechanical hysteresis or a hardware accuracy pass.")
        report["return_comparison"] = comparison
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Trace changed while building stage reports")
    report["limitations"] = [
        "Plateau duration is the interval between first and last matching received command; no silence is counted as hold evidence.",
        "All original static gates remain unchanged; incomplete holds, missing phases and nonstatic intervals remain visible.",
        "Statistics describe each axis independently, not simultaneous whole-body physical stopping.",
        "Local reception pairing is not hardware synchronization or independent publisher identification.",
        "Ideal PD+ff and uncalibrated tau_est do not isolate gravity; capture end does not prove release."]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.trace)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(output=str(args.output), platforms=len(report["platforms"]),
                          expected_sequence_observed=report["expected_sequence_observed"])))


if __name__ == "__main__":
    main()
