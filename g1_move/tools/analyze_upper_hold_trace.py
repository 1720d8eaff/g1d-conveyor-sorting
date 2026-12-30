#!/usr/bin/env python3
"""Offline, all-16-axis analysis of archived passive lowcmd/lowstate JSONL.

Uses the established motor mapping and finite-value validator, and the same
strict preceding-command <=20 ms reception-time rule as the shoulder analyzer.
No transport, robot model, controller, or network code is imported.
"""
import argparse
from collections import Counter, namedtuple
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_manual_shoulder_capture import IDS, NAMES, finite

Pair = namedtuple("Pair", "t q dq target target_dq kp kd ff tau_est error pd total age flag")
MAX_COMMAND_AGE_S = .020


def stats(values):
    values = sorted(values)
    if not values:
        return None
    def percentile(p):
        index = (len(values)-1)*p
        low = int(index)
        return values[low] + (values[min(low+1, len(values)-1)]-values[low])*(index-low)
    absolute = sorted(abs(v) for v in values)
    index = (len(absolute)-1)*.95
    low = int(index)
    abs_p95 = absolute[low] + (absolute[min(low+1, len(absolute)-1)]-absolute[low])*(index-low)
    return dict(count=len(values), min=values[0], max=values[-1], span=values[-1]-values[0],
                mean=mean(values), median=percentile(.5), p95=percentile(.95),
                abs_max=max(absolute), abs_p95=abs_p95,
                rms=math.sqrt(mean(v*v for v in values)))


def rows(path, allow_partial):
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if allow_partial and not line.endswith("\n"):
                    yield {"kind": "partial_final_line", "line": number}
                    break
                raise ValueError(f"Invalid JSON at line {number}") from None
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at line {number}")
            yield row


def compact(row):
    fields = ("q", "dq", "kp", "kd", "tau", "mode") if row["kind"] == "command" else ("q", "dq", "tau_est", "motorstate")
    motors = row.get("motors")
    axes = []
    for index in IDS:
        item = motors[index] if isinstance(motors, list) and len(motors) > index else None
        axes.append(tuple(item.get(key) for key in fields) if isinstance(item, dict) else None)
    return row["received"], row["kind"], row.get("mode_machine"), row.get("mode_pr"), axes


class StaticWindows:
    """Accept contiguous low-speed intervals; every intervening command matters."""
    def __init__(self, gates):
        self.gates, self.current, self.windows = gates, [], []
        self.target_min = self.target_max = self.actual_min = self.actual_max = None

    def flush(self):
        if self.current and self.current[-1].t-self.current[0].t >= self.gates["min_duration_s"]:
            self.windows.append(self.current)
        self.current = []
        self.target_min = self.target_max = self.actual_min = self.actual_max = None

    def command(self, motor, valid_global):
        if (not valid_global or motor is None or not finite(*motor)
                or motor[5] != 1 or motor[2] <= 0 or motor[3] < 0
                or abs(motor[1]) > self.gates["max_target_speed_rad_s"]):
            self.flush()
        elif self.current:
            low, high = min(self.target_min, motor[0]), max(self.target_max, motor[0])
            if high-low > self.gates["max_target_span_rad"]:
                self.flush()
            else:
                self.target_min, self.target_max = low, high

    def add(self, item):
        if (item.flag != 0 or abs(item.dq) > self.gates["max_speed_rad_s"]
                or abs(item.target_dq) > self.gates["max_target_speed_rad_s"]):
            self.flush()
            return
        if self.current:
            actual_min, actual_max = min(self.actual_min, item.q), max(self.actual_max, item.q)
            target_min, target_max = min(self.target_min, item.target), max(self.target_max, item.target)
            if (item.t-self.current[-1].t > self.gates["max_sample_gap_s"]
                    or actual_max-actual_min > self.gates["max_actual_span_rad"]
                    or target_max-target_min > self.gates["max_target_span_rad"]):
                self.flush()
        if not self.current:
            self.actual_min = self.actual_max = item.q
            self.target_min = self.target_max = item.target
        else:
            self.actual_min, self.actual_max = min(self.actual_min, item.q), max(self.actual_max, item.q)
            self.target_min, self.target_max = min(self.target_min, item.target), max(self.target_max, item.target)
        self.current.append(item)

    def report(self):
        self.flush()
        if not self.windows:
            return None
        accepted = [item for window in self.windows for item in window]
        return dict(
            interpretation="Diagnostic static support estimates only; not calibrated torque or isolated gravity.",
            duration_s=sum(window[-1].t-window[0].t for window in self.windows),
            sample_count=len(accepted), window_count=len(self.windows),
            windows=[dict(start_received=w[0].t, end_received=w[-1].t,
                          duration_s=w[-1].t-w[0].t, sample_count=len(w)) for w in self.windows],
            tracking_error_deg=stats(math.degrees(p.error) for p in accepted),
            tau_pd_nm=stats(p.pd for p in accepted), tau_ff_nm=stats(p.ff for p in accepted),
            tau_pd_plus_ff_nm=stats(p.total for p in accepted),
            tau_est_uncalibrated_nm=stats(p.tau_est for p in accepted))


def analyze(path, *, tail_seconds=None, start=None, end=None, allow_partial=False,
            max_speed_rad_s=.03, max_target_span_rad=.002, max_actual_span_rad=.005,
            min_static_duration_s=3., max_sample_gap_s=.05):
    path = Path(path)
    if tail_seconds is not None and (not finite(tail_seconds) or tail_seconds <= 0 or start is not None):
        raise ValueError("tail_seconds must be positive and cannot be combined with start")
    gates = dict(max_speed_rad_s=max_speed_rad_s, max_target_span_rad=max_target_span_rad,
                 max_actual_span_rad=max_actual_span_rad, min_duration_s=min_static_duration_s,
                 max_sample_gap_s=max_sample_gap_s, max_target_speed_rad_s=1e-6)
    if not all(finite(v) and v > 0 for v in gates.values()):
        raise ValueError("All diagnostic gates must be finite and positive")
    before = path.stat()
    counts, metadata, summaries = Counter(), [], []
    invalid_received, first, last_state = 0, None, None
    for row in rows(path, allow_partial):
        kind = row.get("kind", "unknown")
        counts[kind] += 1
        if kind in ("command", "state"):
            t = row.get("received")
            if not finite(t):
                invalid_received += 1
                continue
            first = t if first is None else min(first, t)
            if kind == "state":
                last_state = t if last_state is None else max(last_state, t)
        elif kind == "metadata":
            metadata.append(row)
        elif kind in ("summary", "capture_summary"):
            summaries.append(row)
    if first is None or last_state is None:
        raise ValueError("Trace has no finite state reception timestamp")
    end = last_state if end is None else end
    start = end-tail_seconds if tail_seconds is not None else (first if start is None else start)
    if not finite(start, end) or end < start:
        raise ValueError("Invalid received-time window")
    events, seed = [], None
    for row in rows(path, allow_partial):
        if row.get("kind") not in ("command", "state") or not finite(row.get("received")):
            continue
        t = row["received"]
        if start <= t <= end:
            events.append(compact(row))
        elif row["kind"] == "command" and t < start and (seed is None or t > seed[0]):
            seed = compact(row)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Trace changed during analysis; use a completed local snapshot")
    events.sort(key=lambda event: event[0])
    window_counts = Counter(event[1] for event in events)
    reception_times = {kind: [event[0] for event in events if event[1] == kind] for kind in ("state", "command")}
    paired = [[] for _ in IDS]
    rejected = [Counter() for _ in IDS]
    flags = [Counter() for _ in IDS]
    targets = [[] for _ in IDS]
    windows = [StaticWindows(gates) for _ in IDS]
    current = None
    if seed is not None:
        events.insert(0, seed)
    for event in events:
        t, kind, mode_machine, mode_pr, motors = event
        if kind == "command":
            current = event
            for i, motor in enumerate(motors):
                if motor is not None and finite(motor[0]):
                    targets[i].append(motor[0])
                windows[i].command(motor, mode_machine == 5 and mode_pr == 0)
            continue
        for i, motor in enumerate(motors):
            if motor is not None and finite(motor[3]):
                flags[i][str(motor[3])] += 1
            reason = None
            if current is None:
                reason = "no_prior_command"
            elif not 0 <= t-current[0] <= MAX_COMMAND_AGE_S:
                reason = "command_age_over_20ms"
            elif mode_machine != 5 or mode_pr != 0 or current[2] != 5 or current[3] != 0:
                reason = "mode_mismatch"
            elif motor is None or current[4][i] is None:
                reason = "missing_motor"
            elif not finite(*motor, *current[4][i]):
                reason = "invalid_numeric_fields"
            elif current[4][i][5] != 1 or current[4][i][2] <= 0 or current[4][i][3] < 0:
                reason = "not_position_control_command"
            if reason:
                rejected[i][reason] += 1
                windows[i].flush()
                continue
            q, dq, tau_est, flag = motor
            target, target_dq, kp, kd, ff, _ = current[4][i]
            error = target-q
            pd = kp*error + kd*(target_dq-dq)
            item = Pair(t, q, dq, target, target_dq, kp, kd, ff, tau_est, error, pd, pd+ff, t-current[0], flag)
            if not finite(error, pd, pd+ff):
                rejected[i]["nonfinite_derived_value"] += 1
                windows[i].flush()
                continue
            paired[i].append(item)
            windows[i].add(item)
    per_joint = {}
    for i, (motor_index, name) in enumerate(zip(IDS, NAMES)):
        items = paired[i]
        target_stats = stats(targets[i])
        static_support = windows[i].report() if not invalid_received else None
        result = dict(motor_index=motor_index, paired_samples=len(items),
                      rejected_samples=dict(rejected[i]), state_motor_flags=dict(flags[i]),
                      command_target_rad=target_stats,
                      command_target_span_rad=target_stats["span"] if target_stats else None,
                      command_target_span_deg=math.degrees(target_stats["span"]) if target_stats else None,
                      static_support=static_support,
                      static_support_unavailable_reason=(
                          "unplaceable_records_with_invalid_received_time" if invalid_received else
                          "no_contiguous_window_meets_all_gates" if static_support is None else None))
        for key, field in (("position_rad", "q"), ("velocity_rad_s", "dq"),
                           ("target_velocity_rad_s", "target_dq"), ("kp", "kp"), ("kd", "kd"),
                           ("tracking_error_rad", "error"), ("tau_ff_nm", "ff"),
                           ("tau_pd_nm", "pd"), ("tau_pd_plus_ff_nm", "total"),
                           ("tau_est_uncalibrated_nm", "tau_est"), ("command_age_s", "age")):
            result[key] = stats(getattr(p, field) for p in items)
        result["tracking_error_deg"] = stats(math.degrees(p.error) for p in items)
        result["velocity_deg_s"] = stats(math.degrees(p.dq) for p in items)
        per_joint[name] = result
    state_times = reception_times["state"]
    return dict(
        schema="upper_hold_passive_analysis/v1", trace=str(path.resolve()),
        input_counts=dict(counts), invalid_received_records=invalid_received,
        capture_complete_marker=bool(summaries), capture_metadata=metadata,
        capture_summaries=summaries,
        window=dict(start_received=start, end_received=end, requested_duration_s=end-start,
                    first_state_received=state_times[0] if state_times else None,
                    last_state_received=state_times[-1] if state_times else None,
                    observed_state_duration_s=state_times[-1]-state_times[0] if len(state_times)>1 else 0.,
                    record_counts=dict(window_counts), preceding_command_seed_used=seed is not None),
        reception_intervals_s={kind: stats(b-a for a, b in zip(times, times[1:]))
                               for kind, times in reception_times.items()},
        pairing=dict(rule="Immediately preceding locally received command; never a future command.",
                     maximum_command_age_s=MAX_COMMAND_AGE_S),
        static_quality_gates=gates, per_joint=per_joint,
        evidence_limits=dict(hardware_clock_synchronized=False, publisher_identity_verified=False,
            hardware_precision_verified=False, physical_stop_verified=False, control_release_inferred=False,
            torque_estimate_calibrated=False, isolated_gravity_measured=False,
            notes=["Reception pairing is a diagnostic association, not hardware clock synchronization or proof of command ownership.",
                   "Source publisher identity is not independently established by this passive trace.",
                   "Command callback rate, HTTP polling, and actual writer cycle rate are different measurements.",
                   "PD + feedforward is an ideal calculation, not evidence of actuator saturation, delivered torque, or identified gravity.",
                   "tau_est is an uncalibrated reported motor estimate; friction, constraints, support and dynamics can contribute.",
                   "Motor indices follow the existing software mapping; mechanical mapping and external position accuracy are not independently validated.",
                   "Static gates are diagnostic defaults; a low-speed interval does not prove physical stopping or release.",
                   "Capture termination (including stdin_eof) describes the recorder, not DISARM or control release.",
                   "Sampled records may miss between-sample extrema; rejected or timestamp-invalid records remain reported."]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tail-seconds", type=float)
    parser.add_argument("--start", type=float, help="Local received timestamp, inclusive")
    parser.add_argument("--end", type=float, help="Local received timestamp, inclusive")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--max-speed-rad-s", type=float, default=.03)
    parser.add_argument("--max-target-span-rad", type=float, default=.002)
    parser.add_argument("--max-actual-span-rad", type=float, default=.005)
    args = parser.parse_args()
    report = analyze(args.trace, tail_seconds=args.tail_seconds, start=args.start, end=args.end,
                     allow_partial=args.allow_partial, max_speed_rad_s=args.max_speed_rad_s,
                     max_target_span_rad=args.max_target_span_rad,
                     max_actual_span_rad=args.max_actual_span_rad)
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(output=str(args.output), window=report["window"],
                          axes=len(report["per_joint"])), ensure_ascii=False))


if __name__ == "__main__":
    main()
