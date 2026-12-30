#!/usr/bin/env python3
"""Summarize a read-only shoulder trace using local reception times."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(records, *, window_sec=0.5):
    if not math.isfinite(window_sec) or window_sec <= 0:
        raise ValueError("window_sec must be positive")
    events = sorted((r for r in records if r.get("kind") in ("command", "state")),
                    key=lambda r: r["received"])
    command = None
    paired = []
    for event in events:
        if event["kind"] == "command":
            command = event
        elif command is not None and 0 <= event["received"] - command["received"] <= 0.05:
            paired.append(dict(t=event["received"], target=command["q"],
                               actual=event["q"], dq=event["dq"],
                               error=command["q"] - event["q"],
                               torque=event["tau_est"],
                               command_tau=command["tau"],
                               kp=command["kp"], kd=command["kd"]))
    if not paired:
        raise ValueError("no state samples paired to fresh command receptions")
    origin = paired[0]["t"]
    groups = {}
    for sample in paired:
        key = int((sample["t"] - origin) / window_sec)
        groups.setdefault(key, []).append(sample)
    windows = []
    for key, samples in sorted(groups.items()):
        first, last = samples[0], samples[-1]
        target_change = last["target"] - first["target"]
        actual_change = last["actual"] - first["actual"]
        windows.append(dict(start_sec=key * window_sec, samples=len(samples),
                            target_change_rad=target_change,
                            actual_change_rad=actual_change,
                            median_error_rad=median(x["error"] for x in samples),
                            peak_abs_dq_rad_s=max(abs(x["dq"]) for x in samples),
                            possible_plateau=(len(samples) >= 5 and
                                              target_change > 0.008 and
                                              abs(actual_change) < 0.003)))
    tail_start = paired[-1]["t"] - 1.0
    tail = [x for x in paired if x["t"] >= tail_start and abs(x["dq"]) <= 0.03]
    return dict(scope="read-only reception-time diagnosis", motor_index=16,
                paired_samples=len(paired), duration_sec=paired[-1]["t"] - origin,
                peak_abs_dq_rad_s=max(abs(x["dq"]) for x in paired),
                peak_abs_error_rad=max(abs(x["error"]) for x in paired),
                stationary_tail_median_error_rad=(median(x["error"] for x in tail)
                                                  if tail else None),
                possible_plateau_windows=[w for w in windows if w["possible_plateau"]],
                windows=windows,
                limitations=["Command and state are paired by local reception time.",
                             "A plateau flag is a diagnostic cue, not proof of stiction.",
                             "Motor tau_est is not a calibrated torque measurement."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = (json.loads(line) for line in args.trace.read_text().splitlines())
    result = summarize(records)
    body = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
