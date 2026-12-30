#!/usr/bin/env python3
"""Build an explicitly synthetic, complete report-input package with retries.

No driver, sensor, robot or network is used. Timings and measurements below are
illustrative fixture values, not observed performance. Use recorded real attempts
and an independently retained start ledger for any hardware evaluation.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from g1_move.benchmark import benchmark_report, generate_manifest


def build_package(root):
    root = Path(root)
    example = root / "config" / "examples"
    catalog = json.loads((example / "sorting_catalog.synthetic.json").read_text())
    validation = json.loads((example / "sorting_external_validation.synthetic.json").read_text())
    manifest = generate_manifest(catalog)
    epoch = datetime(2026, 10, 19, tzinfo=timezone.utc)
    def make_attempt(trial, ordinal, *, index=1, previous=None, failed=False, baseline=False):
        identity = ("synthetic-baseline-" if baseline else "synthetic-candidate-") + trial["trial_id"] + f"-a{index}"
        duration = 2. if failed else 12. if baseline else 10.
        started = 100. + ordinal * 20
        stamp = lambda seconds: (epoch + timedelta(seconds=seconds)).isoformat()
        record = {"schema_version": 1, "attempt_id": identity, **{k: trial[k] for k in ("trial_id", "arm", "object_id", "region_id", "waist_posture_id")},
                  "attempt_index": index, "previous_attempt_id": previous, "provenance": "synthetic",
                  "terminal_state": "failed" if failed else "completed", "grasp_verified": not failed,
                  "released": not failed, "settled": not failed,
                  "started_monotonic": started, "finished_monotonic": started+duration, "duration_s": duration,
                  "started_at_utc": stamp(started), "finished_at_utc": stamp(started+duration),
                  "lift_status": "pending_native_interface", "fixture_note": "Synthetic pose and elapsed-time fixture; not hardware measurement."}
        if failed:
            record.update(error="Synthetic independent hold observation did not confirm grasp", measurement_status="not_applicable_failed_before_release")
        else:
            region = next(x for x in catalog["regions"] if x["id"] == trial["region_id"])
            observed = copy.deepcopy(region["target_pose"]); observed["position_m"][0] += .002
            record["settled_at_utc"] = stamp(started+duration-2)
            record["observation"] = {"schema_version": 1, "provenance": "synthetic", "object_id": trial["object_id"],
                                     "reference_point_id": "center", "frame_id": region["frame_id"],
                                     "validation_id": validation["validation_id"], "source_kind": "external_metrology", "source_verified": False,
                                     "device_id": "synthetic-fixture", "calibration_id": "synthetic-calibration",
                                     "evidence_id": identity+"-observation", "captured_at": stamp(started+duration-1),
                                     "robot_fk_used": False, "pose": observed}
        return record
    def ledger(records):
        return {"schema_version": 1, "closed": True, "expected_attempt_count": len(records),
                "started_attempts": [{k: x.get(k) for k in ("attempt_id", "trial_id", "attempt_index", "previous_attempt_id")} for x in records],
                "completed_attempt_ids": [x["attempt_id"] for x in records], "provenance": "synthetic"}
    baseline_attempts = [make_attempt(t, i, failed=i in {0, 30, 60, 90}, baseline=True) for i, t in enumerate(manifest["trials"])]
    baseline_ledger = ledger(baseline_attempts)
    baseline = benchmark_report(manifest, baseline_attempts, catalog, external_validation=validation, ledger=baseline_ledger)
    attempts = [make_attempt(t, i, failed=i == 0) for i, t in enumerate(manifest["trials"])]
    attempts.append(make_attempt(manifest["trials"][0], 120, index=2, previous=attempts[0]["attempt_id"]))
    run_ledger = ledger(attempts)
    report = benchmark_report(manifest, attempts, catalog, external_validation=validation, ledger=run_ledger, baseline=baseline)
    return {"schema_version": 1, "provenance": "synthetic", "hardware_pass": False,
            "note": "Complete synthetic input package. 120 preregistered trials, one retained initial failure and one retry. Measurements and cycle times are illustrative, not robot results.",
            "catalog": catalog, "manifest": manifest, "attempts": attempts, "ledger": run_ledger,
            "external_validation": validation, "baseline": baseline, "report": report}


def api_request(package):
    """Raw holdout input and an ephemeral scoring catalog; never a config write."""
    return {"catalog": copy.deepcopy(package["catalog"]), "manifest": copy.deepcopy(package["manifest"]),
            "attempts": copy.deepcopy(package["attempts"]), "ledger": copy.deepcopy(package["ledger"]),
            "measurement": copy.deepcopy(package["external_validation"]), "baseline": copy.deepcopy(package["baseline"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    data = build_package(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle: handle.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"output": str(args.output.resolve()), "provenance": "synthetic", "trials": 120,
                      "attempts": len(data["attempts"]), "first_attempt_successes": data["report"]["overall"]["successful_first_attempts"],
                      "hardware_pass": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__": raise SystemExit(main())
