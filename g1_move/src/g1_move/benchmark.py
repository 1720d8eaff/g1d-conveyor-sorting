"""Fixed 2 x 4 x 3 x 5 sorting matrix and failure-preserving scoring.

The primary metric is first-attempt success. Retry outcomes are reported alongside
it, never substituted. A separately supplied run ledger is required for a complete
report; the validator cannot discover records intentionally removed from both files.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, defaultdict

from .precision import load_precision_config, number, score_attempt, utc_stamp


def _digest(value):
    def numeric_form(item):
        # Browser JSON roundtrips preserve values but erase 1.0 versus 1 and
        # negative zero. Treat these as the same configuration, without rounding
        # nonintegral measurements or weakening checks on changed values.
        if isinstance(item, float) and item.is_integer(): return int(item)
        if isinstance(item, list): return [numeric_form(x) for x in item]
        if isinstance(item, dict): return {k: numeric_form(v) for k, v in item.items()}
        return item
    return hashlib.sha256(json.dumps(numeric_form(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def generate_manifest(catalog, manifest_id="sorting-v1"):
    if not isinstance(manifest_id, str) or not manifest_id.strip(): raise ValueError("manifest_id is required")
    objects = catalog.get("objects", []); regions = catalog.get("regions", [])
    if len(objects) != 4 or len(regions) != 3: raise ValueError("benchmark requires exactly four registered objects and three placement regions")
    for name, rows in (("object", objects), ("region", regions)):
        ids = [x.get("id") for x in rows]
        if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids): raise ValueError(f"invalid or duplicate {name} IDs")
    postures = catalog.get("waist_postures", [{"id": "waist_pose_1", "verified": False}, {"id": "waist_pose_2", "verified": False}])
    waist_ids = [p.get("id") for p in postures]
    if len(waist_ids) != 2 or any(not isinstance(x, str) or not x for x in waist_ids) or len(set(waist_ids)) != 2: raise ValueError("preregister two distinct waist posture strata")
    trials = []
    for arm_index, arm in enumerate(("left", "right")):
        for object_index, obj in enumerate(sorted(objects, key=lambda x: x["id"])):
            for region_index, region in enumerate(sorted(regions, key=lambda x: x["id"])):
                for repeat in range(1, 6):
                    trials.append({"trial_id": f"{arm}-{obj['id']}-{region['id']}-r{repeat:02}",
                                   "arm": arm, "object_id": obj["id"], "region_id": region["id"], "repeat": repeat,
                                   "waist_posture_id": waist_ids[(arm_index+object_index+region_index+repeat-1) % 2],
                                   "lift_status": "pending_native_interface"})
    body = {"schema_version": 1, "manifest_id": manifest_id, "trial_count": 120,
            "matrix": {"arms": ["left", "right"], "object_count": 4, "region_count": 3, "repeats": 5},
            "upper_body_coverage": {"waist_posture_ids": waist_ids, "waist_trials_per_posture": 60, "lift_status": "pending_native_interface"},
            "metric": "first_attempt_success", "catalog_snapshot": copy.deepcopy(catalog), "trials": trials}
    body["manifest_sha256"] = _digest(body)
    return body


def benchmark_report(manifest, attempts, catalog, config=None, external_validation=None, ledger=None, baseline=None):
    policy = load_precision_config(config)
    issues = []
    if not isinstance(manifest, dict) or not isinstance(attempts, list): raise ValueError("manifest must be an object and attempts a complete list")
    expected = generate_manifest(catalog, manifest.get("manifest_id", "sorting-v1"))
    if manifest != expected: issues.append("manifest does not match the fixed matrix and frozen catalog; edits require a new run")
    trials = expected["trials"]
    trial_map = {t["trial_id"]: t for t in trials}
    by_trial = defaultdict(list); seen = set(); evidence_ids = set(); scored = []
    for attempt in attempts:
        if not isinstance(attempt, dict): issues.append("non-object attempt record"); continue
        identity = attempt.get("attempt_id")
        if not isinstance(identity, str) or not identity or identity in seen: issues.append("missing or duplicate attempt identity")
        seen.add(identity)
        trial = trial_map.get(attempt.get("trial_id"))
        if trial is None or any(attempt.get(key) != trial[key] for key in ("arm", "object_id", "region_id", "waist_posture_id")):
            issues.append(f"attempt {identity} does not match its registered trial")
        index = attempt.get("attempt_index")
        if type(index) is not int or index < 1: issues.append(f"attempt {identity} has an invalid attempt index")
        by_trial[attempt.get("trial_id")].append(attempt)
        evidence_id = (attempt.get("observation") or {}).get("evidence_id")
        if evidence_id:
            if evidence_id in evidence_ids: issues.append("one observation evidence ID was reused for multiple attempts")
            evidence_ids.add(evidence_id)
        score = score_attempt(attempt, catalog, policy, external_validation)
        scored.append({"attempt": copy.deepcopy(attempt), "score": score})
    for trial_id, records in by_trial.items():
        if any(type(x.get("attempt_index")) is not int for x in records): continue
        records.sort(key=lambda x: x["attempt_index"])
        if [x["attempt_index"] for x in records] != list(range(1, len(records)+1)):
            issues.append(f"trial {trial_id} has a hidden/duplicate attempt or retry gap")
        previous = None
        for item in records:
            if item.get("previous_attempt_id") != previous: issues.append(f"trial {trial_id} retry predecessor is missing or incorrect")
            previous = item.get("attempt_id")
    if not isinstance(ledger, dict) or ledger.get("schema_version") != 1 or ledger.get("closed") is not True:
        issues.append("a closed independent started-attempt ledger is required")
    else:
        starts = ledger.get("started_attempts", [])
        terminals = ledger.get("completed_attempt_ids", [])
        if not isinstance(starts, list) or not isinstance(terminals, list):
            issues.append("invalid run ledger")
        else:
            start_ids = [x.get("attempt_id") for x in starts if isinstance(x, dict)]
            if len(start_ids) != len(starts) or len(set(start_ids)) != len(start_ids): issues.append("run ledger has duplicate or malformed starts")
            if Counter(start_ids) != Counter(x.get("attempt_id") for x in attempts if isinstance(x, dict)) or Counter(terminals) != Counter(start_ids):
                issues.append("started, completed and retained attempts differ; failures or unfinished attempts are missing")
            if ledger.get("expected_attempt_count") != len(start_ids): issues.append("run ledger attempt count mismatch")
            retained = {x.get("attempt_id"): x for x in attempts if isinstance(x, dict)}
            for start in starts:
                if isinstance(start, dict) and start.get("attempt_id") in retained:
                    if any(start.get(k) != retained[start["attempt_id"]].get(k) for k in ("trial_id", "attempt_index", "previous_attempt_id")):
                        issues.append("attempt metadata was changed after its start was recorded")
    score_map = {x["attempt"].get("attempt_id"): x["score"] for x in scored}
    first = {}
    for trial in trials:
        records = by_trial.get(trial["trial_id"], [])
        primary = next((x for x in records if x.get("attempt_index") == 1), None)
        first[trial["trial_id"]] = score_map.get(primary.get("attempt_id"), {}) if primary else {}
    def metrics(selected, hardware=False):
        success = sum(first[t["trial_id"]].get("hardware_pass" if hardware else "task_pass") is True for t in selected)
        return {"expected_trials": len(selected), "observed_trials": sum(bool(by_trial.get(t["trial_id"])) for t in selected),
                "successful_first_attempts": success, "success_rate": success / len(selected) if selected else 0.}
    overall = metrics(trials)
    arms = {a: metrics([t for t in trials if t["arm"] == a]) for a in ("left", "right")}
    objects = {o["id"]: metrics([t for t in trials if t["object_id"] == o["id"]]) for o in catalog["objects"]}
    coverage = all(first[t["trial_id"]] for t in trials) and len(by_trial) == 120
    def failed_without_measurement(row):
        a = row["attempt"]
        return (not a.get("observation") and a.get("terminal_state") == "failed" and bool(a.get("error")) and
                a.get("released") is False and a.get("measurement_status") == "not_applicable_failed_before_release")
    measured = bool(scored) and all(x["score"]["measurement_complete"] or failed_without_measurement(x) for x in scored)
    durations = []; timing_missing = []
    for row in scored:
        a = row["attempt"]
        try:
            start = number(a.get("started_monotonic")); finish = number(a.get("finished_monotonic")); duration = number(a.get("duration_s"))
            if start < 0 or finish <= start or duration <= 0 or abs(duration-(finish-start)) > 1e-6: raise ValueError("inconsistent monotonic duration")
            durations.append(duration)
        except ValueError:
            timing_missing.append(a.get("attempt_id"))
    timing_complete = bool(scored) and not timing_missing
    ordered = sorted(durations)
    def percentile(q):
        if not ordered: return None
        i = (len(ordered)-1)*q; low = int(i); high = min(low+1, len(ordered)-1)
        return ordered[low] + (ordered[high]-ordered[low])*(i-low)
    cycle = {"sample_count": len(durations), "mean_s": sum(durations)/len(durations) if durations else None,
             "p95_s": percentile(.95), "max_s": max(durations) if durations else None,
             "scope": "all retained attempts including failures and retries; replay wall time is not robot cycle time"}
    waist_issues = []
    posture_map = {x["id"]: x for x in catalog.get("waist_postures", [])}
    for row in scored:
        a = row["attempt"]; trial = trial_map.get(a.get("trial_id"), {}); evidence = a.get("waist_observation", {})
        posture = posture_map.get(trial.get("waist_posture_id"), {})
        try:
            target = posture.get("joint_positions")
            if posture.get("verified") is not True or not isinstance(target, dict) or set(target) != {"torso_Joint", "Yaw_Joint"}: raise ValueError("waist posture is not measured/preregistered")
            if evidence.get("posture_id") != trial.get("waist_posture_id") or evidence.get("trial_id") != a.get("trial_id") or evidence.get("provenance") != "hardware" or evidence.get("source_verified") is not True or evidence.get("source_kind") != "encoder_measurement" or not evidence.get("evidence_id"):
                raise ValueError("waist observation is not bound to this hardware trial")
            measured_joints = evidence.get("measured_joint_positions", {})
            if any(abs(number(measured_joints.get(j))-number(q)) > policy["waist_posture_tolerance_rad"] for j, q in target.items()): raise ValueError("measured waist posture does not match preregistered target")
            if not utc_stamp(a.get("started_at_utc")) <= utc_stamp(evidence.get("captured_at")) <= utc_stamp(a.get("finished_at_utc")): raise ValueError("waist evidence is outside this attempt")
        except (ValueError, AttributeError) as exc:
            waist_issues.append({"attempt_id": a.get("attempt_id"), "reason": str(exc)})
    waist_complete = bool(scored) and not waist_issues and bool(coverage)
    comparison = None
    if baseline is not None:
        if not isinstance(baseline, dict) or baseline.get("manifest_sha256") != expected["manifest_sha256"]:
            issues.append("baseline comparison requires the exact same immutable manifest")
            comparison = {"comparable": False}
        elif baseline.get("integrity_pass") is not True or baseline.get("coverage_complete") is not True or baseline.get("measurements_complete") is not True:
            issues.append("baseline lacks complete auditable evidence")
            comparison = {"comparable": False}
        elif any(baseline.get("acceptance", {}).get(k) != v for k, v in {
            "position_limit_m": policy["position_limit_m"], "orientation_limit_deg": policy["orientation_limit_deg"],
            "orientation_metric": policy["orientation_metric"], "minimum_success_rate_overall_per_arm_per_object": policy["minimum_success_rate"],
            "primary_metric": "first_attempt_success"}.items()):
            issues.append("baseline comparison requires the same preregistered acceptance policy")
            comparison = {"comparable": False}
        else:
            comparison = {"comparable": True, "same_manifest": True,
                          "first_attempt_success_rate_delta": overall["success_rate"] - baseline["overall"]["success_rate"],
                          "baseline_hardware_pass": baseline.get("hardware_pass", False)}
            if baseline.get("cycle_time", {}).get("mean_s") is not None and cycle["mean_s"] is not None:
                comparison.update(mean_cycle_time_delta_s=cycle["mean_s"]-baseline["cycle_time"]["mean_s"],
                                  p95_cycle_time_delta_s=cycle["p95_s"]-baseline["cycle_time"]["p95_s"])
    integrity = not issues
    rates_pass = all(m["success_rate"] >= policy["minimum_success_rate"] for m in [overall, *arms.values(), *objects.values()])
    performance = bool(integrity and coverage and measured and timing_complete and rates_pass)
    hardware_rates = [metrics(trials, True), *[metrics([t for t in trials if t["arm"] == a], True) for a in ("left", "right")],
                      *[metrics([t for t in trials if t["object_id"] == o["id"]], True) for o in catalog["objects"]]]
    hardware_sources = all(x["attempt"].get("provenance") == "hardware" and ((x["attempt"].get("observation") or {}).get("provenance") == "hardware" or failed_without_measurement(x)) for x in scored)
    precision_hardware = performance and hardware_sources and all(m["success_rate"] >= policy["minimum_success_rate"] for m in hardware_rates)
    stage_pass = bool(precision_hardware and waist_complete)
    # Lift native control/measurement is deliberately not connected by this
    # version. A future verified lift stratum needs a new preregistered manifest.
    hardware = False
    return {"schema_version": 1, "manifest_id": expected["manifest_id"], "manifest_sha256": expected["manifest_sha256"],
            "integrity_pass": integrity, "coverage_complete": bool(coverage), "measurements_complete": measured,
            "performance_pass": performance, "replay_pass": performance and not hardware_sources, "hardware_pass": bool(hardware),
            "precision_hardware_pass": bool(precision_hardware), "stage_pass": stage_pass, "overall_upper_body_complete": False,
            "lift_status": "pending_native_interface", "waist_measurements_complete": waist_complete, "waist_issues": waist_issues,
            "by_waist_posture": {p: metrics([t for t in trials if t["waist_posture_id"] == p]) for p in expected["upper_body_coverage"]["waist_posture_ids"]},
            "timing_complete": timing_complete, "missing_timing_attempt_ids": timing_missing, "cycle_time": cycle,
            "failed_without_final_measurement_count": sum(failed_without_measurement(x) for x in scored),
            "overall": overall, "by_arm": arms, "by_object": objects,
            "missing_trial_ids": [t["trial_id"] for t in trials if not first[t["trial_id"]]],
            "attempt_count": len(attempts), "retry_count": sum(type(x.get("attempt_index")) is int and x["attempt_index"] > 1 for x in attempts if isinstance(x, dict)),
            "failed_attempt_count": sum(not x["score"]["task_pass"] for x in scored),
            "eventual_success_count": sum(any(score_map.get(a.get("attempt_id"), {}).get("task_pass") is True for a in by_trial.get(t["trial_id"], [])) for t in trials),
            "attempts": scored, "ledger": copy.deepcopy(ledger), "issues": issues, "baseline_comparison": comparison,
            "acceptance": {"position_limit_m": policy["position_limit_m"], "orientation_limit_deg": policy["orientation_limit_deg"], "orientation_metric": policy["orientation_metric"],
                           "minimum_success_rate_overall_per_arm_per_object": policy["minimum_success_rate"], "primary_metric": "first_attempt_success"},
            "evidence_limit": "Integrity is checked against the supplied start ledger. Removing records from both sources cannot be detected without an independently retained original. Replay is never hardware validation."}
