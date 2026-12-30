"""Dependency-injected sorting orchestration and explicitly offline file replay.

No native robot/planner/gripper/sensor adapter is fabricated here. The bundled
replay consumes declared records and emits zero hardware commands. A saved file
is not a live sensor, even when its original provenance was hardware.
"""
from __future__ import annotations

import copy
import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .precision import (load_precision_config, number, pose_components, quaternion, score_attempt,
                        utc_stamp, validate_symmetry, vector)


def load_catalog(root_or_json_path):
    if isinstance(root_or_json_path, dict): return copy.deepcopy(root_or_json_path)
    path = Path(root_or_json_path)
    if path.is_dir(): path = path / "config" / "sorting_catalog.json"
    data = json.loads(path.read_text())
    report = validate_catalog(data)
    if not report["valid"]: raise ValueError("invalid sorting catalog: " + "; ".join(report["issues"]))
    return data


def validate_catalog(catalog, require_verified=False):
    issues = []; readiness = []
    try:
        if not isinstance(catalog, dict) or catalog.get("schema_version") != 1: raise ValueError("invalid catalog schema")
        if not catalog.get("catalog_id"): raise ValueError("catalog_id is missing")
        objects = catalog.get("objects"); regions = catalog.get("regions")
        if not isinstance(objects, list) or len(objects) != 4: raise ValueError("register exactly four objects")
        if not isinstance(regions, list) or len(regions) != 3: raise ValueError("register exactly three placement regions")
        for label, rows in (("object", objects), ("region", regions)):
            ids = [x.get("id") for x in rows]
            if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids): raise ValueError(f"invalid or duplicate {label} ID")
        payloads = catalog.get("payloads", {})
        if not isinstance(payloads, dict) or "empty" not in payloads or payloads["empty"] is not None: raise ValueError("payloads.empty must be null")
        for key, payload in payloads.items():
            if key == "empty": continue
            if not isinstance(payload, dict) or payload.get("id") != key: raise ValueError("payload ID mismatch")
            if payload.get("attachment_link") not in {"left_grasp_tcp", "right_grasp_tcp"}: raise ValueError("payload attachment must name the grasp TCP")
            if number(payload.get("mass_kg"), "mass_kg") <= 0: raise ValueError("payload mass must be measured and positive")
            vector(payload.get("com_m"), 3, "payload COM")
            inertia = vector(payload.get("inertia_kg_m2"), 6, "payload inertia")
            if any(inertia[i] <= 0 for i in (0, 3, 5)): raise ValueError("payload inertia diagonal must be positive")
            collision = payload.get("collision", {})
            vector(collision.get("center_m"), 3, "payload collision center")
            if any(x <= 0 for x in vector(collision.get("size_m"), 3, "payload collision size")): raise ValueError("payload collision dimensions must be positive")
            if payload.get("verified") is not True: readiness.append(f"payload {key} remains unverified")
        for obj in objects:
            complete = bool(obj.get("reference_point_id")) and obj.get("reference_point_m") is not None and obj.get("symmetry") is not None
            if complete:
                point = vector(obj["reference_point_m"], 3, "object reference point")
                validate_symmetry(obj["symmetry"], point)
            elif obj.get("verified") is True: raise ValueError("verified object lacks declared reference point or symmetry")
            if not complete: readiness.append(f"{obj['id']}: reference point and symmetry are unmeasured/undeclared")
            if obj.get("verified") is not True or obj.get("geometry_measured") is not True: readiness.append(f"{obj['id']}: physical geometry is unverified")
            payload_id = obj.get("payload_id")
            if payload_id is not None and payload_id not in payloads: raise ValueError("object references an unknown payload")
            if not payload_id or payload_id == "empty": readiness.append(f"{obj['id']}: measured payload is unavailable")
        for region in regions:
            if region.get("target_pose") is not None:
                pose_components(region["target_pose"])
                if not region.get("frame_id"): raise ValueError("region measurement frame is missing")
                if region.get("table_frame_quaternion_xyzw") is None:
                    readiness.append(f"{region['id']}: table orientation is unmeasured")
                else: quaternion(region["table_frame_quaternion_xyzw"])
            else: readiness.append(f"{region['id']}: target pose is unmeasured")
            if region.get("verified") is not True: readiness.append(f"{region['id']}: placement region is unverified")
        stations = catalog.get("stations", {})
        if not isinstance(stations, dict) or "default" not in stations: raise ValueError("default station registration is required")
        if any(not isinstance(s, dict) or s.get("verified") is not True for s in stations.values()): readiness.append("station calibration remains unverified")
        postures = catalog.get("waist_postures", [])
        if len(postures) != 2 or len({x.get("id") for x in postures}) != 2:
            readiness.append("two waist posture strata have not been registered")
        else:
            for posture in postures:
                positions = posture.get("joint_positions")
                if posture.get("verified") is not True or not isinstance(positions, dict) or set(positions) != {"torso_Joint", "Yaw_Joint"}:
                    readiness.append(f"{posture.get('id')}: waist posture remains unmeasured")
                elif any(not math.isfinite(number(v)) for v in positions.values()): raise ValueError("invalid measured waist posture")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        issues.append(str(exc))
    ready = not issues and not readiness
    if require_verified and not ready: issues.extend(readiness)
    return {"valid": not issues, "live_ready": ready, "issues": issues, "readiness_issues": readiness,
            "native_adapters_available": False,
            "note": "Registration is not a measured payload or a connected hardware driver."}


class FileObservationAdapter:
    """Consume ordered observations exported by a real instrument or a replay.

    Input JSON has schema_version, provenance, snapshots (per-stage lists) and
    observations (per-stage lists). Missing/exhausted records fail; they are never
    inferred from FK, copied forward, or fabricated. Hardware provenance is
    preserved for later scoring, but the adapter itself is never a live sensor.
    """
    supports_live = False

    def __init__(self, path):
        self.path = str(Path(path).resolve())
        data = json.loads(Path(path).read_text())
        if data.get("schema_version") != 1 or data.get("provenance") not in {"hardware", "replay", "synthetic"}:
            raise ValueError("invalid observation file schema/provenance")
        self.source_provenance = data["provenance"]
        self._data = data
        self._indices = {}

    def _take(self, section, stage, trial):
        records = self._data.get(section, {}).get(stage, [])
        index = self._indices.get((section, stage), 0)
        if not isinstance(records, list) or index >= len(records): raise ValueError(f"recorded {section}/{stage} is missing or exhausted")
        record = copy.deepcopy(records[index])
        if not isinstance(record, dict): raise ValueError("observation record must be an object")
        if record.get("trial_id") not in {None, trial["trial_id"]}: raise ValueError("observation belongs to a different trial")
        if record.get("object_id") not in {None, trial["object_id"]}: raise ValueError("observation belongs to a different object")
        self._indices[(section, stage)] = index + 1
        record.setdefault("provenance", self.source_provenance)
        record["observation_file"] = self.path
        return record

    def snapshot(self, stage, trial): return self._take("snapshots", stage, trial)
    def observe(self, stage, trial): return self._take("observations", stage, trial)


class SortingTask:
    """Run one attempt; caller-supplied components own their real transports.

    planner.plan(stage, trial, snapshot) -> identity-bound plan
    executor.execute(plan, fresh_snapshot) -> {status: completed, plan_id}
    gripper.close/open(trial) -> ACK only, never grasp evidence
    observer.snapshot(stage, trial) -> state_revision + load_revision
    observer.observe(hold/preplace/settle/measurement, trial) -> external evidence

    A fresh plan is made per motion phase. Any state/load revision change between
    planning and dispatch invalidates that plan and ends the attempt. One bounded
    preplacement correction may be independently replanned. There is no automatic
    grasp retry or automatic release on failure.
    """
    def __init__(self, catalog, *, planner, executor, gripper, observer, config=None, external_validation=None):
        check = validate_catalog(catalog)
        if not check["valid"]: raise ValueError("invalid catalog: " + "; ".join(check["issues"]))
        self.catalog = copy.deepcopy(catalog)
        self.planner = planner; self.executor = executor; self.gripper = gripper; self.observer = observer
        self.config = load_precision_config(config); self.external_validation = copy.deepcopy(external_validation)
        self._lock = threading.Lock()

    def run(self, trial, *, attempt_id=None, attempt_index=1, previous_attempt_id=None, mode="replay", journal_path=None):
        if mode not in {"replay", "live"}: raise ValueError("mode must be replay or live")
        if mode == "replay" and any(getattr(x, "supports_live", False) is True for x in (self.executor, self.gripper)):
            raise ValueError("replay refuses live command-capable executor/gripper adapters")
        if mode == "live":
            ready = validate_catalog(self.catalog, require_verified=True)
            adapters = all(getattr(x, "supports_live", False) is True and getattr(x, "native_interface_verified", False) is True
                           for x in (self.planner, self.executor, self.gripper, self.observer))
            if not self.config["live_enabled"] or not ready["live_ready"] or not adapters or journal_path is None:
                raise ValueError("live sorting is unavailable: native planner/executor/gripper/observer interfaces, measured catalog and durable journal must all be verified")
        if trial.get("arm") not in {"left", "right"} or not trial.get("trial_id"): raise ValueError("trial identity and arm are required")
        if trial.get("object_id") not in {x["id"] for x in self.catalog["objects"]} or trial.get("region_id") not in {x["id"] for x in self.catalog["regions"]}: raise ValueError("unregistered object/region")
        if mode == "live" and trial.get("waist_posture_id") not in {x["id"] for x in self.catalog.get("waist_postures", [])}: raise ValueError("live trial requires a preregistered waist posture")
        if type(attempt_index) is not int or attempt_index < 1 or (attempt_index == 1 and previous_attempt_id is not None) or (attempt_index > 1 and not previous_attempt_id):
            raise ValueError("attempt index and retained retry predecessor are required")
        if not self._lock.acquire(blocking=False): raise ValueError("another sorting attempt is already active")
        handle = None
        try:
            if journal_path:
                path = Path(journal_path); path.parent.mkdir(parents=True, exist_ok=True)
                try: handle = path.open("x")
                except FileExistsError as exc: raise ValueError("attempt journal already exists; refusing to overwrite prior evidence") from exc
            provenance = "hardware" if mode == "live" else "synthetic" if getattr(self.observer, "source_provenance", "synthetic") == "synthetic" else "replay"
            start_monotonic = time.monotonic()
            start_utc = datetime.now(timezone.utc).isoformat()
            result = {"schema_version": 1, "attempt_id": attempt_id or str(uuid4()), **{k: trial[k] for k in ("trial_id", "arm", "object_id", "region_id")},
                      "attempt_index": attempt_index, "previous_attempt_id": previous_attempt_id, "provenance": provenance,
                      "terminal_state": "running", "grasp_verified": False, "released": False, "settled": False,
                      "correction_count": 0, "events": [], "mode": mode,
                      "started_monotonic": start_monotonic, "started_at_utc": start_utc,
                      "waist_posture_id": trial.get("waist_posture_id"), "lift_status": "pending_native_interface", "overall_upper_body_complete": False,
                      "physical_stop_verified": False, "control_release_verified": False}
            def record(event, **payload):
                item = {"sequence": len(result["events"])+1, "event": event, **copy.deepcopy(payload)}
                if handle:
                    handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False)+"\n"); handle.flush(); os.fsync(handle.fileno())
                result["events"].append(item)
            record("attempt_started", **{k: result[k] for k in ("attempt_id", "trial_id", "attempt_index", "previous_attempt_id")})
            used_plans = set()
            observed_ids = set(); empty_load_revision = None; loaded_revision = None
            obj = next(x for x in self.catalog["objects"] if x["id"] == trial["object_id"])
            def snapshot(stage):
                nonlocal empty_load_revision, loaded_revision
                state = self.observer.snapshot(stage, trial)
                if not isinstance(state, dict) or any(not isinstance(state.get(k), (str, int)) or isinstance(state.get(k), bool) or state.get(k) == "" for k in ("state_revision", "load_revision")):
                    raise ValueError("fresh state and load revision identities are required")
                expected_payload = "empty" if stage in {"approach", "grasp"} else obj.get("payload_id") or trial["object_id"]
                if state.get("payload_id") != expected_payload: raise ValueError("measured payload identity does not match the current empty/loaded phase")
                if stage in {"approach", "grasp"}: empty_load_revision = state["load_revision"]
                elif state["load_revision"] == empty_load_revision: raise ValueError("loaded transport cannot reuse the empty-hand load revision")
                else: loaded_revision = state["load_revision"]
                if mode == "live":
                    joints = state.get("joint_positions")
                    if state.get("provenance") != "hardware" or state.get("source_verified") is not True or state.get("age_source") != "local_receive" or not 0 <= number(state.get("age_sec")) <= self.config["max_observation_age_s"]:
                        raise ValueError("live state snapshot is stale or lacks verified local-receive freshness")
                    if not isinstance(joints, dict) or not joints: raise ValueError("live snapshot must contain actual measured joints")
                    for value in joints.values(): number(value, "measured joint position")
                    if stage == "approach":
                        evidence = state.get("waist_observation", {})
                        posture = next(x for x in self.catalog["waist_postures"] if x["id"] == trial["waist_posture_id"])
                        if evidence.get("posture_id") != posture["id"] or evidence.get("trial_id") != trial["trial_id"] or evidence.get("source_kind") != "encoder_measurement" or evidence.get("source_verified") is not True or evidence.get("provenance") != "hardware" or not evidence.get("evidence_id"):
                            raise ValueError("selected waist posture requires measured evidence before approach")
                        if any(abs(number(evidence.get("measured_joint_positions", {}).get(j))-number(q)) > self.config["waist_posture_tolerance_rad"] for j, q in posture["joint_positions"].items()):
                            raise ValueError("current measured waist does not match the selected posture")
                        if not utc_stamp(start_utc) <= utc_stamp(evidence.get("captured_at")) <= datetime.now(timezone.utc): raise ValueError("waist precondition evidence is stale")
                        result["waist_observation"] = copy.deepcopy(evidence)
                return state
            def motion(stage, correction=None):
                state = snapshot(stage)
                request = copy.deepcopy(trial)
                request["phase_speed_scale"] = self.config["phase_speed_scales"][stage]
                if "payload_id" in request and request["payload_id"] != state["payload_id"]:
                    raise ValueError("trial payload_id conflicts with the measured phase payload")
                request["payload_id"] = state["payload_id"]
                if correction is not None: request["correction"] = copy.deepcopy(correction)
                plan = self.planner.plan(stage, request, copy.deepcopy(state))
                if not isinstance(plan, dict) or plan.get("valid") is not True or not plan.get("plan_id") or plan["plan_id"] in used_plans or plan.get("stage") != stage:
                    raise ValueError("planner did not return a fresh valid stage plan")
                if any(plan.get(k) != state[k] for k in ("state_revision", "load_revision")): raise ValueError("plan is not bound to the measured state and current load")
                fresh = snapshot(stage)
                if any(fresh[k] != state[k] for k in ("state_revision", "load_revision")):
                    record("plan_invalidated", stage=stage, plan_id=plan["plan_id"], reason="state_or_load_changed")
                    raise ValueError("state/load changed; old trajectory discarded before execution")
                if mode == "live" and (set(fresh["joint_positions"]) != set(state["joint_positions"]) or
                                       any(abs(fresh["joint_positions"][j]-q) > .015 for j, q in state["joint_positions"].items())):
                    record("plan_invalidated", stage=stage, plan_id=plan["plan_id"], reason="measured_state_changed")
                    raise ValueError("measured state changed despite unchanged revision; trajectory discarded")
                if mode == "live" and plan.get("provenance") != "hardware": raise ValueError("a replay plan cannot be executed live")
                used_plans.add(plan["plan_id"])
                record("motion_started", stage=stage, plan_id=plan["plan_id"], state_revision=state["state_revision"], load_revision=state["load_revision"])
                outcome = self.executor.execute(plan, fresh)
                if not isinstance(outcome, dict) or outcome.get("status") != "completed" or outcome.get("plan_id") != plan["plan_id"]:
                    raise ValueError(f"{stage} execution was not confirmed complete")
                record("motion_finished", stage=stage, outcome=outcome)
            def observe(stage):
                evidence = self.observer.observe(stage, trial)
                if not isinstance(evidence, dict) or evidence.get("source_kind") not in {"external_metrology", "external_observation", "tactile_sensor"} or not evidence.get("evidence_id"):
                    raise ValueError(f"{stage} requires an external observation, not a driver ACK")
                if mode == "live" and (evidence.get("provenance") != "hardware" or evidence.get("source_verified") is not True):
                    raise ValueError(f"{stage} live observation source is unverified")
                if mode == "live":
                    if evidence.get("stage") != stage or evidence.get("trial_id") != trial["trial_id"] or evidence.get("object_id") != trial["object_id"]:
                        raise ValueError("live observation is not bound to this stage/trial/object")
                    if evidence["evidence_id"] in observed_ids: raise ValueError("stale observation evidence was reused")
                    captured = utc_stamp(evidence.get("captured_at"))
                    if not utc_stamp(start_utc) <= captured <= datetime.now(timezone.utc) or not 0 <= (datetime.now(timezone.utc)-captured).total_seconds() <= self.config["max_observation_age_s"]:
                        raise ValueError("live observation is outside the attempt or exceeds freshness limit")
                    if evidence.get("age_source") != "local_receive" or not 0 <= number(evidence.get("age_sec")) <= self.config["max_observation_age_s"]:
                        raise ValueError("live observation lacks local-receive freshness")
                    observed_ids.add(evidence["evidence_id"])
                record("observation", stage=stage, evidence=evidence)
                return evidence
            def verify_hold():
                evidence = observe("hold")
                if evidence.get("grasp_verified") is not True: raise ValueError("grasp not independently verified; close ACK is not grasp success")
                result["grasp_verified"] = True
                result["grasp_evidence"] = evidence
            try:
                motion("approach"); motion("grasp")
                record("gripper_close_ack", acknowledgement=self.gripper.close(trial))
                verify_hold()
                motion("transport"); verify_hold()
                motion("preplace"); verify_hold()
                before = observe("preplace")
                if before.get("correction_required") is True:
                    delta = vector(before.get("position_delta_m"), 3, "correction position")
                    angle = abs(number(before.get("orientation_delta_deg"), "correction orientation"))
                    if self.config["max_corrections"] < 1 or math.sqrt(sum(x*x for x in delta)) > self.config["max_correction_position_m"] or angle > self.config["max_correction_orientation_deg"]:
                        raise ValueError("requested correction exceeds the single bounded correction policy")
                    result["correction_count"] += 1
                    motion("correction", before); verify_hold()
                    if observe("preplace").get("correction_required") is not False: raise ValueError("second correction is prohibited")
                elif before.get("correction_required") is not False:
                    raise ValueError("preplacement correction decision is missing")
                record("gripper_open_ack", acknowledgement=self.gripper.open(trial))
                settled = observe("settle")
                result["settle_evidence"] = settled
                result["released"] = settled.get("released") is True; result["settled"] = settled.get("settled") is True
                if not result["released"] or not result["settled"]: raise ValueError("release and settling require external confirmation")
                if mode == "live" and (settled.get("payload_id") != "empty" or settled.get("load_revision") in {None, empty_load_revision, loaded_revision}): raise ValueError("release must establish a new empty-hand load state")
                result["settled_at_utc"] = settled.get("captured_at") if mode == "live" else datetime.now(timezone.utc).isoformat()
                measurement = observe("measurement")
                pose_components(measurement.get("pose"))
                result["observation"] = measurement
                result["terminal_state"] = "completed"
            except Exception as exc:
                result["terminal_state"] = "failed"; result["error"] = f"{type(exc).__name__}: {exc}"
                if not result["released"] and not result.get("observation"):
                    result["measurement_status"] = "not_applicable_failed_before_release"
            result["finished_monotonic"] = time.monotonic()
            result["duration_s"] = result["finished_monotonic"] - result["started_monotonic"]
            result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            if self.external_validation is not None:
                result["score"] = score_attempt(result, self.catalog, self.config, self.external_validation)
            terminal = {"sequence": len(result["events"])+1, "event": "attempt_finished", "attempt": copy.deepcopy(result)}
            if handle:
                handle.write(json.dumps(terminal, ensure_ascii=False, allow_nan=False)+"\n"); handle.flush(); os.fsync(handle.fileno())
            return result
        finally:
            if handle: handle.close()
            self._lock.release()


class _RecordedMotionAdapter:
    """Replay recorded phase results; does not run motion planning or send commands."""
    supports_live = False

    def __init__(self, records): self.records = copy.deepcopy(records)

    def plan(self, stage, trial, snapshot):
        row = self.records.get(stage)
        if not isinstance(row, dict) or row.get("planned") is not True: raise ValueError(f"recorded plan missing for {stage}")
        return {"plan_id": str(uuid4()), "stage": stage, "valid": True, "provenance": "synthetic",
                "state_revision": snapshot["state_revision"], "load_revision": snapshot["load_revision"],
                "evidence_scope": "recorded state-machine branch; not a collision-checked trajectory"}

    def execute(self, plan, snapshot):
        row = self.records[plan["stage"]]
        return {"status": row.get("status"), "plan_id": plan["plan_id"], "provenance": "synthetic", "robot_commands_sent": 0}


class _RecordedGripperAdapter:
    supports_live = False

    def __init__(self, records): self.records = copy.deepcopy(records)
    def close(self, trial): return copy.deepcopy(self.records.get("close_ack", {"ack": False}))
    def open(self, trial): return copy.deepcopy(self.records.get("open_ack", {"ack": False}))


def run_replay(root_or_catalog, scenario=None, output_dir=None):
    """Run an explicit file replay through the same state machine; zero live I/O.

    Default uses a separate synthetic catalog, leaving registered real objects
    unverified. Returned paths and score are suitable for the local CLI/web UI.
    """
    root = Path(root_or_catalog) if not isinstance(root_or_catalog, dict) else Path(__file__).resolve().parents[2]
    if root.is_file(): root = root.parent.parent
    scenario_path = Path(scenario) if isinstance(scenario, (str, Path)) else root / "config" / "examples" / "sorting_replay.json"
    data = copy.deepcopy(scenario) if isinstance(scenario, dict) else json.loads(scenario_path.read_text())
    if data.get("schema_version") != 1 or data.get("provenance") != "synthetic": raise ValueError("demo must explicitly declare synthetic provenance")
    catalog = data["catalog"]
    observation_path = scenario_path.parent / data["observations_file"]
    adapter = FileObservationAdapter(observation_path)
    motion = _RecordedMotionAdapter(data["motion_records"])
    gripper = _RecordedGripperAdapter(data["gripper_records"])
    output = Path(output_dir) if output_dir else None
    if output: output.mkdir(parents=True, exist_ok=True)
    attempts = []
    ledger = {"schema_version": 1, "closed": False, "expected_attempt_count": 0, "started_attempts": [], "completed_attempt_ids": []}
    def replay_attempt(observer, index, previous, filename):
        identity = str(uuid4())
        ledger["started_attempts"].append({"attempt_id": identity, "trial_id": data["trial"]["trial_id"], "attempt_index": index, "previous_attempt_id": previous})
        ledger["expected_attempt_count"] += 1
        task = SortingTask(catalog, planner=motion, executor=motion, gripper=gripper, observer=observer,
                           external_validation=data["external_validation"])
        row = task.run(data["trial"], attempt_id=identity, attempt_index=index, previous_attempt_id=previous,
                       mode="replay", journal_path=output / filename if output else None)
        attempts.append(row); ledger["completed_attempt_ids"].append(identity)
        return row
    if data.get("initial_failed_attempt_observations_file"):
        failed_adapter = FileObservationAdapter(scenario_path.parent / data["initial_failed_attempt_observations_file"])
        first = replay_attempt(failed_adapter, 1, None, "failed_attempt.jsonl")
        if first["terminal_state"] != "failed": raise ValueError("declared failed replay fixture did not fail")
        attempt = replay_attempt(adapter, 2, first["attempt_id"], "attempt.jsonl")
    else:
        attempt = replay_attempt(adapter, 1, None, "attempt.jsonl")
    ledger["closed"] = True
    from .benchmark import benchmark_report, generate_manifest
    manifest = generate_manifest(catalog)
    report = benchmark_report(manifest, attempts, catalog, external_validation=data["external_validation"], ledger=ledger)
    result = {"schema_version": 1, "mode": "replay", "provenance": "synthetic", "hardware_pass": False,
              "robot_command_count": 0, "native_adapters_available": False, "attempt": attempt,
              "attempts": attempts, "ledger": ledger, "benchmark_report": report,
              "score": score_attempt(attempt, catalog, external_validation=data["external_validation"]),
              "scope": "Offline orchestration and observation replay; no real planning, sensor, grasp or hardware acceptance is claimed."}
    if output:
        with (output / "ledger.json").open("x") as handle: handle.write(json.dumps(ledger, ensure_ascii=False, indent=2)+"\n")
        result_path = output / "replay_result.json"
        with result_path.open("x") as handle: handle.write(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
        result["result_path"] = str(result_path)
    return result
