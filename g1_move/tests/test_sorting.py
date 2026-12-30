import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from precision_fixtures import catalog, pose


class RecordedInputs:
    """External-boundary fixture: no actuators or sensor are created."""
    supports_live = False

    def __init__(self, *, ack_only=False, changed=False, correction=False, correction_twice=False, too_far=False):
        self.calls = []; self.snapshot_calls = {}; self.ack_only = ack_only; self.changed = changed
        self.correction = correction; self.correction_twice = correction_twice; self.too_far = too_far; self.preplace_reads = 0

    def snapshot(self, stage, trial):
        count = self.snapshot_calls.get(stage, 0) + 1; self.snapshot_calls[stage] = count
        return {"state_revision": stage + ("-changed" if self.changed and stage == "approach" and count == 2 else "-state"),
                "load_revision": "empty" if stage in {"approach", "grasp"} else trial["object_id"],
                "payload_id": "empty" if stage in {"approach", "grasp"} else trial["object_id"], "provenance": "synthetic"}

    def plan(self, stage, trial, snapshot):
        self.calls.append(("plan", stage))
        return {"plan_id": stage + "-plan", "stage": stage, "state_revision": snapshot["state_revision"],
                "load_revision": snapshot["load_revision"], "provenance": "synthetic", "valid": True}

    def execute(self, plan, snapshot):
        self.calls.append(("execute", plan["stage"]))
        return {"status": "completed", "plan_id": plan["plan_id"], "provenance": "synthetic"}

    def close(self, trial):
        self.calls.append(("close", "grasp")); return {"ack": True}

    def open(self, trial):
        self.calls.append(("open", "release")); return {"ack": True}

    def observe(self, stage, trial):
        self.calls.append(("observe", stage))
        common = {"provenance": "synthetic", "source_kind": "external_metrology", "evidence_id": f"{stage}-evidence"}
        if stage == "hold": return {**common, "grasp_verified": not self.ack_only}
        if stage == "preplace":
            self.preplace_reads += 1
            needed = self.correction and (self.preplace_reads == 1 or self.correction_twice)
            return {**common, "correction_required": needed, "position_delta_m": [.02 if self.too_far else .004, 0, 0], "orientation_delta_deg": 0.}
        if stage == "settle": return {**common, "released": True, "settled": True}
        if stage == "measurement": return {**common, "schema_version": 1, "object_id": trial["object_id"], "reference_point_id": "center", "frame_id": "measurement_world", "validation_id": "metrology-check-1", "captured_at": "2026-10-19T00:00:00+00:00", "robot_fk_used": False, "pose": pose(.1)}
        raise ValueError("unknown stage")


class SortingContracts(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("g1_move.sorting"), "sorting state machine is not implemented")
        from g1_move.sorting import SortingTask, validate_catalog
        self.Task = SortingTask; self.validate = validate_catalog
        self.trial = {"trial_id": "left-object_01-region_1-r01", "arm": "left", "object_id": "object_01", "region_id": "region_1", "repeat": 1}

    def run_recorded(self, boundary, **kwargs):
        return self.Task(catalog(), planner=boundary, executor=boundary, gripper=boundary, observer=boundary).run(self.trial, **kwargs)

    def test_ack_only_never_reaches_transport_or_release(self):
        boundary = RecordedInputs(ack_only=True)
        result = self.run_recorded(boundary)
        self.assertEqual(result["terminal_state"], "failed")
        self.assertNotIn(("execute", "transport"), boundary.calls)
        self.assertNotIn(("open", "release"), boundary.calls)

    def test_changed_state_discards_old_trajectory_before_execution(self):
        boundary = RecordedInputs(changed=True)
        result = self.run_recorded(boundary)
        self.assertEqual(result["terminal_state"], "failed")
        self.assertNotIn(("execute", "approach"), boundary.calls)
        self.assertTrue(any(e["event"] == "plan_invalidated" for e in result["events"]))

    def test_one_bounded_replanned_correction_then_release_and_measurement(self):
        boundary = RecordedInputs(correction=True)
        result = self.run_recorded(boundary)
        self.assertEqual(result["terminal_state"], "completed")
        self.assertEqual(result["correction_count"], 1)
        self.assertEqual(boundary.calls.count(("plan", "correction")), 1)
        self.assertLess(boundary.calls.index(("open", "release")), boundary.calls.index(("observe", "measurement")))

    def test_second_or_out_of_bounds_correction_is_rejected(self):
        for boundary in (RecordedInputs(correction=True, correction_twice=True), RecordedInputs(correction=True, too_far=True)):
            result = self.run_recorded(boundary)
            self.assertEqual(result["terminal_state"], "failed")
            self.assertNotIn(("open", "release"), boundary.calls)
            self.assertLessEqual(result["correction_count"], 1)

    def test_live_rejects_unverified_catalog_and_replay_adapters_before_side_effect(self):
        boundary = RecordedInputs()
        with self.assertRaisesRegex(ValueError, "live"):
            self.run_recorded(boundary, mode="live")
        self.assertEqual(boundary.calls, [])

    def test_journal_retains_start_and_terminal_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attempt.jsonl"
            result = self.run_recorded(RecordedInputs(ack_only=True), journal_path=path)
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual(rows[0]["event"], "attempt_started")
            self.assertEqual(rows[-1]["event"], "attempt_finished")
            self.assertEqual(rows[-1]["attempt"]["terminal_state"], "failed")
            with self.assertRaises(ValueError): self.run_recorded(RecordedInputs(), journal_path=path)

    def test_placeholder_catalog_valid_but_not_live_ready(self):
        from g1_move.sorting import load_catalog
        root = Path(__file__).parents[1]
        report = self.validate(load_catalog(root))
        self.assertTrue(report["valid"])
        self.assertFalse(report["live_ready"])

    def test_file_adapter_preserves_real_source_but_cannot_be_live_sensor(self):
        from g1_move.sorting import FileObservationAdapter
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recorded.json"
            path.write_text(json.dumps({"schema_version": 1, "provenance": "hardware", "snapshots": {},
                                        "observations": {"measurement": [{"source_kind": "external_metrology", "evidence_id": "real-file", "provenance": "hardware"}]}}))
            adapter = FileObservationAdapter(path)
            self.assertFalse(adapter.supports_live)
            self.assertEqual(adapter.observe("measurement", self.trial)["evidence_id"], "real-file")
            with self.assertRaises(ValueError): adapter.observe("measurement", self.trial)

    def test_offline_demo_never_claims_live_or_hardware_pass(self):
        from g1_move.sorting import run_replay
        root = Path(__file__).parents[1]
        with tempfile.TemporaryDirectory() as directory:
            result = run_replay(root, output_dir=directory)
            self.assertEqual(result["mode"], "replay")
            self.assertEqual(result["attempt"]["terminal_state"], "completed")
            self.assertFalse(result["hardware_pass"])
            self.assertEqual(result["robot_command_count"], 0)
            self.assertEqual(len(result["attempts"]), 2)
            self.assertEqual(result["attempts"][0]["terminal_state"], "failed")
            self.assertEqual(result["attempts"][1]["previous_attempt_id"], result["attempts"][0]["attempt_id"])
            self.assertFalse(result["benchmark_report"]["coverage_complete"])

    def test_empty_load_cannot_be_used_for_transport_after_grasp(self):
        boundary = RecordedInputs()
        snapshot = boundary.snapshot
        def wrong(stage, trial):
            value = snapshot(stage, trial)
            if stage == "transport": value.update(load_revision="empty", payload_id="empty")
            return value
        boundary.snapshot = wrong
        result = self.run_recorded(boundary)
        self.assertEqual(result["terminal_state"], "failed")
        self.assertNotIn(("execute", "transport"), boundary.calls)

    def test_phase_speed_and_attempt_monotonic_duration_reach_the_plan(self):
        boundary = RecordedInputs(); received = {}; plan = boundary.plan
        def capture(stage, trial, snapshot):
            received[stage] = trial.get("phase_speed_scale")
            self.assertEqual(trial.get("payload_id"), snapshot["payload_id"])
            return plan(stage, trial, snapshot)
        boundary.plan = capture
        result = self.run_recorded(boundary)
        self.assertGreater(received["transport"], received["preplace"])
        self.assertAlmostEqual(result["finished_monotonic"] - result["started_monotonic"], result["duration_s"])

    def test_replay_rejects_a_live_executor_before_side_effect(self):
        boundary = RecordedInputs(); boundary.supports_live = True
        with self.assertRaisesRegex(ValueError, "replay"):
            self.run_recorded(boundary)
        self.assertEqual(boundary.calls, [])
