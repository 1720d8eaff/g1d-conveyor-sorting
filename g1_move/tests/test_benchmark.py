import copy
import importlib.util
import json
import unittest

from precision_fixtures import attempt, catalog, external, ledger


class BenchmarkContracts(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("g1_move.benchmark"), "complete benchmark module is not implemented")
        from g1_move.benchmark import benchmark_report, generate_manifest
        self.generate = generate_manifest
        self.report = benchmark_report
        self.cat = catalog()
        self.manifest = self.generate(self.cat)

    def rows(self):
        return [attempt(trial) for trial in self.manifest["trials"]]

    def report_rows(self, rows, **kwargs):
        return self.report(self.manifest, rows, self.cat, external_validation=external(), ledger=kwargs.pop("ledger", ledger(rows)), **kwargs)

    def test_fixed_matrix_has_all_120_unique_cases(self):
        trials = self.manifest["trials"]
        self.assertEqual(len(trials), 120)
        self.assertEqual(len({(x["arm"], x["object_id"], x["region_id"], x["repeat"]) for x in trials}), 120)
        self.assertEqual(sum(x["arm"] == "left" for x in trials), 60)
        self.assertEqual(sum(x["object_id"] == "object_01" for x in trials), 30)

    def test_complete_synthetic_matrix_is_replay_only(self):
        report = self.report_rows(self.rows())
        self.assertTrue(report["coverage_complete"])
        self.assertTrue(report["performance_pass"])
        self.assertTrue(report["replay_pass"])
        self.assertFalse(report["hardware_pass"])

    def test_browser_number_roundtrip_preserves_frozen_manifest_and_baseline(self):
        # JavaScript JSON.stringify writes integral floats such as 1.0 as 1.
        rows = self.rows()
        baseline = self.report_rows(rows)
        payload = json.loads(json.dumps({"manifest": self.manifest, "catalog": self.cat,
                                        "baseline": baseline}),
                             parse_float=lambda s: int(float(s)) if float(s).is_integer() else float(s))
        report = self.report(payload["manifest"], rows, payload["catalog"],
                             external_validation=external(), ledger=ledger(rows),
                             baseline=payload["baseline"])
        self.assertTrue(report["integrity_pass"], report["issues"])
        self.assertTrue(report["baseline_comparison"]["comparable"])
        self.assertTrue(report["replay_pass"])

    def test_missing_case_cannot_pass_at_99_percent(self):
        report = self.report_rows(self.rows()[:-1])
        self.assertFalse(report["coverage_complete"])
        self.assertFalse(report["performance_pass"])

    def test_retries_do_not_erase_first_failure(self):
        rows = self.rows(); rows[0]["terminal_state"] = "failed"
        retry = attempt(self.manifest["trials"][0], index=2, previous=rows[0]["attempt_id"])
        rows.append(retry)
        report = self.report_rows(rows)
        self.assertEqual(report["overall"]["successful_first_attempts"], 119)
        self.assertEqual(report["failed_attempt_count"], 1)
        self.assertEqual(report["retry_count"], 1)
        self.assertEqual(report["eventual_success_count"], 120)

    def test_hidden_failed_attempt_and_retry_gap_rejected(self):
        rows = self.rows(); complete_ledger = ledger(rows)
        hidden = self.report_rows(rows[1:], ledger=complete_ledger)
        self.assertFalse(hidden["integrity_pass"])
        rows[0]["attempt_index"] = 2; rows[0]["previous_attempt_id"] = "missing-failure"
        self.assertFalse(self.report_rows(rows)["integrity_pass"])

    def test_missing_ledger_or_measurement_cannot_pass(self):
        rows = self.rows()
        self.assertFalse(self.report_rows(rows, ledger=None)["integrity_pass"])
        rows[0].pop("observation")
        report = self.report_rows(rows)
        self.assertFalse(report["measurements_complete"])
        self.assertFalse(report["performance_pass"])

    def test_per_object_95_percent_gate_can_fail_with_good_overall(self):
        rows = self.rows()
        failures = [x for x in rows if x["object_id"] == "object_01"][:2]
        for a in failures: a["terminal_state"] = "failed"
        report = self.report_rows(rows)
        self.assertGreater(report["overall"]["success_rate"], .95)
        self.assertLess(report["by_object"]["object_01"]["success_rate"], .95)
        self.assertFalse(report["performance_pass"])

    def test_manifest_tampering_or_different_baseline_rejected(self):
        rows = self.rows(); baseline = self.report_rows(rows)
        other = copy.deepcopy(self.manifest); other["trials"][0]["region_id"] = "region_2"
        result = self.report(other, rows, self.cat, external_validation=external(), ledger=ledger(rows), baseline=baseline)
        self.assertFalse(result["integrity_pass"])

    def test_waist_strata_balanced_lift_pending_and_cycle_times_reported(self):
        counts = {}
        for trial in self.manifest["trials"]: counts[trial["waist_posture_id"]] = counts.get(trial["waist_posture_id"], 0) + 1
        self.assertEqual(sorted(counts.values()), [60, 60])
        report = self.report_rows(self.rows())
        self.assertAlmostEqual(report["cycle_time"]["mean_s"], 10.)
        self.assertAlmostEqual(report["cycle_time"]["p95_s"], 10.)
        self.assertFalse(report["overall_upper_body_complete"])
        self.assertEqual(report["lift_status"], "pending_native_interface")

    def test_missing_duration_and_claimed_waist_without_measurements_cannot_hardware_pass(self):
        rows = self.rows(); rows[0].pop("duration_s")
        self.assertFalse(self.report_rows(rows)["timing_complete"])
        report = self.report_rows(self.rows())
        self.assertFalse(report["waist_measurements_complete"])

    def test_explicit_failed_before_release_is_failure_not_invented_final_measurement(self):
        rows = self.rows(); rows[0].pop("observation")
        rows[0].update(terminal_state="failed", error="grasp not verified", released=False,
                       measurement_status="not_applicable_failed_before_release")
        report = self.report_rows(rows)
        self.assertTrue(report["performance_pass"])
        self.assertEqual(report["failed_without_final_measurement_count"], 1)
        self.assertEqual(report["overall"]["successful_first_attempts"], 119)

    def test_baseline_using_different_acceptance_metric_is_not_comparable(self):
        baseline = self.report_rows(self.rows()); baseline["acceptance"]["orientation_metric"] = "full_so3"
        result = self.report_rows(self.rows(), baseline=baseline)
        self.assertFalse(result["baseline_comparison"]["comparable"])
