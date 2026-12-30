import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/analyze_upper_hold_stages.py"
spec = importlib.util.spec_from_file_location("upper_hold_stages", TOOL)
stages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stages)


def command(t, degrees, *, mode=1):
    motors = [dict(q=0., dq=0., kp=40., kd=1., tau=0., mode=mode) for _ in range(35)]
    motors[16]["q"] = math.radians(degrees)
    return dict(kind="command", received=t, mode_machine=5, mode_pr=0, motors=motors)


class StageIdentificationTest(unittest.TestCase):
    def identify(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
            return stages.identify_platforms(path)

    def test_labels_do_not_promote_short_platforms_to_ten_second_holds(self):
        rows = []
        for start, target in ((0., 2.58), (5., 10.), (10., 20.), (15., 2.58)):
            rows.extend(command(start+i*.01, target) for i in range(401))
        result = self.identify(rows)
        self.assertEqual([p["role"] for p in result["platforms"]],
                         ["initial", "nominal_10_candidate", "nominal_20_candidate", "return_candidate"])
        self.assertTrue(result["expected_sequence_observed"])
        self.assertTrue(all(not p["requested_ten_second_hold_observed"] for p in result["platforms"]))

    def test_changing_targets_and_invalid_mode_break_platform(self):
        rows = [command(i*.01, 10.+i*.001) for i in range(401)]
        self.assertEqual(self.identify(rows)["platforms"], [])
        rows = [command(i*.01, 10., mode=0 if i == 100 else 1) for i in range(201)]
        self.assertEqual(self.identify(rows)["platforms"], [])

    def test_command_gaps_do_not_count_as_observed_hold(self):
        result = self.identify([command(0., 2.58), command(20., 2.58)])
        self.assertEqual(result["platforms"], [])

    def test_repeated_timestamp_with_invalid_command_is_not_sorted_by_value(self):
        result = self.identify([command(0., 2.58), command(0., 2.58, mode=0)])
        self.assertEqual(result["platforms"], [])

    def test_completed_trace_reports_all_axes_and_return_offset_without_pass(self):
        rows = []
        for stage, (start, target) in enumerate(((0., 2.58), (4., 10.), (8., 20.), (12., 2.58))):
            for i in range(321):
                t = start+i*.01
                cmd = command(t, target)
                error = .02 if stage == 3 else .01
                motors = [dict(q=m["q"]-error, dq=0., tau_est=.4, motorstate=0) for m in cmd["motors"]]
                rows.extend((cmd, dict(kind="state", received=t+.001, mode_machine=5, mode_pr=0, motors=motors)))
        rows.append(dict(kind="summary", command_messages_sent=0))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
            report = stages.build_report(path)
        self.assertFalse(report["hardware_precision_verified"])
        self.assertTrue(report["return_comparison"]["available"])
        self.assertAlmostEqual(report["return_comparison"]["actual_return_minus_initial_deg"], math.degrees(-.01))
        self.assertTrue(all(len(p["analysis"]["per_joint"]) == 16 for p in report["platforms"]))
        self.assertTrue(all(p["left_roll_has_static_window"] for p in report["platforms"]))
        self.assertTrue(all(not p["ten_second_static_window_observed"] for p in report["platforms"]))


if __name__ == "__main__":
    unittest.main()
