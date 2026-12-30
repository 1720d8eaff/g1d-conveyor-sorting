"""Offline trace tests use the actual all-motor record shape, without transport."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/analyze_upper_hold_trace.py"
spec = importlib.util.spec_from_file_location("upper_hold_analyzer", TOOL)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


def command(t, target=.1):
    return dict(kind="command", received=t, unix=1000+t, mode_machine=5,
                mode_pr=0, motors=[dict(q=target, dq=0., kp=40., kd=1.,
                                       tau=.2, mode=1) for _ in range(35)])


def state(t):
    return dict(kind="state", received=t, unix=1000+t, mode_machine=5,
                mode_pr=0, tick=round(t*1000) if math.isfinite(t) else 0, motors=[dict(q=.09, dq=.001,
                tau_est=.6, motorstate=0) for _ in range(35)])


def hold(duration=4.):
    rows = []
    for i in range(round(duration/.01)+1):
        rows.extend((command(i*.01), state(i*.01+.001)))
    return rows


class UpperHoldTraceTest(unittest.TestCase):
    def analyze(self, rows, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            with path.open("w") as stream:
                for row in [dict(kind="metadata", publisher_identity_verified=False,
                                 pairing="local reception time only", all_joints=True),
                            *rows, dict(kind="summary", dropped_records=0,
                                        command_messages_sent=0, exit_reason="stdin_eof")]:
                    stream.write(json.dumps(row)+"\n")
            report = analyzer.analyze(path, **kwargs)
            json.dumps(report, allow_nan=False)
            return report

    def test_all_axes_math_and_static_support_are_estimates(self):
        report = self.analyze(hold())
        self.assertEqual(len(report["per_joint"]), 16)
        joint = report["per_joint"]["left_shoulder_roll_joint"]
        self.assertEqual(joint["paired_samples"], 401)
        self.assertAlmostEqual(joint["tracking_error_rad"]["mean"], .01)
        self.assertAlmostEqual(joint["tau_pd_nm"]["mean"], .399)
        self.assertAlmostEqual(joint["tau_pd_plus_ff_nm"]["mean"], .599)
        self.assertAlmostEqual(joint["static_support"]["duration_s"], 4.)
        self.assertFalse(report["evidence_limits"]["hardware_precision_verified"])
        self.assertFalse(report["evidence_limits"]["hardware_clock_synchronized"])
        self.assertFalse(report["evidence_limits"]["physical_stop_verified"])
        self.assertFalse(report["evidence_limits"]["control_release_inferred"])

    def test_strict_preceding_command_and_stale_rejection(self):
        report = self.analyze([state(0.), command(.001), state(.022)])
        joint = report["per_joint"]["torso_Joint"]
        self.assertEqual(joint["paired_samples"], 0)
        self.assertEqual(joint["rejected_samples"]["no_prior_command"], 1)
        self.assertEqual(joint["rejected_samples"]["command_age_over_20ms"], 1)
        self.assertIsNone(joint["static_support"])

    def test_nonfinite_missing_motor_and_bad_mode_are_visible(self):
        cmd, feedback = command(0.), state(.001)
        feedback["motors"][16]["tau_est"] = math.nan
        feedback["motors"] = feedback["motors"][:28]
        cmd["motors"][15]["mode"] = 0
        report = self.analyze([cmd, feedback])
        joints = report["per_joint"]
        self.assertEqual(joints["left_shoulder_roll_joint"]["rejected_samples"]["invalid_numeric_fields"], 1)
        self.assertEqual(joints["right_wrist_yaw_joint"]["rejected_samples"]["missing_motor"], 1)
        self.assertEqual(joints["left_shoulder_pitch_joint"]["rejected_samples"]["not_position_control_command"], 1)
        self.assertEqual(joints["torso_Joint"]["paired_samples"], 1)

    def test_motion_speed_and_motor_flags_exclude_static(self):
        rows = hold()
        for row in rows:
            if row["kind"] == "command":
                row["motors"][16]["q"] += .01*row["received"]
            else:
                row["motors"][15]["dq"] = .04
                row["motors"][17]["motorstate"] = 1
        joints = self.analyze(rows)["per_joint"]
        for name in ("left_shoulder_roll_joint", "left_shoulder_pitch_joint", "left_shoulder_yaw_joint"):
            self.assertEqual(joints[name]["paired_samples"], 401)
            self.assertIsNone(joints[name]["static_support"])
        self.assertGreater(joints["left_shoulder_roll_joint"]["command_target_span_rad"], .03)
        self.assertIsNotNone(joints["torso_Joint"]["static_support"])

    def test_target_spike_between_feedback_cannot_hide_in_static_window(self):
        rows = hold()
        rows.append(command(2.005, .2))
        rows.append(command(2.006, .1))
        report = self.analyze(rows)
        joint = report["per_joint"]["torso_Joint"]
        self.assertAlmostEqual(joint["command_target_span_rad"], .1)
        self.assertIsNone(joint["static_support"])

    def test_tail_window_uses_preceding_command_seed(self):
        report = self.analyze([command(0.), state(.001), command(9.99),
                               state(10.), command(10.005), state(10.01)],
                              tail_seconds=.01)
        self.assertAlmostEqual(report["window"]["requested_duration_s"], .01)
        joint = report["per_joint"]["torso_Joint"]
        self.assertEqual(joint["paired_samples"], 2)
        self.assertAlmostEqual(joint["command_age_s"]["max"], .01)

    def test_global_mode_mismatch_and_invalid_timestamp(self):
        feedback = state(.001)
        feedback["mode_machine"] = 0
        report = self.analyze([command(0.), feedback, state(math.nan)])
        self.assertEqual(report["invalid_received_records"], 1)
        self.assertEqual(report["per_joint"]["torso_Joint"]["rejected_samples"]["mode_mismatch"], 1)

    def test_unplaceable_command_prevents_static_claim(self):
        report = self.analyze([*hold(), command(math.nan, .2)])
        self.assertEqual(report["invalid_received_records"], 1)
        joint = report["per_joint"]["torso_Joint"]
        self.assertEqual(joint["paired_samples"], 401)
        self.assertIsNone(joint["static_support"])
        self.assertEqual(joint["static_support_unavailable_reason"], "unplaceable_records_with_invalid_received_time")


if __name__ == "__main__":
    unittest.main()
