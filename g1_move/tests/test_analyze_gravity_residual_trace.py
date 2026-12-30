"""Exercise archived-record pairing and full-pose residuals without transport."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('residual_analyzer', ROOT/'tools/analyze_gravity_residual_trace.py')
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


def command(t, target=.1):
    return dict(kind='command', received=t, mode_machine=5, mode_pr=0,
                motors=[dict(q=target, dq=0., kp=40., kd=1., tau=.2, mode=1) for _ in range(35)])


def state(t):
    return dict(kind='state', received=t, mode_machine=5, mode_pr=0,
                motors=[dict(q=.09, dq=.001, tau_est=.6, motorstate=0) for _ in range(35)])


def hold():
    events=[]
    for i in range(401):
        events.extend((command(i*.01), state(i*.01+.001)))
    return events


class ResidualTraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from g1_move.dynamics import GravityCandidate
        from g1_move.model import load_model
        cls.gravity = GravityCandidate(load_model(ROOT, group='upper_body'))

    def analyze(self, events):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.jsonl'
            path.write_text(''.join(json.dumps(row)+'\n' for row in [dict(kind='metadata', all_joints=True), *events, dict(kind='summary')]))
            report, samples=analyzer.analyze(path, self.gravity)
            json.dumps(report, allow_nan=False)
            return report, samples

    def test_never_pairs_future_or_stale_commands(self):
        report, samples=self.analyze([state(0), command(.001), state(.022), command(.03), state(.031)])
        self.assertEqual(len(samples), 1)
        self.assertAlmostEqual(samples[0]['command_age_s'], .001)
        self.assertEqual(report['rejected_frames'], {'no_prior_command':1, 'command_age_over_20ms':1})

    def test_one_missing_other_axis_invalidates_the_whole_pose(self):
        missing, invalid = state(.001), state(.011)
        missing['motors'][28] = None
        invalid['motors'][12]['q'] = math.nan
        report, samples=self.analyze([command(0), missing, command(.01), invalid])
        self.assertEqual(samples, [])
        self.assertEqual(report['rejected_frames'], {'missing_motor':1, 'invalid_numeric_fields':1})
        self.assertEqual(report['gravity_evaluation_frames'], 0)

    def test_measured_full_pose_and_signed_pd_ff_residual(self):
        cmd, feedback=command(0),state(.001)
        cmd['motors'][16].update(q=.02, dq=.03, kp=40., kd=2., tau=-.2)
        feedback['motors'][16].update(q=.12, dq=-.01, tau_est=99.)
        report, samples=self.analyze([cmd, feedback])
        sample=samples[0]
        self.assertEqual(len(sample['q_rad']),16)
        self.assertAlmostEqual(sample['error_rad'][3],-.10)
        self.assertAlmostEqual(sample['pd_nm'][3],-3.92)
        self.assertAlmostEqual(sample['support_nm'][3],-4.12)
        self.assertAlmostEqual(sample['residual_nm'][3]+sample['gravity_nm'][3],-4.12)
        self.assertEqual(sample['tau_est_uncalibrated_nm'][3],99.)
        measured=dict(zip(analyzer.NAMES,sample['q_rad']))
        self.assertEqual(sample['gravity_nm'],self.gravity.gravity_only(measured))
        self.assertFalse(report['evidence_limits']['torque_estimate_calibrated'])

    def test_intervening_command_spike_breaks_strict_static_window(self):
        report, samples=self.analyze(hold())
        self.assertEqual(report['full_pose_static_frames'],401)
        self.assertEqual(report['per_joint']['left_shoulder_roll_joint']['static_frames'],401)
        events=hold()
        spike=command(2.005)
        spike['motors'][16]['q']=.2
        events.append(spike)
        report, samples=self.analyze(events)
        self.assertEqual(report['per_joint']['left_shoulder_roll_joint']['static_frames'],0)
        self.assertEqual(report['full_pose_static_frames'],0)
        self.assertFalse(any(row['static_joint'][3] for row in samples))

    def test_staggered_window_intersections_must_each_last_three_seconds(self):
        events=[]
        for i in range(603):
            cmd=command(i*.01)
            cmd['motors'][16]['q']=.1 if i<=300 else .11
            cmd['motors'][17]['q']=.11 if 150<=i<=450 else .1
            events.extend((cmd,state(i*.01+.001)))
        report,samples=self.analyze(events)
        self.assertGreater(report['per_joint']['left_shoulder_roll_joint']['static_frames'],600)
        self.assertEqual(report['per_joint']['left_shoulder_yaw_joint']['static_frames'],301)
        self.assertEqual(report['full_pose_static_frames'],0)

    def test_invalid_timestamp_disables_static_evidence(self):
        events=hold()+[command(float('nan'))]
        report, samples=self.analyze(events)
        self.assertEqual(report['invalid_received_records'],1)
        self.assertEqual(report['full_pose_static_frames'],0)
        self.assertEqual(report['per_joint']['left_shoulder_roll_joint']['static_frames'],0)

    def test_nonzero_flag_preserved_but_not_static(self):
        events=hold()
        for row in events:
            if row['kind']=='state': row['motors'][16]['motorstate']=1
        report,samples=self.analyze(events)
        self.assertEqual(report['accepted_frames'],401)
        self.assertEqual(report['per_joint']['left_shoulder_roll_joint']['static_frames'],0)
        self.assertEqual(samples[0]['motorstate'][3],1)


if __name__=='__main__': unittest.main()
