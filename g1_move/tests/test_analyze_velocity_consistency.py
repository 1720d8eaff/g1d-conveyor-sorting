"""Synthetic telemetry challenges for the offline consistency diagnostic."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'tools/analyze_velocity_consistency.py'
spec = importlib.util.spec_from_file_location('velocity_consistency', TOOL)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


def frames(duration=4., step=.01, velocity=0., reported=None):
    result=[]
    for i in range(round(duration/step)+1):
        t=i*step
        result.append(dict(kind='state', received=t, tick=round(t*1000), mode_machine=5, mode_pr=0,
            motors=[dict(q=velocity*t, dq=velocity if reported is None else reported,
                         tau_est=0.,motorstate=0) for _ in range(35)]))
    return result


class VelocityConsistencyTests(unittest.TestCase):
    def analyze(self, records, complete=True, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.jsonl'
            all_records=[*records]+([{'kind':'summary','command_messages_sent':0}] if complete else [])
            path.write_text(''.join(json.dumps(r)+'\n' for r in all_records))
            r=analyzer.analyze(path,joints=['left_shoulder_roll_joint'],**kwargs)
            json.dumps(r,allow_nan=False)
            return r

    def test_consistent_velocity_matches_displacement_and_windows_detect_motion(self):
        r=self.analyze(frames(velocity=.02));j=r['per_joint']['left_shoulder_roll_joint']
        self.assertAlmostEqual(j['integration']['integral_dq_rad'],.08)
        self.assertAlmostEqual(j['integration']['valid_interval_q_change_rad'],.08)
        self.assertAlmostEqual(j['rolling_position']['3.0']['span_rad']['max'],.06,places=3)
        self.assertEqual(j['reported_speed_over_reference']['samples'],0)
        self.assertFalse(r['physical_stop_verified'])

    def test_constant_encoder_with_reported_bias_is_visible_not_passed(self):
        r=self.analyze(frames(reported=-.003));j=r['per_joint']['left_shoulder_roll_joint']
        self.assertAlmostEqual(j['integration']['integral_dq_rad'],-.012)
        self.assertEqual(j['integration']['valid_interval_q_change_rad'],0)
        self.assertEqual(j['rolling_position']['3.0']['span_rad']['max'],0)
        self.assertFalse(r['candidate_observer_enabled'])

    def test_duplicate_ticks_and_conflicting_values_are_counted(self):
        records=frames(duration=.04)
        records[2]['tick']=records[1]['tick']
        records[2]['motors'][16]['dq']=.04
        r=self.analyze(records)
        self.assertEqual(r['tick_diagnostics']['repeated_adjacent_tick_count'],1)
        self.assertEqual(r['tick_diagnostics']['same_tick_selected_state_disagrees_count'],1)
        self.assertEqual(r['per_joint']['left_shoulder_roll_joint']['tick_association']['repeated_tick_pairs_with_dq_change'],1)

    def test_large_gap_does_not_integrate_or_make_rolling_window(self):
        records=frames(duration=.04,reported=.1)
        records+=frames(duration=.04,reported=.1)
        for r in records[5:]:r['received']+=10;r['tick']+=10000
        j=self.analyze(records)['per_joint']['left_shoulder_roll_joint']
        self.assertEqual(j['integration']['gap_intervals_skipped'],1)
        self.assertAlmostEqual(j['integration']['integral_dq_rad'],.008)
        self.assertIsNone(j['rolling_position']['1.0']['span_rad'])

    def test_exceedance_duration_distinguishes_one_sample_and_sustained(self):
        records=frames()
        records[100]['motors'][16]['dq']=.04
        for r in records[200:251]:r['motors'][16]['dq']=.05
        j=self.analyze(records)['per_joint']['left_shoulder_roll_joint']
        e=j['reported_speed_over_reference']
        self.assertEqual(e['samples'],52)
        self.assertEqual(e['episode_count'],2)
        self.assertEqual(e['isolated_sample_episodes'],1)
        self.assertAlmostEqual(e['longest_sample_run_s'],.5)

    def test_invalid_values_break_intervals_and_are_not_hidden(self):
        records=frames(duration=.04,reported=.1)
        records[2]['motors'][16]['q']=math.nan
        j=self.analyze(records)['per_joint']['left_shoulder_roll_joint']
        self.assertEqual(j['invalid_joint_sample_count'],1)
        self.assertAlmostEqual(j['integration']['integral_dq_rad'],.002)

    def test_incomplete_capture_and_unknown_joint_rejected(self):
        with self.assertRaisesRegex(ValueError,'complete'):
            self.analyze(frames(),complete=False)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'t.jsonl';path.write_text('{}\n')
            with self.assertRaisesRegex(ValueError,'Unknown'):
                analyzer.analyze(path,joints=['imaginary_joint'])

    def test_receive_reversal_not_sorted_into_false_consistency(self):
        records=frames(duration=.04,reported=.1)
        records[2]['received']=.005
        r=self.analyze(records)
        self.assertEqual(r['receive_time_diagnostics']['nonpositive_adjacent_intervals'],1)
        self.assertEqual(r['per_joint']['left_shoulder_roll_joint']['integration']['nonpositive_intervals_skipped'],1)


if __name__ == '__main__':unittest.main()
