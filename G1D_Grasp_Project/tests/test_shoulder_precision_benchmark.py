"""Closed-loop checks on explicitly synthetic plants, never robot validation."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.check_shoulder_precision import run_benchmark


class PrecisionBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_benchmark()

    def test_scenarios_are_explicitly_synthetic_and_share_nominal_target(self):
        report = self.report
        self.assertTrue(report['synthetic_only'])
        self.assertFalse(report['live_execution_allowed'])
        self.assertEqual(report['nominal_target_deg'], 60.)
        self.assertGreaterEqual(len(report['conditions']), 2)
        for condition in report['conditions']:
            self.assertTrue(condition['synthetic_plant'])
            self.assertEqual(set(condition['controllers']),
                             {'pure_pd', 'feedforward', 'feedforward_integral'})
            for scenario in condition['controllers'].values():
                self.assertEqual(scenario['nominal_target_deg'], 60.)
                self.assertAlmostEqual(scenario['final_q_cmd_deg'], 60., places=8)
                self.assertFalse(scenario['real_robot_precision_verified'])
                self.assertIsNone(scenario['fault'])
                for sample in scenario['samples']:
                    self.assertEqual(sample['nominal_target_deg'], 60.)

    def test_controller_outputs_respect_declared_synthetic_limits(self):
        limits = self.report['synthetic_limits']
        for condition in self.report['conditions']:
            for scenario in condition['controllers'].values():
                with self.subTest(condition=condition['name'], controller=scenario['name']):
                    self.assertLessEqual(scenario['max_abs_ideal_torque_nm'],
                                         limits['torque_cap_nm'] + 1e-8)
                    self.assertLessEqual(scenario['max_abs_feedforward_nm'],
                                         limits['ff_cap_nm'] + 1e-8)
                    self.assertLessEqual(scenario['max_abs_integral_nm'],
                                         limits['integral_cap_nm'] + 1e-8)
                    self.assertLessEqual(scenario['max_feedforward_rate_nm_s'],
                                         limits['ff_rate_nm_s'] + 1e-8)
                    self.assertLessEqual(scenario['max_motion_reference_rate_rad_s'],
                                         limits['reference_rate_rad_s'] + 1e-8)
                    self.assertLessEqual(scenario['max_abs_speed_rad_s'],
                                         limits['hard_speed_rad_s'] + 1e-8)

    def test_feedforward_and_integral_improve_static_load_residual(self):
        for condition in self.report['conditions']:
            rows = condition['controllers']
            pd = rows['pure_pd']['last_5s_mean_abs_error_deg']
            ff = rows['feedforward']['last_5s_mean_abs_error_deg']
            integral = rows['feedforward_integral']['last_5s_mean_abs_error_deg']
            self.assertLess(ff, pd)
            self.assertLess(integral, .2 * ff)
            self.assertEqual(rows['feedforward']['gains']['ki'], 0.)
            self.assertGreater(rows['feedforward_integral']['gains']['ki'], 0.)

    def test_output_is_finite_json(self):
        json.dumps(self.report, allow_nan=False)

    def test_pd_residual_matches_independent_static_torque_balance(self):
        for condition in self.report['conditions']:
            row = condition['controllers']['pure_pd']
            measured = math.radians(row['final_measured_q_deg'])
            gravity = 10. * math.sin(measured)
            support = 40. * (math.radians(60.) - measured)
            self.assertAlmostEqual(gravity, support, places=8)

    def test_halving_integration_interval_preserves_the_comparison(self):
        refined = run_benchmark(dt_s=.001)
        for first, second in zip(self.report['conditions'], refined['conditions']):
            for name, row in first['controllers'].items():
                comparison = second['controllers'][name]
                self.assertIsNone(comparison['fault'])
                self.assertAlmostEqual(row['last_5s_mean_abs_error_deg'],
                                       comparison['last_5s_mean_abs_error_deg'], delta=.002)

    def test_invalid_simulation_intervals_are_rejected(self):
        for kwargs in ({'dt_s': 0}, {'dt_s': .1}, {'dt_s': True},
                       {'motion_duration_s': 2}, {'motion_duration_s': float('nan')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_benchmark(**kwargs)

    def test_cli_refuses_to_replace_existing_report(self):
        script = Path(__file__).resolve().parents[1] / 'tools/check_shoulder_precision.py'
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'existing.json'
            output.write_text('keep this result\n')
            result = subprocess.run([sys.executable, str(script), '--output', str(output)],
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_text(), 'keep this result\n')


if __name__ == '__main__':
    unittest.main()
