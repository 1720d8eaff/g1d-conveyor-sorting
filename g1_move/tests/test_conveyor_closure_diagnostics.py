"""Pure diagnostic boundaries: no model, renderer, network or hardware."""
import copy
import json
import unittest

from g1_move.conveyor_closure_diagnostics import make_closure_gate_sample, closure_gate_view


def sample(**changes):
    values = dict(time_s=13.2, position_error_m=.0088, orientation_error_deg=.43,
                  control_relative_speed_m_s=.0313,
                  gate=dict(position_threshold_m=.01, orientation_threshold_deg=10.,
                            relative_speed_threshold_m_s=.02, continuous_gate_time_s=0.,
                            alignment_hold_s=.25, gate_passed=False),
                  start_ready=False, requested_close=False, rearming=False,
                  relative_speed_source='visual_track_minus_tcp_velocity',
                  observation_capture_time_s=13., control_source='visual')
    values.update(changes)
    return make_closure_gate_sample(**values)


def view(value, **changes):
    values = dict(now_s=13.2, status='running', stage='tracking', approved=True, captured=False)
    values.update(changes)
    return closure_gate_view(value, **values)


class ClosureDiagnosticsTests(unittest.TestCase):
    def test_reported_failure_explains_control_speed_not_contact_speed(self):
        result = sample()
        self.assertEqual(result['unmet_reasons'], ['control_relative_speed', 'alignment_duration'])
        self.assertEqual(result['control_relative_speed_m_s'], .0313)
        self.assertEqual(result['observation_capture_time_s'], 13.)
        self.assertFalse(result['execution_allowed'])

    def test_threshold_equality_and_250ms_match_existing_gate_tolerance(self):
        result = sample(position_error_m=.01, orientation_error_deg=10., control_relative_speed_m_s=.02,
            gate=dict(position_threshold_m=.01, orientation_threshold_deg=10.,
                      relative_speed_threshold_m_s=.02, continuous_gate_time_s=.25-1e-12,
                      alignment_hold_s=.25, gate_passed=True), start_ready=True, requested_close=True)
        self.assertEqual(result['unmet_reasons'], [])
        self.assertTrue(result['start_ready'])
        self.assertTrue(result['requested_close'])
        self.assertFalse(result['execution_allowed'])

    def test_each_failed_input_is_identified_and_nonfinite_is_json_safe(self):
        result = sample(position_error_m=.01001, orientation_error_deg=10.01,
                        control_relative_speed_m_s=float('nan'), rearming=True)
        self.assertEqual(result['unmet_reasons'], ['position_error', 'orientation_error',
            'invalid_control_relative_speed', 'alignment_duration', 'reopening_before_retry'])
        self.assertIsNone(result['control_relative_speed_m_s'])
        self.assertFalse(result['gate_evaluated'])
        json.dumps(result, allow_nan=False)

    def test_before_first_check_is_null(self):
        self.assertIsNone(view(None))

    def test_blocked_and_sensor_loss_preserve_historical_last_sample(self):
        original = sample()
        frozen = copy.deepcopy(original)
        self.assertTrue(view(original)['current_sample'])
        for changes, reason in ((dict(status='blocked'), 'blocked'),
                                (dict(now_s=13.21, stage='vision_lost'), 'vision_lost'),
                                (dict(now_s=13.21), 'no_check_this_step'),
                                (dict(captured=True), 'captured'),
                                (dict(approved=False), 'approval_required'),
                                (dict(closed=True), 'closed')):
            result = view(original, **changes)
            self.assertTrue(result['historical'])
            self.assertFalse(result['current_sample'])
            self.assertEqual(result['history_reason'], reason)
            self.assertEqual(result['control_relative_speed_m_s'], .0313)
        self.assertEqual(original, frozen)
        result['unmet_reasons'].clear()
        self.assertEqual(original, frozen)


if __name__ == '__main__':
    unittest.main()
