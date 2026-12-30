"""Fake contact tick tests; imports MuJoCo helpers but never loads a model."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from g1_move.conveyor_contact_sequence import ContactConveyorSequence, ClosureGuard
from g1_move.conveyor_sequence import ConveyorSequence, CaptureGate
from g1_move.conveyor_visual_sequence import VisualConveyorSequence


def fake_sequence():
    sim = VisualConveyorSequence.__new__(VisualConveyorSequence)
    sim.time_s = 13.2
    sim.status, sim.stage = 'running', 'tracking'
    sim.approval = dict(approved=True)
    sim._closed = sim._captured = sim._closing = False
    sim._closure_gate_sample = None
    sim._closure_guard, sim.gate = ClosureGuard(), CaptureGate()
    sim._measurement = dict(position_m=[0., 0., .8], velocity_m_s=[0., .031, 0.],
                            capture_time_s=13., age_s=0., track_confirmed=True)
    sim._perception_source = 'visual'
    sim.config = dict(lane_offset_m=0.)
    sim._height = .08
    sim.core = SimpleNamespace(site=0, belt_center=np.zeros(3), normal=np.array([1., 0., 0.]),
        long_axis=np.array([0., 1., 0.]), geometry={'belt_dimensions_m': [.2, 1., .07], 'cube_side_m': .05},
        cube=np.array([0., 0., .8]), target_rotation=np.eye(3),
        _errors=lambda: (np.array([.008, 0., 0.]), np.zeros(3)))
    sim.data = SimpleNamespace(site_xpos=np.array([[0., 0., .88]]))
    feedback = dict(feedback_fresh={key: True for key in ('angle_act', 'force_act', 'status', 'error')},
                    feedback=dict(error=[0]*6, status=[1]*6))
    physical = dict(cube_position_m=[0., 0., .8], relative_speed_m_s=.001,
                    opposed_finger_contact=False, contact_hold_ready=False, angles_actual=[1000]*6)
    sim.hand_bridge = SimpleNamespace(device=SimpleNamespace(snapshot=lambda **kw: feedback),
        step=lambda *a, **kw: physical, physics=SimpleNamespace(config={'default_open_angles': [1000]*6}),
        command=Mock(), commands=[{}])
    sim._active_ticks = sim._metric_ticks = sim._good_ticks = sim._saturated_ticks = 0
    sim._error_sum_sq = sim._orientation_sum_sq = sim._error_max = sim._good_distance_m = 0.
    sim._control_phase = 'open'
    sim.saturation, sim.collision, sim.baseline = [], {}, {}
    sim._tracking_motion = lambda velocity: True
    sim._palm_pose = lambda: {}
    sim._belt_velocity = lambda: np.array([0., .15, 0.])
    sim._apply_physics = lambda state: None
    sim._check_collisions = lambda: {}
    sim._update_hand_geometry = lambda: None
    sim._emit = Mock()
    return sim


class ClosureIntegrationTests(unittest.TestCase):
    def test_actual_gate_speed_recorded_and_existing_250ms_behavior_unchanged(self):
        sim = fake_sequence()
        with patch('g1_move.conveyor_contact_sequence.evaluate_collision_policy', return_value={'motion_blocked': False}):
            for _ in range(30):
                sim._contact_active()
        value = sim._closure_gate_sample
        self.assertEqual(value['control_relative_speed_m_s'], .031)
        self.assertEqual(sim._relative_speed, .001)
        self.assertEqual(value['relative_speed_source'], 'visual_track_minus_tcp_velocity')
        self.assertEqual(value['sample_time_s'], 13.2)
        self.assertFalse(value['start_ready'])
        sim.hand_bridge.command.assert_not_called()
        sim._measurement['velocity_m_s'] = [0., .02, 0.]
        with patch('g1_move.conveyor_contact_sequence.evaluate_collision_policy', return_value={'motion_blocked': False}):
            for _ in range(24):
                sim._contact_active()
            sim.hand_bridge.command.assert_not_called()
            sim._contact_active()
        sim.hand_bridge.command.assert_called_once_with(True)
        self.assertTrue(sim._closure_gate_sample['start_ready'])
        self.assertTrue(sim._closure_gate_sample['requested_close'])

    def test_snapshot_preserves_last_check_after_block_and_sensor_loss(self):
        sim = fake_sequence()
        with patch('g1_move.conveyor_contact_sequence.evaluate_collision_policy', return_value={'motion_blocked': False}):
            sim._contact_active()
        sim.hand_bridge = None
        with patch.object(ConveyorSequence, 'snapshot', return_value={'capture': {}}):
            sim.status = 'blocked'
            stopped = ContactConveyorSequence.snapshot(sim)['capture']['closure_gate']
            self.assertTrue(stopped['historical'])
            self.assertEqual(stopped['control_relative_speed_m_s'], .031)
            sim.status, sim.stage, sim.time_s = 'running', 'vision_lost', 13.21
            lost = ContactConveyorSequence.snapshot(sim)['capture']['closure_gate']
            self.assertEqual(lost['history_reason'], 'vision_lost')
            self.assertAlmostEqual(lost['age_s'], .01)

    def test_public_reset_clears_sample_before_base_publishes_snapshot(self):
        sim = fake_sequence()
        sim._closure_gate_sample = {'old': True}
        sim.hand_bridge = None
        def base_reset(instance, config):
            self.assertIsNone(instance._closure_gate_sample)
            return {'capture': {'closure_gate': None}}
        with patch.object(ConveyorSequence, 'reset', base_reset):
            result = ContactConveyorSequence.reset(sim)
        self.assertIsNone(sim._closure_gate_sample)
        self.assertIsNone(result['capture']['closure_gate'])

    def test_contact_loss_log_distinguishes_sliding_from_lost_contact(self):
        sim = fake_sequence()
        sim._captured = True
        sim._contact_loss_s = .14
        sim._stop_elapsed = sim._lift_elapsed = 0.
        sim._capture_tcp = sim.data.site_xpos[0].copy()
        sim._capture_velocity = sim._capture_object_in_palm = np.zeros(3)
        sim._object_in_actual_palm = lambda state: np.array([.006, 0., 0.])
        sim._lift_height_correction = lambda: 0.
        physical = dict(cube_position_m=[0., 0., .8], relative_speed_m_s=.031,
                        opposed_finger_contact=True, contact_hold_ready=True,
                        angles_actual=[1000]*6)
        sim.hand_bridge.state = physical
        sim.hand_bridge.step = lambda *args, **kwargs: physical
        with patch('g1_move.conveyor_contact_sequence.evaluate_collision_policy',
                   return_value={'motion_blocked': False}):
            sim._contact_active()
        self.assertEqual(sim.terminal_reason, 'contact_lost')
        _, code, message, details = sim._emit.call_args.args
        self.assertEqual(code, 'contact_lost')
        self.assertIn('31.0 mm/s > 20 mm/s', message)
        self.assertNotIn('失去对向手指接触', message)
        self.assertNotIn('累计滑移', message)
        self.assertTrue(details['opposed_finger_contact'])
        self.assertAlmostEqual(details['capture_relative_slip_m'], .006)
        self.assertAlmostEqual(details['continuous_unstable_s'], .15)


if __name__ == '__main__':
    unittest.main()
