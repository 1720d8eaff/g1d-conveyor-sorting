"""Vision-gated simulation chronology, using injected observations without rendering.

The environment's object is deliberately independent of the sensor result. These
checks validate command admission and timing, not camera detection accuracy or
real-hardware grasping. Existing contact/collision tests cover their own models.
"""
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class FakeVision:
    """A clocked sensor that can see nothing even when a real simulated cube exists."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.reset_count = 0
        self.closed = False
        self.reset()

    def reset(self):
        self.reset_count += 1
        self.position = None
        self.velocity = np.zeros(3)
        self.valid = True
        self.confirm_after = 3
        self.frame_count = 0
        self.current = None

    def see(self, position, *, velocity=(0., 0., 0.), valid=True, confirm_after=3):
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.valid = valid
        self.confirm_after = confirm_after
        self.frame_count = 0
        self.current = None

    def lose(self):
        self.position = None
        self.current = None

    def update(self, now_s):
        if self.position is None:
            self.current = None
            return
        self.frame_count += 1
        self.current = dict(
            position_m=self.position.tolist(), velocity_m_s=self.velocity.tolist(),
            capture_time_s=float(now_s), available_time_s=float(now_s), age_s=0.,
            valid=self.valid, track_confirmed=self.frame_count >= self.confirm_after,
            consecutive_detections=self.frame_count, track_id='fake_visual_001',
            frame_id=self.frame_count, source='injected_rgbd_observation',
        )

    def observation(self, now_s):
        if self.current is None:
            return None
        result = copy.deepcopy(self.current)
        result['age_s'] = max(0., float(now_s)-result['capture_time_s'])
        return result

    def snapshot(self, now_s):
        observation = self.observation(now_s)
        return dict(backend='injected_no_render', frame_count=self.frame_count,
                    observation=observation, valid=bool(observation and observation['valid']),
                    track_confirmed=bool(observation and observation['track_confirmed']))

    def frame(self):
        return np.zeros((48, 64, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


class FakeVisionFactory:
    def __init__(self):
        self.instances = []

    def __call__(self, model, data):
        sensor = FakeVision(model, data)
        self.instances.append(sensor)
        return sensor

    @property
    def sensor(self):
        return self.instances[-1]


class VisualConveyorSequenceTests(unittest.TestCase):
    def make_sim(self, **config):
        from g1_move.conveyor_visual_sequence import VisualConveyorSequence
        factory = FakeVisionFactory()
        sim = VisualConveyorSequence(ROOT, {'automatic_spawn': False, 'motion_speed_scale': 5, **config},
                                     vision_factory=factory)
        self.addCleanup(sim.close)
        return sim, factory

    def test_cube_color_changes_only_rendered_environment_and_reset_clears_lock(self):
        sim, _ = self.make_sim(cube_color='green')
        self.assertEqual(sim.config['cube_color'], 'green')
        np.testing.assert_allclose(sim.model.geom('conveyor_conveyor_cube').rgba[:3], [.10, .85, .10])
        self.assertEqual(sim.snapshot()['object_color'], 'unknown')
        sim._locked_object_color = 'green'
        self.assertIsNone(sim._select_control_observation({'track_confirmed': True, 'object_color': 'yellow'}))
        self.assertEqual(sim._gate_reason, 'object_color_mismatch')
        sim.reset({'cube_color': 'yellow'})
        self.assertEqual(sim._locked_object_color, 'unknown')
        np.testing.assert_allclose(sim.model.geom('conveyor_conveyor_cube').rgba[:3], [.95, .80, .08])

    def assert_running_safely(self, state):
        self.assertNotEqual(state['status'], 'blocked', state.get('block_reason'))
        self.assertNotEqual(state['status'], 'finished', state.get('terminal_reason'))
        self.assertFalse(state['hardware_enabled'])
        self.assertFalse(state['physical_grasp_verified'])

    def reach_watch(self, sim, *, complete_preparation=False):
        if not complete_preparation:
            # Isolate the new observation stages from the already-tested 245-point
            # preparation. One test below also executes every preparation tick.
            sim.data.qpos[sim.core.arm_qpos] = sim._q_path[-1]
            sim.core._forward()
            sim.ticks = sim.preparation_ticks
            sim.time_s = sim.ticks*.01
            sim._await_tracking_approval()
        stages = set()
        for _ in range(sim.preparation_ticks+1500):
            state = sim.step()
            stages.add(state['stage'])
            self.assert_running_safely(state)
            if state['stage'] == 'watching':
                return state, stages
        self.fail(f"Did not reach watching: {sim.snapshot()['stage']}")

    def confirmed_approval(self, sim, factory):
        position = sim.data.site_xpos[sim.core.site].copy()-[0., 0., sim._height]
        factory.sensor.see(position)
        for _ in range(3):
            state = sim.step()
        self.assertEqual(state['stage'], 'awaiting_approval')
        self.assertTrue(state['approval']['pending'])
        return position, state

    @staticmethod
    def controlled_joints(sim):
        return sim.data.qpos[np.r_[sim.core.arm_qpos, sim.core.waist_qpos]].copy()

    def test_full_preparation_and_look_do_not_spawn_or_authorize_without_a_detection(self):
        sim, _ = self.make_sim(automatic_spawn=True, arrival_delay_s=120., motion_speed_scale=1)
        initial = sim.snapshot()
        self.assertEqual(initial['stage'], 'natural')
        state, stages = self.reach_watch(sim, complete_preparation=True)
        self.assertIn('preparing', stages)
        self.assertIn('orienting', stages)
        self.assertTrue(state['preparation']['target_reached'])
        self.assertFalse(state['cube_visible'])
        self.assertFalse(state['approval']['approved'])
        self.assertFalse(state['approval']['pending'])
        with self.assertRaises(ValueError):
            sim.approve_tracking()
        self.assertEqual(sim.snapshot()['stage'], 'watching')

    def test_early_automatic_arrival_moves_during_preparation_before_approval(self):
        sim, _ = self.make_sim(automatic_spawn=True, arrival_delay_s=.05)
        for _ in range(4):
            state = sim.step()
            self.assertFalse(state['cube_visible'])
        for _ in range(2):
            state = sim.step()
        self.assertEqual(state['stage'], 'preparing')
        self.assertTrue(state['cube_visible'])
        self.assertFalse(state['approval']['approved'])
        first = np.array(state['cube_position_m'])
        for _ in range(20):
            state = sim.step()
            self.assert_running_safely(state)
        movement = np.array(state['cube_position_m'])-first
        belt_axis = np.array(state['geometry']['belt_long_axis_world'])
        self.assertGreater(float(movement@belt_axis)*state['config']['direction'], .001)
        self.assertEqual(state['tracking_time_s'], 0.)

    def test_real_cube_without_visual_observation_never_starts_following(self):
        sim, _ = self.make_sim()
        state, _ = self.reach_watch(sim)
        sim.spawn_object()
        before = sim.snapshot()
        joints, target = self.controlled_joints(sim), sim.core.target.copy()
        for _ in range(25):
            state = sim.step()
            self.assert_running_safely(state)
            self.assertEqual(state['stage'], 'watching')
            self.assertFalse(state['approval']['approved'])
            np.testing.assert_allclose(self.controlled_joints(sim), joints, atol=1e-12)
            np.testing.assert_allclose(sim.core.target, target, atol=1e-12)
        self.assertTrue(state['cube_visible'])
        self.assertGreater(np.linalg.norm(np.array(state['cube_position_m'])-before['cube_position_m']), .001)
        self.assertEqual(state['tracking_time_s'], 0.)
        with self.assertRaises(ValueError):
            sim.approve_tracking()

    def test_unconfirmed_then_confirmed_detection_requires_explicit_approval(self):
        sim, factory = self.make_sim()
        self.reach_watch(sim)
        sim.spawn_object()
        target = sim.core.target.copy()
        joints = self.controlled_joints(sim)
        position = sim.data.site_xpos[sim.core.site].copy()-[0., 0., sim._height]
        factory.sensor.see(position)
        for _ in range(2):
            state = sim.step()
            self.assertEqual(state['stage'], 'watching')
            np.testing.assert_allclose(self.controlled_joints(sim), joints, atol=1e-12)
            with self.assertRaises(ValueError):
                sim.approve_tracking()
        state = sim.step()
        self.assertEqual(state['stage'], 'awaiting_approval')
        self.assertFalse(state['approval']['approved'])
        self.assertTrue(state['approval']['pending'])
        approval_time = state['time_s']
        for _ in range(5):
            state = sim.step()
            self.assertEqual(state['stage'], 'awaiting_approval')
            self.assertEqual(state['time_s'], approval_time)
            np.testing.assert_allclose(self.controlled_joints(sim), joints, atol=1e-12)
            np.testing.assert_allclose(sim.core.target, target, atol=1e-12)
        state = sim.approve_tracking()
        self.assertTrue(state['approval']['approved'])
        self.assertEqual(state['stage'], 'tracking')
        state = sim.step()
        self.assert_running_safely(state)
        np.testing.assert_allclose(sim.core.target, position+[0., 0., sim._height], atol=1e-9)
        self.assertGreater(np.linalg.norm(sim.core.target-(sim.core.cube+[0., 0., sim._height])), .05,
                           'The injected measurement must differ from hidden simulator truth')

    def test_invalid_confirmed_sensor_result_does_not_open_approval_gate(self):
        sim, factory = self.make_sim()
        self.reach_watch(sim)
        factory.sensor.see(sim.core.cube.copy(), valid=False, confirm_after=1)
        for _ in range(5):
            state = sim.step()
            self.assertEqual(state['stage'], 'watching')
            self.assertFalse(state['approval']['pending'])
        with self.assertRaises(ValueError):
            sim.approve_tracking()

    def test_observation_loss_stops_following_while_environment_keeps_moving(self):
        sim, factory = self.make_sim()
        self.reach_watch(sim)
        sim.spawn_object()
        self.confirmed_approval(sim, factory)
        sim.approve_tracking()
        state = sim.step()
        self.assert_running_safely(state)
        # Reproduce a partially latched closure before the image disappears.
        sim._closing = True
        sim._closure_guard.closing = True
        sim._closure_guard.rearming = False
        sim._closure_guard.elapsed_s = .3
        sim._closure_guard.lost_s = .08
        factory.sensor.lose()
        state = sim.step()
        self.assertEqual(state['stage'], 'vision_lost')
        self.assertFalse(sim._closing)
        self.assertFalse(sim._closure_guard.closing)
        self.assertTrue(sim._closure_guard.rearming)
        self.assertEqual(sim._closure_guard.elapsed_s, 0.)
        self.assertEqual(sim._closure_guard.lost_s, 0.)
        joints, target = self.controlled_joints(sim), sim.core.target.copy()
        cube = np.array(state['cube_position_m'])
        for _ in range(20):
            state = sim.step()
            self.assert_running_safely(state)
            self.assertEqual(state['stage'], 'vision_lost')
            np.testing.assert_allclose(self.controlled_joints(sim), joints, atol=1e-12)
            np.testing.assert_allclose(sim.core.target, target, atol=1e-12)
        self.assertGreater(np.linalg.norm(np.array(state['cube_position_m'])-cube), .001)
        self.assertFalse(state['capture']['captured'])

    def test_camera_failure_revokes_approval_and_blocks_without_more_motion(self):
        sim, factory = self.make_sim()
        self.reach_watch(sim)
        sim.spawn_object()
        self.confirmed_approval(sim, factory)
        sim.approve_tracking()
        joints, target, clock = self.controlled_joints(sim), sim.core.target.copy(), sim.time_s
        with patch.object(factory.sensor, 'update', side_effect=RuntimeError('synthetic camera fault')):
            state = sim.step()
        self.assertEqual(state['status'], 'blocked')
        self.assertEqual(state['terminal_reason'], 'camera_fault')
        self.assertIn('synthetic camera fault', state['block_reason'])
        self.assertFalse(state['approval']['approved'])
        self.assertFalse(state['approval']['pending'])
        self.assertFalse(state['perception_gate']['motion_allowed'])
        self.assertEqual(state['perception_gate']['reason'], 'camera_fault')
        self.assertFalse(state['vision']['detected'])
        self.assertIsNone(state['target_position_m'])
        self.assertEqual(state['time_s'], clock)
        np.testing.assert_allclose(self.controlled_joints(sim), joints, atol=1e-12)
        np.testing.assert_allclose(sim.core.target, target, atol=1e-12)
        self.assertEqual(sim.step()['time_s'], clock)
        with self.assertRaises(ValueError):
            sim.approve_tracking()

    def test_terminal_contact_fault_remains_visible_and_cannot_authorize_motion(self):
        from g1_move.conveyor_contact_sequence import ContactConveyorSequence
        sim, _ = self.make_sim()
        sim._captured = True  # Isolate display/admission; not a simulated grasp claim.
        sim.approval['approved'] = True
        sim._perception_source = 'contact_feedback'
        sim._gate_reason = 'contact_feedback_grasp'
        for status, reason in (('finished', 'contact_lost'), ('blocked', 'hand_feedback_fault')):
            sim.status, sim.terminal_reason = status, reason
            base = dict(limitations=[], preparation={}, stage_label='接触保持')
            with patch.object(ContactConveyorSequence, 'snapshot', return_value=base):
                state = sim.snapshot()
            self.assertFalse(state['perception_gate']['motion_allowed'])
            self.assertEqual(state['perception_gate']['source'], 'none')
            self.assertEqual(state['perception_gate']['reason'], reason)

    def test_recovery_without_an_anchor_still_has_a_finite_deadline(self):
        from g1_move.conveyor_visual_sequence import VisualConveyorSequence
        sim = VisualConveyorSequence.__new__(VisualConveyorSequence)
        sim._visual_recovery = dict(started_s=1., anchor=None)
        sim.time_s = 21.01
        sim.config = dict(occlusion_prediction_max_s=20.)
        sim.approval = dict(approved=True)
        self.assertIsNone(sim._recover_visual_observation(None))
        self.assertEqual(sim.status, 'finished')
        self.assertEqual(sim.terminal_reason, 'visual_recovery_timeout')
        self.assertFalse(sim.approval['approved'])

    def test_scan_does_not_restart_waist_motion_and_captured_stage_uses_contact_control(self):
        from g1_move.conveyor_contact_sequence import ClosureGuard
        from g1_move.conveyor_visual_sequence import VisualConveyorSequence
        for captured in (False, True):
            with self.subTest(captured=captured):
                # Isolate the sequencing rule: the physical capture outcome and
                # its snapshot are deliberately mocked, not fabricated as a grasp.
                sim = VisualConveyorSequence.__new__(VisualConveyorSequence)
                sim._closed = False
                sim.status, sim.stage = 'running', 'tracking'
                sim.time_s, sim.ticks = 2., 200
                sim.max_episode_steps = 10000
                sim.config = {'automatic_spawn': False, 'observation_side': 'scan'}
                sim._spawned = True
                sim.approval = dict(required=True, pending=False, approved=True)
                sim._captured, sim._closing = captured, False
                sim._closure_guard = ClosureGuard()
                sim._observation_ready = True
                sim._look_targets, sim._look_index = [(.6, .6), (-.4, -.4)], 0
                sim._scan_dwell = .99
                sim._terminal_event_emitted = False
                sim._measurement = None
                sim.core = SimpleNamespace(_forward=Mock())
                sim.vision = SimpleNamespace(update=Mock())
                sim.hand_bridge = SimpleNamespace(command=Mock())
                sim.gate = SimpleNamespace(reset=Mock())
                sim._read_observation = Mock(return_value=None)
                sim._sync_visuals, sim._idle_physics = Mock(), Mock()
                sim._orient, sim._select_look_target, sim._active, sim._emit = Mock(), Mock(), Mock(), Mock()
                sim.trace = []
                sim.snapshot = lambda: dict(time_s=sim.time_s, tracking_time_s=0., stage=sim.stage,
                                           position_error_m=None, orientation_error_deg=None,
                                           waist_angle_rad=.6, status=sim.status)
                for _ in range(125):
                    state = sim.step()
                    self.assertEqual(state['stage'], 'tracking' if captured else 'vision_lost')
                    self.assertTrue(sim.approval['approved'])
                self.assertAlmostEqual(sim.time_s, 3.25)
                sim._orient.assert_not_called()
                sim._select_look_target.assert_not_called()
                if captured:
                    self.assertEqual(sim._active.call_count, 125)
                    self.assertEqual(sim._perception_source, 'contact_feedback')
                else:
                    sim._active.assert_not_called()
                self.assertEqual(sim._look_index, 0)

    def test_same_target_recovers_inside_second_step_without_another_approval(self):
        sim, factory = self.make_sim()
        self.reach_watch(sim)
        position, _ = self.confirmed_approval(sim, factory)
        sim.approve_tracking()
        sim.step()
        tracking_ticks = sim._active_ticks
        factory.sensor.lose()
        state = sim.step()
        self.assertEqual(state['stage'], 'vision_lost')
        self.assertTrue(state['approval']['approved'])
        self.assertFalse(state['approval']['pending'])
        self.assertFalse(state['perception_gate']['motion_allowed'])
        factory.sensor.see(position)
        for _ in range(3):
            state = sim.step()
            self.assertNotEqual(state['status'], 'awaiting_approval')
        self.assertTrue(state['perception_gate']['motion_allowed'])
        self.assertTrue(state['approval']['approved'])
        self.assertGreater(sim._active_ticks, tracking_ticks)
        self.assertEqual(sum(e['code']=='visual_tracking_approved' for e in sim.events), 1)

    def test_different_target_does_not_resume_and_recovery_timeout_finishes(self):
        sim, factory = self.make_sim(occlusion_prediction_max_s=.1)
        self.reach_watch(sim)
        position, _ = self.confirmed_approval(sim, factory)
        sim.approve_tracking()
        sim.step()
        factory.sensor.lose()
        sim.step()
        factory.sensor.see(position+[.3, 0., 0.])
        for _ in range(15):
            state = sim.step()
            self.assertFalse(state['perception_gate']['motion_allowed'])
            self.assertFalse(state['approval']['pending'])
        self.assertEqual(state['status'], 'finished')
        self.assertEqual(state['terminal_reason'], 'visual_recovery_timeout')
        self.assertFalse(state['approval']['approved'])

    def test_alignment_speed_uses_visual_velocity_and_measured_tcp_motion_only(self):
        from g1_move.conveyor_visual_sequence import VisualConveyorSequence
        sim = VisualConveyorSequence.__new__(VisualConveyorSequence)
        sim._measurement = {'velocity_m_s': [.04, .03, 0.]}
        sim._tcp_velocity = np.array([.01, -.01, 0.])
        for simulator_truth in (0., 1., float('nan')):
            sim._relative_speed = simulator_truth
            self.assertAlmostEqual(sim._alignment_relative_speed(), .05)
        sim._measurement['velocity_m_s'] = sim._tcp_velocity.tolist()
        self.assertAlmostEqual(sim._alignment_relative_speed(), 0.)

    def test_reset_clears_visual_confirmation_approval_and_environment(self):
        sim, factory = self.make_sim()
        self.reach_watch(sim)
        sim.spawn_object()
        self.confirmed_approval(sim, factory)
        sim.approve_tracking()
        sim.step()
        state = sim.reset()
        self.assertEqual(state['time_s'], 0.)
        self.assertEqual(state['tracking_time_s'], 0.)
        self.assertEqual(state['stage'], 'natural')
        self.assertFalse(state['cube_visible'])
        self.assertFalse(state['approval']['approved'])
        self.assertFalse(state['approval']['pending'])
        self.assertIsNone(factory.sensor.observation(0.))
        self.assertFalse(state['capture']['captured'])
        with self.assertRaises(ValueError):
            sim.approve_tracking()

    def test_left_and_right_prelook_face_their_static_belt_entrance_within_safety_limits(self):
        for side in ('left', 'right'):
            with self.subTest(side=side):
                sim, _ = self.make_sim(observation_side=side, profile='constrained')
                state, _ = self.reach_watch(sim)
                center = np.array(state['geometry']['belt_center_m'])
                axis = np.array(state['geometry']['belt_long_axis_world'])
                extent = state['geometry']['belt_dimensions_m'][1]/2.-state['geometry']['cube_side_m']/2.
                endpoints = [center-axis*extent, center+axis*extent]
                entrance = (max if side == 'left' else min)(endpoints, key=lambda point: point[1])
                relative = entrance-sim.core.initial_torso_origin
                angle = math.atan2(relative[1], relative[0])
                yaw = state['waist_angle_rad']
                remaining = math.atan2(math.sin(angle-yaw), math.cos(angle-yaw))
                self.assertLess(abs(remaining), abs(angle))
                if side == 'left':
                    self.assertGreater(yaw, .1)
                else:
                    self.assertLess(yaw, -.1)
                self.assertAlmostEqual(yaw, state['observation']['waist_target_rad'], places=8)
                low, high = state['limits']['waist_range_rad']
                self.assertGreaterEqual(yaw, low)
                self.assertLessEqual(yaw, high)
                self.assertFalse(state['collision']['motion_blocked'])
                self.assertFalse(state['cube_visible'])
                self.assertFalse(state['approval']['pending'])


if __name__ == '__main__':
    unittest.main()
