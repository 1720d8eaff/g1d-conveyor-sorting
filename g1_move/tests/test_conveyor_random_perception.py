"""Random environment / observed-data separation without constructing a scene."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class InjectedVision:
    def __init__(self):
        self.position = None
        self.velocity = np.zeros(3)
        self.current = None

    def reset(self):
        self.current = None

    def set_sensor_profile(self, profile):
        self.profile = profile

    def update(self, now_s):
        self.current = None if self.position is None else dict(
            position_m=list(self.position), velocity_m_s=self.velocity.tolist(),
            capture_time_s=now_s, available_time_s=now_s, valid=True, track_confirmed=True)

    def observation(self, now_s):
        return copy.deepcopy(self.current)


class NoTargetState(SimpleNamespace):
    @property
    def cube(self):
        raise AssertionError('perception/control must not read target truth')


class RandomPerceptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from g1_move.conveyor_visual_sequence import VisualConveyorSequence, VISUAL_DEFAULTS
        from g1_move.conveyor_contact_sequence import ContactConveyorSequence
        from g1_move.conveyor_vision import ConveyorVision
        cls.visual_class = VisualConveyorSequence
        cls.contact_class = ContactConveyorSequence
        cls.camera_class = ConveyorVision
        cls.visual_defaults = VISUAL_DEFAULTS

    def make_visual(self, *, automatic=True):
        sim = object.__new__(self.visual_class)
        sim._closed = False
        sim._visual_ready = False
        sim._visual_config = dict(self.visual_defaults)
        sim.config = dict(lane_offset_m=0., direction=1)
        geometry = dict(belt_center_m=[.5, 0., .5], belt_long_axis_world=[0., -1., 0.],
            belt_normal_world=[1., 0., 0.], belt_dimensions_m=[.2, 1., .07],
            belt_surface_height_m=.535, cube_side_m=.05)
        sim.core = SimpleNamespace(cube=np.array([.5, .475, .56]), geometry=geometry,
            site=0, target=np.array([.2, .1, .7]), _forward=Mock())
        sim.data = SimpleNamespace(site_xpos=np.array([[.2, .1, .7]]))
        sim.vision = InjectedVision()
        sim.hand_bridge = None
        sim.spawn = {}
        sim.events, sim.trace = [], []
        sim.time_s, sim.ticks = 0., 0
        sim.status, sim.stage = 'running', 'preparing'
        sim.approval = dict(required=True, pending=False, approved=False)
        sim._captured = False
        sim._terminal_event_emitted = False
        sim._emit = Mock()
        sim._sync_visuals = Mock()
        sim._reset_contact = Mock()
        sim._park_unspawned_object = Mock()
        sim._prepare = Mock()  # No taught motion or dynamics are constructed.
        sim._idle_physics = Mock()
        sim._active = Mock()
        sim._select_control_observation = Mock(side_effect=lambda observation: observation)
        sim.snapshot = Mock(side_effect=lambda: dict(time_s=sim.time_s, tracking_time_s=0.,
            stage=sim.stage, status=sim.status, position_error_m=0., orientation_error_deg=0.,
            waist_angle_rad=0., approval=copy.deepcopy(sim.approval)))
        with patch.object(self.contact_class, 'reset', lambda instance, config: instance.config.update(config)):
            sim.reset(dict(spawn_mode='random_left', sensor_profile='stereo_mild',
                           automatic_spawn=automatic, arrival_delay_s=0.))
        sim._spawn_sampler.sample = Mock(wraps=sim._spawn_sampler.sample)
        return sim

    def test_default_web_preset_uses_random_left_and_mild_sensor(self):
        preset = json.loads((ROOT/'config/conveyor_web_preset.json').read_text())
        self.assertEqual(preset['spawn_mode'], 'random_left')
        self.assertEqual(preset['sensor_profile'], 'stereo_mild')

    def test_reset_does_not_sample_a_future_random_entry(self):
        sim = self.make_visual()
        self.assertIsNone(sim._entry_position)
        self.assertIsNone(sim._spawn_placement)
        self.assertFalse(sim._spawn_sampler._sampled)
        self.assertFalse(sim._spawned)
        for field in ('position_world_m', 'center_longitudinal_m', 'passage_duration_s'):
            self.assertIsNone(sim.spawn[field])
        self.assertEqual(sim.vision.profile, 'stereo_mild')

    def test_manual_spawn_before_preparation_is_rejected_without_sampling(self):
        sim = self.make_visual(automatic=False)
        with self.assertRaises(ValueError):
            sim.spawn_object()
        sim._spawn_sampler.sample.assert_not_called()
        self.assertIsNone(sim._entry_position)
        self.assertFalse(sim._spawned)

    def test_elapsed_timer_does_not_spawn_until_preparation_finishes(self):
        sim = self.make_visual()
        for _ in range(4):
            sim.step()
        self.assertGreater(sim.time_s, sim.config['arrival_delay_s'])
        self.assertIsNone(sim._preparation_completed_s)
        self.assertIsNone(sim._entry_position)
        sim._spawn_sampler.sample.assert_not_called()
        sim._preparation_completed_s = sim.time_s
        sim.stage = 'watching'
        sim._observation_ready = True
        sim.step()
        sim._spawn_sampler.sample.assert_called_once_with(preparation_complete=True)
        self.assertTrue(sim._spawned)
        self.assertIsNotNone(sim._entry_position)
        self.assertFalse(sim.approval['approved'])
        self.assertFalse(sim.approval['pending'])

    def test_spawned_object_without_detection_does_not_drive_control_or_approval(self):
        sim = self.make_visual(automatic=False)
        sim._preparation_completed_s = 0.
        sim._observation_ready = True
        sim.stage = 'watching'
        sim.spawn_object()
        target = sim.core.target.copy()
        # Any accidental read of the sampled physical cube now fails this test.
        sim.core = NoTargetState(**{key: value for key, value in vars(sim.core).items() if key != 'cube'})
        for _ in range(5):
            sim.step()
        np.testing.assert_array_equal(sim.core.target, target)
        sim._active.assert_not_called()
        self.assertFalse(sim.approval['pending'])
        self.assertFalse(sim.approval['approved'])
        self.assertEqual(sim.stage, 'watching')
        with self.assertRaises(ValueError):
            sim.approve_tracking()

    def test_observed_position_alone_drives_admitted_tracking_after_spawn(self):
        sim = self.make_visual(automatic=False)
        sim._preparation_completed_s = 0.
        sim._observation_ready = True
        sim.stage = 'watching'
        sim.spawn_object()
        sampled = sim._entry_position.copy()
        sim.core = NoTargetState(**{key: value for key, value in vars(sim.core).items() if key != 'cube'})
        observed = np.array([.8, -.3, .9])
        self.assertGreater(np.linalg.norm(sampled-observed), .1)
        sim.vision.position = observed.tolist()
        sim.vision.velocity = np.array([0., .12, 0.])
        sim.step()
        self.assertTrue(sim.approval['pending'])
        self.assertFalse(sim.approval['approved'])
        sim._active.assert_not_called()
        def begin():
            sim.stage = 'tracking'
        sim._begin_tracking = Mock(side_effect=begin)
        sim.approve_tracking()
        captured_control = []
        sim._active = Mock(side_effect=lambda: captured_control.append(sim._tracking_observation()))
        sim.vision.position = (observed+[.02, .01, 0.]).tolist()
        sim.step()
        self.assertEqual(len(captured_control), 1)
        position, velocity = captured_control[0]
        np.testing.assert_allclose(position, np.array(sim.vision.position)+sim.vision.velocity*.01)
        np.testing.assert_allclose(velocity, sim.vision.velocity)

    def make_camera(self):
        # Only the camera transform and named robot-hand lookup are available.
        # There is no target pose, body state or geometry query to leak.
        class CameraModel:
            cam_fovy = np.array([60.])
            def camera(self, name):
                self_name = 'conveyor_robot_camera'
                if name != self_name:
                    raise AssertionError('unexpected camera lookup')
                return SimpleNamespace(id=0)
            def geom(self, name):
                if not name.startswith('left_h1_cad_part_'):
                    raise AssertionError('target geometry lookup is forbidden')
                raise KeyError(name)
        model = CameraModel()
        data = NoTargetState(cam_xpos=np.array([[1., 2., 3.]]), cam_xmat=np.eye(3).reshape(1, 9))
        vision = self.camera_class(model, data, width=12, height=10, latency_s=.1)
        rgb = np.full((10, 12, 3), [200, 100, 20], dtype=np.uint8)
        depth = np.ones((10, 12), dtype=np.float32)
        vision._render = Mock(return_value=(rgb, depth))
        calls = []
        class CorruptingSensor:
            def apply(self, image, clean_depth, capture_time_s):
                output = clean_depth.copy()+np.float32(.23)
                output[:, :3] = 0.
                calls.append((capture_time_s, output.copy()))
                return image.copy(), output, dict(profile='test_corruption', calibrated=False,
                    no_ground_truth_used=True, capture_time_s=capture_time_s, missing_ratio=.25)
            def reset(self): pass
        vision._depth_sensor = CorruptingSensor()
        self.addCleanup(vision.close)
        return vision, rgb, depth, calls

    def test_same_corrupted_depth_reaches_detector_delayed_raw_capture_and_cloud(self):
        vision, rgb, clean, corrupted = self.make_camera()
        with patch('g1_move.conveyor_vision.detect_orange_cube', return_value=None) as detect:
            vision.update(0.)
            self.assertIsNone(vision.raw_capture())
            self.assertFalse(vision.algorithm_view(0.)['available'])
            vision.update(.1)
        self.assertEqual(len(corrupted), 2)
        np.testing.assert_array_equal(detect.call_args_list[0].args[1], corrupted[0][1])
        raw = vision.raw_capture()
        self.assertEqual(raw['capture_time_s'], 0.)
        np.testing.assert_array_equal(raw['depth'], corrupted[0][1])
        np.testing.assert_array_equal(raw['rgb'], rgb)
        np.testing.assert_array_equal(clean, np.ones_like(clean))
        view = vision.algorithm_view(.1)
        self.assertEqual(view['capture_time_s'], 0.)
        self.assertFalse(view['object_ground_truth_consumed'])
        self.assertEqual(view['sensor']['profile'], 'test_corruption')
        self.assertEqual(view['counts']['valid_depth_pixels'], 90)
        self.assertEqual(view['counts']['display_points'], 90)
        # Camera OpenGL forward is -Z; output includes only the perturbed 1.23 m plane.
        np.testing.assert_allclose(np.asarray(view['points_world_m'])[:, 2], 3.-1.23, atol=1e-6)
        self.assertIsNone(view['observation'])  # Orange points do not manufacture a detection.
        raw['depth'][:] = 99.
        self.assertFalse(np.any(vision.raw_capture()['depth'] == 99.))

    def test_algorithm_view_uses_measurement_for_estimate_and_never_cube_truth(self):
        sim = self.make_visual(automatic=False)
        sim.core = NoTargetState()
        sim.vision = SimpleNamespace(algorithm_view=Mock(return_value=dict(available=True, points_world_m=[])))
        sim.time_s = 3.
        sim._measurement = dict(position_m=[.4, .1, .6], velocity_m_s=[0., .1, 0.], capture_time_s=2.8)
        for source in ('prediction', 'visual', 'reacquired_visual'):
            sim._perception_source = source
            view = sim.algorithm_view()
            np.testing.assert_allclose(view['estimate']['position_m'], [.4, .12, .6])
            self.assertFalse(view['estimate']['measurement_is_current'])
            self.assertEqual(view['estimate']['source_measurement_is_fresh'], source != 'prediction')
            self.assertEqual(view['estimate']['extrapolated_to_time_s'], 3.)
        sim._measurement = None
        self.assertIsNone(sim.algorithm_view()['estimate'])

    def test_camera_reset_withdraws_old_point_cloud(self):
        vision, _, _, _ = self.make_camera()
        with patch('g1_move.conveyor_vision.detect_orange_cube', return_value=None):
            vision.update(0.)
            vision.update(.1)
        old_id = vision.algorithm_view(.1)['frame_id']
        vision.reset()
        new_view = vision.algorithm_view(0.)
        self.assertFalse(new_view['available'])
        self.assertEqual(new_view['points_world_m'], [])
        self.assertNotEqual(old_id, new_view['frame_id'])


if __name__ == '__main__':
    unittest.main()
