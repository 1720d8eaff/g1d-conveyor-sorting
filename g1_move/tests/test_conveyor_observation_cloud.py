"""Pixel-grounded display clouds; no simulation or inference required."""
import copy
import json
import unittest

import numpy as np

from g1_move.conveyor_observation_cloud import build_observation_cloud


def capture(height=8, width=10):
    rgb = np.full((height, width, 3), [40, 100, 40], dtype=np.uint8)
    return dict(rgb=rgb, depth=np.ones((height, width), dtype=np.float32),
                camera_position=np.zeros(3), camera_rotation=np.eye(3),
                fovy_deg=90., capture_time_s=2.5)


def observation(timestamp=2.5, confirmed=True):
    return dict(position_m=[.1, .2, -.9], capture_time_s=timestamp,
                track_confirmed=confirmed, valid=True)


class ObservationCloudTests(unittest.TestCase):
    def test_opengl_projection_and_world_transform(self):
        data = capture(2, 2)
        data['camera_rotation'] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        data['camera_position'] = np.array([1., 2., 3.])
        result = build_observation_cloud(data)
        expected_camera = np.array([[-.5, .5, -1.], [.5, .5, -1.], [-.5, -.5, -1.], [.5, -.5, -1.]])
        np.testing.assert_allclose(result['points_world_m'], expected_camera@data['camera_rotation'].T+data['camera_position'])
        self.assertEqual(result['frame'], 'world')
        self.assertEqual(result['frame_id'], '2.5')

    def test_invalid_depth_never_creates_points_or_completed_surfaces(self):
        data = capture(2, 4)
        data['depth'] = np.array([[0., np.nan, np.inf, .05], [3., -.1, 1., 2.]], dtype=float)
        data['rgb'][:] = [200, 90, 20]
        result = build_observation_cloud(data)
        self.assertEqual(result['counts']['valid_depth_pixels'], 2)
        self.assertEqual(result['counts']['display_points'], 2)
        self.assertEqual(result['counts']['rendered_pixels'], 8)
        self.assertEqual(sorted(np.array(result['points_world_m'])[:, 2].tolist()), [-2., -1.])
        self.assertFalse(result['surface_completion'])
        json.dumps(result, allow_nan=False)

    def test_no_target_still_displays_real_background(self):
        result = build_observation_cloud(capture())
        self.assertTrue(result['available'])
        self.assertEqual(result['counts']['display_points'], 80)
        self.assertEqual(result['counts']['target_points'], 0)
        self.assertFalse(any(result['target_mask']))
        self.assertEqual(result['target_mask_status'], 'no_color_candidate')

    def test_largest_eight_connected_component_and_candidate_label(self):
        data = capture()
        data['rgb'][1:4, 1:4] = [200, 90, 20]
        data['rgb'][4, 4] = [200, 90, 20]  # diagonal neighbour belongs to the larger component
        data['rgb'][6:8, 8:10] = [200, 90, 20]
        result = build_observation_cloud(data)
        self.assertEqual(result['counts']['observed_target_pixels'], 10)
        self.assertEqual(result['target_mask_status'], 'candidate_mask_not_confirmed_detection')
        self.assertEqual(result['target_mask'][:10], [True]*10)
        self.assertEqual(result['target_mask'][10:], [False]*70)

    def test_limits_are_deterministic_unique_and_target_first(self):
        data = capture(100, 100)
        data['rgb'][:50] = [200, 90, 20]
        first = build_observation_cloud(data, max_scene_points=300, max_target_points=120)
        second = build_observation_cloud(data, max_scene_points=300, max_target_points=120)
        self.assertEqual(first, second)
        self.assertEqual(first['counts']['display_points'], 300)
        self.assertEqual(first['counts']['target_points'], 120)
        self.assertEqual(first['target_mask'], [True]*120+[False]*180)
        self.assertEqual(len(set(tuple(point) for point in first['points_world_m'])), 300)
        self.assertEqual(first['counts']['observed_target_pixels'], 5000)

    def test_same_capture_observation_is_only_admitted_measurement(self):
        data = capture()
        data['rgb'][1:5, 1:6] = [200, 90, 20]
        measured = build_observation_cloud(data, observation())
        self.assertEqual(measured['observation']['source'], 'measured')
        self.assertEqual(measured['target_mask_status'], 'confirmed_same_frame_detection')
        wrong_time = build_observation_cloud(data, observation(2.4))
        self.assertIsNone(wrong_time['observation'])
        self.assertEqual(wrong_time['observation_reason'], 'observation_timestamp_mismatch')
        self.assertEqual(wrong_time['target_mask_status'], 'candidate_mask_not_confirmed_detection')
        predicted = observation()
        predicted['source'] = 'prediction'
        result = build_observation_cloud(data, predicted)
        self.assertIsNone(result['observation'])
        self.assertEqual(result['observation_reason'], 'observation_is_prediction_not_measurement')
        oracle = observation()
        oracle['source'] = 'simulator_ground_truth'
        result = build_observation_cloud(data, oracle)
        self.assertIsNone(result['observation'])
        self.assertEqual(result['observation_reason'], 'observation_source_not_measured')
        tentative = build_observation_cloud(data, observation(confirmed=False))
        self.assertFalse(tentative['observation']['track_confirmed'])
        self.assertEqual(tentative['target_mask_status'], 'candidate_mask_not_confirmed_detection')

    def test_no_capture_and_no_valid_depth_are_json_safe(self):
        missing = build_observation_cloud(None)
        self.assertFalse(missing['available'])
        data = capture()
        data['depth'][:] = np.nan
        empty = build_observation_cloud(data, observation())
        self.assertFalse(empty['available'])
        self.assertEqual(empty['reason'], 'no_valid_depth_pixels')
        self.assertEqual(empty['points_world_m'], [])
        self.assertIsNone(empty['observation'])
        json.dumps(empty, allow_nan=False)

    def test_strict_pose_and_capture_whitelist(self):
        for mutation in (lambda data: data.update(cube_position_m=[1, 2, 3]),
                         lambda data: data.update(camera_rotation=np.diag([1., 1., -1.])),
                         lambda data: data.update(camera_rotation=np.eye(3)*2),
                         lambda data: data.update(camera_position=[1, 2, np.nan]),
                         lambda data: data.update(capture_time_s=True),
                         lambda data: data.update(fovy_deg=180.)):
            data = capture()
            mutation(data)
            with self.assertRaises(ValueError):
                build_observation_cloud(data)

    def test_inputs_and_sensor_are_detached_and_finite(self):
        data = capture()
        sensor = dict(profile='test', missing_ratio=.2, nested={'value': 3})
        original = copy.deepcopy(data)
        result = build_observation_cloud(data, sensor=sensor)
        result['sensor']['nested']['value'] = 4
        self.assertEqual(sensor['nested']['value'], 3)
        for key in original:
            np.testing.assert_array_equal(original[key], data[key])
        with self.assertRaises(ValueError):
            build_observation_cloud(data, sensor={'bad': float('nan')})
        with self.assertRaises(ValueError):
            build_observation_cloud(data, max_scene_points=True)


if __name__ == '__main__':
    unittest.main()
