"""Saved sensor-pixel regression: no renderer, robot model, or runs dependency."""
import copy
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from g1_move.conveyor_vision import detect_orange_cube


FIXTURES = Path(__file__).with_name('fixtures')
MANIFEST = json.loads((FIXTURES / 'conveyor_rgb_edge_frames.json').read_text())


def saved_frame(stamp):
    case = next(item for item in MANIFEST['cases'] if item['capture_time_s'] == stamp)
    key = case['key']
    with np.load(FIXTURES / 'conveyor_rgb_edge_frames.npz', allow_pickle=False) as compact:
        shape = tuple(compact[key+'_image_shape'])
        y0, x0, y1, x1 = compact[key+'_roi_yxyx']
        rgb = np.full((*shape, 3), 70, dtype=np.uint8)
        depth = np.full(shape, np.nan, dtype=np.float32)
        rgb[y0:y1, x0:x1] = compact[key+'_rgb_roi']
        depth[y0:y1, x0:x1] = compact[key+'_depth_roi']
        args = [rgb, depth, compact[key+'_camera_position'].copy(),
                compact[key+'_camera_rotation'].copy(), float(compact[key+'_fovy_deg'])]
    return args, copy.deepcopy(case)


class RgbEdgeFilterTests(unittest.TestCase):
    def test_original_success_dict_is_identical_and_never_filters_pixels(self):
        for stamp in (11.6, 13.0):
            args, case = saved_frame(stamp)
            for prior in (case['visual_prior'], None):
                with self.subTest(stamp=stamp, prior=prior), patch(
                        'g1_move.conveyor_vision.np.pad', side_effect=AssertionError('Original success must not erode')):
                    result = detect_orange_cube(*args, visual_prior=prior)
                self.assertEqual(result, case['expected_original_detection'])
                self.assertNotIn('rgb_edge_filter', result)

    def test_saved_edge_depth_mix_recovers_with_same_strict_top_geometry(self):
        args, case = saved_frame(13.1)
        result = detect_orange_cube(*args, visual_prior=case['visual_prior'])
        self.assertIsNotNone(result)
        self.assertEqual(result['localization_status'], 'full_top')
        self.assertEqual(result['constrained_horizontal_axes'], 2)
        np.testing.assert_allclose(result['top_observed_span_m'], [.046196282038149517, .043849899074511894], atol=1e-12)
        np.testing.assert_allclose(result['position_m'], [.42020991334360136, .059797732348721516, .8600030859383749], atol=1e-12)
        self.assertEqual(result['pixel_count'], 486)
        self.assertEqual(result['rgb_edge_filter'], dict(applied=True,
            method='rgb_3x3_interior_after_geometry_rejection', kernel_size_px=3,
            input_pixel_count=577, retained_pixel_count=486, removed_pixel_count=91,
            original_top_pixel_count=413, filtered_top_pixel_count=356,
            depth_holes_eroded=False, filled_pixel_count=0,
            top_percentile=95, top_band_half_width_m=.0015))
        self.assertLess(case['prior_source']['capture_time_s'], case['capture_time_s'])
        # The original rejected geometry still rejects without a prior. This
        # fallback cannot initialize a target from a cleaned-up silhouette.
        self.assertIsNone(detect_orange_cube(*args))

    def test_tilted_contact_frames_still_fail_geometry_after_edge_cleanup(self):
        for stamp in (11.8, 11.9, 12.0):
            args, case = saved_frame(stamp)
            with self.subTest(stamp=stamp):
                self.assertIsNone(detect_orange_cube(*args, visual_prior=case['visual_prior']))
                self.assertIsNone(detect_orange_cube(*args))

    def test_missing_malformed_or_expired_prior_cannot_enable_fallback(self):
        args, case = saved_frame(13.1)
        prior = case['visual_prior']
        for invalid in (None, {}, {'position_m': prior['position_m']},
                        {**prior, 'position_m': [0., np.nan, 0.]},
                        {**prior, 'shape_yaw_rad': math.inf},
                        {**prior, 'reference_age_s': .61},
                        {**prior, 'reference_age_s': -.01},
                        {**prior, 'full_shape_age_s': 1.01},
                        {**prior, 'full_shape_age_s': math.nan}):
            with self.subTest(prior=invalid), patch(
                    'g1_move.conveyor_vision.np.pad', side_effect=AssertionError('Invalid prior must not erode')):
                self.assertIsNone(detect_orange_cube(*args, visual_prior=invalid))

    def test_cleaned_full_face_cannot_bypass_prior_position_or_height_gates(self):
        args, case = saved_frame(13.1)
        for offset in ([.020, 0., 0.], [0., 0., .010]):
            prior = {**case['visual_prior'], 'position_m': (
                np.asarray(case['visual_prior']['position_m'])+offset).tolist()}
            with self.subTest(offset=offset):
                self.assertIsNone(detect_orange_cube(*args, visual_prior=prior))

    def test_depth_hole_is_not_eroded_as_a_color_boundary_and_inputs_are_unchanged(self):
        args, case = saved_frame(13.1)
        rgb, depth = args[:2]
        r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
        orange = (r > 55) & (g > 20) & (r > 1.35*g) & (g > 1.35*b) & (g > .24*r)
        candidates = [(row, col) for row, col in zip(*np.nonzero(orange))
                      if orange[row-1:row+2, col-1:col+2].all()
                      and np.isfinite(depth[row-1:row+2, col-1:col+2]).all()]
        middle = np.mean(np.array(candidates), axis=0)
        row, col = min(candidates, key=lambda point: np.linalg.norm(np.asarray(point)-middle))
        depth[row, col] = np.nan
        before_rgb, before_depth = rgb.copy(), depth.copy()
        result = detect_orange_cube(*args, visual_prior=case['visual_prior'])
        self.assertIsNotNone(result)
        self.assertEqual(result['rgb_edge_filter']['input_pixel_count'], 576)
        self.assertEqual(result['rgb_edge_filter']['retained_pixel_count'], 485)
        self.assertEqual(result['rgb_edge_filter']['removed_pixel_count'], 91)
        self.assertEqual(result['rgb_edge_filter']['filled_pixel_count'], 0)
        np.testing.assert_array_equal(rgb, before_rgb)
        np.testing.assert_array_equal(depth, before_depth)

    def test_less_than_eighteen_interior_pixels_does_not_retry_geometry(self):
        rgb = np.full((240, 320, 3), 70, dtype=np.uint8)
        rgb[100:105, 140:145] = [200, 100, 20]
        depth = np.ones((240, 320))
        prior = dict(position_m=[0., 0., -1.025], shape_yaw_rad=0.)
        with patch('g1_move.conveyor_vision.localize_cube_top', return_value=None) as locate:
            self.assertIsNone(detect_orange_cube(rgb, depth, np.zeros(3), np.eye(3), 58., visual_prior=prior))
        self.assertEqual(locate.call_count, 1)


if __name__ == '__main__':
    unittest.main()
