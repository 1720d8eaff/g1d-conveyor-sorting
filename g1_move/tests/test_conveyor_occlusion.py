"""Admission and failure boundaries for expected, finite hand occlusion."""
import copy
import unittest

import numpy as np

from g1_move.conveyor_occlusion import OcclusionPredictor


def measurement(t=1., *, confirmed=True, p=None, v=(0., -.15, 0.)):
    return dict(position_m=p or [.4, .2, .86], velocity_m_s=list(v),
                capture_time_s=t, available_time_s=t+.1, age_s=.1,
                track_confirmed=confirmed, consecutive_detections=6,
                velocity_sample_count=6, confidence=1., pixel_count=300, valid=True)


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        self.predictor = OcclusionPredictor()
        self.args = dict(now_s=1.1, approved=True, stage='tracking', captured=False,
                         tcp_position_m=[.4, .185, .94], approach_height_m=.08,
                         orientation_error_deg=1., evidence={}, frame_capture_time_s=1.)
        self.predictor.select(measurement(), **self.args)

    def occlude(self, now=1.25, **overrides):
        args = {**self.args, 'now_s': now, 'frame_capture_time_s': now-.1,
                'tcp_position_m': [.4, .2-.15*(now-1.), .94],
                'evidence': dict(expected=True, target_in_frame=True, capture_time_s=now-.1,
                                 target_position_m=[.4, .2-.15*(now-.1-1.), .86])}
        args.update(overrides)
        return self.predictor.select(None, **args)

    def test_default_20_seconds_and_config_validation(self):
        self.assertEqual(self.predictor.snapshot()['max_horizon_s'], 20.)
        for bad in (0., 60.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                OcclusionPredictor(bad)

    def test_network_offset_drives_near_approach_gate(self):
        offset = np.array([.03, -.02, .075])
        predicted = np.array([.4, .2-.15*.25, .86])
        self.assertIsNotNone(self.occlude(tcp_position_m=predicted+offset,
                                          approach_offset_world=offset))
        self.assertIsNone(self.occlude(approach_offset_world=[0., float('nan'), .08]))
        self.assertEqual(self.predictor.snapshot()['reason'], 'invalid_approach_offset')

    def test_predicted_position_uses_last_image_and_velocity_without_freshening(self):
        original = self.predictor.reference()
        for now in (1.21, 1.25, 1.35):
            result = self.occlude(now)
            self.assertFalse(result['track_confirmed'])
            self.assertTrue(result['control_valid'])
            self.assertEqual(result['capture_time_s'], 1.)
            self.assertAlmostEqual(result['age_s'], now-1.)
            np.testing.assert_allclose(np.array(result['position_m'])+np.array(result['velocity_m_s'])*result['age_s'],
                                       [.4, .2-.15*(now-1.), .86])
        self.assertEqual(self.predictor.reference(), original)
        self.assertTrue(self.predictor.snapshot()['active'])

    def test_error_budget_can_stop_before_20_seconds(self):
        self.assertIsNotNone(self.occlude(1.3))
        self.assertIsNone(self.occlude(1.7))
        self.assertEqual(self.predictor.snapshot()['reason'], 'prediction_uncertain')
        self.assertLess(self.predictor.snapshot()['elapsed_s'], 20.)

    def test_invalid_uncertainty_never_becomes_a_small_default_budget(self):
        for invalid in (float('nan'), float('inf'), -.01, True):
            with self.subTest(invalid=invalid):
                self.predictor.reset()
                self.predictor.select({**measurement(), 'position_residual_m': invalid}, **self.args)
                self.assertIsNone(self.occlude())
                self.assertEqual(self.predictor.snapshot()['reason'], 'prediction_uncertain')

    def test_configured_deadline_still_stops_with_small_error(self):
        self.predictor.max_horizon_s = .2
        self.assertIsNone(self.occlude(1.21))
        self.assertEqual(self.predictor.snapshot()['reason'], 'prediction_timeout')

    def test_unknown_occlusion_out_of_view_stale_frame_and_wrong_frame_stop(self):
        cases = [
            ({'evidence': dict(expected=False, target_in_frame=True, capture_time_s=1.15)}, 'unexpected_visual_loss'),
            ({'evidence': dict(expected=True, target_in_frame=False, capture_time_s=1.15)}, 'target_out_of_view'),
            ({'frame_capture_time_s': .8}, 'stale_camera_frame'),
            ({'evidence': dict(expected=True, target_in_frame=True, capture_time_s=1.05)}, 'stale_camera_frame'),
        ]
        for overrides, reason in cases:
            with self.subTest(reason=reason, overrides=overrides):
                self.assertIsNone(self.occlude(**overrides))
                self.assertEqual(self.predictor.snapshot()['reason'], reason)

    def test_approval_history_final_approach_and_post_contact_are_required(self):
        self.assertIsNone(self.occlude(approved=False))
        for overrides, reason in [
            ({'tcp_position_m': [.1, .1, .94]}, 'not_final_approach'),
            ({'orientation_error_deg': 30.}, 'not_final_approach'),
            ({'stage': 'preparing'}, 'not_final_approach'),
            ({'captured': True}, 'post_contact_prediction_forbidden'),
        ]:
            with self.subTest(overrides=overrides):
                self.assertIsNone(self.occlude(**overrides))
                self.assertEqual(self.predictor.snapshot()['reason'], reason)
        self.predictor.reset()
        self.assertIsNone(self.occlude())
        self.assertEqual(self.predictor.snapshot()['reason'], 'missing_velocity_history')

    def test_reacquisition_requires_distinct_matching_frames_not_control_ticks(self):
        self.occlude(1.2)
        first = measurement(1.2, confirmed=False, p=[.4, .17, .86])
        for now in (1.3, 1.31, 1.32):
            result = self.predictor.select(first, **{**self.args, 'now_s': now,
                'frame_capture_time_s': 1.2, 'tcp_position_m': [.4, .15, .94]})
            self.assertEqual(result['measurement_source'], 'reacquired_visual')
            self.assertEqual(self.predictor.reference()['capture_time_s'], 1.)
        second = measurement(1.3, confirmed=False, p=[.4, .155, .86])
        result = self.predictor.select(second, **{**self.args, 'now_s': 1.4,
            'frame_capture_time_s': 1.3, 'tcp_position_m': [.4, .14, .94]})
        self.assertFalse(result['track_confirmed'])
        self.assertTrue(result['control_valid'])
        self.assertEqual(self.predictor.reference()['capture_time_s'], 1.3)
        # A cached second detection stays a real associated measurement, not
        # a newly fabricated confirmed image or a new occlusion episode.
        result = self.predictor.select(second, **{**self.args, 'now_s': 1.41,
                    'frame_capture_time_s': 1.3, 'tcp_position_m': [.4, .14, .94]})
        self.assertEqual(result['measurement_source'], 'reacquired_visual')
        self.assertFalse(result['track_confirmed'])

    def test_reappearing_different_object_does_not_resume_approved_motion(self):
        self.occlude(1.2)
        other = measurement(1.2, confirmed=True, p=[.4, .25, .86])
        self.assertIsNone(self.predictor.select(other, **{**self.args, 'now_s': 1.3,
                         'frame_capture_time_s': 1.2, 'tcp_position_m': [.4, .15, .94]}))
        self.assertEqual(self.predictor.snapshot()['reason'], 'reacquisition_mismatch')

    def test_reassociated_velocity_disagreement_increases_prediction_error_budget(self):
        self.occlude(1.2)
        for stamp, y in ((1.2, .17), (1.3, .146)):
            result = self.predictor.select(measurement(stamp, confirmed=False, p=[.4, y, .86]),
                **{**self.args, 'now_s': stamp+.1, 'frame_capture_time_s': stamp,
                   'tcp_position_m': [.4, y-.015, .94]})
            self.assertIsNotNone(result)
        self.assertGreaterEqual(self.predictor.reference()['velocity_uncertainty_m_s'], .089)
        cached = measurement(1.3, confirmed=False, p=[.4, .146, .86])
        self.assertIsNone(self.predictor.select(cached, **{**self.args, 'now_s': 1.55,
                         'frame_capture_time_s': 1.3, 'tcp_position_m': [.4, .11, .94]}))
        self.assertEqual(self.predictor.snapshot()['reason'], 'prediction_uncertain')

    def test_weak_or_repeated_measurement_does_not_extend_deadline(self):
        self.occlude(1.2)
        weak = measurement(1.2, confirmed=False, p=[.4, .17, .86])
        weak.update(confidence=.3, pixel_count=20)
        result = self.predictor.select(weak, **{**self.args, 'now_s': 1.3,
            'frame_capture_time_s': 1.2, 'tcp_position_m': [.4, .15, .94],
            'evidence': dict(expected=True, target_in_frame=True, capture_time_s=1.2,
                             target_position_m=[.4, .17, .86])})
        self.assertEqual(result['measurement_source'], 'prediction')
        self.assertEqual(self.predictor.reference()['capture_time_s'], 1.)

    def test_same_frame_evidence_for_different_target_hypothesis_is_rejected(self):
        for point in ([.5, .1775, .86], [float('nan'), .1775, .86], []):
            self.assertIsNone(self.occlude(evidence=dict(expected=True, target_in_frame=True,
                              capture_time_s=1.15, target_position_m=point)))
            self.assertEqual(self.predictor.snapshot()['reason'], 'occlusion_reference_mismatch')

    def test_snapshot_and_reference_cannot_mutate_internal_anchor(self):
        self.occlude()
        reference = self.predictor.reference()
        state = self.predictor.snapshot()
        reference['position_m'][0] = 99
        state['position_m'][0] = 99
        self.assertEqual(self.predictor.reference()['position_m'][0], .4)
        self.assertEqual(self.predictor.snapshot()['position_m'][0], .4)


if __name__ == '__main__':
    unittest.main()
