"""Offline transport timing checks; synthetic plants are not robot validation."""
from collections import deque
import unittest

import numpy as np

from g1_move.conveyor_sorting_hardware import CartesianTransportFollower


def targets(*points):
    return [dict(tcp_position_agv_m=list(point), tcp_rotation=np.eye(3).tolist())
            for point in points]


class CartesianTransportFollowerTests(unittest.TestCase):
    def test_doubled_reference_speed_preserves_route_endpoint_and_lookahead(self):
        path = targets([.24, 0., 0.])
        slow = CartesianTransportFollower([0., 0., 0.], path, speed_scale=6.)
        fast = CartesianTransportFollower([0., 0., 0.], path)
        self.assertAlmostEqual(slow.speed_m_s, .012)
        self.assertAlmostEqual(fast.speed_m_s, .024)
        self.assertAlmostEqual(fast.lookahead_m, .009)
        self.assertEqual(fast.lookahead_m, slow.lookahead_m)
        np.testing.assert_array_equal(slow.points, fast.points)
        for follower, expected_ticks in ((slow, 200), (fast, 100)):
            measured = np.zeros(3)
            for tick in range(1, expected_ticks+1):
                result = follower.step(measured, .1)
                measured = result['position_m']
                self.assertEqual(result['finished'], tick == expected_ticks)
            np.testing.assert_allclose(measured, [.24, 0., 0.], atol=1e-12)

    def test_duplicate_points_and_short_path_finish_at_exact_position(self):
        start = [.4, -.02, .85]
        end = [.4007, -.02, .85]
        follower = CartesianTransportFollower(start, targets(start, start, end, end))
        result = follower.step(start, .2)
        self.assertTrue(result['finished'])
        np.testing.assert_array_equal(result['position_m'], end)
        np.testing.assert_array_equal(result['velocity_m_s'], np.zeros(3))
        for _ in range(3):
            result = follower.step(end, .2)
            np.testing.assert_array_equal(result['position_m'], end)
            np.testing.assert_array_equal(result['velocity_m_s'], np.zeros(3))

    def test_zero_length_path_is_already_complete(self):
        for path in ([], targets([.4, .1, .8], [.4, .1, .8])):
            follower = CartesianTransportFollower([.4, .1, .8], path)
            result = follower.step([.4, .1, .8], .1)
            self.assertTrue(result['finished'])
            self.assertEqual(result['path_length_m'], 0.)
            np.testing.assert_array_equal(result['position_m'], [.4, .1, .8])
            np.testing.assert_array_equal(result['velocity_m_s'], np.zeros(3))

    def test_reference_visits_corner_instead_of_heading_straight_to_end(self):
        follower = CartesianTransportFollower([0., 0., 0.],
            targets([.03, 0., 0.], [.03, .03, 0.], [0., .03, 0.]))
        measured = np.zeros(3)
        visited = []
        for _ in range(151):
            result = follower.step(measured, .025)
            measured = result['position_m']
            visited.append(measured.copy())
            x, y, z = measured
            on_first = abs(y) < 1e-10 and 0. <= x <= .03+1e-10
            on_second = abs(x-.03) < 1e-10 and 0. <= y <= .03+1e-10
            on_third = abs(y-.03) < 1e-10 and 0. <= x <= .03+1e-10
            self.assertTrue(on_first or on_second or on_third)
            self.assertEqual(z, 0.)
        np.testing.assert_allclose(visited[49], [.03, 0., 0.], atol=1e-12)
        np.testing.assert_allclose(visited[99], [.03, .03, 0.], atol=1e-12)
        self.assertTrue(result['finished'])
        np.testing.assert_allclose(measured, [0., .03, 0.], atol=1e-12)

    def test_stationary_feedback_caps_reference_at_nine_mm_and_then_resumes(self):
        follower = CartesianTransportFollower([0., 0., 0.], targets([.15, 0., 0.]))
        for _ in range(500):
            result = follower.step([0., 0., 0.], .1)
            self.assertLessEqual(result['reference_progress_m'], .009+1e-12)
            self.assertFalse(result['finished'])
        np.testing.assert_allclose(result['position_m'], [.009, 0., 0.], atol=1e-12)
        np.testing.assert_allclose(result['velocity_m_s'], np.zeros(3), atol=1e-12)
        resumed = follower.step([.006, 0., 0.], .1)
        self.assertGreater(resumed['reference_progress_m'], result['reference_progress_m'])
        self.assertLessEqual(resumed['reference_progress_m']-
                             resumed['measured_progress_m'], .009+1e-12)

    def test_nearby_later_path_segment_does_not_skip_detour(self):
        # The final segment is beside the start, but reaching it requires the
        # two-centimetre outward leg and return, not a nearest-point jump.
        follower = CartesianTransportFollower([0., 0., 0.],
            targets([.02, 0., 0.], [.02, .001, 0.], [0., .001, 0.]))
        for _ in range(100):
            result = follower.step([0., .001, 0.], .1)
        self.assertFalse(result['finished'])
        self.assertAlmostEqual(result['measured_progress_m'], 0.)
        np.testing.assert_allclose(result['position_m'], [.009, 0., 0.], atol=1e-12)

    def test_finished_reference_has_zero_feedforward_with_measured_lag(self):
        follower = CartesianTransportFollower([0., 0., 0.], targets([.006, 0., 0.]))
        for _ in range(10):
            result = follower.step([0., 0., 0.], .1)
        self.assertTrue(result['finished'])
        self.assertEqual(result['measured_progress_m'], 0.)
        np.testing.assert_allclose(result['position_m'], [.006, 0., 0.], atol=1e-12)
        np.testing.assert_array_equal(result['velocity_m_s'], np.zeros(3))
        # Reference completion is deliberately not proof of actual arrival;
        # the caller retains its measured final pose/release checks.

    def test_delayed_synthetic_plant_reaches_final_reference_without_drift(self):
        follower = CartesianTransportFollower([0., 0., 0.], targets([.17, 0., 0.]))
        actual = np.zeros(3)
        velocity = np.zeros(3)
        feedback = deque([actual.copy() for _ in range(4)])
        dt = .05
        for step in range(900):
            measured = feedback.popleft()
            result = follower.step(measured, dt)
            # A simple 200 ms observation delay and damped velocity plant.
            # This exercises lag handling, not MuJoCo or the real motor PD.
            requested = 3.*(result['position_m']-measured)+result['velocity_m_s']
            velocity += (requested-velocity)*(dt/.25)
            actual += velocity*dt
            feedback.append(actual.copy())
            self.assertLessEqual(result['reference_progress_m']-
                                 result['measured_progress_m'], .009+1e-12)
            if result['finished'] and np.linalg.norm(actual-[.17, 0., 0.]) < .001:
                break
        self.assertLess(step*dt, 35.)
        self.assertTrue(result['finished'])
        np.testing.assert_array_equal(result['velocity_m_s'], np.zeros(3))
        np.testing.assert_allclose(actual, [.17, 0., 0.], atol=.001)

    def test_nonfinite_or_invalid_reference_inputs_are_rejected(self):
        for scale in (0., -1., float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                CartesianTransportFollower([0., 0., 0.], targets([.1, 0., 0.]),
                                           speed_scale=scale)
        follower = CartesianTransportFollower([0., 0., 0.], targets([.1, 0., 0.]))
        for dt in (0., -.1, .201, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                follower.step([0., 0., 0.], dt)
        with self.assertRaises(ValueError):
            follower.step([float('nan'), 0., 0.], .1)


if __name__ == '__main__':
    unittest.main()
