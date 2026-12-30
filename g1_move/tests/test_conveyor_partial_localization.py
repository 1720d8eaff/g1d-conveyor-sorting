"""Known-shape localization must not turn a clipped top into a false center."""
import math
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from g1_move.control_model import mujoco
from g1_move.conveyor_vision import (ConveyorVision, add_robot_camera,
                                   detect_orange_cube, fit_current_edge_pose,
                                   localize_cube_top)


def square_points(center=(.75, 0., .25), yaw=0.):
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                         [math.sin(yaw), math.cos(yaw)]])
    xy = np.array([[x, y] for x in np.linspace(-.025, .025, 31)
                   for y in np.linspace(-.025, .025, 31)])
    return np.column_stack((xy @ rotation.T+np.asarray(center)[:2],
                            np.full(len(xy), center[2]+.025)))


def make_scene():
    xml = ET.fromstring('''<mujoco>
      <visual><global offwidth="320" offheight="240"/></visual>
      <worldbody><light pos="0 0 3"/>
        <body name="head_link" pos="0 0 .55"><geom type="sphere" size=".05"/></body>
        <body name="object" pos=".75 0 .25">
          <geom type="box" size=".025 .025 .025" group="2" rgba=".95 .45 .08 1"/>
        </body>
      </worldbody></mujoco>''')
    add_robot_camera(xml)
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def adjacent_edge_points(short_length=.015, short_yaw=0.):
    """Two directly measured outer edges, independently parameterized."""
    y = np.linspace(-.025, -.025+short_length, 9)
    short = np.column_stack((.025-(y+.025)*math.tan(short_yaw), y))
    long = np.column_stack((np.linspace(-.025, .025, 21), np.full(21, -.025)))
    xy = np.vstack((short, long))+[.75, 0.]
    return np.column_stack((xy, np.full(len(xy), .275)))


class PartialTopTests(unittest.TestCase):
    def test_adjacent_edges_independently_measure_current_yaw(self):
        top = adjacent_edge_points()
        yaw = math.radians(2.)
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                             [math.sin(yaw), math.cos(yaw)]])
        top[:, :2] = (top[:, :2]-[.75, 0.]) @ rotation.T+[.75, 0.]
        prior = dict(position_m=[.751, -.001, .25], shape_yaw_rad=0.)
        found = fit_current_edge_pose(top, prior, ['upper', 'lower'])
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found['shape_yaw_rad'], yaw, delta=.01)
        np.testing.assert_allclose(found['position_m'], [.75, 0., .25], atol=.001)
        self.assertTrue(all(length >= .012 for length in found['independent_edge_spans_m']))
        self.assertTrue(all(count >= 6 for count in found['independent_edge_point_counts']))

    def test_short_edge_and_disagreeing_edge_yaws_cannot_refresh_pose(self):
        prior = dict(position_m=[.75, 0., .25], shape_yaw_rad=0.)
        self.assertIsNone(fit_current_edge_pose(adjacent_edge_points(short_length=.009),
                                              prior, ['upper', 'lower']))
        # Both lines have ample points and negligible individual residuals.
        # A long-line-dominated orthogonal fit could still look very good;
        # their independently measured square yaws disagree by six degrees.
        inconsistent = adjacent_edge_points(short_yaw=math.radians(6.))
        self.assertIsNone(fit_current_edge_pose(inconsistent, prior, ['upper', 'lower']))

    @staticmethod
    def detection(tick, *, partial=False, candidate=False, offset=0.):
        point = [.75, .015*tick+offset, .25]
        result = dict(position_m=point, confidence=.9, pixel_count=100,
            bbox_xyxy=[100, 100, 110, 110], shape_yaw_rad=0., partial_occlusion=partial,
            localization_status='partial_top_outer_edges' if partial else 'full_top',
            velocity_update_allowed=not partial)
        if candidate:
            result['current_edge_pose_candidate'] = dict(position_m=point.copy(), shape_yaw_rad=.01)
        return result

    def test_two_distinct_frames_refresh_pose_but_weak_frames_do_not_renew_ttl(self):
        model, data = make_scene()
        vision = ConveyorVision(model, data)
        self.addCleanup(vision.close)
        detections = [self.detection(tick, partial=tick >= 3, candidate=tick in (3, 4))
                      for tick in range(8)]
        with patch.object(vision, '_render', return_value=(np.zeros((240, 320, 3), dtype=np.uint8),
                                                        np.ones((240, 320)))), \
                patch('g1_move.conveyor_vision.detect_orange_cube', side_effect=detections):
            for tick in range(4):
                vision.update(tick*.1)
            self.assertEqual(vision._pending[-1][1]['edge_pose_confirmations'], 1)
            self.assertAlmostEqual(vision._shape_reference['shape_observed_time_s'], .2)
            vision.update(.31)  # Reusing one captured image cannot confirm it.
            self.assertEqual(len(vision._edge_pose_history), 1)
            vision.update(.4)
            current = vision._pending[-1][1]
            self.assertEqual(current['localization_status'], 'current_edge_pose')
            self.assertTrue(current['pose_independently_observed'])
            self.assertTrue(current['partial_occlusion'])
            self.assertAlmostEqual(vision._shape_reference['shape_observed_time_s'], .4)
            self.assertEqual(vision._shape_reference['source'], 'current_edge_pose')
            np.testing.assert_allclose(current['velocity_m_s'], [0., .15, 0.], atol=1e-10)
            for tick in range(5, 8):
                vision.update(tick*.1)
        self.assertEqual(vision._pending[-1][1]['velocity_source'], 'retained_current_edge_pose_fit')
        self.assertAlmostEqual(vision._shape_reference['shape_observed_time_s'], .4)
        # Isolate the shape TTL from the shorter last-observation age limit.
        vision._shape_reference['capture_time_s'] = 1.2
        self.assertIsNotNone(vision._visual_shape_prior(1.3))
        self.assertIsNone(vision._visual_shape_prior(1.41))

    def test_track_break_clears_edge_confirmation_and_old_velocity_samples(self):
        model, data = make_scene()
        vision = ConveyorVision(model, data)
        self.addCleanup(vision.close)
        detections = [self.detection(tick, partial=tick >= 3, candidate=tick >= 3,
                                     offset=.04 if tick == 4 else 0.) for tick in range(5)]
        with patch.object(vision, '_render', return_value=(np.zeros((240, 320, 3), dtype=np.uint8),
                                                        np.ones((240, 320)))), \
                patch('g1_move.conveyor_vision.detect_orange_cube', side_effect=detections):
            for tick in range(5):
                vision.update(tick*.1)
        current = vision._pending[-1][1]
        self.assertEqual(current['edge_pose_confirmations'], 0)
        self.assertFalse(current['pose_independently_observed'])
        self.assertFalse(current['velocity_update_allowed'])
        self.assertFalse(current['track_confirmed'])
        self.assertEqual(len(vision._edge_pose_history), 0)
        self.assertEqual(len(vision._full_history), 0)
        self.assertIsNone(vision._reliable_velocity)
        self.assertAlmostEqual(vision._shape_reference['shape_observed_time_s'], .2)

    def test_isolated_high_rgb_depth_edge_outlier_does_not_expand_top(self):
        # Analytic raster of an upright square top, with the real synthetic
        # camera convention. No MuJoCo model or simulation truth is queried.
        height, width, fovy = 240, 320, 58.
        focal = .5*height/math.tan(math.radians(fovy)/2)
        pitch = math.radians(40.)
        rotation = np.column_stack(([0., -1., 0.],
                                    [math.sin(pitch), 0., math.cos(pitch)],
                                    [-math.cos(pitch), 0., math.sin(pitch)]))
        camera = np.array([.1, 0., 1.04])
        rows, cols = np.indices((height, width))
        rays = np.stack(((cols+.5-width/2)/focal, -(rows+.5-height/2)/focal,
                         -np.ones((height, width))), axis=-1) @ rotation.T
        plane_z = .275
        distances = (plane_z-camera[2])/rays[..., 2]
        points = camera+distances[..., None]*rays
        visible = ((np.abs(points[..., 0]-.75) <= .025)
                   & (np.abs(points[..., 1]) <= .025) & (distances > 0.))
        rgb = np.full((height, width, 3), 70, dtype=np.uint8)
        rgb[visible] = [200, 100, 20]
        depth = np.where(visible, distances, 3.)
        baseline = detect_orange_cube(rgb, depth, camera, rotation, fovy)
        self.assertIsNotNone(baseline)
        pixels = np.column_stack(np.nonzero(visible))
        chosen = pixels[np.argmin(points[visible, 0])]
        bad_depth = depth.copy()
        bad_depth[tuple(chosen)] *= (camera[2]-plane_z-.03)/(camera[2]-plane_z)
        damaged = detect_orange_cube(rgb, bad_depth, camera, rotation, fovy)
        self.assertIsNotNone(damaged, 'One high depth outlier cannot turn a 50 mm face into a 70 mm rectangle')
        self.assertEqual(damaged['localization_status'], 'full_top')
        np.testing.assert_allclose(damaged['position_m'], baseline['position_m'], atol=.002)

    def test_full_square_establishes_center_and_yaw_from_geometry(self):
        for degrees in (0., 17., 44., 78.):
            with self.subTest(yaw=degrees):
                found = localize_cube_top(square_points(yaw=math.radians(degrees)))
                self.assertEqual(found['localization_status'], 'full_top')
                np.testing.assert_allclose(found['position_m'], [.75, 0., .25], atol=1e-9)

    def test_one_sided_cut_uses_outer_edge_not_visible_centroid(self):
        for degrees in (0., 27., 73.):
            yaw = math.radians(degrees)
            top = square_points(yaw=yaw)
            rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                                 [math.sin(yaw), math.cos(yaw)]])
            local = (top[:, :2]-[.75, 0.]) @ rotation
            clipped = top[local[:, 1] < -.002]
            prior = dict(position_m=[.751, -.001, .25], shape_yaw_rad=yaw)
            result = localize_cube_top(clipped, visual_prior=prior)
            self.assertIsNotNone(result)
            self.assertEqual(result['localization_status'], 'partial_top_outer_edges')
            self.assertFalse(result['velocity_update_allowed'])
            self.assertEqual(result['constrained_horizontal_axes'], 2)
            np.testing.assert_allclose(result['position_m'], [.75, 0., .25], atol=1e-9)
            self.assertGreater(np.linalg.norm(clipped[:, :2].mean(0)-[.75, 0.]), .01)

    def test_unobserved_coordinate_and_wrong_reference_are_rejected(self):
        top = square_points()
        prior = dict(position_m=[.75, 0., .25], shape_yaw_rad=0.)
        one_sided = top[top[:, 1] < 0.]
        self.assertIsNone(localize_cube_top(one_sided), 'A clipped face cannot initialize a shape track')
        interior = top[np.abs(top[:, 1]) < .016]
        self.assertIsNone(localize_cube_top(interior, visual_prior=prior),
                          'Neither true y edge is observed; the prior cannot supply that coordinate')
        self.assertIsNone(localize_cube_top(one_sided, visual_prior={**prior, 'position_m': [.75, .02, .25]}))
        self.assertIsNone(localize_cube_top(one_sided, visual_prior={**prior, 'position_m': [.75, 0., .28]}))

    def test_rendered_depth_with_synthetic_partial_rgb_cut_recovers_center(self):
        model, data = make_scene()
        vision = ConveyorVision(model, data)
        self.addCleanup(vision.close)
        rgb, depth = vision._render()
        camera = vision.camera_id
        position = data.cam_xpos[camera].copy()
        rotation = data.cam_xmat[camera].reshape(3, 3).copy()
        fovy = model.cam_fovy[camera]
        full = detect_orange_cube(rgb, depth, position, rotation, fovy)
        self.assertEqual(full['localization_status'], 'full_top')
        rows, cols = np.indices(depth.shape)
        focal = .5*vision.height/math.tan(math.radians(fovy)/2)
        points = np.stack(((cols+.5-vision.width/2)*depth/focal,
                           -(rows+.5-vision.height/2)*depth/focal, -depth), axis=-1) @ rotation.T+position
        clipped = rgb.copy()
        clipped[points[..., 1] > -.002] = [70, 70, 70]
        prior = dict(position_m=full['position_m'], shape_yaw_rad=full['shape_yaw_rad'])
        self.assertIsNone(detect_orange_cube(clipped, depth, position, rotation, fovy))
        found = detect_orange_cube(clipped, depth, position, rotation, fovy, visual_prior=prior)
        self.assertEqual(found['localization_status'], 'partial_top_outer_edges')
        np.testing.assert_allclose(found['position_m'], [.75, 0., .25], atol=.003)

    def test_partial_frames_do_not_rewrite_full_face_velocity(self):
        model, data = make_scene()
        vision = ConveyorVision(model, data)
        self.addCleanup(vision.close)
        detections = []
        for tick in range(7):
            # Full frames establish 0.15 m/s. The partial measurements have
            # alternating submillimetre raster error; their slope is not used.
            partial = tick >= 3
            point = [.75, .015*tick+(.001 if tick % 2 else -.001) * partial, .25]
            detections.append(dict(position_m=point, confidence=.9, pixel_count=100,
                bbox_xyxy=[100, 100, 110, 110], shape_yaw_rad=0.,
                localization_status='partial_top_outer_edges' if partial else 'full_top',
                velocity_update_allowed=not partial))
        with patch.object(vision, '_render', return_value=(np.zeros((240, 320, 3), dtype=np.uint8),
                                                        np.ones((240, 320)))), \
                patch('g1_move.conveyor_vision.detect_orange_cube', side_effect=detections):
            for tick in range(7):
                vision.update(tick*.1)
        observation = vision.observation(.6)
        self.assertTrue(observation['track_confirmed'])
        self.assertEqual(observation['velocity_source'], 'retained_full_top_fit')
        np.testing.assert_allclose(observation['velocity_m_s'], [0., .15, 0.], atol=1e-10)
        self.assertEqual(observation['velocity_sample_count'], 3)
        self.assertGreater(observation['position_residual_m'], 0.)
        self.assertIsNotNone(vision._visual_shape_prior(.7))
        self.assertIsNone(vision._visual_shape_prior(1.21), 'Full-shape/velocity reference cannot persist indefinitely')
        vision.reset()
        self.assertIsNone(vision._visual_shape_prior(0.))


if __name__ == '__main__':
    unittest.main()
