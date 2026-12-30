"""Real rendered RGB-D visibility, latency, and measurement-only tracking."""
import math
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from g1_move.control_model import mujoco
from g1_move.conveyor_vision import (CAMERA_NAME, ConveyorVision,
                                   add_robot_camera, largest_component)


def make_scene(*, bearing=0., occluder=False, extra_green=False):
    xml = ET.fromstring('''<mujoco>
      <visual><global offwidth="320" offheight="240"/></visual>
      <worldbody><light pos="0 0 3"/>
        <geom type="plane" size="2 2 .1" rgba=".4 .4 .4 1"/>
        <body name="head_link" pos="0 0 .55">
          <joint name="yaw" axis="0 0 1"/>
          <geom type="sphere" size=".05" mass="1"/>
        </body>
        <body name="object" pos=".75 0 .25"><freejoint name="object_joint"/>
          <geom name="object_surface" type="box" size=".025 .025 .025"
                rgba=".95 .45 .08 1" group="2"/>
        </body>
      </worldbody></mujoco>''')
    if occluder:
        ET.SubElement(xml.find('worldbody'), 'geom', type='box',
                      pos='.44 0 .65', size='.05 .15 .25', rgba='.5 .5 .5 1', group='1')
    if extra_green:
        ET.SubElement(xml.find('worldbody'), 'geom', name='green_surface', type='box',
                      pos='.75 .11 .25', size='.025 .025 .025', rgba='.10 .85 .10 1', group='2')
    add_robot_camera(xml)
    add_robot_camera(xml)
    assert len(xml.findall(f'.//camera[@name="{CAMERA_NAME}"]')) == 1
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
    data = mujoco.MjData(model)
    address = int(model.jnt_qposadr[model.joint('object_joint').id])
    data.qpos[address:address+3] = [.75*math.cos(bearing), .75*math.sin(bearing), .25]
    mujoco.mj_forward(model, data)
    return model, data, address


class VisionTests(unittest.TestCase):
    def test_two_visible_cubes_yellow_first_and_locked_green_until_reset(self):
        model, data, address = make_scene(extra_green=True)
        model.geom(0).group = 2
        vision = ConveyorVision(model, data)
        try:
            for tick in range(4):
                vision.update(tick*.1)
            self.assertEqual(vision.observation(.3)['object_color'], 'yellow')
            data.qpos[address] = -1.  # Move only the yellow cube out of the field of view.
            mujoco.mj_forward(model, data)
            for tick in range(4, 9):
                vision.update(tick*.1)
            green = vision.observation(.8)
            self.assertTrue(green['track_confirmed'])
            self.assertEqual(green['object_color'], 'green')
            vision.lock_target_color(green['object_color'])
            data.qpos[address] = .75
            mujoco.mj_forward(model, data)
            for tick in range(9, 13):
                vision.update(tick*.1)
            self.assertEqual(vision.observation(1.2)['object_color'], 'green')
            vision.reset()
            for tick in range(4):
                vision.update(tick*.1)
            self.assertEqual(vision.observation(.3)['object_color'], 'yellow')
        finally:
            vision.close()

    def test_largest_component_ignores_small_isolated_pixels(self):
        mask = np.zeros((12, 12), dtype=bool)
        mask[1:4, 1:5] = True
        mask[8, 8] = True
        pixels = largest_component(mask)
        self.assertEqual(len(pixels), 12)
        self.assertTrue((pixels < 5).all())

    def test_actual_depth_backprojection_latency_and_three_frame_confirmation(self):
        model, data, _ = make_scene()
        vision = ConveyorVision(model, data)
        try:
            vision.update(0.)
            self.assertIsNone(vision.observation(0.))
            self.assertIsNone(vision.frame(), 'Preview must wait for the same delivery as its detection')
            self.assertIsNone(vision.raw_capture())
            self.assertIsNone(vision.snapshot(0.)['robot_camera_pose'])
            self.assertIsNone(vision.snapshot(0.)['frame_capture_time_s'])
            self.assertEqual(vision.snapshot(0.)['detections'], 0)
            vision.update(.1)
            first = vision.observation(.1)
            self.assertFalse(first['track_confirmed'])
            self.assertAlmostEqual(first['capture_time_s'], 0.)
            self.assertEqual(vision.snapshot(.1)['frame_capture_time_s'], first['capture_time_s'])
            raw = vision.raw_capture()
            self.assertEqual(raw['capture_time_s'], first['capture_time_s'])
            self.assertEqual(raw['rgb'].shape, (240, 320, 3))
            self.assertEqual(raw['depth'].shape, (240, 320))
            self.assertEqual(raw['camera_rotation'].shape, (3, 3))
            raw['depth'][:] = -123.
            self.assertTrue(np.all(vision.raw_capture()['depth'] >= 0.))
            vision.update(.2)
            self.assertFalse(vision.observation(.2)['track_confirmed'])
            vision.update(.3)
            observation = vision.observation(.3)
            self.assertTrue(observation['track_confirmed'])
            np.testing.assert_allclose(observation['position_m'], [.75, 0, .25], atol=.004)
            self.assertAlmostEqual(observation['age_s'], .1)
            self.assertEqual(vision.snapshot(.3)['frame_capture_time_s'], observation['capture_time_s'])
            self.assertEqual(vision.raw_capture()['capture_time_s'], observation['capture_time_s'])
            self.assertTrue(vision.frame().startswith(b'\xff\xd8'))
            self.assertIsNone(vision.observation(.51), 'Old position must expire without new camera frames')
        finally:
            vision.close()

    def test_velocity_is_estimated_from_successive_images(self):
        model, data, address = make_scene()
        vision = ConveyorVision(model, data)
        try:
            for tick in range(9):
                now = tick*.1
                data.qpos[address+1] = .15*now
                mujoco.mj_forward(model, data)
                vision.update(now)
            observation = vision.observation(.8)
            self.assertTrue(observation['track_confirmed'])
            np.testing.assert_allclose(observation['velocity_m_s'], [0, .15, 0], atol=.018)
            # Reversing image motion reverses estimated velocity with no
            # direction or conveyor-speed input to the vision module.
            for tick in range(9, 17):
                now = tick*.1
                data.qpos[address+1] = .12-.15*(now-.8)
                mujoco.mj_forward(model, data)
                vision.update(now)
            np.testing.assert_allclose(vision.observation(1.6)['velocity_m_s'], [0, -.15, 0], atol=.018)
        finally:
            vision.close()

    def test_waist_turn_changes_visibility_for_both_sides(self):
        for bearing in (-1., 1.):
            with self.subTest(bearing=bearing):
                model, data, _ = make_scene(bearing=bearing)
                vision = ConveyorVision(model, data)
                try:
                    for now in (0., .1, .2, .3):
                        vision.update(now)
                    self.assertIsNone(vision.observation(.3), 'Object starts outside head camera field of view')
                    data.qpos[model.jnt_qposadr[model.joint('yaw').id]] = bearing
                    mujoco.mj_forward(model, data)
                    for now in (.4, .5, .6, .7):
                        vision.update(now)
                    observation = vision.observation(.7)
                    self.assertTrue(observation['track_confirmed'])
                    np.testing.assert_allclose(observation['position_m'],
                                               [.75*math.cos(bearing), .75*math.sin(bearing), .25], atol=.005)
                finally:
                    vision.close()

    def test_real_occlusion_prevents_detection(self):
        model, data, _ = make_scene(occluder=True)
        vision = ConveyorVision(model, data)
        try:
            for now in (0., .1, .2, .3):
                vision.update(now)
            self.assertIsNone(vision.observation(.3))
            self.assertEqual(vision.snapshot(.3)['detections'], 0)
        finally:
            vision.close()

    def test_geometry_without_rgb_signature_is_not_detected(self):
        model, data, _ = make_scene()
        model.geom('object_surface').rgba[:] = [.5, .5, .5, 1.]
        vision = ConveyorVision(model, data)
        try:
            for now in (0., .1, .2, .3):
                vision.update(now)
            self.assertIsNone(vision.observation(.3), 'Knowing a cube exists in the world is not a detection')
        finally:
            vision.close()

    def test_green_cube_is_detected_and_color_change_starts_a_new_track(self):
        model, data, _ = make_scene()
        model.geom(0).group = 2  # Render observed lower support around the cube.
        vision = ConveyorVision(model, data)
        try:
            for now in (0., .1, .2, .3):
                vision.update(now)
            assert vision.observation(.3)['object_color'] == 'yellow'
            assert vision.observation(.3)['track_confirmed']
            model.geom('object_surface').rgba[:] = [.10, .85, .10, 1.]
            for now in (.4, .5):
                vision.update(now)
            first_green = vision.observation(.5)
            assert first_green is not None and first_green['object_color'] == 'green'
            assert not first_green['track_confirmed']
            for now in (.6, .7):
                vision.update(now)
            green = vision.observation(.7)
            assert green['track_confirmed'] and green['object_color'] == 'green'
            np.testing.assert_allclose(green['position_m'], [.75, 0, .25], atol=.004)
        finally:
            vision.close()

    def test_flat_green_square_is_not_a_cube(self):
        model, data, address = make_scene()
        model.geom(0).group = 2
        model.geom('object_surface').rgba[:] = [.10, .85, .10, 1.]
        model.geom('object_surface').size[2] = .001
        data.qpos[address+2] = .001
        mujoco.mj_forward(model, data)
        vision = ConveyorVision(model, data)
        try:
            for now in (0., .1, .2, .3):
                vision.update(now)
            assert vision.observation(.3) is None
        finally:
            vision.close()

    def test_disappearance_invalidates_track_after_sensor_latency(self):
        model, data, _ = make_scene()
        vision = ConveyorVision(model, data)
        try:
            for now in (0., .1, .2, .3):
                vision.update(now)
            self.assertTrue(vision.observation(.3)['track_confirmed'])
            model.geom('object_surface').group = 3
            mujoco.mj_forward(model, data)
            vision.update(.4)
            self.assertIsNotNone(vision.observation(.4), 'Previous acquired frame is still arriving')
            self.assertAlmostEqual(vision.snapshot(.4)['frame_capture_time_s'], .3)
            visible_frame = vision.frame()
            vision.update(.5)
            self.assertIsNone(vision.observation(.5))
            self.assertAlmostEqual(vision.snapshot(.5)['frame_capture_time_s'], .4)
            self.assertNotEqual(vision.frame(), visible_frame, 'SEARCHING image and missing observation arrive together')
            self.assertEqual(vision.snapshot(.5)['status'], 'searching')
            model.geom('object_surface').group = 2
            mujoco.mj_forward(model, data)
            vision.update(.6)
            vision.update(.7)
            self.assertFalse(vision.observation(.7)['track_confirmed'], 'Reappearance must confirm again')
        finally:
            vision.close()

    def test_skipped_time_does_not_invent_frames_and_reset_clears_history(self):
        model, data, _ = make_scene()
        vision = ConveyorVision(model, data)
        try:
            vision.update(0.)
            vision.update(3.)
            self.assertEqual(vision.snapshot(3.)['captured_frame_count'], 2)
            self.assertEqual(vision.snapshot(3.)['frame_count'], 1)
            self.assertIsNone(vision.observation(3.))
            with self.assertRaises(ValueError):
                vision.update(2.)
            vision.reset()
            self.assertIsNone(vision.observation(0.))
            self.assertIsNone(vision.frame())
            vision.update(0.)
            self.assertEqual(vision.snapshot(0.)['captured_frame_count'], 1)
            self.assertEqual(vision.snapshot(0.)['frame_count'], 0)
        finally:
            vision.close()


if __name__ == '__main__':
    unittest.main()
