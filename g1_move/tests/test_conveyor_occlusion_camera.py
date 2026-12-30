"""Small RGB-D scenes for conservative robot-hand occlusion evidence.

These scenes test the sensor interface, not a physical hand or full robot.
"""
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from g1_move.control_model import mujoco
from g1_move.conveyor_vision import ConveyorVision, add_robot_camera


def make_scene():
    # A tiny convex mesh substitutes for a known robot hand CAD component. The
    # target is hidden by this mesh along the head-camera line of sight.
    vertices = ' '.join(str(value) for x in (-.05, .05)
                        for y in (-.12, .12) for z in (-.15, .15)
                        for value in (x, y, z))
    xml = ET.fromstring(f'''<mujoco>
      <visual><global offwidth="320" offheight="240"/></visual>
      <asset><mesh name="hand_mesh" vertex="{vertices}"/></asset>
      <worldbody><light pos="0 0 3"/>
        <body name="head_link" pos="0 0 .55">
          <geom type="sphere" size=".05"/>
        </body>
        <body name="hand" pos=".425 0 .645"><freejoint name="hand_joint"/>
          <geom name="left_h1_cad_part_00" type="mesh" mesh="hand_mesh"
                rgba=".5 .5 .5 1" group="1"/>
        </body>
        <body name="object" pos=".75 0 .25"><freejoint name="object_joint"/>
          <geom name="object_surface" type="box" size=".025 .025 .025"
                rgba=".95 .45 .08 1" group="2"/>
        </body>
        <geom name="unknown_foreground" type="box" pos=".30 0 .80"
              size=".04 .14 .16" rgba=".5 .5 .5 1" group="3"/>
      </worldbody></mujoco>''')
    add_robot_camera(xml)
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def reference(**overrides):
    result = dict(position_m=[.75, 0., .25], velocity_m_s=[0., 0., 0.],
                  capture_time_s=0., track_confirmed=True)
    result.update(overrides)
    return result


class OcclusionCameraTests(unittest.TestCase):
    def setUp(self):
        self.model, self.data = make_scene()
        self.vision = ConveyorVision(self.model, self.data)
        self.addCleanup(self.vision.close)

    def capture_evidence(self, now_s=0.):
        _, depth = self.vision._render()
        camera = self.vision.camera_id
        return self.vision._capture_self_occlusion(
            depth, self.data.cam_xpos[camera].copy(),
            self.data.cam_xmat[camera].reshape(3, 3).copy(), now_s)

    def test_hand_depth_evidence_image_and_detection_share_delay(self):
        self.vision.set_occlusion_reference(reference())
        self.vision.update(0.)
        pending = self.vision.snapshot(0.)
        self.assertFalse(pending['self_occlusion']['expected'])
        self.assertIsNone(pending['self_occlusion']['capture_time_s'])
        self.assertIsNone(self.vision.frame())

        # Move the hand after acquisition. Delivery must retain the old hand
        # pose/depth evidence instead of reading the current world geometry.
        address = self.model.jnt_qposadr[self.model.joint('hand_joint').id]
        self.data.qpos[address+1] = .7
        mujoco.mj_forward(self.model, self.data)
        self.vision.update(.1)
        delivered = self.vision.snapshot(.1)
        evidence = delivered['self_occlusion']
        self.assertTrue(evidence['expected'])
        self.assertTrue(evidence['target_in_frame'])
        self.assertGreaterEqual(evidence['occluded_fraction'], .35)
        self.assertEqual(evidence['capture_time_s'], delivered['frame_capture_time_s'])
        self.assertEqual(evidence['capture_time_s'], 0.)
        self.assertIsNone(delivered['observation'], 'An occlusion hypothesis is never a detection')
        self.assertTrue(self.vision.frame().startswith(b'\xff\xd8'))

        self.vision.update(.2)
        clear = self.vision.snapshot(.2)
        self.assertFalse(clear['self_occlusion']['expected'])
        self.assertAlmostEqual(clear['self_occlusion']['capture_time_s'], .1)
        self.assertIsNotNone(clear['observation'])
        self.assertFalse(clear['observation']['track_confirmed'])

    def test_unrelated_foreground_cannot_match_known_hand_depth(self):
        self.vision.set_occlusion_reference(reference())
        self.assertTrue(self.capture_evidence()['expected'])
        self.model.geom('unknown_foreground').group = 1
        mujoco.mj_forward(self.model, self.data)
        evidence = self.capture_evidence()
        self.assertFalse(evidence['expected'])
        self.assertGreater(evidence['foreground_hand_rays'], 0)
        self.assertEqual(evidence['matching_hand_rays'], 0)
        self.assertEqual(evidence['reason'], 'insufficient_depth_verified_hand_occlusion')

    def test_reference_validation_horizon_and_fresh_camera_are_independent(self):
        for invalid in (reference(track_confirmed=False),
                        reference(track_confirmed=False, track_associated=1),
                        reference(valid=False),
                        reference(position_m=[float('nan'), 0., .25]),
                        reference(velocity_m_s=[.601, 0., 0.]),
                        reference(max_horizon_s=.09), reference(max_horizon_s=61.),
                        reference(max_horizon_s=float('inf')), reference(capture_time_s=True)):
            with self.subTest(reference=invalid):
                self.vision.set_occlusion_reference(invalid)
                evidence = self.capture_evidence()
                self.assertFalse(evidence['expected'])
                self.assertEqual(evidence['reason'], 'invalid_or_unconfirmed_visual_reference')
        self.vision.set_occlusion_reference(reference())
        self.vision.update(19.9)
        self.vision.update(20.)
        delivered = self.vision.snapshot(20.)['self_occlusion']
        self.assertTrue(delivered['expected'])
        self.assertEqual(delivered['reference_max_horizon_s'], 20.)
        stale = self.vision.snapshot(20.21)['self_occlusion']
        self.assertFalse(stale['expected'])
        self.assertEqual(stale['reason'], 'camera_frame_stale')
        expired = self.capture_evidence(20.01)
        self.assertFalse(expired['expected'])
        self.assertEqual(expired['reason'], 'visual_reference_outside_horizon')
        self.vision.set_occlusion_reference(reference(max_horizon_s=.2))
        self.assertEqual(self.capture_evidence(.21)['reason'], 'visual_reference_outside_horizon')
        self.vision.set_occlusion_reference(reference(capture_time_s=1.))
        self.assertEqual(self.capture_evidence(.1)['reason'], 'visual_reference_outside_horizon')

    def test_controller_association_does_not_promote_sensor_confirmation(self):
        self.vision.set_occlusion_reference(reference(track_confirmed=False, track_associated=True))
        self.vision.update(0.)
        self.vision.update(.1)
        state = self.vision.snapshot(.1)
        self.assertTrue(state['self_occlusion']['expected'])
        self.assertIsNone(state['observation'])
        self.assertEqual(state['detections'], 0)

    def test_target_must_be_fully_in_view_and_hand_must_be_rendered(self):
        self.vision.set_occlusion_reference(reference(position_m=[.75, 2., .25]))
        outside = self.capture_evidence()
        self.assertFalse(outside['expected'])
        self.assertFalse(outside['target_in_frame'])
        self.assertEqual(outside['reason'], 'target_not_fully_in_frame')
        self.vision.set_occlusion_reference(reference())
        self.model.geom('left_h1_cad_part_00').group = 3
        mujoco.mj_forward(self.model, self.data)
        self.assertFalse(self.capture_evidence()['expected'])

    def test_position_is_extrapolated_from_visual_reference_only(self):
        self.vision.set_occlusion_reference(reference(position_m=[.75, -.02, .25],
                                                       velocity_m_s=[0., .1, 0.]))
        # Removing the target must not change a hand-occlusion hypothesis: it
        # explains the missing view but does not prove the object still exists.
        self.model.geom('object_surface').group = 3
        address = self.model.jnt_qposadr[self.model.joint('object_joint').id]
        self.data.qpos[address:address+3] = [-2., 3., 4.]
        mujoco.mj_forward(self.model, self.data)
        evidence = self.capture_evidence(.2)
        self.assertTrue(evidence['expected'])
        np.testing.assert_allclose(evidence['target_position_m'], [.75, 0., .25], atol=1e-12)
        self.vision.set_occlusion_reference(None)
        self.assertEqual(self.capture_evidence(.2)['reason'], 'no_visual_reference')
        self.vision.reset()
        self.assertFalse(self.vision.snapshot(.2)['self_occlusion']['expected'])

    def test_velocity_diagnostics_come_from_observed_fit_residual(self):
        # A deterministic sensor double isolates the estimator; no target pose
        # enters the module. Rendering/depth behavior is covered above.
        points = np.array([[.75, .1*t+noise, .25]
                           for t, noise in zip((0., .1, .2, .3), (0., .002, -.001, .001))])
        detections = [dict(position_m=p.tolist(), confidence=.9, pixel_count=100,
                           bbox_xyxy=[100, 100, 110, 110]) for p in points]
        with patch.object(self.vision, '_render', return_value=(np.zeros((240, 320, 3), dtype=np.uint8),
                                                               np.ones((240, 320)))), \
                patch('g1_move.conveyor_vision.detect_orange_cube', side_effect=detections):
            for now in (0., .1, .2, .3):
                self.vision.update(now)
        observation = self.vision.observation(.3)
        self.assertEqual(observation['velocity_sample_count'], 3)
        self.assertTrue(observation['track_confirmed'])
        times = np.array([0., .1, .2])
        centered = times-times.mean()
        velocity = (centered[:, None]*(points[:3]-points[:3].mean(0))).sum(0)/(centered@centered)
        errors = points[:3]-(points[:3].mean(0)+centered[:, None]*velocity)
        residual = np.sqrt(np.mean(np.sum(errors*errors, axis=1)))
        self.assertAlmostEqual(observation['position_residual_m'], residual)
        self.assertAlmostEqual(observation['velocity_uncertainty_m_s'],
                               max(.02, residual/np.sqrt(centered@centered)))
        self.assertEqual(observation['uncertainty_scope'], 'engineering_residual_not_calibrated')


if __name__ == '__main__':
    unittest.main()
