"""Check actual MJCF attachment without robot transport; run in the MuJoCo env."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'requires existing MuJoCo environment')
class HandMountPreviewTests(unittest.TestCase):
    def test_confirmed_hand_clocking_preserves_wrist_and_measured_angles(self):
        import mujoco
        from g1_move.control_model import MujocoScene
        scene = MujocoScene(ROOT)
        original = mujoco.MjModel.from_xml_path(str(scene.source))
        original_data = mujoco.MjData(original)
        positions = dict(scene.initial)
        positions.update(left_wrist_roll_joint=-.1325, left_wrist_pitch_joint=-.0167,
                         left_wrist_yaw_joint=-.1682, right_wrist_roll_joint=.1403,
                         right_wrist_pitch_joint=.0732, right_wrist_yaw_joint=-.1614)
        try:
            scene.set_measured_positions(positions)
            scene.render()
            for joint in range(original.njnt):
                name = original.joint(joint).name
                value = positions['lift']/2 if name in ('LZ_mt_Joint', 'LZ_it_Joint') else positions.get(name, 0.)
                original_data.qpos[original.jnt_qposadr[joint]] = value
            mujoco.mj_forward(original, original_data)
            for name, value in positions.items():
                if name != 'lift':
                    self.assertEqual(scene._data.qpos[scene.model.joint(name).qposadr[0]], value)
            for side, cad_center, pivot in (
                    ('left', [.053338623, -.160584267, .103328400], [.0415, .003, 0]),
                    ('right', [.053338622, .060584270, .103328399], [.0415, -.003, 0])):
                wrist = side + '_wrist_yaw_link'
                np.testing.assert_allclose(scene._data.body(wrist).xpos, original_data.body(wrist).xpos, atol=1e-12)
                np.testing.assert_allclose(scene._data.body(wrist).xmat, original_data.body(wrist).xmat, atol=1e-12)
                hand = scene.model.body(side + '_rh56h1_visual')
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, hand.quat)
                rotation = rotation.reshape(3, 3)
                # Independent literal: CAD +X points wrist -Z; fingers -CAD Z still wrist +X.
                np.testing.assert_allclose(rotation, [[0,0,-1],[0,-1,0],[-1,0,0]], atol=1e-12)
                np.testing.assert_allclose(rotation @ cad_center + hand.pos, pivot, atol=1e-8)
            self.assertFalse(scene.metadata['mount_verified'])
        finally:
            scene.close()


if __name__ == '__main__':
    unittest.main()
