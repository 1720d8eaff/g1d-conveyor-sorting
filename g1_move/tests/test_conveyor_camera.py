"""Free-view regression checks on the real local MuJoCo assembly."""
import copy
import importlib.util
import io
import os
from pathlib import Path
import threading
import unittest

ROOT = Path(os.environ.get('G1_MOVE_ASSET_ROOT', Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec('mujoco') is not None,
                     'Run camera tests with the existing MuJoCo Python environment')
class ConveyorCameraTests(unittest.TestCase):
    def setUp(self):
        from g1_move.conveyor_sim import _ConveyorScene
        self.scene = _ConveyorScene(ROOT)
        self.addCleanup(self.scene.close)

    def test_pan_rotate_and_close_zoom_change_real_frames_without_joint_motion(self):
        import numpy as np
        from PIL import Image
        camera = {'azimuth': 135., 'elevation': -14., 'distance': 2.65,
                  'lookat': [.1, 0., .63]}
        def image(view):
            return np.array(Image.open(io.BytesIO(self.scene.render(view))), dtype=float)
        baseline = image(camera)
        joints = self.scene._data.qpos.copy()
        for changed in ({'lookat': [.4, .2, .9]}, {'azimuth': 45., 'elevation': 30.},
                        {'distance': .8}):
            with self.subTest(change=changed):
                actual = image({**camera, **changed})
                self.assertEqual(actual.shape, (720, 960, 3))
                self.assertGreater(float(np.mean(np.abs(actual - baseline))), 1.)
                np.testing.assert_array_equal(self.scene._data.qpos, joints)

    def test_invalid_free_camera_is_atomic_and_rejects_nonfinite_values(self):
        self.scene.render({'lookat': [.1, 0., .63]})
        before = copy.deepcopy(self.scene._camera)
        invalid = [
            {'distance': float('nan')}, {'azimuth': float('inf')},
            {'elevation': -float('inf')}, {'distance': True},
            {'lookat': [0., float('nan'), 1.]}, {'lookat': [0., 1.]},
            {'lookat': [0., True, 1.]}, {'lookat': [0., 0., 4.]},
            {'azimuth': 60., 'lookat': [float('inf'), 0., 1.]},
            {'distance': .1}, {'elevation': 90.}, {'unknown': 0.},
        ]
        for camera in invalid:
            with self.subTest(camera=camera):
                with self.assertRaises(ValueError):
                    self.scene.render(camera)
                self.assertEqual(self.scene._camera, before)

    def test_renderer_remains_owned_by_creating_thread(self):
        self.scene.render({'lookat': [.1, 0., .63]})
        errors = []
        def other_thread():
            for operation in (self.scene.render, self.scene.close):
                try:
                    operation()
                except RuntimeError as error:
                    errors.append(str(error))
        worker = threading.Thread(target=other_thread)
        worker.start()
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(errors), 2)
        self.assertTrue(self.scene.render().startswith(b'\xff\xd8'))


if __name__ == '__main__':
    unittest.main()
