"""Contact-model contract tests; offline estimates, never hardware acceptance."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from g1_move.control_model import mujoco
from g1_move.rh56h1_physics import Rh56H1Physics

ROOT = Path(__file__).resolve().parents[1]
# FK of the previous accepted offline 50-mm cube pose, not measured hardware.
PALM = np.array([.3438130845714218, .18898008762798557, .7652746775477144])
PALM_Q = [.5118403677716807, -.34660358795355406, -.3931286726566834, .6806873272452394]
CUBE = [.39388975155970574, .23603508491643213, .8595089999999999]
CUBE_Q = [.9983184714677967, 0., 0., .057967486802535]
BOXES = [dict(name='work_table', position=[.421320137636166, .0006278337118519274, .7995089999999998],
              size=[.2, 1., .07], quaternion_xyzw=[0., 0., .057967486802535, .9983184714677967])]
BELT_AXIS = np.array([.11574002563907285, -.993279540947596, 0.])


def make_physics(*, far=False, speed=0.):
    physics = Rh56H1Physics(ROOT)
    palm = PALM + [0., 0., 1.] if far else PALM
    physics.reset(palm_position=palm, palm_quaternion=PALM_Q, cube_position=CUBE,
                  cube_quaternion=CUBE_Q, belt_geometry=BOXES, belt_velocity=BELT_AXIS * speed)
    return physics, palm


class Rh56H1PhysicsTests(unittest.TestCase):
    def test_six_real_actuators_and_cad_mass_inertia(self):
        physics, _ = make_physics()
        self.assertEqual(physics.model.nu, 6)
        self.assertEqual(len(physics.joint_names), 10)
        self.assertAlmostEqual(sum(physics.model.body_mass) - 1000. - .05, .470, places=10)
        bodies = [i for i in range(physics.model.nbody) if physics.model.body(i).name.startswith('left_')]
        self.assertTrue(np.all(physics.model.body_inertia[bodies] > 0.))
        cube = int(physics.model.body('cube').id)
        for index in range(physics.model.neq):
            if physics.model.eq_type[index] == mujoco.mjtEq.mjEQ_WELD:
                self.assertNotIn(cube, [physics.model.eq_obj1id[index], physics.model.eq_obj2id[index]])
        snapshot = physics.snapshot()
        self.assertIsNone(snapshot['manufacturer_joint_count'])
        self.assertEqual(snapshot['manufacturer_joint_count_sources'], {'website': 11, 'manual_v1_2': 12})
        self.assertFalse(snapshot['cube_attachment'])
        json.dumps(snapshot)

    def test_atomic_commands_and_unsupported_force_channel(self):
        physics, _ = make_physics()
        before = physics.snapshot()
        with self.assertRaises(ValueError):
            physics.set_command(angles=[1491, 1491, 1307, 1307, 1235, 880], forces=[800] * 6)
        self.assertEqual(physics.snapshot()['angles_command'], before['angles_command'])
        with self.assertRaises(ValueError):
            physics.set_command(angles=[1491, 1491, 100, 1307, 1235, 880])
        self.assertEqual(physics.snapshot()['angles_command'], before['angles_command'])
        physics.set_command(angles=[-1, -1, 1307, 1307, 1235, -1], forces=[800] * 5 + [None])
        self.assertEqual(physics.snapshot()['angles_command'], [1491, 1491, 1307, 1307, 1235, 880])
        self.assertIsNone(physics.snapshot()['force_g'][5])
        self.assertEqual(physics.snapshot()['current_ma'], [None] * 6)

    def test_contact_lift_and_release_drop_with_distinct_feedback(self):
        physics, palm = make_physics()
        for index in range(300):
            time = index * .01
            if index == 10:
                physics.set_command(angles=[1491, 1491, 1307, 1307, 1235, 880])
            state = physics.step(.01, palm_position=palm + [0., 0., .05 * np.clip(time - 1., 0., 1.)], palm_quaternion=PALM_Q)
        self.assertGreater(state['cube_lift_m'], .045)
        self.assertLess(state['cube_lift_m'], .06)
        self.assertTrue(state['contact_hold_ready'])
        self.assertLess(state['relative_speed_m_s'], .02)
        self.assertLess(state['relative_slip_m'], .01)
        self.assertGreater(len(state['contacts']), 0)
        self.assertNotEqual(state['angles_actual'][2:5], state['angles_command'][2:5])
        physics.set_command(angles=[1491, 1491, 1491, 1491, 1350, 880])
        for _ in range(150):
            state = physics.step(.01, palm_position=palm + [0., 0., .05], palm_quaternion=PALM_Q)
        self.assertLess(state['cube_lift_m'], .005)
        self.assertFalse(state['contact_hold_ready'])

    def test_belt_friction_carries_free_cube_at_speed_bounds(self):
        for speed in (.02, .2):
            with self.subTest(speed=speed):
                physics, palm = make_physics(far=True, speed=speed)
                initial_qpos = physics.data.qpos.copy()
                for _ in range(50):
                    state = physics.step(.01, palm_position=palm, palm_quaternion=PALM_Q, belt_velocity=BELT_AXIS * speed)
                travel = float(np.dot(np.asarray(state['cube_position_m']) - CUBE, BELT_AXIS))
                self.assertAlmostEqual(travel, .5 * speed, delta=.002)
                self.assertTrue(state['supported_by_belt'])
                self.assertFalse(np.array_equal(initial_qpos, physics.data.qpos))
                self.assertFalse(state['contact_hold_ready'])

    def test_ring_little_and_thumb_rotation_are_independent(self):
        physics, palm = make_physics(far=True)
        physics.set_command(angles=[1350, 1400, -1, -1, -1, 1000])
        for _ in range(100):
            state = physics.step(.01, palm_position=palm, palm_quaternion=PALM_Q)
        joints = state['joint_positions']
        self.assertGreater(joints['left_h1_ring_proximal'], .1)
        self.assertGreater(joints['left_h1_little_proximal'], .1)
        self.assertGreater(joints['left_h1_thumb_abduction'], .1)
        self.assertLess(abs(joints['left_h1_index_proximal']), .02)
        physics.set_command(speeds=[0, 0, 0, 0, 0, 0], angles=[1491, 1491, 1307, 1307, 1235, 880])
        setpoint = state['angles_setpoint']
        for _ in range(10):
            state = physics.step(.01, palm_position=palm, palm_quaternion=PALM_Q)
        self.assertEqual(state['angles_setpoint'], setpoint)

    def test_no_bending_motor_effort_does_not_create_a_grasp(self):
        physics, palm = make_physics()
        physics.set_command(angles=[1491, 1491, 1307, 1307, 1235, 880], forces=[0] * 5 + [None])
        for index in range(300):
            state = physics.step(.01, palm_position=palm + [0., 0., .05 * np.clip(index * .01 - 1., 0., 1.)], palm_quaternion=PALM_Q)
        self.assertLess(state['cube_lift_m'], .005)
        self.assertFalse(state['contact_hold_ready'])
        self.assertTrue(all(abs(value) < 1e-12 for value in state['actuator_force_nm'][:5]))

    def test_mujoco_warning_and_nonfinite_state_latch_fault(self):
        physics, palm = make_physics()
        real_step = mujoco.mj_step
        def inject_warning(model, data):
            real_step(model, data)
            warning = int(mujoco.mjtWarning.mjWARN_BADQACC)
            data.warning[warning].number += 1
            data.warning[warning].lastinfo = 3
        with patch('g1_move.rh56h1_physics.mujoco.mj_step', side_effect=inject_warning):
            with self.assertRaisesRegex(RuntimeError, 'BADQACC'):
                physics.step(.01, palm_position=palm, palm_quaternion=PALM_Q)
        self.assertEqual(physics.numerical_fault['warnings']['BADQACC']['last_info'], 3)
        self.assertIsNone(physics.numerical_fault['manufacturer_error_bits'])
        with self.assertRaisesRegex(RuntimeError, 'latched'):
            physics.snapshot()
        with self.assertRaises(RuntimeError):
            physics.step(.01, palm_position=palm, palm_quaternion=PALM_Q)
        physics, palm = make_physics()
        physics.data.qvel[0] = float('nan')
        with self.assertRaisesRegex(RuntimeError, 'qvel'):
            physics.step(.01, palm_position=palm, palm_quaternion=PALM_Q)
        self.assertEqual(physics.numerical_fault['stage'], 'before_step')

    def test_invalid_step_does_not_advance_state(self):
        physics, palm = make_physics()
        before = physics.data.qpos.copy()
        for dt in (0., -.1, True, float('nan'), .101):
            with self.assertRaises(ValueError):
                physics.step(dt, palm_position=palm, palm_quaternion=PALM_Q)
            np.testing.assert_array_equal(physics.data.qpos, before)


if __name__ == '__main__':
    unittest.main()
