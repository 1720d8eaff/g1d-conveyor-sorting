"""Behavior checks using the real local MuJoCo assembly (no robot transport)."""
import importlib.util
import json
import os
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(os.environ.get('G1_MOVE_ASSET_ROOT', Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec('mujoco') is not None,
                     'Run real-model tests with the existing MuJoCo Python environment')
class ConveyorTests(unittest.TestCase):
    def setUp(self):
        from g1_move.conveyor_sim import ConveyorSimulation
        self.sim = ConveyorSimulation(ROOT)
        self.addCleanup(self.sim.close)

    def test_column_raise_moves_robot_relative_to_fixed_world_tables(self):
        baseline = self.sim.reset({'column_raise_m': .15})['geometry']
        baseline_surface = baseline['belt_surface_height_m']
        baseline_shoulder = baseline['initial_shoulder_position_m'][2]
        baseline_boxes = [box['position'] for box in baseline['boxes']]
        for column, shoulder_shift in ((.10, -.05), (.20, .05)):
            with self.subTest(column_raise_m=column):
                geometry = self.sim.reset({'column_raise_m': column})['geometry']
                self.assertAlmostEqual(geometry['initial_shoulder_position_m'][2],
                                       baseline_shoulder + shoulder_shift, places=9)
                self.assertAlmostEqual(geometry['belt_surface_height_m'], baseline_surface, places=9)
                for expected, actual in zip(baseline_boxes, geometry['boxes']):
                    np.testing.assert_allclose(actual['position'], expected, atol=1e-9, rtol=0)

    def test_mutable_world_geometry_rotations_match_collision_boxes_and_held_cube(self):
        from g1_move.conveyor_sim import _quat_rotation
        for box in self.sim.boxes:
            geom = self.sim.model.geom('conveyor_' + box['name'])
            np.testing.assert_allclose(self.sim.data.geom_xmat[geom.id].reshape(3, 3),
                                       _quat_rotation(box['quaternion_xyzw']), atol=1e-12)
        cube = self.sim.model.geom('conveyor_conveyor_cube')
        cube.quat[:] = [np.cos(.3), np.sin(.3), 0., 0.]
        self.sim._forward()
        np.testing.assert_allclose(self.sim.data.geom_xmat[cube.id].reshape(3, 3),
                                   _quat_rotation([np.sin(.3), 0., 0., np.cos(.3)]), atol=1e-12)

    def test_shoulder_gap_and_world_tables_stay_fixed_while_waist_moves(self):
        state = self.sim.snapshot()
        geometry = state['geometry']
        shoulder = np.array(geometry['initial_shoulder_position_m'])
        edge = np.array(geometry['belt_near_edge_position_m'])
        normal = np.array(geometry['belt_normal_world'])
        self.assertAlmostEqual(float((edge - shoulder) @ normal), .25, places=9)
        before = geometry['boxes']
        for _ in range(50):
            state = self.sim.step()
        self.assertEqual(before, state['geometry']['boxes'])

    def test_cube_advances_by_fixed_simulation_time_and_reset_replays(self):
        before = self.sim.snapshot()
        for _ in range(100):
            after = self.sim.step()
        self.assertAlmostEqual(after['time_s'], 1., places=9)
        self.assertAlmostEqual(float(np.linalg.norm(np.array(after['cube_position_m']) - before['cube_position_m'])), .04, places=8)
        reset = self.sim.reset()
        self.assertEqual(reset['cube_position_m'], before['cube_position_m'])
        self.assertEqual(reset['joint_positions'], before['joint_positions'])
        self.assertEqual(reset['time_s'], 0)

    def test_active_motion_respects_velocity_and_session_displacement_caps(self):
        start = previous = self.sim.snapshot()['joint_positions']
        for _ in range(250):
            state = self.sim.step()
            for name, value in state['joint_positions'].items():
                cap = .075 if name == 'torso_Joint' else .15
                self.assertLessEqual(abs(value - previous[name]), cap * .01 + 1e-9)
                self.assertLessEqual(abs(value - start[name]), (.25 if name == 'torso_Joint' else .6) + 1e-9)
            previous = state['joint_positions']
        self.assertFalse(state['hardware_enabled'])
        self.assertFalse(state['physical_grasp_verified'])
        json.dumps(state, allow_nan=False)

    def test_modes_start_identically_and_invalid_configuration_is_atomic(self):
        initial = self.sim.snapshot()
        fixed = self.sim.reset({'mode': 'fixed'})
        self.assertEqual(fixed['joint_positions'], initial['joint_positions'])
        self.assertEqual(fixed['target_position_m'], initial['target_position_m'])
        for bad in ({'direction': 0}, {'lane_offset_m': .2}, {'belt_speed_m_s': float('nan')}, {'mode': 'hardware'}):
            with self.assertRaises(ValueError):
                self.sim.reset(bad)
            self.assertEqual(self.sim.snapshot()['config'], fixed['config'])
        with self.assertRaises(ValueError):
            self.sim.step(.02)

    def test_nearby_proxy_is_avoided_without_suppressing_collision_pair(self):
        for _ in range(500):
            state = self.sim.step()
        self.assertEqual(state['status'], 'running')
        self.assertTrue(state['collision']['passed'])
        self.assertGreater(state['summary']['collision_avoidance_ticks'], 0)

    def test_time_limit_does_not_claim_full_belt_passage(self):
        self.sim.reset({'belt_speed_m_s': .02})
        for _ in range(2500):
            state = self.sim.step()
        self.assertEqual(state['status'], 'finished')
        self.assertFalse(state['summary']['completed_passage'])
        self.assertEqual(state['terminal_reason'], 'time_limit')

    def test_unreachable_initial_target_is_blocked_and_blocked_steps_freeze(self):
        state = self.sim.reset({'shoulder_gap_m': .8})
        self.assertEqual(state['status'], 'blocked')
        self.assertGreater(state['position_error_m'], .03)
        self.assertFalse(state['preparation']['target_reached'])
        after = self.sim.step()
        self.assertEqual(state['joint_positions'], after['joint_positions'])
        self.assertEqual(after['time_s'], 0)

    def test_approach_collision_is_exposed_and_never_claims_grasp(self):
        state = self.sim.reset({'phase': 'approach'})
        self.assertEqual(state['status'], 'blocked')
        self.assertFalse(state['collision']['passed'])
        self.assertTrue(state['collision']['world_collisions'])
        self.assertFalse(state['physical_grasp_verified'])

    def test_coordinated_heading_accounts_for_belt_velocity_from_start(self):
        for _ in range(50):
            state = self.sim.step()
        self.assertLess(state['waist_angle_rad'], 0.)


if __name__ == '__main__':
    unittest.main()
