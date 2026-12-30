"""Sequence behavior on the real kinematic model; capture logic is a proxy."""
import importlib.util
import json
import os
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(os.environ.get('G1_MOVE_ASSET_ROOT', Path(__file__).resolve().parents[1]))
HAS_MUJOCO = importlib.util.find_spec('mujoco') is not None


@unittest.skipUnless(HAS_MUJOCO, 'Requires existing MuJoCo Python environment')
class CaptureGateTests(unittest.TestCase):
    def test_geometry_timer_cannot_capture_before_visible_hand_is_ready(self):
        from g1_move.conveyor_sequence import CaptureGate
        gate = CaptureGate()
        for _ in range(150):
            self.assertFalse(gate.advance(.01, .005, 3., .01, True, hand_ready=False))
        self.assertEqual(gate.state, 'closing')
        self.assertTrue(gate.advance(.01, .005, 3., .01, True, hand_ready=True))
        gate.reset()
        self.assertFalse(gate.advance(.01, .02, 3., .01, True, hand_ready=True))

    def test_losing_alignment_cancels_closure_and_timer_alone_cannot_capture(self):
        from g1_move.conveyor_sequence import CaptureGate
        gate = CaptureGate()
        for _ in range(40):
            self.assertFalse(gate.advance(.01, .005, 3., .01, True))
        self.assertEqual(gate.state, 'closing')
        self.assertFalse(gate.advance(.01, .02, 3., .01, True))
        self.assertEqual(gate.state, 'attempting')
        for _ in range(100):
            self.assertFalse(gate.advance(.01, .005, 3., .04, True))
        for _ in range(74):
            self.assertFalse(gate.advance(.01, .005, 3., .01, True))
        self.assertTrue(gate.advance(.01, .005, 3., .01, True))

    def test_held_cube_world_check_allows_touch_but_rejects_penetration(self):
        from g1_move.conveyor_sequence import held_cube_world_collisions
        boxes = [dict(name='belt',position=[0,0,0],size=[1,1,.1],quaternion_xyzw=[0,0,0,1])]
        self.assertFalse(held_cube_world_collisions(np.array([0,0,.075]), np.eye(3), boxes))
        self.assertTrue(held_cube_world_collisions(np.array([0,0,.065]), np.eye(3), boxes))
        self.assertFalse(held_cube_world_collisions(np.array([0,0,.125]), np.eye(3), boxes))

    def test_capture_requires_clearance_and_reset_cancels_state(self):
        from g1_move.conveyor_sequence import CaptureGate
        gate = CaptureGate()
        for _ in range(100):
            self.assertFalse(gate.advance(.01, .001, 0., 0., False))
        for _ in range(75):
            gate.advance(.01, .001, 0., 0., True)
        self.assertEqual(gate.state, 'captured_proxy')
        gate.reset()
        self.assertEqual(gate.state, 'attempting')
        self.assertEqual(gate.elapsed_s, 0.)


@unittest.skipUnless(HAS_MUJOCO, 'Requires existing MuJoCo Python environment')
class ConveyorSequenceTests(unittest.TestCase):
    def setUp(self):
        from g1_move.conveyor_sequence import ConveyorSequence
        self.sim = ConveyorSequence(ROOT)
        self.addCleanup(self.sim.close)

    def test_original_h1_geometry_has_visible_left_fingers_and_reset_opens_them(self):
        state = self.sim.snapshot()
        self.assertTrue(state['capture']['hand_articulation_available'])
        self.assertEqual(state['hand']['close_fraction'], 0.)
        self.assertFalse(state['hand_model']['kinematics_verified'])
        self.assertIn('RH56H1', state['hand_model']['name'])
        self.assertTrue(state['hand_model']['original_cad_preserved'])
        fingers = {n:state['joint_positions'][n] for n in self.sim.hand_model.joint_names}
        self.assertGreater(len(fingers), 0)
        self.assertTrue(all(n.startswith('left_') for n in fingers))
        self.sim.hand_action.advance(.01, closing_allowed=True)
        reset = self.sim.reset()
        self.assertEqual(reset['hand']['close_fraction'], 0.)
        self.assertFalse(reset['hand']['ready_to_capture'])
        self.assertEqual({n:reset['joint_positions'][n] for n in fingers}, fingers)

    def test_natural_down_initial_state_is_original_taught_start_and_right_mirror(self):
        state = self.sim.snapshot()
        taught = json.loads((ROOT / 'config/conveyor_taught_trajectory.json').read_text())
        self.assertEqual(state['stage'], 'natural')
        left = [state['joint_positions'][n] for n in taught['joint_names']]
        np.testing.assert_allclose(left, taught['points'][0]['positions_rad'], atol=1e-12)
        signs = [1,-1,-1,1,-1,1,-1]
        for name, q, sign in zip(taught['joint_names'], left, signs):
            self.assertAlmostEqual(state['joint_positions'][name.replace('left_', 'right_')], q*sign)
        self.assertFalse(state['physical_grasp_verified'])
        self.assertFalse(state['contact_dynamics_enabled'])
        self.assertFalse(state['collision']['passed'])
        self.assertFalse(state['collision']['motion_blocked'])
        self.assertGreater(len(state['collision']['baseline_allowance']['pairs']), 0)
        self.assertIn('narrowphase',state['collision'])
        self.assertLess(len(state['collision']['motion_self_collisions']),len(state['collision']['self_collisions']))
        json.dumps(state, allow_nan=False)

    def test_complete_preparation_replays_taught_endpoint_before_belt_moves(self):
        state = self.sim.snapshot()
        self.assertEqual(state['preparation']['speed_scale'],5)
        self.assertEqual(state['preparation']['duration_s'],8.69)
        self.assertEqual(state['limits']['preparation_arm_speed_rad_s'],.75)
        cube = state['cube_position_m']
        right = {n:v for n,v in state['joint_positions'].items() if n.startswith('right_')}
        previous = state['joint_positions']
        observed = set()
        for _ in range(state['max_episode_steps']):
            state = self.sim.step()
            observed.add(state['stage'])
            self.assertNotEqual(state['status'], 'blocked', state.get('block_reason'))
            for n,v in right.items():
                self.assertEqual(state['joint_positions'][n], v)
            for n,v in state['joint_positions'].items():
                self.assertLessEqual(abs(v-previous[n]), .75*.01+1e-9)
            previous = state['joint_positions']
            self.assertEqual(state['cube_position_m'], cube)
            self.assertEqual(state['tracking_time_s'], 0.)
            if state['stage'] == 'awaiting_approval':
                break
        self.assertIn('preparing', observed)
        self.assertTrue(state['preparation']['target_reached'])
        taught = json.loads((ROOT / 'config/conveyor_taught_trajectory.json').read_text())
        endpoint = [state['joint_positions'][n] for n in taught['joint_names']]
        np.testing.assert_allclose(endpoint, taught['points'][-1]['positions_rad'], atol=1e-12)
        self.assertEqual(state['time_s'], 8.69)
        self.assertEqual(state['status'], 'awaiting_approval')
        self.assertTrue(state['cube_visible'])
        self.assertEqual(state['approval'], {'required':True, 'pending':True, 'approved':False})
        self.assertEqual([event['code'] for event in state['events']], ['reset','preparation_started','awaiting_approval'])
        # Repeated simulation requests cannot bypass the user's stage approval.
        for _ in range(100):
            frozen = self.sim.step()
            self.assertEqual(frozen, state)
        approved = self.sim.approve_tracking()
        self.assertEqual(approved['time_s'], state['time_s'])
        self.assertEqual(approved['tracking_time_s'], 0.)
        self.assertTrue(approved['approval']['approved'])
        self.assertEqual(approved['stage'], 'tracking')
        with self.assertRaises(ValueError):
            self.sim.approve_tracking()
        # The first approved tracking tick moves the belt exactly .4 mm.
        after = self.sim.step()
        self.assertEqual(after['tracking_time_s'], .01)
        self.assertAlmostEqual(np.linalg.norm(np.array(after['cube_position_m'])-cube), .0004, places=8)
        self.assertFalse(after['capture']['captured'])
        self.assertEqual(after['capture']['lift_height_m'], 0.)
        reset = self.sim.reset()
        self.assertFalse(reset['approval']['approved'])
        self.assertFalse(reset['cube_visible'])
        self.assertEqual([event['code'] for event in reset['events']], ['reset'])
        with self.assertRaises(ValueError):
            self.sim.approve_tracking()

    def test_spawn_visibility_approval_and_reverse_belt_end_are_explicit(self):
        state = self.sim.snapshot()
        self.assertFalse(state['cube_visible'])
        self.assertEqual(state['approval'], {'required':True, 'pending':False, 'approved':False})
        with self.assertRaises(ValueError):
            self.sim.approve_tracking()
        for geom in ('conveyor_conveyor_cube','conveyor_target'):
            self.assertEqual(self.sim.model.geom(geom).rgba[3], 0.)
        normal = np.array(state['geometry']['belt_long_axis_world'])
        center = np.array(state['geometry']['belt_center_m'])
        coordinate = (np.array(state['cube_position_m'])-center)@normal
        self.assertAlmostEqual(coordinate, -.475)
        self.assertGreater(state['cube_position_m'][1], center[1])
        self.assertEqual(state['spawn']['entry_side'], 'robot_left')
        self.assertAlmostEqual(state['spawn']['passage_duration_s'], 23.75)
        reverse = self.sim.reset({'direction':-1})
        coordinate = (np.array(reverse['cube_position_m'])-center)@normal
        self.assertAlmostEqual(coordinate, .475)
        self.assertEqual(reverse['spawn']['entry_side'], 'robot_right')
        self.assertFalse(reverse['approval']['approved'])
        self.assertEqual(len(reverse['events']), 1)
        self.assertEqual(reverse['events'][0]['code'], 'reset')

    def test_belt_height_offset_translates_both_tables_once_without_changing_robot(self):
        self.assertEqual(self.sim.snapshot()['config']['belt_height_offset_m'], .085)
        before = self.sim.reset({'belt_height_offset_m':0.})
        raised = self.sim.reset({'belt_height_offset_m':.055})
        self.assertEqual(raised['joint_positions'], before['joint_positions'])
        self.assertAlmostEqual(raised['geometry']['belt_surface_height_m']-before['geometry']['belt_surface_height_m'], .055)
        for old,new in zip(before['geometry']['boxes'],raised['geometry']['boxes']):
            np.testing.assert_allclose(np.array(new['position'])-old['position'], [0,0,.055], atol=1e-12)
        raised_again = self.sim.reset({'belt_height_offset_m':.1})
        self.assertAlmostEqual(raised_again['geometry']['belt_surface_height_m']-before['geometry']['belt_surface_height_m'], .1)
        for bad in (float('nan'), .21, -.21, True):
            with self.assertRaises(ValueError):
                self.sim.reset({'belt_height_offset_m':bad})
            self.assertEqual(self.sim.snapshot()['config'], raised_again['config'])

    def test_event_log_tracks_constraint_edges_without_per_tick_spam(self):
        sim = self.sim
        sim.saturation = ['torso_Joint:speed', 'torso_Joint:collision_limited']
        sim._update_constraint_events()
        first = sim.snapshot()['events']
        for _ in range(25):
            sim._update_constraint_events()
        self.assertEqual(sim.snapshot()['events'], first)
        self.assertIn('waist_collision_limited', [event['code'] for event in first])
        sim.saturation = []
        sim._update_constraint_events()
        self.assertIn('waist_collision_released', [event['code'] for event in sim.snapshot()['events']])
        for i in range(250):
            sim._emit('info', 'synthetic_log_capacity', '测试有界事件窗口', {'sample':i})
        events = sim.snapshot()['events']
        self.assertEqual(len(events), 200)
        self.assertEqual(len({event['id'] for event in events}), 200)
        self.assertTrue(all(set(('id','time_s','tracking_time_s','level','code','message','details')) <= set(event) for event in events))
        reset = sim.reset()
        self.assertEqual([event['code'] for event in reset['events']], ['reset'])

    def test_initial_transition_is_continuous_and_reset_restarts_without_capture(self):
        before = self.sim.snapshot()
        after = self.sim.step()
        self.assertEqual(after['stage'], 'preparing')
        self.assertLess(max(abs(after['joint_positions'][n]-v) for n,v in before['joint_positions'].items()), .001500001)
        reset = self.sim.reset()
        self.assertEqual(reset['joint_positions'], before['joint_positions'])
        self.assertEqual(reset['stage'], 'natural')
        self.assertFalse(reset['capture']['captured'])
        with self.assertRaises(ValueError):
            self.sim.reset({'grasp_tcp_height_m': float('nan')})
        self.assertEqual(self.sim.snapshot()['config'], reset['config'])
        with self.assertRaises(ValueError):
            self.sim.step(.02)

    def test_grasp_orientation_uses_current_model_fk_of_authentic_manual_endpoint(self):
        from g1_move.conveyor_sim import mujoco, _rotation_error
        source = ROOT.parent/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/data/references/left_grasp_manual_teach_calibration_20260909.json'
        taught = json.loads(source.read_text())
        sim, core = self.sim, self.sim.core
        independent = mujoco.MjData(sim.model)
        independent.qpos[:] = sim.data.qpos
        independent.qpos[core.arm_qpos] = taught['endpoint_positions_rad']
        mujoco.mj_forward(sim.model, independent)
        expected = independent.site_xmat[core.site].reshape(3,3)
        difference = np.linalg.norm(_rotation_error(core.target_rotation, expected))
        self.assertLess(difference, 1e-8, 'Historical quaternion belongs to the old hand/TCP frame')
        np.testing.assert_allclose(sim.data.qpos[core.arm_qpos], sim._q_path[0], atol=1e-12)

    def test_synthetic_capture_preserves_object_pose_and_lift_requires_actual_height(self):
        # Deliberately bypass the real gate to isolate the transform/state logic.
        # This synthetic fixture is not evidence that the default run can grasp.
        sim, core = self.sim, self.sim.core
        before = core.cube.copy()
        sim._capture()
        np.testing.assert_array_equal(core.cube, before)
        sim._follow_captured_object()
        np.testing.assert_allclose(core.cube, before, atol=1e-14)
        sim.data.site_xpos[core.site, 2] += .02
        sim._follow_captured_object()
        sim._lift_elapsed = 3.
        sim._update_lift_outcome(0.)
        self.assertEqual(sim.stage, 'lifting')
        self.assertFalse(sim.snapshot()['capture']['lift_completed'])
        self.assertAlmostEqual(sim.snapshot()['capture']['lift_height_m'], .02)
        sim.data.site_xpos[core.site, 2] += .03
        sim._follow_captured_object()
        for _ in range(25):
            sim._update_lift_outcome(0.)
        self.assertEqual(sim.stage, 'holding')
        self.assertFalse(sim.snapshot()['capture']['lift_completed'])
        # A loss of height cancels the required holding interval.
        sim.data.site_xpos[core.site, 2] -= .03
        sim._follow_captured_object()
        sim._update_lift_outcome(0.)
        self.assertEqual(sim.stage, 'lifting')
        self.assertEqual(sim._hold_elapsed, 0.)
        sim.data.site_xpos[core.site, 2] += .03
        sim._follow_captured_object()
        for _ in range(50):
            sim._update_lift_outcome(0.)
        result = sim.snapshot()
        self.assertEqual(result['terminal_reason'], 'lifted_proxy')
        self.assertTrue(result['capture']['lift_completed'])
        self.assertAlmostEqual(result['capture']['lift_height_m'], .05)
        self.assertFalse(result['physical_grasp_verified'])

    def test_collision_policy_preserves_raw_failure_and_blocks_new_or_worse_pairs(self):
        raw = {'passed':False, 'self_collisions':[{'links':['a','b'],'penetration_m':.02}], 'world_collisions':[]}
        from g1_move.conveyor_sequence import evaluate_collision_policy
        allowed = {('a','b'):.02}
        self.assertFalse(evaluate_collision_policy(raw, allowed)['motion_blocked'])
        self.assertFalse(evaluate_collision_policy(raw, allowed)['passed'])
        raw['self_collisions'][0]['penetration_m'] = .021
        self.assertTrue(evaluate_collision_policy(raw, allowed)['motion_blocked'])
        raw['self_collisions'] = [{'links':['b','c'],'penetration_m':.00001}]
        self.assertTrue(evaluate_collision_policy(raw, allowed)['motion_blocked'])
        raw['self_collisions'] = []
        raw['world_collisions'] = [{'link':'a','obstacle':'work_table','penetration_m':.00001}]
        self.assertTrue(evaluate_collision_policy(raw, allowed)['motion_blocked'])
        # Verified broad-phase false positives remain reported, but do not block.
        raw['motion_world_collisions'] = []
        self.assertFalse(evaluate_collision_policy(raw, allowed)['motion_blocked'])
        self.assertFalse(evaluate_collision_policy(raw, allowed)['passed'])
        raw['mesh_blocking_collisions'] = [{'minimum_distance_m':.001}]
        self.assertTrue(evaluate_collision_policy(raw, allowed)['motion_blocked'])


if __name__ == '__main__':
    unittest.main()
