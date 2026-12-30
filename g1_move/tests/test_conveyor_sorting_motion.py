"""Offline sorting transfer checks; no hardware transport is instantiated."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from g1_move.conveyor_contact_sequence import ContactConveyorSequence
from g1_move.conveyor_sorting_layout import SortingContactScene, load_sorting_spec, sorting_layout
from g1_move.conveyor_sorting_motion import (
    JOINT_NAMES, evaluate_sorting_collision, plan_sorting_transfer)
from g1_move.joints import RIGHT_JOINTS


ROOT = Path(__file__).resolve().parents[1]
APPROVED_PAIR = ['right_rh56h1_collision_link', 'LZ_mt_Link']


class _DummyModel:
    def joint(self, name):
        return SimpleNamespace(qposadr=[RIGHT_JOINTS.index(name)])


def _collision_raw(pair=APPROVED_PAIR):
    proxy = dict(links=list(pair), penetration_m=.003)
    mesh = dict(kind='self', hand=pair[0], obstacle=pair[1],
                decision='retain', reason='CAD proxy overlap')
    return dict(self_collisions=[proxy], motion_self_collisions=[proxy],
        world_collisions=[], motion_world_collisions=[], mesh_blocking_collisions=[mesh])


class SortingCollisionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.model = _DummyModel()
        self.data = SimpleNamespace(qpos=np.zeros(len(RIGHT_JOINTS)))
        self.reference = {name: 0. for name in RIGHT_JOINTS}

    def test_only_approved_static_right_pair_is_waived_and_raw_is_preserved(self):
        raw = _collision_raw()
        report = evaluate_sorting_collision(raw, {}, model=self.model,
            data=self.data, right_reference=self.reference)
        self.assertFalse(report['motion_blocked'])
        self.assertEqual(report['self_collisions'], raw['self_collisions'])
        self.assertEqual(report['mesh_blocking_collisions'], [])
        self.assertEqual(len(report['sorting_static_right_exception']['waived_mesh_collisions']), 1)
        self.assertEqual(len(report['sorting_static_right_exception']['waived_proxy_self_collisions']), 1)
        report = evaluate_sorting_collision(_collision_raw(
            ['left_rh56h1_collision_link', 'LZ_mt_Link']), {}, model=self.model,
            data=self.data, right_reference=self.reference)
        self.assertTrue(report['motion_blocked'])

    def test_right_arm_must_remain_at_reference(self):
        self.data.qpos[0] = .001
        report = evaluate_sorting_collision(_collision_raw(), {}, model=self.model,
            data=self.data, right_reference=self.reference)
        self.assertTrue(report['motion_blocked'])
        self.assertFalse(report['sorting_static_right_exception']['stationary_right_joint_guard_passed'])

    def test_world_collision_still_blocks_approved_pair(self):
        raw = _collision_raw()
        raw['world_collisions'] = [dict(link='left_wrist_roll_link', obstacle='support_table')]
        raw['motion_world_collisions'] = raw['world_collisions']
        report = evaluate_sorting_collision(raw, {}, model=self.model,
            data=self.data, right_reference=self.reference)
        self.assertTrue(report['motion_blocked'])
        self.assertEqual(report['motion_world_collisions'], raw['world_collisions'])


class OfflineContactLiftTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sequence = ContactConveyorSequence(ROOT,
            dict(belt_speed_m_s=.04, profile='constrained'),
            scene_factory=SortingContactScene)
        try:
            state = cls.sequence.snapshot()
            for _ in range(state['max_episode_steps']+1):
                state = cls.sequence.step()
                if state['stage'] == 'awaiting_approval':
                    state = cls.sequence.approve_tracking()
                if state['status'] in ('finished', 'blocked'):
                    break
            if state['terminal_reason'] != 'lifted_contact':
                raise AssertionError(f'Contact lift fixture failed: {state["terminal_reason"]}')
            cls.layout = sorting_layout(cls.sequence.core.boxes, load_sorting_spec(ROOT))
            cls.sequence.core.scene.sync_sorting_markers(cls.layout)
        except BaseException:
            cls.sequence.close()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.sequence.close()

    def test_both_zones_have_full_checked_transfer_without_mutating_lift(self):
        sequence = self.sequence
        qpos_before = sequence.data.qpos.copy()
        cube_before = sequence.core.cube.copy()
        rotation_before = sequence._cube_rotation.copy()
        data_before = sequence.data
        for zone in self.layout['zones']:
            with self.subTest(zone=zone['id']):
                plan = plan_sorting_transfer(sequence, zone)
                self.assertTrue(plan['ok'], plan['reason'])
                self.assertEqual(plan['joint_names'], list(JOINT_NAMES))
                self.assertGreater(len(plan['joint_path']), 10)
                self.assertEqual(len(plan['joint_path']), len(plan['times_s']))
                self.assertTrue(np.all(np.diff(plan['times_s']) > 0.))
                self.assertIn(plan['diagnostics']['route'],
                    ('direct', 'enter_lane_0.65', 'enter_lane_0.8',
                     'along_then_outward', 'outward_then_along'))
                self.assertLess(plan['diagnostics']['release_position_error_m'], .003)
                self.assertLess(plan['diagnostics']['release_orientation_error_deg'], 5.)
                self.assertTrue(plan['diagnostics']['whole_cube_inside_zone_at_release'])
                self.assertTrue(all(margin > 0. for margin in
                                    plan['diagnostics']['footprint_margin_m']))
                self.assertAlmostEqual(plan['times_s'][-1]-plan['times_s'][-2], .2)
                np.testing.assert_array_equal(plan['joint_path'][-1], plan['joint_path'][-2])
                self.assertAlmostEqual(plan['release_cube_center_m'][0], zone['center_world_m'][0], delta=.003)
                self.assertAlmostEqual(plan['release_cube_center_m'][1], zone['center_world_m'][1], delta=.003)
                self.assertGreaterEqual(plan['release_cube_center_m'][2], cube_before[2]-.003)
        self.assertIs(sequence.data, data_before)
        self.assertIs(sequence.core.data, data_before)
        np.testing.assert_array_equal(sequence.data.qpos, qpos_before)
        np.testing.assert_array_equal(sequence.core.cube, cube_before)
        np.testing.assert_array_equal(sequence._cube_rotation, rotation_before)

    def test_transfer_handoff_requires_completed_lift_flags(self):
        sequence = self.sequence
        old = sequence.status, sequence.stage, sequence.terminal_reason, sequence._lift_completed
        try:
            sequence.status, sequence.stage, sequence.terminal_reason = 'running', 'planning_transfer', None
            zone = self.layout['zones'][0]
            self.assertTrue(plan_sorting_transfer(sequence, zone)['ok'])
            sequence._lift_completed = False
            self.assertEqual(plan_sorting_transfer(sequence, zone)['reason'], 'lift_not_completed')
            sequence._lift_completed = True
            sequence.stage = 'tracking'
            self.assertEqual(plan_sorting_transfer(sequence, zone)['reason'], 'lift_not_completed')
        finally:
            sequence.status, sequence.stage, sequence.terminal_reason, sequence._lift_completed = old

    def test_invalid_zone_returns_no_path(self):
        zone = dict(self.layout['zones'][0])
        zone['frame'] = 'robot_moving_frame'
        plan = plan_sorting_transfer(self.sequence, zone)
        self.assertFalse(plan['ok'])
        self.assertEqual(plan['reason'], 'invalid_sorting_zone')
        self.assertEqual(plan['joint_path'], [])


if __name__ == '__main__':
    unittest.main()
