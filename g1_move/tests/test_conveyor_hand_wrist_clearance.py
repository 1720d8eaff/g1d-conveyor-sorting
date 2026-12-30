"""Primitive CAD fixtures only: no full robot, renderer, services, or hardware."""
import copy
import importlib.util
import unittest
from unittest.mock import patch

HAND = 'left_rh56h1_collision_link'
WRIST = 'left_wrist_roll_link'
ELBOW = 'left_elbow_link'


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'Requires existing MuJoCo Python')
class HandWristClearanceTests(unittest.TestCase):
    def setUp(self):
        import mujoco
        from g1_move.conveyor_clearance import HandMeshClearance, COLUMN_LINKS

        self.mujoco = mujoco
        vertices = ' '.join(f'{x} {y} {z}' for x in (-.01, .01)
                            for y in (-.01, .01) for z in (-.01, .01))
        columns = ''.join(f'<body name="{name}" pos="{10+i} 0 0"><geom type="mesh" mesh="cad"/></body>'
                          for i, name in enumerate(sorted(COLUMN_LINKS)))
        self.model = mujoco.MjModel.from_xml_string(f'''
        <mujoco><asset><mesh name="cad" vertex="{vertices}"/></asset>
        <default><geom contype="0" conaffinity="0" group="1" mass=".01"/></default>
        <worldbody>
          <body name="{WRIST}">
            <geom name="wrist_cad" type="mesh" mesh="cad"/>
            <geom name="wrist_proxy" type="sphere" size=".2" group="0"/>
            <body name="left_wrist_yaw_link" pos=".07 0 0">
              <body name="left_rh56h1_visual"><geom name="palm_cad" type="mesh" mesh="cad"/>
                <body name="finger" pos=".04 0 0">
                  <joint name="finger_slide" type="slide" axis="1 0 0"/>
                  <geom name="finger_cad" type="mesh" mesh="cad"/>
                </body>
              </body>
              <body name="{HAND}"/>
            </body>
          </body>
          <body name="right_wrist" pos="2 0 0">
            <body name="right_rh56h1_visual"><geom type="mesh" mesh="cad"/></body>
            <body name="right_rh56h1_collision_link"/>
          </body>
          <body name="{ELBOW}" pos=".2 0 0">
            <geom name="elbow_cad" type="mesh" mesh="cad"/>
            <geom name="elbow_proxy" type="sphere" size=".2" group="0"/>
          </body>
          {columns}
          <geom name="conveyor_work_table" type="box" size=".01 .01 .01" pos="20 0 0"/>
          <geom name="conveyor_support_table" type="box" size=".01 .01 .01" pos="22 0 0"/>
        </worldbody></mujoco>''')
        self.data = mujoco.MjData(self.model)
        self.check = HandMeshClearance(self.model)
        self.boxes = [dict(name=name, position=[x, 0., 0.], size=[.02]*3, quaternion_xyzw=[0., 0., 0., 1.])
                      for name, x in (('work_table', 20.), ('support_table', 22.))]
        self.mujoco.mj_forward(self.model, self.data)

    def raw(self, *, hit=True, reverse=False):
        links = [WRIST, HAND] if reverse else [HAND, WRIST]
        return dict(passed=not hit,
                    self_collisions=[dict(links=links, penetration_m=1e-5)] if hit else [],
                    world_collisions=[])

    def move_finger_to_gap(self, gap):
        # Wrist/palm half extent is 10 mm; the finger initially sits at x=.11.
        self.data.qpos[self.model.joint('finger_slide').qposadr[0]] = .02+gap-.11
        self.mujoco.mj_forward(self.model, self.data)

    def evidence(self, result):
        return [e for e in result['narrowphase']['evidence']
                if e.get('hand') == HAND and e.get('obstacle') == WRIST]

    def test_false_positive_clears_only_registered_visual_cad_and_keeps_raw(self):
        from g1_move.conveyor_clearance import STRUCTURAL_SELF_PAIRS
        from g1_move.conveyor_sequence import evaluate_collision_policy

        self.assertNotIn(frozenset((HAND, WRIST)), STRUCTURAL_SELF_PAIRS)
        for reverse in (False, True):
            raw = self.raw(reverse=reverse); before = copy.deepcopy(raw)
            result = self.check.refine(self.data, raw, self.boxes)
            self.assertEqual(raw, before)
            self.assertEqual(result['self_collisions'], raw['self_collisions'])
            self.assertFalse(result['passed'])
            self.assertEqual(result['motion_self_collisions'], [])
            self.assertFalse(evaluate_collision_policy(result, {})['motion_blocked'])
            item, = self.evidence(result)
            self.assertEqual(item['decision'], 'clear')
            self.assertGreater(item['minimum_distance_m'], .002)
            self.assertEqual(item['geometry_role'], 'registered_hand_structural_visual_mesh')
            self.assertEqual(self.check._structural_geoms(WRIST), [self.model.geom('wrist_cad').id])
            self.assertEqual(set(item['hand_geom_ids']),
                             {self.model.geom('palm_cad').id, self.model.geom('finger_cad').id})
            self.assertEqual(result['narrowphase']['registered_hand_structural_pairs'],
                             sorted([[HAND, WRIST], [HAND, ELBOW]]))

    def test_near_and_penetrating_cad_override_even_allowed_raw_baseline(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy

        for gap in (.001, -.001):
            with self.subTest(gap=gap):
                self.move_finger_to_gap(gap)
                raw = self.raw()
                result = self.check.refine(self.data, raw, self.boxes)
                item, = self.evidence(result)
                self.assertAlmostEqual(item['minimum_distance_m'], gap, places=6)
                self.assertEqual(item['decision'], 'retain')
                self.assertEqual(result['motion_self_collisions'], raw['self_collisions'])
                self.assertIn(item, result['mesh_blocking_collisions'])
                self.assertTrue(evaluate_collision_policy(result, {tuple(sorted((HAND, WRIST))): 1e-5})['motion_blocked'])

    def test_exact_two_mm_hard_margin_does_not_clear(self):
        self.move_finger_to_gap(.001)
        with patch.object(self.mujoco, 'mj_geomDistance', return_value=.002):
            result = self.check.refine(self.data, self.raw(), self.boxes)
        item, = self.evidence(result)
        self.assertEqual(item['minimum_distance_m'], .002)
        self.assertEqual(item['decision'], 'retain')
        self.assertEqual(self.check.margin, .002)

    def test_moving_finger_near_wrist_is_checked_without_raw_sphere_hit(self):
        self.move_finger_to_gap(.001)
        raw = self.raw(hit=False); before = copy.deepcopy(raw)
        result = self.check.refine(self.data, raw, self.boxes)
        self.assertEqual(raw, before)
        self.assertTrue(result['passed'])
        self.assertEqual(result['self_collisions'], [])
        item, = self.evidence(result)
        self.assertTrue(item['outside_static_broad_phase'])
        self.assertAlmostEqual(item['minimum_distance_m'], .001, places=6)
        self.assertIn(item, result['mesh_blocking_collisions'])

    def test_missing_or_unsupported_wrist_cad_fails_closed_without_broad_phase(self):
        geom = self.model.geom('wrist_cad').id
        for array, value in ((self.model.geom_group, 0),
                             (self.model.geom_type, int(self.mujoco.mjtGeom.mjGEOM_BOX))):
            original = int(array[geom])
            try:
                array[geom] = value
                result = self.check.refine(self.data, self.raw(hit=False), self.boxes)
                item, = self.evidence(result)
                self.assertEqual(item['decision'], 'retain')
                self.assertIn('error', item)
                self.assertTrue(item['outside_static_broad_phase'])
                self.assertIn(item, result['mesh_blocking_collisions'])
            finally:
                array[geom] = original

    def test_hand_attachment_registration_error_retains_raw_hit(self):
        self.model.body(HAND).pos[0] = .01
        self.mujoco.mj_forward(self.model, self.data)
        raw = self.raw()
        result = self.check.refine(self.data, raw, self.boxes)
        item, = self.evidence(result)
        self.assertIn('error', item)
        self.assertEqual(item['decision'], 'retain')
        self.assertEqual(result['motion_self_collisions'], raw['self_collisions'])
        self.assertIn(item, result['mesh_blocking_collisions'])

    def test_query_failure_and_nonfinite_distance_fail_closed(self):
        self.move_finger_to_gap(.001)
        for kwargs in ({'side_effect': RuntimeError('synthetic distance failure')}, {'return_value': float('nan')}):
            for hit in (False, True):
                with self.subTest(hit=hit, kwargs=kwargs), patch.object(self.mujoco, 'mj_geomDistance', **kwargs):
                    result = self.check.refine(self.data, self.raw(hit=hit), self.boxes)
                item, = self.evidence(result)
                self.assertEqual(item['decision'], 'retain')
                self.assertIn('error', item)
                self.assertIn(item, result['mesh_blocking_collisions'])

    def test_other_hand_or_wrist_pairs_remain_unregistered(self):
        for links in ([HAND, 'left_wrist_pitch_link'], ['right_rh56h1_collision_link', 'right_wrist_roll_link']):
            raw = dict(passed=False, self_collisions=[dict(links=links, penetration_m=.001)], world_collisions=[])
            result = self.check.refine(self.data, raw, self.boxes)
            self.assertEqual(result['motion_self_collisions'], raw['self_collisions'])
            self.assertFalse(any(set(e.get('links', [])) == set(links) for e in result['narrowphase']['evidence']))

    def test_elbow_false_positive_clears_in_both_raw_orders_without_gradient_registration(self):
        from g1_move.conveyor_clearance import STRUCTURAL_SELF_PAIRS
        from g1_move.conveyor_sequence import evaluate_collision_policy

        self.assertNotIn(frozenset((HAND, ELBOW)), STRUCTURAL_SELF_PAIRS)
        for links in ([HAND, ELBOW], [ELBOW, HAND]):
            raw = dict(passed=False, self_collisions=[dict(links=links, penetration_m=.0000578)], world_collisions=[])
            before = copy.deepcopy(raw)
            result = self.check.refine(self.data, raw, self.boxes)
            item, = [e for e in result['narrowphase']['evidence'] if e['hand'] == HAND and e['obstacle'] == ELBOW]
            self.assertEqual(raw, before)
            self.assertEqual(result['self_collisions'], before['self_collisions'])
            self.assertFalse(result['passed'])
            self.assertEqual(result['motion_self_collisions'], [])
            self.assertEqual(item['decision'], 'clear')
            self.assertGreater(item['minimum_distance_m'], .002)
            self.assertEqual(item['geometry_role'], 'registered_hand_structural_visual_mesh')
            self.assertEqual(self.check._structural_geoms(ELBOW), [self.model.geom('elbow_cad').id])
            self.assertFalse(evaluate_collision_policy(result, {})['motion_blocked'])

    def test_elbow_direct_check_blocks_moving_finger_without_raw_hit(self):
        self.model.body(ELBOW).pos[:] = [.131, 0., 0.]  # 1 mm from the finger at x=.11.
        self.mujoco.mj_forward(self.model, self.data)
        raw = self.raw(hit=False)
        result = self.check.refine(self.data, raw, self.boxes)
        item, = [e for e in result['mesh_blocking_collisions'] if e['hand'] == HAND and e['obstacle'] == ELBOW]
        self.assertTrue(item['outside_static_broad_phase'])
        self.assertAlmostEqual(item['minimum_distance_m'], .001, places=6)
        self.assertEqual(item['decision'], 'retain')
        self.assertTrue(result['passed'])
        self.assertEqual(result['self_collisions'], [])

    def test_elbow_exact_two_mm_margin_and_missing_cad_fail_closed(self):
        self.model.body(ELBOW).pos[:] = [.131, 0., 0.]
        self.mujoco.mj_forward(self.model, self.data)
        with patch.object(self.mujoco, 'mj_geomDistance', return_value=.002):
            result = self.check.refine(self.data, self.raw(hit=False), self.boxes)
        item, = [e for e in result['mesh_blocking_collisions'] if e['hand'] == HAND and e['obstacle'] == ELBOW]
        self.assertEqual(item['minimum_distance_m'], .002)
        self.assertEqual(item['decision'], 'retain')
        self.assertEqual(self.check.margin, .002)
        self.model.geom_group[self.model.geom('elbow_cad').id] = 0
        result = self.check.refine(self.data, self.raw(hit=False), self.boxes)
        item, = [e for e in result['mesh_blocking_collisions'] if e['hand'] == HAND and e['obstacle'] == ELBOW]
        self.assertIn('error', item)
        self.assertTrue(item['outside_static_broad_phase'])


if __name__ == '__main__':
    unittest.main()
