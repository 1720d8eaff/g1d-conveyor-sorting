"""Registered structural mesh checks use local model poses, never a live service."""
import copy
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(os.environ.get('G1_MOVE_ASSET_ROOT', Path(__file__).resolve().parents[1]))
HAS_MUJOCO = importlib.util.find_spec('mujoco') is not None
SHOULDER = ('left_shoulder_roll_link', 'torso_link')
SHOULDER_YAW = ('left_shoulder_yaw_link', 'torso_link')
LOGO_SHOULDER = ('left_shoulder_yaw_link', 'logo_link')
ELBOW_WRIST = ('left_elbow_link', 'left_wrist_yaw_link')
PITCHING_RIGHT_WRIST = ('Pitching_Link', 'right_wrist_pitch_link')
# Last accepted 4 cm/s, geometric, 5x shoulder posture. A legal 0.01 s roll
# increment below reproduces the same worsening-sphere/clear-mesh discrepancy.
SHOULDER_ARM = [-1.121027311138283, .3249909464542432, -1.3187605324263862,
                1.3564500463008884, .10739499295664702, -.23631464595930685,
                -.06953664897927331]
# Exact final rejected proposal reconstructed from the saved 15 cm/s state.
ELBOW_WRIST_ARM = [-.7719664771790583, .4931120931402011, -1.194903367493092,
                   .05781284555716308, .14688945676593135, 1.0994149694962487,
                   .0701560072429871]
# Exact final rejected proposal from the 20 cm/s, geometric, 5x report.
SHOULDER_YAW_ARM = [-.7339349620285407, .2506855674300461, -1.0778600007727681,
                    .11467985741036837, .13481521918574615, 1.457514810973635,
                    .20636143239973004]
# Exact rejected proposal 0.04 s after capture in the next 20 cm/s lift report.
LOGO_SHOULDER_ARM = [-.7718808233973813, .08227222941523031, -1.0115149303301558,
                     .289556210539163, .14548603934877247, 1.5029337537928913,
                     .2568193289602238]
# Reconstructed from reported_state.json at t=14.67: saved accepted qpos plus
# active_motion_constraints.velocity_rad_s * 0.01, not the rolled-back pose.
PITCHING_RIGHT_WRIST_ARM = [-.9188880998516724, .1451703024452376, -1.1811799898323305,
                            .6339880331844129, -.9646042166202898, .7807541210615636,
                            1.164346673875796]
PITCHING_RIGHT_WRIST_WAIST = -.4648533724092157
# Exact roll rejection at t=14.77, plus independently reproduced static yaw and
# elbow proxy overlaps at later waist samples. The scan is not a feasible path.
RIGHT_ROLL_PROPOSAL_ARM = [-.9474104882076749, .1450102499897482, -1.1835330966144553,
                           .7117872990876198, -1.0431077772673976, .7519652864608267,
                           1.1992353092413468]
RIGHT_NEIGHBOR_CASES = (
    ('right_wrist_roll_link', -.5436033724092155, .00002249269492347883, .06239086050667649),
    ('right_wrist_yaw_link', -.7482613856759335, .00001984769445042417, .026955342442722845),
    ('right_elbow_link', -1.0128193052646177, .000006219659248865583, .08525351083949308),
)
RIGHT_NATURAL = dict(right_shoulder_pitch_joint=.07441005110740662,
                    right_shoulder_roll_joint=-.06711166352033615,
                    right_shoulder_yaw_joint=1.556870698928833,
                    right_elbow_joint=1.5321831703186035,
                    right_wrist_roll_joint=1.5672130584716797,
                    right_wrist_pitch_joint=-.005656554363667965,
                    right_wrist_yaw_joint=-.0007070692954584956)


@unittest.skipUnless(HAS_MUJOCO, 'Requires existing MuJoCo Python')
class StructuralMeshClearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from g1_move.conveyor_sim import ConveyorSimulation
        cls.sim = ConveyorSimulation(ROOT, {'profile': 'geometric', 'motion_speed_scale': 5})

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def setUp(self):
        from g1_move.conveyor_clearance import HandMeshClearance
        self.check = HandMeshClearance(self.sim.model)

    def pose_report(self, arm, waist, pair):
        s = self.sim
        s.data.qpos[s.arm_qpos] = arm
        s.data.qpos[s.waist_qpos] = waist
        s._forward()
        report = s._collision.check(s.data, s.boxes)
        hits = [hit for hit in report['self_collisions'] if set(hit['links']) == set(pair)]
        self.assertEqual(len(hits), 1)
        # Isolate the known pair; unrelated pairs retain their own policies.
        return dict(passed=False, self_collisions=hits, world_collisions=[])

    def evidence_for(self, result, pair):
        found = [item for item in result['narrowphase']['evidence']
                 if set(item.get('links', [])) == set(pair)]
        self.assertEqual(len(found), 1)
        return found[0]

    def right_wrist_proposal(self, arm=PITCHING_RIGHT_WRIST_ARM,
                             waist=PITCHING_RIGHT_WRIST_WAIST, pair=PITCHING_RIGHT_WRIST):
        saved = self.sim.data.qpos.copy()

        def restore():
            self.sim.data.qpos[:] = saved
            self.sim._forward()

        self.addCleanup(restore)
        pose = {**RIGHT_NATURAL, 'LZ_mt_Joint': .075, 'LZ_it_Joint': .075, 'Yaw_Joint': 0.}
        for name, value in pose.items():
            self.sim.data.qpos[int(self.sim.model.joint(name).qposadr[0])] = value
        return self.pose_report(arm, waist, pair)

    def test_reproduced_right_roll_yaw_elbow_proxy_overlaps_have_clear_cad(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        for name, waist, overlap, gap in RIGHT_NEIGHBOR_CASES:
            with self.subTest(link=name):
                pair = ('Pitching_Link', name)
                raw = self.right_wrist_proposal(RIGHT_ROLL_PROPOSAL_ARM, waist, pair)
                self.assertAlmostEqual(raw['self_collisions'][0]['penetration_m'], overlap, places=10)
                self.assertTrue(evaluate_collision_policy(raw, {})['motion_blocked'])
                before = copy.deepcopy(raw)
                result = self.check.refine(self.sim.data, raw, self.sim.boxes)
                self.assertEqual(raw, before)
                self.assertEqual(result['self_collisions'], raw['self_collisions'])
                self.assertFalse(result['passed'])
                self.assertEqual(result['motion_self_collisions'], [])
                self.assertFalse(evaluate_collision_policy(result, {})['motion_blocked'])
                item = self.evidence_for(result, pair)
                self.assertEqual(item['decision'], 'clear')
                self.assertAlmostEqual(item['minimum_distance_m'], gap, places=8)
                self.assertEqual(result['narrowphase']['clearance_margin_m'], .002)

    def test_exact_pitching_right_wrist_proposal_has_48_mm_mesh_gap(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        raw = self.right_wrist_proposal()
        self.assertAlmostEqual(raw['self_collisions'][0]['penetration_m'],
                               .00004863215766666429, places=10)
        self.assertTrue(evaluate_collision_policy(raw, {})['motion_blocked'])
        before = copy.deepcopy(raw)
        result = self.check.refine(self.sim.data, raw, self.sim.boxes)
        self.assertEqual(raw, before)
        self.assertEqual(result['self_collisions'], raw['self_collisions'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['motion_self_collisions'], [])
        self.assertFalse(evaluate_collision_policy(result, {})['motion_blocked'])
        evidence = self.evidence_for(result, PITCHING_RIGHT_WRIST)
        self.assertAlmostEqual(evidence['minimum_distance_m'], .0480716358260054, places=8)
        self.assertEqual(evidence['decision'], 'clear')

    def test_pitching_right_wrist_cad_within_margin_or_intersecting_still_blocks(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        raw = self.right_wrist_proposal()
        baseline = {tuple(sorted(PITCHING_RIGHT_WRIST)): raw['self_collisions'][0]['penetration_m']}
        evidence = self.check._structural_evidence(self.sim.data, *PITCHING_RIGHT_WRIST)
        pair = evidence['geom_distances'][0]
        segment = np.asarray(pair['nearest_segment_m'])
        normal = segment[3:]-segment[:3]
        normal /= np.linalg.norm(normal)
        geom = pair['other_geom_id']
        original = self.sim.data.geom_xpos[geom].copy()
        try:
            # A static CAD-distance fixture, not a claim about a joint-space
            # path: translate the actual wrist hull along its separation normal.
            for desired_gap in (.0015, -.001):
                with self.subTest(gap=desired_gap):
                    self.sim.data.geom_xpos[geom] = original+normal*(desired_gap-pair['signed_distance_m'])
                    result = self.check.refine(self.sim.data, raw, self.sim.boxes)
                    item = self.evidence_for(result, PITCHING_RIGHT_WRIST)
                    self.assertLessEqual(item['minimum_distance_m'], .002)
                    if desired_gap > 0:
                        self.assertGreater(item['minimum_distance_m'], 0.)
                    else:
                        self.assertLessEqual(item['minimum_distance_m'], 0.)
                    self.assertEqual(item['decision'], 'retain')
                    self.assertIn(item, result['mesh_blocking_collisions'])
                    self.assertTrue(evaluate_collision_policy(result, baseline)['motion_blocked'])
        finally:
            self.sim.data.geom_xpos[geom] = original

    def test_pitching_right_wrist_missing_either_visual_mesh_fails_closed(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        raw = self.right_wrist_proposal()
        baseline = {tuple(sorted(PITCHING_RIGHT_WRIST)): raw['self_collisions'][0]['penetration_m']}
        for name in PITCHING_RIGHT_WRIST:
            with self.subTest(body=name):
                geoms = self.check._structural_geoms(name)
                saved = self.sim.model.geom_group[geoms].copy()
                try:
                    self.sim.model.geom_group[geoms] = 0
                    result = self.check.refine(self.sim.data, raw, self.sim.boxes)
                    item = self.evidence_for(result, PITCHING_RIGHT_WRIST)
                    self.assertEqual(item['decision'], 'retain')
                    self.assertIn('error', item)
                    self.assertTrue(evaluate_collision_policy(result, baseline)['motion_blocked'])
                finally:
                    self.sim.model.geom_group[geoms] = saved

    def test_pitching_right_wrist_is_inspected_by_existing_velocity_avoidance(self):
        from g1_move.conveyor_motion_constraints import registered_mesh_velocity_constraints
        self.right_wrist_proposal()
        _, report = registered_mesh_velocity_constraints(self.check, self.sim.data,
                                                         np.r_[self.sim.arm_dofs, self.sim.waist_dof])
        inspected = [item for item in report['inspected_pairs']
                     if set(item['links']) == set(PITCHING_RIGHT_WRIST)]
        self.assertEqual(len(inspected), 1)
        self.assertAlmostEqual(inspected[0]['minimum_distance_m'], .0480716358260054, places=8)
        self.assertEqual(report['hard_margin_m'], .002)

    def test_shoulder_sphere_worsening_is_cleared_only_by_actual_mesh_gap(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        arm = SHOULDER_ARM.copy()
        arm[1] -= .0075
        raw = self.pose_report(arm, .6810528748825964, SHOULDER)
        self.assertAlmostEqual(raw['self_collisions'][0]['penetration_m'], .017354602269274613, places=8)
        baseline = {tuple(sorted(SHOULDER)): .0169045428}
        self.assertTrue(evaluate_collision_policy(raw, baseline)['motion_blocked'])
        before = copy.deepcopy(raw)
        result = self.check.refine(self.sim.data, raw, self.sim.boxes)
        self.assertEqual(raw, before)
        self.assertEqual(result['self_collisions'], raw['self_collisions'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['motion_self_collisions'], [])
        self.assertFalse(evaluate_collision_policy(result, baseline)['motion_blocked'])
        evidence = self.evidence_for(result, SHOULDER)
        self.assertEqual(evidence['decision'], 'clear')
        self.assertAlmostEqual(evidence['minimum_distance_m'], .0051965850119450995, places=7)

    def test_exact_elbow_wrist_rejected_proposal_has_31_mm_mesh_gap(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        raw = self.pose_report(ELBOW_WRIST_ARM, .19207481839236817, ELBOW_WRIST)
        self.assertAlmostEqual(raw['self_collisions'][0]['penetration_m'], .00015698310091151468, places=9)
        self.assertTrue(evaluate_collision_policy(raw, {})['motion_blocked'])
        result = self.check.refine(self.sim.data, raw, self.sim.boxes)
        self.assertEqual(result['motion_self_collisions'], [])
        self.assertFalse(evaluate_collision_policy(result, {})['motion_blocked'])
        evidence = self.evidence_for(result, ELBOW_WRIST)
        self.assertAlmostEqual(evidence['minimum_distance_m'], .031039128973077566, places=7)
        self.assertEqual(evidence['decision'], 'clear')

    def test_near_and_intersecting_shoulder_meshes_block_even_if_baseline_allows(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        for roll, expected in ((.08, .0019711503939647307), (0., -.000752073240700942)):
            with self.subTest(roll=roll):
                arm = SHOULDER_ARM.copy()
                arm[1] = roll
                raw = self.pose_report(arm, .6810528748825964, SHOULDER)
                baseline = {tuple(sorted(SHOULDER)): raw['self_collisions'][0]['penetration_m']}
                self.assertFalse(evaluate_collision_policy(raw, baseline)['motion_blocked'])
                result = self.check.refine(self.sim.data, raw, self.sim.boxes)
                self.assertEqual(result['motion_self_collisions'], raw['self_collisions'])
                evidence = self.evidence_for(result, SHOULDER)
                self.assertAlmostEqual(evidence['minimum_distance_m'], expected, places=7)
                self.assertEqual(evidence['decision'], 'retain')
                self.assertTrue(evaluate_collision_policy(result, baseline)['motion_blocked'])

    def test_exact_shoulder_yaw_rejected_proposal_has_29_mm_mesh_gap(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        raw = self.pose_report(SHOULDER_YAW_ARM, -.09476346307374833, SHOULDER_YAW)
        baseline = {tuple(sorted(SHOULDER_YAW)): .03471408708318324}
        self.assertAlmostEqual(raw['self_collisions'][0]['penetration_m'], .03503141807187605, places=9)
        self.assertTrue(evaluate_collision_policy(raw, baseline)['motion_blocked'])
        before = copy.deepcopy(raw)
        result = self.check.refine(self.sim.data, raw, self.sim.boxes)
        self.assertEqual(raw, before)
        self.assertEqual(result['self_collisions'], raw['self_collisions'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['motion_self_collisions'], [])
        self.assertFalse(evaluate_collision_policy(result, baseline)['motion_blocked'])
        evidence = self.evidence_for(result, SHOULDER_YAW)
        self.assertAlmostEqual(evidence['minimum_distance_m'], .029548540997378553, places=7)
        self.assertEqual(evidence['decision'], 'clear')

    def test_shoulder_yaw_near_contact_and_penetration_override_baseline(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        for roll, penetrating in ((-.11, False), (-.2, True)):
            with self.subTest(roll=roll):
                arm = SHOULDER_YAW_ARM.copy()
                arm[1] = roll
                raw = self.pose_report(arm, -.09476346307374833, SHOULDER_YAW)
                baseline = {tuple(sorted(SHOULDER_YAW)): raw['self_collisions'][0]['penetration_m']}
                self.assertFalse(evaluate_collision_policy(raw, baseline)['motion_blocked'])
                result = self.check.refine(self.sim.data, raw, self.sim.boxes)
                evidence = self.evidence_for(result, SHOULDER_YAW)
                self.assertLess(evidence['minimum_distance_m'], .002)
                if penetrating:
                    self.assertLess(evidence['minimum_distance_m'], 0.)
                else:
                    self.assertGreater(evidence['minimum_distance_m'], 0.)
                self.assertEqual(evidence['decision'], 'retain')
                self.assertTrue(evaluate_collision_policy(result, baseline)['motion_blocked'])

    def test_shoulder_yaw_missing_visual_mesh_overrides_baseline(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        raw = self.pose_report(SHOULDER_YAW_ARM, -.09476346307374833, SHOULDER_YAW)
        baseline = {tuple(sorted(SHOULDER_YAW)): raw['self_collisions'][0]['penetration_m']}
        m = self.sim.model
        body = m.body('left_shoulder_yaw_link')
        geom = next(g for g in range(int(body.geomadr[0]), int(body.geomadr[0]+body.geomnum[0]))
                    if m.geom_group[g] == 1)
        try:
            m.geom_group[geom] = 0
            result = self.check.refine(self.sim.data, raw, self.sim.boxes)
            evidence = self.evidence_for(result, SHOULDER_YAW)
            self.assertEqual(evidence['decision'], 'retain')
            self.assertIn('error', evidence)
            self.assertTrue(evaluate_collision_policy(result, baseline)['motion_blocked'])
        finally:
            m.geom_group[geom] = 1

    def test_exact_logo_shoulder_lift_proposal_has_48_mm_mesh_gap(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        raw = self.pose_report(LOGO_SHOULDER_ARM, -.1772634630737484, LOGO_SHOULDER)
        self.assertAlmostEqual(raw['self_collisions'][0]['penetration_m'], .0002082614323491369, places=9)
        self.assertTrue(evaluate_collision_policy(raw, {})['motion_blocked'])
        before = copy.deepcopy(raw)
        result = self.check.refine(self.sim.data, raw, self.sim.boxes)
        self.assertEqual(raw, before)
        self.assertEqual(result['self_collisions'], raw['self_collisions'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['motion_self_collisions'], [])
        self.assertFalse(evaluate_collision_policy(result, {})['motion_blocked'])
        evidence = self.evidence_for(result, LOGO_SHOULDER)
        self.assertAlmostEqual(evidence['minimum_distance_m'], .04874504064889474, places=7)
        self.assertEqual(evidence['decision'], 'clear')

    def test_logo_shoulder_near_contact_and_penetration_override_baseline(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        for roll, penetrating in ((-.53, False), (-.6, True)):
            with self.subTest(roll=roll):
                arm = LOGO_SHOULDER_ARM.copy()
                arm[1] = roll
                raw = self.pose_report(arm, -.1772634630737484, LOGO_SHOULDER)
                baseline = {tuple(sorted(LOGO_SHOULDER)): raw['self_collisions'][0]['penetration_m']}
                self.assertFalse(evaluate_collision_policy(raw, baseline)['motion_blocked'])
                result = self.check.refine(self.sim.data, raw, self.sim.boxes)
                evidence = self.evidence_for(result, LOGO_SHOULDER)
                self.assertLess(evidence['minimum_distance_m'], .002)
                if penetrating:
                    self.assertLess(evidence['minimum_distance_m'], 0.)
                else:
                    self.assertGreater(evidence['minimum_distance_m'], 0.)
                self.assertEqual(evidence['decision'], 'retain')
                self.assertTrue(evaluate_collision_policy(result, baseline)['motion_blocked'])

    def test_logo_missing_visual_mesh_cannot_clear_lift_proposal(self):
        from g1_move.conveyor_sequence import evaluate_collision_policy
        raw = self.pose_report(LOGO_SHOULDER_ARM, -.1772634630737484, LOGO_SHOULDER)
        baseline = {tuple(sorted(LOGO_SHOULDER)): raw['self_collisions'][0]['penetration_m']}
        m = self.sim.model
        body = m.body('logo_link')
        geom = next(g for g in range(int(body.geomadr[0]), int(body.geomadr[0]+body.geomnum[0]))
                    if m.geom_group[g] == 1)
        try:
            m.geom_group[geom] = 0
            result = self.check.refine(self.sim.data, raw, self.sim.boxes)
            evidence = self.evidence_for(result, LOGO_SHOULDER)
            self.assertEqual(evidence['decision'], 'retain')
            self.assertIn('error', evidence)
            self.assertTrue(evaluate_collision_policy(result, baseline)['motion_blocked'])
        finally:
            m.geom_group[geom] = 1

    def test_missing_or_non_mesh_visual_registration_cannot_clear(self):
        from g1_move.conveyor_clearance import mujoco
        raw = self.pose_report(ELBOW_WRIST_ARM, .19207481839236817, ELBOW_WRIST)
        m = self.sim.model
        body = m.body('left_wrist_yaw_link')
        geom = next(g for g in range(int(body.geomadr[0]), int(body.geomadr[0]+body.geomnum[0]))
                    if m.geom_group[g] == 1)
        for array, value in ((m.geom_group, 0), (m.geom_type, int(mujoco.mjtGeom.mjGEOM_BOX))):
            with self.subTest(value=value):
                original = int(array[geom])
                try:
                    array[geom] = value
                    result = self.check.refine(self.sim.data, raw, self.sim.boxes)
                    self.assertEqual(result['motion_self_collisions'], raw['self_collisions'])
                    evidence = self.evidence_for(result, ELBOW_WRIST)
                    self.assertEqual(evidence['decision'], 'retain')
                    self.assertIn('error', evidence)
                    self.assertIn(evidence, result['mesh_blocking_collisions'])
                finally:
                    array[geom] = original

    def test_mesh_query_error_and_nonfinite_result_fail_closed(self):
        from g1_move.conveyor_clearance import mujoco
        raw = self.pose_report(ELBOW_WRIST_ARM, .19207481839236817, ELBOW_WRIST)
        for kwargs in ({'side_effect': RuntimeError('synthetic query failure')}, {'return_value': float('nan')}):
            with self.subTest(query=kwargs), patch.object(mujoco, 'mj_geomDistance', **kwargs):
                result = self.check.refine(self.sim.data, raw, self.sim.boxes)
                self.assertEqual(result['motion_self_collisions'], raw['self_collisions'])
                evidence = self.evidence_for(result, ELBOW_WRIST)
                self.assertEqual(evidence['decision'], 'retain')
                self.assertIn('error', evidence)
                self.assertIn(evidence, result['mesh_blocking_collisions'])

    def test_unregistered_structural_pair_is_not_relaxed(self):
        raw = dict(passed=False, self_collisions=[dict(links=['torso_link', 'head_link'], penetration_m=.001)],
                   world_collisions=[])
        result = self.check.refine(self.sim.data, raw, self.sim.boxes)
        self.assertEqual(result['motion_self_collisions'], raw['self_collisions'])
        self.assertFalse(any(item.get('links') for item in result['narrowphase']['evidence']))


if __name__ == '__main__':
    unittest.main()
