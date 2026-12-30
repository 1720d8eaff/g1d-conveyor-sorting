"""Offline collision regressions using the actual rendered hand mesh frames."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(os.environ.get('G1_MOVE_ASSET_ROOT', Path(__file__).resolve().parents[1]))
HAS_MUJOCO = importlib.util.find_spec('mujoco') is not None


@unittest.skipUnless(HAS_MUJOCO, 'Requires existing MuJoCo Python')
class HandMeshClearanceTests(unittest.TestCase):
    def setUp(self):
        from g1_move.conveyor_sim import ConveyorSimulation
        from g1_move.conveyor_clearance import HandMeshClearance
        self.sim = ConveyorSimulation(ROOT)
        self.addCleanup(self.sim.close)
        self.check = HandMeshClearance(self.sim.model)
        taught = json.loads((ROOT/'config/conveyor_taught_trajectory.json').read_text())
        self.sim.data.qpos[self.sim.arm_qpos] = taught['points'][-1]['positions_rad']
        for name, q, sign in zip(taught['joint_names'], taught['points'][0]['positions_rad'], [1,-1,-1,1,-1,1,-1]):
            self.sim.data.qpos[self.sim.model.joint(name.replace('left_', 'right_')).qposadr[0]] = q*sign
        self.sim._forward()

    def test_fixed_right_arm_column_false_positives_have_positive_mesh_clearance(self):
        for yaw in [0., .00675, .05, .15, .25]:
            self.sim.data.qpos[self.sim.waist_qpos] = yaw
            self.sim._forward()
            raw = self.sim._collision.check(self.sim.data, self.sim.boxes)
            before = copy.deepcopy(raw)
            result = self.check.refine(self.sim.data, raw, self.sim.boxes)
            self.assertEqual(raw, before)
            self.assertEqual(result['self_collisions'], raw['self_collisions'])
            self.assertFalse(result['passed'])
            evidence = [e for e in result['narrowphase']['evidence'] if e['hand']=='right_rh56h1_collision_link']
            self.assertGreaterEqual(len(evidence), 5)
            self.assertTrue(all(e['decision']=='clear' and e['minimum_distance_m']>.04 for e in evidence))
            self.assertFalse(any('right_rh56h1_collision_link' in h['links'] for h in result['motion_self_collisions']))

    def test_mesh_world_near_contact_is_retained_and_forces_block(self):
        # Put a broad belt surface 1 mm below the actual right-hand mesh bottom.
        s = self.sim; m = s.model; d = s.data
        g = int(m.body('right_rh56h1_visual').geomadr[0]); mid=int(m.geom_dataid[g])
        vertices=m.mesh_vert[int(m.mesh_vertadr[mid]):int(m.mesh_vertadr[mid]+m.mesh_vertnum[mid])]
        world=vertices@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        box=next(b for b in s.boxes if b['name']=='work_table')
        box['position']=[float(world[:,0].mean()),float(world[:,1].mean()),float(world[:,2].min())-.001-.035]
        box['size']=[1.,1.,.07];box['quaternion_xyzw']=[0.,0.,0.,1.]
        geom=m.geom('conveyor_work_table');geom.pos[:]=box['position'];geom.size[:]=np.array(box['size'])/2;geom.quat[:]=[1,0,0,0]
        s._forward()
        raw=s._collision.check(d,s.boxes)
        result=self.check.refine(d,raw,s.boxes)
        hit=[h for h in result['motion_world_collisions'] if h['link']=='right_rh56h1_collision_link' and h['obstacle']=='work_table']
        self.assertTrue(hit)
        evidence=[e for e in result['narrowphase']['evidence'] if e['hand']=='right_rh56h1_collision_link' and e['obstacle']=='work_table'][0]
        self.assertAlmostEqual(evidence['minimum_distance_m'],.001,places=5)
        self.assertEqual(evidence['decision'],'retain')
        self.assertTrue(result['mesh_blocking_collisions'])
        box['position'][2]+=.002
        geom.pos[:]=box['position'];s._forward()
        penetrated=self.check.refine(d,s._collision.check(d,s.boxes),s.boxes)
        evidence=[e for e in penetrated['narrowphase']['evidence'] if e['hand']=='right_rh56h1_collision_link' and e['obstacle']=='work_table'][0]
        self.assertLess(evidence['minimum_distance_m'],0.)
        self.assertTrue(penetrated['mesh_blocking_collisions'])

    def test_mesh_query_failure_cannot_clear_a_collision(self):
        from g1_move.conveyor_clearance import mujoco
        raw=self.sim._collision.check(self.sim.data,self.sim.boxes)
        with patch.object(mujoco,'mj_geomDistance',side_effect=RuntimeError('synthetic query failure')):
            result=self.check.refine(self.sim.data,raw,self.sim.boxes)
        self.assertEqual(result['motion_self_collisions'],raw['self_collisions'])
        self.assertTrue(result['mesh_blocking_collisions'])
        self.assertTrue(all(e['decision']=='retain' and 'error' in e for e in result['narrowphase']['evidence']))

    def test_registered_world_frame_mismatch_and_unsupported_pairs_stay_blocking(self):
        raw={'passed':False,'self_collisions':[{'links':['torso_link','head_link'],'penetration_m':.001}],
             'world_collisions':[{'link':'left_rh56h1_collision_link','obstacle':'work_table','penetration_m':.001}]}
        boxes=copy.deepcopy(self.sim.boxes);boxes[0]['position'][0]+=.1
        result=self.check.refine(self.sim.data,raw,boxes)
        self.assertEqual(result['motion_self_collisions'],raw['self_collisions'])
        self.assertEqual(result['motion_world_collisions'],raw['world_collisions'])
        self.assertTrue(result['mesh_blocking_collisions'])

    def test_blocked_left_hand_pose_mesh_is_above_belt_despite_coarse_envelope(self):
        # Accepted q immediately before the reported 1.94 s sphere rejection.
        q=[-.42766007100595754,1.3864249832308635,-1.108753237171248,-.3331757360071791,
           -.0910636492273301,.5864134962558717,.01118814927343692]
        s=self.sim;s.data.qpos[s.arm_qpos]=q;s.data.qpos[s.waist_qpos]=.0061875;s._forward()
        # Raise the modeled table 0.3 mm to reproduce the broad-phase overlap.
        belt=next(b for b in s.boxes if b['name']=='work_table');belt['position'][2]+=.0003
        s.model.geom('conveyor_work_table').pos[:]=belt['position'];s._forward()
        raw=s._collision.check(s.data,s.boxes)
        self.assertTrue(any(h['link']=='left_rh56h1_collision_link' for h in raw['world_collisions']))
        result=self.check.refine(s.data,raw,s.boxes)
        evidence=[e for e in result['narrowphase']['evidence'] if e['hand']=='left_rh56h1_collision_link' and e['obstacle']=='work_table'][0]
        self.assertGreater(evidence['minimum_distance_m'],.09)
        self.assertEqual(evidence['decision'],'clear')
        self.assertEqual(evidence['hand_geom_id'],int(s.model.body('left_rh56h1_visual').geomadr[0]))


if __name__=='__main__':
    unittest.main()
