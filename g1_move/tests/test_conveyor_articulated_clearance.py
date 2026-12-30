"""Synthetic articulated descendants on the real static scene, never hardware tests.

The added hinge/finger meshes intentionally extend beyond the old RH56H1
sphere cover so the new direct checks, rather than the old cover, are tested.
"""
import copy
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(os.environ.get('G1_MOVE_ASSET_ROOT', Path(__file__).resolve().parents[1]))
HAS_MUJOCO = importlib.util.find_spec('mujoco') is not None


@unittest.skipUnless(HAS_MUJOCO, 'Requires existing MuJoCo Python')
class ArticulatedHandClearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from g1_move.conveyor_sim import ConveyorSimulation, _ConveyorScene

        class InjectedFingerScene(_ConveyorScene):
            def _scene_xml(self, source):
                xml = ET.fromstring(super()._scene_xml(source))
                vertices = ' '.join(str(v) for x in (-.01,.01) for y in (-.01,.01)
                                    for z in (-.01,.01) for v in (x,y,z))
                ET.SubElement(xml.find('asset'), 'mesh', name='audit_finger_mesh', vertex=vertices)
                palm = xml.find(".//body[@name='left_rh56h1_visual']")
                finger = ET.SubElement(palm,'body',name='audit_finger',pos='.4 0 0')
                ET.SubElement(finger,'joint',name='audit_hinge',type='hinge',axis='0 1 0',range='-90 90')
                ET.SubElement(finger,'geom',name='audit_proximal_geom',type='mesh',mesh='audit_finger_mesh',mass='.02')
                distal = ET.SubElement(finger,'body',name='audit_distal',pos='.12 0 0')
                ET.SubElement(distal,'geom',name='audit_distal_geom',type='mesh',mesh='audit_finger_mesh',mass='.02')
                return ET.tostring(xml,encoding='unicode')

        cls.sim = ConveyorSimulation(ROOT, scene_factory=InjectedFingerScene)

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def setUp(self):
        from g1_move.conveyor_clearance import HandMeshClearance
        self.sim.reset()
        self.check = HandMeshClearance(self.sim.model)

    def put_work_table_below_distal(self, gap):
        s=self.sim; m=s.model; d=s.data
        g=m.geom('audit_distal_geom').id; mid=int(m.geom_dataid[g])
        vertices=m.mesh_vert[int(m.mesh_vertadr[mid]):int(m.mesh_vertadr[mid]+m.mesh_vertnum[mid])]
        world=vertices@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        box=next(b for b in s.boxes if b['name']=='work_table')
        box['position']=[float(world[:,0].mean()),float(world[:,1].mean()),float(world[:,2].min())-gap-.01]
        box['size']=[.05,.05,.02]; box['quaternion_xyzw']=[0.,0.,0.,1.]
        geom=m.geom('conveyor_work_table')
        geom.pos[:]=box['position']; geom.size[:]=np.array(box['size'])/2; geom.quat[:]=[1,0,0,0]
        s._forward()
        raw=s._collision.check(d,s.boxes)
        # The table is near only the injected descendant, outside the original
        # static hand cover. No pre-existing broad-phase hand/table hit exists.
        self.assertFalse(any(h['link']=='left_rh56h1_collision_link' and h['obstacle']=='work_table'
                             for h in raw['world_collisions']))
        return raw

    def test_collects_all_descendant_meshes_and_tracks_hinge_motion(self):
        s=self.sim; m=s.model
        ids=self.check._hand_geoms('left_rh56h1_collision_link')
        self.assertIn(m.geom('audit_proximal_geom').id,ids)
        self.assertIn(m.geom('audit_distal_geom').id,ids)
        self.assertEqual(len(ids),3)
        initial=s.data.geom_xpos[m.geom('audit_distal_geom').id].copy()
        s.data.qpos[m.joint('audit_hinge').qposadr[0]]=.5
        s._forward()
        self.assertGreater(np.linalg.norm(s.data.geom_xpos[m.geom('audit_distal_geom').id]-initial),.01)
        self.assertEqual(self.check._hand_geoms('left_rh56h1_collision_link'),ids)

    def test_descendant_near_contact_blocks_when_static_sphere_report_misses(self):
        raw=self.put_work_table_below_distal(.001)
        before=copy.deepcopy(raw)
        result=self.check.refine(self.sim.data,raw,self.sim.boxes)
        self.assertEqual(raw,before)
        self.assertEqual(result['self_collisions'],raw['self_collisions'])
        self.assertEqual(result['world_collisions'],raw['world_collisions'])
        hits=[e for e in result['mesh_blocking_collisions']
              if e['hand']=='left_rh56h1_collision_link' and e['obstacle']=='work_table']
        self.assertEqual(len(hits),1)
        self.assertTrue(hits[0]['outside_static_broad_phase'])
        self.assertAlmostEqual(hits[0]['minimum_distance_m'],.001,places=5)
        self.assertIn(self.sim.model.geom('audit_distal_geom').id,hits[0]['hand_geom_ids'])
        from g1_move.conveyor_sequence import evaluate_collision_policy
        baseline={tuple(sorted(hit['links'])):hit['penetration_m'] for hit in raw['self_collisions']}
        self.assertTrue(evaluate_collision_policy(result,baseline)['motion_blocked'])

    def test_descendant_penetration_blocks_when_static_sphere_report_misses(self):
        raw=self.put_work_table_below_distal(-.001)
        result=self.check.refine(self.sim.data,raw,self.sim.boxes)
        hits=[e for e in result['mesh_blocking_collisions']
              if e['hand']=='left_rh56h1_collision_link' and e['obstacle']=='work_table']
        self.assertEqual(len(hits),1)
        self.assertLess(hits[0]['minimum_distance_m'],0.)
        self.assertTrue(hits[0]['outside_static_broad_phase'])

    def test_direct_mesh_query_exception_fails_closed(self):
        from g1_move.conveyor_clearance import mujoco
        raw=self.put_work_table_below_distal(.001)
        with patch.object(mujoco,'mj_geomDistance',side_effect=RuntimeError('synthetic query failure')):
            result=self.check.refine(self.sim.data,raw,self.sim.boxes)
        hits=[e for e in result['mesh_blocking_collisions']
              if e['hand']=='left_rh56h1_collision_link' and e['obstacle']=='work_table']
        self.assertEqual(len(hits),1)
        self.assertIn('RuntimeError',hits[0]['error'])
        self.assertTrue(hits[0]['outside_static_broad_phase'])

    def test_direct_registration_exception_is_reported_as_blocking(self):
        raw=self.put_work_table_below_distal(.001)
        boxes=copy.deepcopy(self.sim.boxes)
        next(b for b in boxes if b['name']=='work_table')['position'][0]+=.001
        result=self.check.refine(self.sim.data,raw,boxes)
        hits=[e for e in result['mesh_blocking_collisions']
              if e['hand']=='left_rh56h1_collision_link' and e['obstacle']=='work_table']
        self.assertEqual(len(hits),1)
        self.assertIn('error',hits[0])
        self.assertTrue(hits[0]['outside_static_broad_phase'])


    def test_direct_hand_registration_exception_is_reported_as_blocking(self):
        raw=self.put_work_table_below_distal(.001)
        with patch.object(self.check,'_hand_geoms',side_effect=ValueError('synthetic hand attachment mismatch')):
            result=self.check.refine(self.sim.data,raw,self.sim.boxes)
        hits=[e for e in result['mesh_blocking_collisions']
              if e.get('hand')=='left_rh56h1_collision_link']
        self.assertTrue(hits)
        self.assertTrue(any('error' in e for e in hits))


@unittest.skipUnless(HAS_MUJOCO, 'Requires existing MuJoCo Python imports')
class HandMotionRollbackTests(unittest.TestCase):
    def fixture(self, blocked):
        from types import SimpleNamespace
        from g1_move.conveyor_sequence import ConveyorSequence
        from g1_move.conveyor_hand_action import HandAction
        seq=ConveyorSequence.__new__(ConveyorSequence)
        seq.hand_action=HandAction()
        seq.hand_action.advance(.25,closing_allowed=True)
        seq.data=SimpleNamespace(qpos=np.array([.1,.5,.2]))
        seq._captured=False
        def apply(data, fraction):
            data.qpos[1]=fraction
        seq.hand_model=SimpleNamespace(apply=apply)
        seq.core=SimpleNamespace(_forward=lambda:None)
        seq.baseline={}
        seq._check_collisions=lambda:dict(passed=True,self_collisions=[],world_collisions=[],
            mesh_blocking_collisions=[{'reason':'synthetic descendant near contact'}] if blocked else [])
        seq.collision=dict(passed=True,self_collisions=[],world_collisions=[],motion_blocked=False)
        seq._emit=lambda *args:None
        return seq

    def test_rejected_finger_step_restores_scheduler_and_all_qpos(self):
        seq=self.fixture(True)
        before=seq.hand_action.snapshot(); qpos=seq.data.qpos.copy()
        self.assertFalse(seq._advance_hand(True))
        self.assertEqual(seq.hand_action.snapshot(),before)
        np.testing.assert_array_equal(seq.data.qpos,qpos)
        self.assertEqual(seq.status,'blocked')
        self.assertTrue(seq.collision['motion_blocked'])
        self.assertTrue(seq.collision['rejected_proposal'])
        # The raw broad phase remains honest even though direct mesh protection
        # rejects the motion outside that cover.
        self.assertTrue(seq.collision['passed'])

    def test_accepted_finger_step_preserves_held_object_clearance_evidence(self):
        seq=self.fixture(False)
        seq.collision['held_object_collisions']=[]
        seq.collision['held_object_check']='oriented-box separating axes against conveyor and support table'
        self.assertTrue(seq._advance_hand(True))
        self.assertIn('held_object_collisions',seq.collision)
        self.assertEqual(seq.collision['held_object_collisions'],[])
        self.assertEqual(seq.collision['held_object_check'],
                         'oriented-box separating axes against conveyor and support table')

    def test_unchanged_fingers_reuse_current_geometry_report_but_advance_hold_and_latch(self):
        seq=self.fixture(False)
        seq.hand_action.advance(.25,closing_allowed=True)
        seq.data.qpos[1]=1.
        # Represents the current-pose report already checked by tracking motion.
        before=copy.deepcopy(seq.collision)
        events=[]
        seq._emit=lambda *args:events.append(args)
        with patch.object(seq,'_check_collisions',side_effect=AssertionError('No geometry changed')):
            self.assertTrue(seq._advance_hand(True))
            self.assertAlmostEqual(seq.hand_action.snapshot()['hold_elapsed_s'],.01)
            self.assertEqual(seq.collision,before)
            seq.hand_action.advance(.24,closing_allowed=True)
            seq._captured=True
            self.assertTrue(seq._advance_hand(True))
        self.assertEqual(seq.hand_action.snapshot()['phase'],'held')
        self.assertEqual(seq.collision,before)
        self.assertTrue(any(event[1]=='hand_held' for event in events))

    def test_alignment_loss_applies_continuous_reopening_to_model(self):
        seq=self.fixture(False)
        self.assertTrue(seq._advance_hand(False))
        state=seq.hand_action.snapshot()
        self.assertEqual(state['phase'],'reopening')
        self.assertAlmostEqual(state['close_fraction'],.48)
        self.assertAlmostEqual(seq.data.qpos[1],.48)
        self.assertEqual(state['hold_elapsed_s'],0.)
        self.assertFalse(state['ready_to_capture'])


if __name__=='__main__':
    unittest.main()
