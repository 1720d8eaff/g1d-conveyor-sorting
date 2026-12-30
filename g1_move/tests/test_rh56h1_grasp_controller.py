"""Staged controller policy tests independent of MuJoCo."""
import copy
import json
from pathlib import Path
import unittest
from g1_move.rh56h1_grasp_controller import RH56H1GraspController

ROOT = Path(__file__).resolve().parents[1]


def feedback(angles=None, contacts=(), forces=None, speed=0.):
    angles = angles or [1491,1491,1491,1491,1350,880]
    return dict(angles_actual=angles, force_g=forces or [0.,0.,0.,0.,0.,None],
                contacting_channels=list(contacts), relative_speed_m_s=speed, contact_hold_ready=False)


def device():
    return dict(feedback_fresh={name:True for name in ('angle_act','force_act','status','error')},
                feedback=dict(error=[0]*6,status=[2]*6))


class GraspControllerTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'config/rh56h1_physics.json').read_text())
        self.policy=json.loads((ROOT/'config/rh56h1_grasp_control.json').read_text())
        self.c=RH56H1GraspController(self.cfg,self.policy)

    def test_start_at_intermediate_angles_and_preserve_unused_fingers(self):
        plan=self.c.request(True)
        self.assertEqual(plan['angles'][:2],[-1,-1])
        for i in (2,3,4):
            self.assertGreater(plan['angles'][i],self.cfg['default_grasp_angles'][i])
            self.assertLess(plan['angles'][i],self.cfg['default_open_angles'][i])
        self.assertFalse(self.c.snapshot()['pause_lift_requested'])

    def test_fingers_slow_independently_and_no_one_frame_open(self):
        self.c.request(True)
        for _ in range(4):
            plan=self.c.advance(.01,feedback(contacts=['thumb_flexion'],forces=[0,0,0,0,100,None]),device())
        self.assertEqual(plan['speeds'][4],self.policy['contact_speed'])
        self.assertEqual(plan['speeds'][2],self.cfg['default_speeds'][2])
        self.assertEqual(plan['angles'][4],self.cfg['default_grasp_angles'][4])
        plan=self.c.advance(.01,feedback(),device())
        self.assertEqual(plan['angles'][4],self.cfg['default_grasp_angles'][4])
        self.assertNotEqual(self.c.snapshot()['phase'],'open')
        self.assertFalse(self.c.snapshot()['pause_lift_requested'])

    def test_progress_enters_slow_search_before_contact(self):
        self.c.request(True)
        plan=self.c.advance(.01,feedback(angles=[1491,1491,1410,1410,1299,880]),device())
        self.assertEqual(plan['speeds'][2:5],[self.policy['search_speed']]*3)
        self.assertEqual(plan['angles'][2:5],self.cfg['default_grasp_angles'][2:5])

    def test_slip_pause_only_after_capture_and_is_debounced(self):
        self.c.request(True)
        p=feedback(contacts=['index','thumb_flexion'],forces=[0,0,0,100,100,None],speed=.04)
        for _ in range(10):self.c.advance(.01,p,device())
        self.assertFalse(self.c.snapshot()['pause_lift_requested'])
        self.c.mark_captured()
        for _ in range(4):self.c.advance(.01,p,device())
        self.assertFalse(self.c.snapshot()['pause_lift_requested'])
        self.c.advance(.01,p,device())
        self.assertTrue(self.c.snapshot()['pause_lift_requested'])
        p['relative_speed_m_s']=0.
        for _ in range(10):self.c.advance(.01,p,device())
        self.assertFalse(self.c.snapshot()['pause_lift_requested'])
        self.c.request(False)
        self.assertFalse(self.c.snapshot()['captured'])

    def test_all_outputs_stay_inside_original_close_range_and_speed_limit(self):
        self.c.request(True)
        for _ in range(100):
            plan=self.c.advance(.01,feedback(contacts=['middle','index','thumb_flexion'],forces=[0,0,200,300,600,None],speed=.04),device())
            for i in (2,3,4):
                self.assertGreaterEqual(plan['angles'][i],self.cfg['default_grasp_angles'][i])
                self.assertLessEqual(plan['angles'][i],self.cfg['default_open_angles'][i])
                self.assertLessEqual(plan['speeds'][i],self.cfg['default_speeds'][i])
            self.assertNotIn('forces',plan)

    def test_stale_feedback_blocks_without_mutating_commands(self):
        self.c.request(True)
        before=self.c.snapshot()
        d=device();d['feedback_fresh']['force_act']=False
        with self.assertRaises(RuntimeError):self.c.advance(.01,feedback(),d)
        self.assertEqual(self.c.snapshot(),before)


if __name__=='__main__':unittest.main()
