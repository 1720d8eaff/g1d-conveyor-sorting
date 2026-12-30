"""Staged closure through the actual H1 codec/device/physics chain."""
import unittest
import numpy as np
from g1_move.rh56h1_sim_bridge import RH56H1SimBridge
from test_rh56h1_physics import ROOT, PALM, PALM_Q, CUBE, CUBE_Q, BOXES


def make_bridge():
    bridge=RH56H1SimBridge(ROOT)
    bridge.reset(now_s=0.,palm_position=PALM,palm_quaternion=PALM_Q,
                 cube_position=CUBE,cube_quaternion=CUBE_Q,belt_geometry=BOXES)
    return bridge


class StagedBridgeTests(unittest.TestCase):
    def test_physical_staged_grasp_lift_and_release_without_more_force(self):
        bridge=make_bridge()
        capture_time=None
        phases=set()
        for tick in range(300):
            time=(tick+1)*.01
            if tick==10:bridge.command(True)
            state=bridge.step(.01,now_s=time,palm_position=PALM+[0.,0.,.05*np.clip(time-1.,0.,1.)],palm_quaternion=PALM_Q)
            phases.add(state['grasp_control']['phase'])
            if state['contact_hold_ready'] and capture_time is None:
                capture_time=time
                bridge.mark_captured()
        self.assertIsNotNone(capture_time)
        self.assertLess(capture_time-.1,1.)
        self.assertGreater(state['cube_lift_m'],.049)
        self.assertLess(state['relative_speed_m_s'],.02)
        self.assertFalse(state['grasp_control']['pause_lift_requested'])
        self.assertTrue({'fast_approach','slow_search','contact_seating','holding'} <= phases)
        commands=list(bridge.commands)
        forces=[row for row in commands if row['address']==1046]
        self.assertEqual(len(forces),1)
        self.assertEqual(forces[0]['values'],[800]*5)
        for row in commands:
            self.assertTrue(row['request_hex'].startswith('eb90'))
            self.assertTrue(row['response_hex'].startswith('90eb'))
            if row['address']==1040:
                for i in (2,3,4):
                    self.assertGreaterEqual(row['values'][i],bridge.physics.config['default_grasp_angles'][i])
                    self.assertLessEqual(row['values'][i],bridge.physics.config['default_open_angles'][i])
            if row['address']==1052:
                self.assertTrue(all(a<=b for a,b in zip(row['values'],bridge.physics.config['default_speeds'])))
        bridge.command(False)
        self.assertFalse(bridge.controller.captured)
        for tick in range(150):
            state=bridge.step(.01,now_s=3.+(tick+1)*.01,palm_position=PALM+[0.,0.,.05],palm_quaternion=PALM_Q)
        self.assertLess(state['cube_lift_m'],.005)
        self.assertFalse(state['contact_hold_ready'])

    def test_repeat_request_does_not_restart_closure_and_capture_needs_contact(self):
        bridge=make_bridge()
        bridge.command(True)
        before=list(bridge.commands)
        bridge.command(True)
        self.assertEqual(list(bridge.commands),before)
        with self.assertRaises(RuntimeError):bridge.mark_captured()
        self.assertFalse(bridge.controller.captured)
        bridge.command(False)
        self.assertEqual(bridge.device.snapshot()['targets']['angle_set'],bridge.physics.config['default_open_angles'])
        self.assertEqual(bridge.device.snapshot()['targets']['force_set'],bridge.physics.config['default_force_g'])


if __name__=='__main__':unittest.main()
