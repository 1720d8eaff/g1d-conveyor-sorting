"""Selectable simulated speed caps, without changing position/contact limits."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MotionSpeedTests(unittest.TestCase):
    def test_presets_preserve_preparation_and_reject_bad_values_atomically(self):
        from g1_move.conveyor_contact_sequence import ContactConveyorSequence
        sim = ContactConveyorSequence(ROOT)
        try:
            before = sim.snapshot()
            geometry = before['geometry']
            hand = before['hand_interface']
            for scale, waist_scale in ((3,1),(5,2),(1,1)):
                state = sim.reset({'motion_speed_scale':scale, 'waist_speed_scale':waist_scale})
                self.assertEqual(state['config']['motion_speed_scale'],scale)
                self.assertEqual(state['config']['waist_speed_scale'],waist_scale)
                self.assertAlmostEqual(state['limits']['arm_speed_rad_s'],.15*scale)
                self.assertAlmostEqual(state['limits']['waist_speed_rad_s'],.075*scale*waist_scale)
                self.assertEqual(state['limits']['arm_min_rad'],before['limits']['arm_min_rad'])
                self.assertEqual(state['limits']['arm_max_rad'],before['limits']['arm_max_rad'])
                self.assertEqual(state['limits']['waist_range_rad'],before['limits']['waist_range_rad'])
                self.assertEqual(state['preparation']['duration_s'],8.69)
                self.assertEqual(state['preparation']['speed_scale'],5)
                self.assertEqual(state['limits']['preparation_arm_speed_rad_s'],.75)
                self.assertEqual(state['geometry'],geometry)
                self.assertEqual(state['hand_interface']['speeds'],hand['speeds'])
                self.assertEqual(state['hand_interface']['force_limits_g'],hand['force_limits_g'])
                self.assertFalse(state['approval']['approved'])
            unchanged = sim.snapshot()
            for bad in (True,False,'3',2,4,0,-1,3.5,None,float('nan'),float('inf'),[],{}):
                with self.subTest(value=bad):
                    with self.assertRaises(ValueError):sim.reset({'motion_speed_scale':bad})
                    self.assertEqual(sim.snapshot(),unchanged)
            for bad in (True,False,'2',0,-1,1.5,3,None,float('nan'),float('inf'),[],{}):
                with self.subTest(waist_speed_scale=bad):
                    with self.assertRaises(ValueError):sim.reset({'waist_speed_scale':bad})
                    self.assertEqual(sim.snapshot(),unchanged)
        finally:sim.close()

    def test_core_motion_uses_selected_caps_and_retains_position_bounds(self):
        from g1_move.conveyor_sim import ConveyorSimulation
        from g1_move.joints import LEFT_JOINTS
        sim = ConveyorSimulation(ROOT)
        try:
            for scale, waist_scale in ((1,1),(3,1),(5,2)):
                previous = sim.reset({'motion_speed_scale':scale,'waist_speed_scale':waist_scale,'belt_speed_m_s':.2})
                peak_arm = peak_waist = 0.
                for _ in range(150):
                    state=sim.step()
                    for name in LEFT_JOINTS:
                        speed=abs(state['joint_positions'][name]-previous['joint_positions'][name])/.01
                        peak_arm=max(peak_arm,speed)
                        self.assertLessEqual(speed,.15*scale+1e-8)
                    speed=abs(state['waist_angle_rad']-previous['waist_angle_rad'])/.01
                    peak_waist=max(peak_waist,speed)
                    self.assertLessEqual(speed,.075*scale*waist_scale+1e-8)
                    for name,lo,hi in zip(LEFT_JOINTS,state['limits']['arm_min_rad'],state['limits']['arm_max_rad']):
                        self.assertLessEqual(lo-1e-9,state['joint_positions'][name])
                        self.assertLessEqual(state['joint_positions'][name],hi+1e-9)
                    previous=state
                if scale>1:
                    self.assertGreater(peak_arm,.15+1e-4)
                    self.assertGreater(peak_waist,.075+1e-4)
        finally:sim.close()


if __name__ == '__main__':unittest.main()
