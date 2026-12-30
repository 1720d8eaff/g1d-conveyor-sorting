"""Actual model construction and contact/feedback gates, without hardware."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ContactReadyTests(unittest.TestCase):
    def test_captured_lift_uses_proprioceptive_reference_without_visual_target(self):
        import numpy as np
        from types import SimpleNamespace
        from g1_move.conveyor_contact_sequence import ContactConveyorSequence, lift_reference
        sim = ContactConveyorSequence.__new__(ContactConveyorSequence)
        feedback = dict(feedback_fresh={name: True for name in
            ('angle_act', 'force_act', 'status', 'error')},
            feedback={'error': [0]*6, 'status': [1]*6})
        sim.core = SimpleNamespace(site=0)
        sim.data = SimpleNamespace(site_xpos=np.array([[.4, .1, .9]]))
        sim.hand_bridge = SimpleNamespace(
            device=SimpleNamespace(snapshot=lambda **kw: feedback), state={})
        sim.time_s = 5.
        sim._captured = True
        sim._active_ticks = 10
        sim._stop_elapsed = sim._lift_elapsed = .2
        sim._capture_tcp = np.array([.4, .1, .9])
        sim._capture_velocity = np.array([0., -.15, 0.])
        sim._tracking_observation = lambda: self.fail('Captured lift must not request a camera target')
        sim._lift_height_correction = lambda: 0.
        feedforwards = []
        sim._tracking_motion = lambda velocity: feedforwards.append(velocity.copy()) or False
        sim._contact_active()
        expected, velocity = lift_reference(.21, sim._capture_tcp, sim._capture_velocity)
        np.testing.assert_allclose(sim.core.target, expected)
        np.testing.assert_allclose(feedforwards[0], velocity)

    def test_closure_survives_brief_alignment_loss_but_cancels_sustained_loss(self):
        from g1_move.conveyor_contact_sequence import ClosureGuard
        guard = ClosureGuard()
        self.assertFalse(guard.advance(.01, False, True, False))
        self.assertTrue(guard.advance(.01, True, True, False))
        # A closed-loop tracking fluctuation must not restart the hand.
        for _ in range(10):
            self.assertTrue(guard.advance(.01, False, False, False))
        self.assertTrue(guard.advance(.01, False, True, False))
        for _ in range(14):
            self.assertTrue(guard.advance(.01, False, False, False))
        self.assertFalse(guard.advance(.01, False, False, False))
        self.assertFalse(guard.advance(.01, False, True, False))

    def test_closure_contact_is_kept_and_no_contact_attempt_is_bounded(self):
        from g1_move.conveyor_contact_sequence import ClosureGuard
        guard = ClosureGuard()
        guard.advance(.01, True, True, False)
        for _ in range(300):
            self.assertTrue(guard.advance(.01, False, False, True))
        guard = ClosureGuard()
        guard.advance(.01, True, True, False)
        for _ in range(249):
            self.assertTrue(guard.advance(.01, True, True, False))
        self.assertFalse(guard.advance(.01, True, True, False))
        self.assertEqual(guard.reason, 'no_contact_timeout')
        for _ in range(40):
            self.assertFalse(guard.advance(.01, True, True, False), 'Must finish reopening before another close')
        self.assertFalse(guard.advance(.01, True, True, False, open_ready=True))
        self.assertTrue(guard.advance(.01, True, True, False, open_ready=True))

    def test_lift_completion_rejects_overshoot_and_object_motion_relative_to_palm(self):
        import numpy as np
        from types import SimpleNamespace
        from g1_move.conveyor_contact_sequence import ContactConveyorSequence
        for rise,slip in ((.08,0.),(.05,.02)):
            sim=ContactConveyorSequence.__new__(ContactConveyorSequence)
            sim.core=SimpleNamespace(cube=np.array([0.,0.,rise]),site=0)
            sim._capture_cube=sim._capture_tcp=np.zeros(3)
            sim._lift_target=np.array([0.,0.,.05])
            sim.data=SimpleNamespace(site_xpos=np.array([[0.,0.,.05]]))
            sim._lift_elapsed=3.;sim._hold_elapsed=0.;sim._lift_completed=False
            sim.status='running';sim.terminal_reason=None;sim._grasp_relative_slip_m=slip
            for _ in range(60):sim._update_contact_lift_outcome(0.)
            self.assertFalse(sim._lift_completed)
            self.assertNotEqual(sim.terminal_reason,'lifted_contact')

    def test_lift_starts_at_tracking_velocity_and_stops_at_actual_planned_offset(self):
        import numpy as np
        from g1_move.conveyor_contact_sequence import lift_reference
        origin = np.array([.4, .2, .9])
        velocity = np.array([.02, -.15, 0.])
        p0, v0 = lift_reference(0., origin, velocity)
        np.testing.assert_allclose(p0, origin)
        np.testing.assert_allclose(v0, velocity)
        dt = 1e-5
        p1, _ = lift_reference(dt, origin, velocity)
        np.testing.assert_allclose((p1-p0)/dt, velocity, atol=1e-7)
        end, stop = lift_reference(2.5, origin, velocity)
        np.testing.assert_allclose(end, origin+velocity*.25+[0,0,.05])
        np.testing.assert_allclose(stop, [0,0,0])
        for t in (.1,.3,.4999,.5,.5001,1.,2.499):
            p, v = lift_reference(t, origin, velocity)
            ahead, _ = lift_reference(t+dt, origin, velocity)
            np.testing.assert_allclose((ahead-p)/dt, v, atol=1e-5)

    def test_reset_clears_previous_episode_feedback_clock_and_approval(self):
        from g1_move.conveyor_contact_sequence import ContactConveyorSequence
        sim = ContactConveyorSequence(ROOT)
        try:
            sim.time_s = 5.
            sim.hand_bridge.device.apply_feedback(status=[0]*6, sim_time_s=5., source='prior episode feedback')
            sim.approval['approved'] = True
            state = sim.reset({'belt_speed_m_s':.15})
            self.assertEqual(state['time_s'],0.)
            self.assertEqual(state['tracking_time_s'],0.)
            self.assertEqual(state['stage'],'natural')
            self.assertFalse(state['approval']['approved'])
            self.assertFalse(state['cube_visible'])
            self.assertTrue(state['hand_interface']['feedback_fresh'])
            self.assertEqual(state['config']['belt_speed_m_s'],.15)
            self.assertEqual(state['hand_interface']['target_angles'],sim.hand_bridge.physics.config['default_open_angles'])
        finally:sim.close()

    def test_contact_requires_fresh_force_status_angles_and_no_fault(self):
        from g1_move.conveyor_contact_sequence import contact_ready
        physical = dict(contact_hold_ready=True, opposed_finger_contact=True)
        feedback = dict(feedback_fresh={name: True for name in
            ('angle_act','force_act','status','error')}, feedback={'error':[0]*6, 'status':[1]*6})
        self.assertTrue(contact_ready(physical, feedback, .01))
        self.assertFalse(contact_ready(physical, feedback, .03))
        for group in feedback['feedback_fresh']:
            feedback['feedback_fresh'][group] = False
            self.assertFalse(contact_ready(physical, feedback, .01))
            feedback['feedback_fresh'][group] = True
        feedback['feedback']['error'][2] = 1
        self.assertFalse(contact_ready(physical, feedback, .01))
        feedback['feedback']['error'][2] = 0
        for status in (5,6,7):
            feedback['feedback']['status'][2] = status
            self.assertFalse(contact_ready(physical, feedback, .01))
        feedback['feedback']['status'][2] = 1
        physical['contact_hold_ready'] = False
        self.assertFalse(contact_ready(physical, feedback, 0.))

    def test_new_scene_is_unapproved_with_six_drives_and_unknown_sensor_channels(self):
        from g1_move.conveyor_contact_sequence import ContactConveyorSequence
        sim = ContactConveyorSequence(ROOT)
        try:
            state = sim.snapshot()
            self.assertFalse(state['approval']['approved'])
            self.assertFalse(state['cube_visible'])
            self.assertTrue(state['contact_dynamics_enabled'])
            self.assertEqual(state['hand_physics']['actuator_count'], 6)
            self.assertEqual(state['hand_physics']['model_joint_count'], 10)
            self.assertTrue(state['hand_physics']['cube_free_body'])
            self.assertFalse(state['hand_physics']['object_welded'])
            self.assertFalse(state['physical_grasp_verified'])
            self.assertEqual(state['hand_device']['feedback']['current_act'], [None]*6)
            with self.assertRaises(ValueError):sim.approve_tracking()
            self.assertEqual(state,sim.snapshot())
            sim.hand_bridge.device.apply_feedback(status=[0,0,5,0,0,0], sim_time_s=0., source='injected protection-status test')
            before=sim.data.qpos.copy()
            sim._contact_active()
            self.assertEqual(sim.status,'blocked')
            self.assertTrue((sim.data.qpos==before).all())
            fault_state=sim.snapshot()
            self.assertFalse(fault_state['hand_interface']['feedback_fresh'])
            self.assertTrue(fault_state['hand_physics']['simulation_fault'])
        finally:sim.close()


if __name__ == '__main__':unittest.main()
