"""Protocol-compatible state is not contact or physical grasp evidence."""
import importlib
import importlib.util
import unittest


class RH56H1DeviceTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('g1_move.rh56h1_device'))
        self.m = importlib.import_module('g1_move.rh56h1_device')
        self.p = importlib.import_module('g1_move.rh56h1_protocol')
        self.device = self.m.RH56H1Device()
        self.angles = [1600, 1600, 1491, 1491, 1350, 880]

    def test_write_ack_changes_target_without_fabricating_feedback(self):
        ack = self.device.transact(self.p.encode_write(1, 1043, [1307]))
        self.assertEqual(self.p.decode_response(ack).command, 0x12)
        snapshot = self.device.snapshot(now_s=0)
        self.assertEqual(snapshot['targets']['angle_set'][3], 1307)
        self.assertIsNone(snapshot['feedback']['angle_act'][3])
        self.assertFalse(snapshot['fresh'])
        self.assertFalse(snapshot['physical_grasp_verified'])
        with self.assertRaises(self.m.FeedbackUnavailable):
            self.device.read_registers(1064, 6)

    def test_unchanged_single_write_and_atomic_invalid_group(self):
        before = self.device.snapshot(now_s=0)['targets']['angle_set']
        self.device.write_registers(1040, [-1, -1, 1307, 1307, 1350, 880])
        self.assertEqual(self.device.read_registers(1040, 2), before[:2])
        before = self.device.snapshot(now_s=0)
        with self.assertRaises(ValueError):
            self.device.write_registers(1042, [1400, 9999])
        self.assertEqual(before, self.device.snapshot(now_s=0))

    def test_read_only_unknown_and_undefined_thumb_force_are_not_silently_accepted(self):
        for address, values in [(1064, [1300]), (999, [1]), (1051, [200]),
                                (1057, [2000]), (1100, [1]), (1040, [True])]:
            with self.subTest(address=address), self.assertRaises((ValueError, TypeError)):
                self.device.write_registers(address, values)
        self.device.write_registers(1057, [10])
        self.assertEqual(self.device.read_registers(1057, 1), [10])

    def test_only_supplied_feedback_is_fresh_and_force_is_not_a_grasp_flag(self):
        self.device.apply_feedback(angles=self.angles, sim_time_s=1,
                                   source='mujoco_joint_mapping')
        self.assertEqual(self.device.read_registers(1064, 6), self.angles)
        state = self.device.snapshot(now_s=1.1)
        self.assertTrue(state['fresh'])
        self.assertEqual(state['feedback_sources']['angle_act'], 'mujoco_joint_mapping')
        self.assertIsNone(state['feedback']['force_act'][0])
        self.assertFalse(self.device.snapshot(now_s=1.6)['fresh'])
        self.device.apply_feedback(angles=self.angles, forces=[0, 0, 200, 210, 180, None],
                                   sim_time_s=2, source='mujoco_contact_projection')
        self.assertEqual(self.device.read_registers(1070, 6), [0, 0, 200, 210, 180, 0])
        state = self.device.snapshot(now_s=2)
        self.assertFalse(state['supported_channels']['force_act'][5])
        self.assertFalse(state['physical_grasp_verified'])

    def test_feedback_validation_is_atomic_and_time_cannot_reverse(self):
        self.device.apply_feedback(angles=self.angles, sim_time_s=1, source='simulation')
        before = self.device.snapshot(now_s=1)
        for kwargs in [{'angles': [1491] * 5}, {'angles': [9999] * 6},
                       {'angles': self.angles, 'forces': [1, 2, 3, 4, 5, 6]},
                       {'angles': self.angles, 'sim_time_s': .5}]:
            args = {'angles': self.angles, 'sim_time_s': 1, 'source': 'simulation'}
            args.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                self.device.apply_feedback(**args)
            self.assertEqual(before, self.device.snapshot(now_s=1))

    def test_disconnect_dropped_feedback_and_checksum_fault_are_explicit(self):
        self.device.apply_feedback(angles=self.angles, sim_time_s=0, source='simulation')
        self.device.inject_fault('drop_feedback', True)
        self.device.apply_feedback(angles=[1500, 1500, 1307, 1307, 1350, 880],
                                   sim_time_s=1, source='simulation')
        self.assertFalse(self.device.snapshot(now_s=1)['fresh'])
        self.assertEqual(self.device.read_registers(1064, 6), self.angles)
        self.device.inject_fault('disconnect', True)
        with self.assertRaises(self.m.DeviceDisconnected):
            self.device.transact(self.p.encode_read(1, 1064, 12))
        self.device.inject_fault('disconnect', False)
        self.device.inject_fault('bad_checksum', True)
        bad = self.device.transact(self.p.encode_read(1, 1064, 12))
        with self.assertRaises(self.p.ProtocolError):
            self.p.decode_response(bad)

    def test_status_errors_and_temperature_are_injected_not_invented(self):
        self.device.apply_feedback(angles=self.angles, status=[2, 2, 3, 3, 3, 2],
                                   errors=[0, 0, 0, 0, 0, 0],
                                   temperatures=[25, 25, 26, 26, 26, None],
                                   currents=[0, 0, 200, 210, 200, None],
                                   sim_time_s=1, source='test_fixture')
        self.assertEqual(self.device.read_registers(1088, 6), [2, 2, 3, 3, 3, 2])
        self.assertEqual(self.device.read_registers(1094, 6), [25, 25, 26, 26, 26, 0])
        self.assertFalse(self.device.snapshot(now_s=1)['hardware_connected'])

    def test_response_id_and_whole_payload_validation_prevent_partial_changes(self):
        before = self.device.snapshot(now_s=0)
        for request in [self.p.encode_write(2, 1043, [1307]),
                        self.p.encode_write(1, 1042, [1307, 9999])]:
            with self.assertRaises(ValueError):
                self.device.transact(request)
            self.assertEqual(before, self.device.snapshot(now_s=0))

    def test_direct_api_cannot_write_reserved_null_or_refresh_omitted_force(self):
        with self.assertRaises(ValueError):
            self.device.write_registers(1051, [None])
        self.device.apply_feedback(angles=self.angles, forces=[0, 0, 100, 100, 100, None],
                                   sim_time_s=0, source='contact_fixture')
        self.device.apply_feedback(angles=self.angles, sim_time_s=1, source='kinematics')
        state = self.device.snapshot(now_s=1)
        self.assertTrue(state['feedback_fresh']['angle_act'])
        self.assertFalse(state['feedback_fresh']['force_act'])
        self.assertEqual(state['feedback_sources']['force_act'], 'contact_fixture')


if __name__ == '__main__':
    unittest.main()
