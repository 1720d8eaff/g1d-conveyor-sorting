"""H1 V1.2 wire fixtures, independent of hardware and ROS."""
import importlib
import importlib.util
import unittest


class RH56H1ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('g1_move.rh56h1_protocol'))
        self.p = importlib.import_module('g1_move.rh56h1_protocol')

    def test_manual_angle_read_and_predecessor_single_write_bytes(self):
        self.assertEqual(self.p.encode_read(1, 1064, 12).hex(' ').upper(),
                         'EB 90 01 04 11 28 04 0C 4E')
        self.assertEqual(self.p.encode_write(1, 1043, [1307]).hex(' ').upper(),
                         'EB 90 01 05 12 13 04 1B 05 4F')
        self.assertEqual(self.p.encode_write_ack(1, 1043).hex(' ').upper(),
                         '90 EB 01 04 12 13 04 01 2F')

    def test_manual_reply_values_and_signed_unchanged_round_trip(self):
        reply = bytes.fromhex('90 EB 01 0F 11 28 04 E8 03 E8 03 E8 03 E8 03 78 05 E8 03 61')
        decoded = self.p.decode_response(reply, expected_id=1, expected_command=0x11,
                                         expected_address=1064)
        self.assertEqual(decoded.values, (1000, 1000, 1000, 1000, 1400, 1000))
        request = self.p.decode_request(self.p.encode_write(1, 1040, [-1, -1, 1491, 1491, 1350, 880]))
        self.assertEqual(request.values[:2], (-1, -1))
        self.assertEqual(request.nbytes, 12)

    def test_corruption_length_extra_bytes_and_request_echo_are_rejected(self):
        packet = self.p.encode_read_response(1, 1064, [1491] * 6)
        for invalid in [packet[:-1], packet + b'\0', packet[:-1] + bytes([packet[-1] ^ 1]),
                        self.p.encode_read(1, 1064, 12)]:
            with self.subTest(invalid=invalid.hex()), self.assertRaises(self.p.ProtocolError):
                self.p.decode_response(invalid)

    def test_response_identity_command_address_and_negative_ack_are_rejected(self):
        for expected in [{'expected_id': 2}, {'expected_command': 0x12}, {'expected_address': 1070}]:
            with self.subTest(expected=expected), self.assertRaises(self.p.ProtocolError):
                self.p.decode_response(self.p.encode_read_response(1, 1064, [1491] * 6), **expected)
        invalid = bytearray(self.p.encode_write_ack(1, 1043))
        invalid[7] = 0
        invalid[-1] = sum(invalid[2:-1]) & 255
        with self.assertRaises(self.p.ProtocolError):
            self.p.decode_response(bytes(invalid))

    def test_invalid_integral_fields_do_not_wrap_or_truncate(self):
        for invalid in [True, 1.5, -32769, 32768]:
            with self.subTest(invalid=invalid), self.assertRaises((ValueError, TypeError)):
                self.p.encode_write(1, 1040, [invalid])
        for nbytes in [0, 1, 253, 256, True]:
            with self.subTest(nbytes=nbytes), self.assertRaises((ValueError, TypeError)):
                self.p.encode_read(1, 1064, nbytes)


if __name__ == '__main__':
    unittest.main()
