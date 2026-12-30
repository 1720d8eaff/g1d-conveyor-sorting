"""Pure RH56H1 RS485 codec; no serial, sockets, ROS, or hardware access.

The H1 V1.2 manual uses word-addressed INT16 registers, little-endian data,
EB 90 requests, 90 EB replies, and an additive checksum (not Modbus CRC).
This deliberately implements only read (0x11) and write (0x12) frames.
"""
from dataclasses import dataclass
from numbers import Integral
import struct


class ProtocolError(ValueError):
    """A frame failed structural or transaction matching validation."""


@dataclass(frozen=True)
class Packet:
    hand_id: int
    command: int
    address: int
    nbytes: int
    values: tuple[int, ...] = ()
    acknowledged: bool = False


def _integer(value, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f'{name} must be an integer')
    value = int(value)
    if not minimum <= value <= maximum:
        raise ProtocolError(f'{name} outside [{minimum}, {maximum}]')
    return value


def _header(hand_id, address):
    return (_integer(hand_id, 'hand_id', 1, 254),
            _integer(address, 'address', 0, 65535))


def _byte_count(nbytes):
    nbytes = _integer(nbytes, 'nbytes', 2, 252)
    if nbytes % 2:
        raise ProtocolError('INT16 register payload requires an even byte count')
    return nbytes


def _values(values):
    values = tuple(_integer(v, 'register value', -32768, 32767) for v in values)
    _byte_count(2 * len(values))
    return values


def _frame(header: bytes, hand_id: int, command: int, address: int, payload: bytes):
    data = bytes([hand_id, len(payload) + 3, command, address & 255, address >> 8]) + payload
    return header + data + bytes([sum(data) & 255])


def encode_read(hand_id: int, address: int, nbytes: int) -> bytes:
    hand_id, address = _header(hand_id, address)
    return _frame(b'\xEB\x90', hand_id, 0x11, address, bytes([_byte_count(nbytes)]))


def encode_write(hand_id: int, address: int, values) -> bytes:
    hand_id, address = _header(hand_id, address)
    values = _values(values)
    return _frame(b'\xEB\x90', hand_id, 0x12, address,
                  struct.pack('<' + 'h' * len(values), *values))


def encode_read_response(hand_id: int, address: int, values) -> bytes:
    hand_id, address = _header(hand_id, address)
    values = _values(values)
    return _frame(b'\x90\xEB', hand_id, 0x11, address,
                  struct.pack('<' + 'h' * len(values), *values))


def encode_write_ack(hand_id: int, address: int) -> bytes:
    hand_id, address = _header(hand_id, address)
    return _frame(b'\x90\xEB', hand_id, 0x12, address, b'\x01')


def _decode(frame, response: bool) -> Packet:
    if not isinstance(frame, (bytes, bytearray, memoryview)):
        raise TypeError('frame must be bytes')
    frame = bytes(frame)
    if len(frame) < 9:
        raise ProtocolError('frame too short')
    if frame[:2] != (b'\x90\xEB' if response else b'\xEB\x90'):
        raise ProtocolError('wrong frame header')
    if len(frame) != frame[3] + 5:
        raise ProtocolError('frame length mismatch')
    if sum(frame[2:-1]) & 255 != frame[-1]:
        raise ProtocolError('bad checksum')
    hand_id, address = _header(frame[2], frame[5] | (frame[6] << 8))
    command, payload = frame[4], frame[7:-1]
    if command not in (0x11, 0x12):
        raise ProtocolError('unsupported command')
    if not response and command == 0x11:
        if len(payload) != 1:
            raise ProtocolError('read request requires one byte count')
        return Packet(hand_id, command, address, _byte_count(payload[0]))
    if response and command == 0x12:
        if payload != b'\x01':
            raise ProtocolError('write not acknowledged')
        return Packet(hand_id, command, address, 0, acknowledged=True)
    nbytes = _byte_count(len(payload))
    values = struct.unpack('<' + 'h' * (nbytes // 2), payload)
    return Packet(hand_id, command, address, nbytes, values)


def decode_request(frame: bytes) -> Packet:
    return _decode(frame, response=False)


def decode_response(frame: bytes, *, expected_id=None, expected_command=None,
                    expected_address=None) -> Packet:
    packet = _decode(frame, response=True)
    for name, actual, expected in [('hand_id', packet.hand_id, expected_id),
                                   ('command', packet.command, expected_command),
                                   ('address', packet.address, expected_address)]:
        if expected is not None and actual != expected:
            raise ProtocolError(f'response {name} mismatch')
    return packet
