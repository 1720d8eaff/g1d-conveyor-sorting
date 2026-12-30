"""In-memory RH56H1 register device for software-in-the-loop validation.

Commands update targets only. A physics model or replay must call
apply_feedback; this device never invents force, motion, or grasp success.
Unknown registers and unsupported per-channel functions fail explicitly.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from numbers import Integral, Real
from pathlib import Path

from . import rh56h1_protocol as protocol


class FeedbackUnavailable(RuntimeError):
    pass


class DeviceDisconnected(ConnectionError):
    pass


class RegisterError(ValueError):
    pass


CHANNEL_ORDER = ('pinky', 'ring', 'middle', 'index', 'thumb_flexion', 'thumb_abduction')
STATUS_CODES = {0: 'releasing', 1: 'gripping', 2: 'position_reached', 3: 'force_reached',
                5: 'current_protection', 6: 'locked_rotor', 7: 'fault_stop'}
ERROR_BITS = {0: 'locked_rotor', 1: 'over_temperature', 2: 'over_current',
              3: 'motor_abnormal', 4: 'communication'}


@dataclass(frozen=True)
class RegisterGroup:
    name: str
    address: int
    writable: bool
    unit: str
    support: tuple[bool, ...] = (True,) * 6
    unchanged_minus_one: bool = False


_FIVE = (True, True, True, True, True, False)
REGISTER_GROUPS = (
    RegisterGroup('position_set', 1034, True, 'dimensionless_0_2000', _FIVE, True),
    RegisterGroup('angle_set', 1040, True, '0.1_degree', unchanged_minus_one=True),
    RegisterGroup('force_set', 1046, True, 'gram_force', _FIVE),
    RegisterGroup('speed_set', 1052, True, 'dimensionless_device_speed'),
    RegisterGroup('position_act', 1058, False, 'dimensionless_0_2000', _FIVE),
    RegisterGroup('angle_act', 1064, False, '0.1_degree'),
    RegisterGroup('force_act', 1070, False, 'raw_force_manual_unit_ambiguous', _FIVE),
    RegisterGroup('current_act', 1076, False, 'mA', _FIVE),
    RegisterGroup('error', 1082, False, 'bitmask'),
    RegisterGroup('status', 1088, False, 'status_code'),
    RegisterGroup('temperature', 1094, False, 'degree_C', _FIVE),
    RegisterGroup('mode', 1100, True, 'mode0_only'),
)


def _int(value, label):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f'{label} must be an integer')
    return int(value)


def _seconds(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError('simulation time must be a finite nonnegative number')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('simulation time must be a finite nonnegative number')
    return value


class RH56H1Device:
    """A transport-free H1 profile, not a firmware or actuator replica."""

    def __init__(self, profile=None):
        if profile is None:
            profile = Path(__file__).resolve().parents[2] / 'config/rh56h1_sim_profile.json'
        if isinstance(profile, (str, Path)):
            profile = json.loads(Path(profile).read_text())
        self.profile = deepcopy(profile)
        self.hand_id = _int(self.profile['hand_id'], 'hand_id')
        if not 1 <= self.hand_id <= 254:
            raise ValueError('hand_id must be 1..254')
        self.feedback_timeout_s = _seconds(self.profile['feedback_timeout_s'])
        self._groups = {group.name: group for group in REGISTER_GROUPS}
        self._targets = {group.name: [0 if enabled else None for enabled in group.support]
                         for group in REGISTER_GROUPS if group.writable}
        for name in ('angle_set', 'force_set', 'speed_set'):
            values = list(self.profile['initial_' + name])
            if len(values) != 6:
                raise ValueError(f'initial_{name} requires six channels')
            for index, value in enumerate(values):
                self._validate_value(self._groups[name], index, value, allow_missing=False)
            self._targets[name] = values
        self._feedback = {group.name: [None] * 6 for group in REGISTER_GROUPS if not group.writable}
        self._feedback_times = {name: None for name in self._feedback}
        self._feedback_sources = {name: None for name in self._feedback}
        self._last_time_s = None
        self._faults = {'disconnect': False, 'drop_feedback': False, 'bad_checksum': False}

    def _bounds(self, name, index):
        if name.startswith('angle_'):
            return self.profile['angle_limits'][index]
        if name.startswith('position_'):
            return 0, 2000
        if name == 'force_set':
            return 0, 900
        if name == 'force_act':
            return 0, 3000
        if name == 'speed_set':
            return (0, 20) if index == 5 else (0, 3000)
        if name == 'current_act':
            return 0, 1500
        if name == 'temperature':
            return 0, 100
        if name == 'error':
            return 0, 31
        if name == 'mode':
            return 0, 0
        if name == 'status':
            return 0, 7
        raise RegisterError(f'unsupported group {name}')

    def _validate_value(self, group, index, value, *, allow_missing):
        if not group.support[index]:
            if value is not None:
                raise RegisterError(f'{group.name} channel {index + 1} is unspecified by this H1 profile')
            return None
        if value is None and allow_missing:
            return None
        value = _int(value, group.name)
        if value == -1 and group.unchanged_minus_one:
            return value
        low, high = self._bounds(group.name, index)
        if not low <= value <= high:
            raise RegisterError(f'{group.name} channel {index + 1} outside [{low}, {high}]')
        if group.name == 'status' and value not in STATUS_CODES:
            raise RegisterError('undefined status code')
        return value

    def _locate(self, address):
        address = _int(address, 'address')
        for group in REGISTER_GROUPS:
            if group.address <= address < group.address + 6:
                return group, address - group.address
        raise RegisterError(f'unsupported register {address}')

    def write_registers(self, address: int, values) -> None:
        """Validate the whole transaction before changing any target register."""
        address = _int(address, 'address')
        values = tuple(values)
        if not 1 <= len(values) <= 126:
            raise RegisterError('write requires 1..126 INT16 values')
        changes = []
        for offset, value in enumerate(values):
            group, index = self._locate(address + offset)
            if not group.writable:
                raise RegisterError(f'{group.name} is read-only')
            if not group.support[index]:
                raise RegisterError(f'{group.name} channel {index + 1} has no writable definition')
            value = self._validate_value(group, index, value, allow_missing=False)
            if value != -1:
                changes.append((group.name, index, value))
        for name, index, value in changes:
            self._targets[name][index] = value

    def read_registers(self, address: int, count: int) -> list[int]:
        """Read stored values; missing feedback fails, reserved slots encode zero.

        The binary legacy six-word format cannot represent unknown channels.
        Reserved slots are zero only on this interface; snapshot exposes None
        and support masks, and a supported but unobserved channel raises.
        """
        address, count = _int(address, 'address'), _int(count, 'count')
        if not 1 <= count <= 126:
            raise RegisterError('read requires 1..126 INT16 values')
        result = []
        for offset in range(count):
            group, index = self._locate(address + offset)
            if not group.support[index]:
                result.append(0)
                continue
            value = (self._targets if group.writable else self._feedback)[group.name][index]
            if value is None:
                raise FeedbackUnavailable(f'{group.name} channel {index + 1} has no supplied feedback')
            result.append(value)
        return result

    def apply_feedback(self, *, angles=None, positions=None, forces=None, currents=None,
                       status=None, errors=None, temperatures=None, sim_time_s: float,
                       source: str) -> bool:
        """Atomically accept a model/replay observation; return False if dropped.

        Arrays are six channels, using None for unknown/unsupported values.
        Fields omitted from this call keep their own previous timestamp; new
        angle data cannot make old force data appear fresh.
        """
        now = _seconds(sim_time_s)
        if self._last_time_s is not None and now < self._last_time_s:
            raise ValueError('feedback time cannot move backwards')
        if not isinstance(source, str) or not source.strip():
            raise ValueError('feedback source must be explicit')
        updates = {}
        fields = {'angle_act': angles, 'position_act': positions, 'force_act': forces,
                  'current_act': currents, 'status': status, 'error': errors,
                  'temperature': temperatures}
        for name, values in fields.items():
            if values is None:
                continue
            values = tuple(values)
            if len(values) != 6:
                raise ValueError(f'{name} requires six channel values')
            updates[name] = [self._validate_value(self._groups[name], index, value, allow_missing=True)
                             for index, value in enumerate(values)]
        if not updates:
            raise ValueError('at least one feedback group must be supplied')
        if self._faults['drop_feedback'] or self._faults['disconnect']:
            return False
        for name, values in updates.items():
            self._feedback[name] = values
            self._feedback_times[name] = now
            self._feedback_sources[name] = source
        self._last_time_s = now
        return True

    def inject_fault(self, name: str, enabled: bool = True) -> None:
        if name not in self._faults:
            raise ValueError(f'unknown injected fault {name}')
        if type(enabled) is not bool:
            raise TypeError('enabled must be bool')
        self._faults[name] = enabled

    def transact(self, request: bytes) -> bytes:
        """Execute one in-memory wire transaction, never opening a transport."""
        if self._faults['disconnect']:
            raise DeviceDisconnected('simulated RH56H1 device disconnected')
        packet = protocol.decode_request(request)
        if packet.hand_id != self.hand_id:
            raise RegisterError('request hand_id does not match simulated device')
        if packet.command == 0x11:
            values = self.read_registers(packet.address, packet.nbytes // 2)
            reply = protocol.encode_read_response(self.hand_id, packet.address, values)
        else:
            self.write_registers(packet.address, packet.values)
            reply = protocol.encode_write_ack(self.hand_id, packet.address)
        if self._faults['bad_checksum']:
            reply = reply[:-1] + bytes([reply[-1] ^ 1])
        return reply

    def snapshot(self, *, now_s=None) -> dict:
        now = _seconds((self._last_time_s or 0.) if now_s is None else now_s)
        if self._last_time_s is not None and now < self._last_time_s:
            raise ValueError('snapshot time precedes latest feedback')
        ages = {name: None if stamp is None else now - stamp
                for name, stamp in self._feedback_times.items()}
        fresh_groups = {name: age is not None and age <= self.feedback_timeout_s
                        and not self._faults['disconnect']
                        and all(value is not None for value, supported in
                                zip(self._feedback[name], self._groups[name].support) if supported)
                        for name, age in ages.items()}
        return {
            'profile': self.profile['profile'], 'hand_id': self.hand_id,
            'channel_order': list(CHANNEL_ORDER), 'angle_unit': '0.1_degree',
            'targets': deepcopy(self._targets), 'feedback': deepcopy(self._feedback),
            'feedback_sources': dict(self._feedback_sources), 'feedback_age_s': ages,
            'feedback_fresh': fresh_groups, 'fresh': fresh_groups['angle_act'],
            'fresh_definition': 'all six angle_act channels present and within host freshness timeout',
            'supported_channels': {g.name: list(g.support) for g in REGISTER_GROUPS},
            'registers': {g.name: {'address': g.address, 'count': 6, 'writable': g.writable,
                                  'unit': g.unit} for g in REGISTER_GROUPS},
            'status_codes': dict(STATUS_CODES), 'error_bits': dict(ERROR_BITS),
            'injected_faults': dict(self._faults),
            'connected': not self._faults['disconnect'],
            'hardware_connected': False, 'hardware_execution_allowed': False,
            'physical_grasp_verified': False,
            'reserved_binary_slots': 'zero represents an unsupported slot, never a measured zero',
            'unsupported': list(self.profile['unsupported']),
        }
