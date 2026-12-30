"""Read-only measured upper-body state for MoveIt; no ROS or robot SDK imports.

Wheel and lift values are explicit model references, never measured axes or
execution evidence. Transport operations are read-only state GETs.
"""
import math
import time
import json
from pathlib import Path
from uuid import UUID

from .conveyor_protection import LOWSTATE_MAX_AGE_S
from .joints import UPPER_JOINTS


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(label + ' must be a finite number')
    return float(value)


def _references(lift_reference_m):
    lift = _number(lift_reference_m, 'explicit lift reference')
    if not 0. <= lift <= .5:
        raise ValueError('lift reference must be within 0..0.5 m')
    return dict(Left_Wheel_Joint=0., Right_Wheel_Joint=0.,
                LZ_mt_Joint=lift / 2., LZ_it_Joint=lift / 2.)


def build_joint_state(state, *, lift_reference_m, http_round_trip_s, seen_sample_ids=()):
    """Validate one raw response and return ROS-independent fields, or None if seen.

    ``age_sec`` is the board's local LowState receipt age; the entire HTTP RTT is
    added conservatively. No remote monotonic timestamp is subtracted locally.
    This function neither mutates inputs nor invents sample identities.
    """
    references = _references(lift_reference_m)
    if (not isinstance(state, dict) or type(state.get('schema_version')) is not int
            or state['schema_version'] != 1 or state.get('provenance') != 'live'
            or state.get('source_verified') is not True
            or state.get('source') != 'board raw LowState'
            or state.get('age_source') != 'local_receive'):
        raise ValueError('verified live board raw LowState with local receipt age is required')
    sample = state.get('sample_id')
    if type(sample) not in (str, int) or (isinstance(sample, str) and not sample.strip()):
        raise ValueError('a source sample_id is required')
    source_age = _number(state.get('age_sec'), 'source age')
    round_trip = _number(http_round_trip_s, 'HTTP round trip')
    age = source_age + round_trip
    if source_age < 0. or round_trip < 0. or not 0. <= age <= LOWSTATE_MAX_AGE_S:
        raise ValueError('source age plus HTTP round trip exceeds 0.10 s or is invalid')
    values = []
    for field, measured_field in (('joint_positions', 'measured_joints'),
                                  ('joint_velocities', 'measured_velocity_joints')):
        measured = state.get(measured_field)
        mapping = state.get(field)
        if (not isinstance(measured, list) or not isinstance(mapping, dict)
                or not all(name in measured for name in UPPER_JOINTS)):
            raise ValueError('all 16 upper-body positions and velocities must be measured')
        values.append([_number(mapping.get(name), field + ': ' + name) for name in UPPER_JOINTS])
    if sample in seen_sample_ids:
        return None
    names = list(references) + list(UPPER_JOINTS)
    return dict(name=names, position=list(references.values()) + values[0],
                velocity=[0.] * len(references) + values[1], metadata=dict(
                    schema_version=1, provenance='live', source=state['source'],
                    source_verified=True, sample_id=sample, source_age_sec=source_age,
                    http_round_trip_s=round_trip, age_sec=age,
                    age_source='source_local_receive_plus_http_round_trip',
                    max_age_sec=LOWSTATE_MAX_AGE_S,
                    measured_joints=list(UPPER_JOINTS), measured_velocity_joints=list(UPPER_JOINTS),
                    model_reference_joints=references, lift_reference_m=float(lift_reference_m),
                    lift_measured=False, wheels_measured=False,
                    joint_sources={name: 'model_reference' if name in references else 'board raw LowState'
                                   for name in names},
                    reference_note='Wheel zero and equal-split lift are model references, not measured axes.',
                    stamp_basis='estimated source receipt time; not hardware capture time',
                    execution_allowed=False, hardware_commands_sent=0))


class JointStateReader:
    """Read one endpoint and suppress every previously published source identity."""
    def __init__(self, client, *, lift_reference_m, clock=time.monotonic):
        _references(lift_reference_m)
        self.client, self.lift_reference_m, self.clock = client, lift_reference_m, clock
        self._seen = set()

    def poll(self):
        started = _number(self.clock(), 'local clock')
        state = self.client.request('/execution/state')
        received = _number(self.clock(), 'local clock')
        result = build_joint_state(state, lift_reference_m=self.lift_reference_m,
                                   http_round_trip_s=received-started, seen_sample_ids=self._seen)
        if result is not None:
            metadata = result['metadata']
            metadata['estimated_source_receive_monotonic_s'] = received - metadata['age_sec']
            self._seen.add(metadata['sample_id'])
        return result


class ConfiguredJointStateReader:
    """Follow completed column references, bound to the current live board boot.

    One GET /state/live supplies both boot identity and the same LowState sample.
    Unconfirmed, invalidated or prior-boot references never produce JointState.
    """
    def __init__(self, client, config_path, *, clock=time.monotonic):
        self.client, self.config_path, self.clock = client, Path(config_path), clock
        self._seen = set()

    def _reference(self):
        from .conveyor_column import validate_column_result
        config = json.loads(self.config_path.read_text())
        source = config.get('lift_reference_source') or {}
        if (not isinstance(source, dict) or source.get('kind') != 'column_motion_result_snapshot'
                or source.get('current_boot_verified') is not True
                or source.get('zero_confirmed_this_boot') is not True
                or source.get('continuous_feedback') is not False):
            raise ValueError('等待网页完成本次开机立柱升至15 cm；暂不发布模型关节状态')
        try:
            boot = str(UUID(source['boot_id']))
            evidence = Path(source['evidence_path'])
            if not evidence.is_absolute():
                raise ValueError('立柱结果证据需要绝对路径')
            result = validate_column_result(json.loads(evidence.read_text()), 'raise15')
            height = _number(config.get('lift_reference_m'), '立柱参考高度')
            if result['boot_id'] != boot or abs(result['final_height_cm']/100.-height) > 1e-9:
                raise ValueError('立柱参考与成功结果不一致')
        except (KeyError, TypeError, AttributeError, OSError) as exc:
            raise ValueError('立柱参考缺少有效的成功结果证据') from exc
        return height, source

    def poll(self):
        reference = self._reference()
        started = _number(self.clock(), 'local clock')
        live = self.client.request('/state/live')
        received = _number(self.clock(), 'local clock')
        if (not isinstance(live, dict) or live.get('mode') != 'hardware'
                or live.get('hardware_enabled') is not True or live.get('feedback_fresh') is not True
                or live.get('mode_machine') != 5 or live.get('mode_pr') != 0):
            raise ValueError('等待新鲜的板端 LowState，暂不发布模型关节状态')
        try:
            boot = str(UUID(live['board_clock_id']))
            instance = str(UUID(live['backend_instance']))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError('板端反馈缺少有效本次开机标识') from exc
        height, source = reference
        if boot != source['boot_id']:
            raise ValueError('机器人开机标识已改变，等待本次开机立柱定位结果')
        stamp = _number(live.get('feedback_received_monotonic_s'), 'LowState receipt')
        if stamp <= 0:
            raise ValueError('LowState receipt must be positive')
        # These positions, velocities and receipt identity are one _feedback()
        # snapshot in LegacyBackendObserver.snapshot(), not poll-time samples.
        state = dict(schema_version=1, provenance='live', source='board raw LowState',
            source_verified=True, age_sec=live.get('lowstate_age'), age_source='local_receive',
            sample_id=instance + ':' + repr(stamp), joint_positions=live.get('positions'),
            joint_velocities=live.get('velocities'), measured_joints=list(UPPER_JOINTS),
            measured_velocity_joints=list(UPPER_JOINTS))
        # A zero/move may revoke the saved reference while HTTP is in flight.
        if self._reference() != reference:
            raise ValueError('立柱参考在取样期间改变，等待下一份完整状态')
        result = build_joint_state(state, lift_reference_m=height,
            http_round_trip_s=received-started, seen_sample_ids=self._seen)
        if result is not None:
            metadata = result['metadata']
            metadata.update(lift_reference_source=source, board_clock_id=boot,
                http_source='/state/live', backend_instance=instance,
                estimated_source_receive_monotonic_s=received-metadata['age_sec'])
            self._seen.add(metadata['sample_id'])
        return result
