"""Read-only bridge contracts, using synthetic HTTP responses and no ROS."""
import copy
import importlib
import json
import math
import runpy
from pathlib import Path

import pytest

from g1_move.joints import UPPER_JOINTS


def api():
    return importlib.import_module('g1_move.conveyor_joint_state')


def state(sample='123.456'):
    return dict(schema_version=1, provenance='live', source='board raw LowState',
                source_verified=True, age_sec=.01, age_source='local_receive',
                sample_id=sample,
                joint_positions={name: index / 100. for index, name in enumerate(UPPER_JOINTS)},
                joint_velocities=dict.fromkeys(UPPER_JOINTS, .02),
                measured_joints=list(UPPER_JOINTS), measured_velocity_joints=list(UPPER_JOINTS))


def build(value, **kwargs):
    return api().build_joint_state(value, lift_reference_m=.149111892,
                                   http_round_trip_s=.02, **kwargs)


def test_measured_upper_joints_and_explicit_model_references_are_separate():
    raw = state()
    before = copy.deepcopy(raw)
    result = build(raw)
    positions = dict(zip(result['name'], result['position']))
    velocities = dict(zip(result['name'], result['velocity']))
    assert len(positions) == 20
    assert {name: positions[name] for name in UPPER_JOINTS} == raw['joint_positions']
    assert {name: velocities[name] for name in UPPER_JOINTS} == raw['joint_velocities']
    assert positions['Left_Wheel_Joint'] == positions['Right_Wheel_Joint'] == 0.
    assert positions['LZ_mt_Joint'] == positions['LZ_it_Joint'] == pytest.approx(.149111892 / 2)
    metadata = result['metadata']
    assert metadata['sample_id'] == raw['sample_id']
    assert metadata['age_sec'] == pytest.approx(.03)
    assert metadata['measured_joints'] == UPPER_JOINTS
    assert metadata['lift_measured'] is False
    assert metadata['execution_allowed'] is False
    assert set(metadata['model_reference_joints']) == set(positions) - set(UPPER_JOINTS)
    assert all(metadata['joint_sources'][name] == 'model_reference' for name in metadata['model_reference_joints'])
    assert raw == before


@pytest.mark.parametrize('key,value', [
    ('schema_version', True), ('provenance', 'simulation'), ('source_verified', 1),
    ('source_verified', False), ('source', 'synthesized JointState'),
    ('age_source', 'remote_clock'), ('age_sec', .081), ('age_sec', -.01),
    ('age_sec', math.nan), ('age_sec', True), ('sample_id', ''), ('sample_id', '  '),
    ('sample_id', None), ('sample_id', True), ('sample_id', 1.5),
    ('measured_joints', UPPER_JOINTS[:-1]), ('measured_velocity_joints', []),
])
def test_untrusted_or_incomplete_source_is_rejected(key, value):
    raw = state()
    raw[key] = value
    with pytest.raises(ValueError):
        build(raw)


@pytest.mark.parametrize('group', ['joint_positions', 'joint_velocities'])
@pytest.mark.parametrize('bad', [None, math.nan, math.inf, True, '0.1'])
def test_every_measured_axis_requires_a_finite_number(group, bad):
    raw = state()
    raw[group][UPPER_JOINTS[-1]] = bad
    with pytest.raises(ValueError):
        build(raw)


@pytest.mark.parametrize('rtt', [-.001, math.nan, math.inf, True, .091])
def test_http_round_trip_cannot_hide_stale_state(rtt):
    with pytest.raises(ValueError):
        api().build_joint_state(state(), lift_reference_m=.149111892, http_round_trip_s=rtt)


@pytest.mark.parametrize('lift', [None, True, math.nan, -.001, .501])
def test_lift_reference_must_be_explicit_and_valid(lift):
    with pytest.raises(ValueError):
        api().build_joint_state(state(), lift_reference_m=lift, http_round_trip_s=.02)


def test_exact_freshness_boundary_and_duplicate_identity():
    result = api().build_joint_state(state(), lift_reference_m=0., http_round_trip_s=.09)
    assert result['metadata']['age_sec'] == pytest.approx(.1)
    assert build(state(), seen_sample_ids={'123.456'}) is None


def test_poll_only_reads_execution_state_and_never_republishes_old_samples():
    calls = []
    samples = iter(['a', 'a', 'b', 'a'])

    class Client:
        def request(self, path, payload=None):
            calls.append((path, payload))
            return state(next(samples))

    ticks = iter([10., 10.02, 11., 11.02, 12., 12.02, 13., 13.02])
    bridge = api().JointStateReader(Client(), lift_reference_m=.149111892,
                                    clock=lambda: next(ticks))
    first, duplicate, second, repeated_old = [bridge.poll() for _ in range(4)]
    assert first['metadata']['sample_id'] == 'a'
    assert first['metadata']['estimated_source_receive_monotonic_s'] == pytest.approx(9.99)
    assert second['metadata']['sample_id'] == 'b'
    assert duplicate is repeated_old is None
    assert calls == [('/execution/state', None)] * 4


def test_launcher_rejects_invalid_explicit_lift_before_importing_ros():
    launcher = Path(__file__).resolve().parents[1] / 'tools/run_conveyor_joint_state_bridge.py'
    module = runpy.run_path(str(launcher))
    with pytest.raises(SystemExit) as raised:
        module['main'](['--lift-reference-m', '-1'])
    assert raised.value.code == 2


BOOT = '56a4be91-2e76-4196-bb40-719183930750'
OTHER_BOOT = '9895e68b-1755-47f6-9690-e17155caee8f'
INSTANCE = '7cfe195b-cf22-425c-a0ef-fc7211d9fe43'


def column_config(tmp_path, *, height=.149, boot=BOOT):
    result_path = tmp_path / ('column-' + str(height) + '.json')
    result_path.write_text(json.dumps(dict(action='raise15', completed=True,
        stop_confirmed=True, boot_id=boot, zero_feedback_m=0.,
        final_feedback_m=height, final_height_cm=height*100, target_cm=15.)))
    config = dict(lift_reference_m=height, lift_reference_source=dict(
        kind='column_motion_result_snapshot', boot_id=boot, current_boot_verified=True,
        zero_confirmed_this_boot=True, continuous_feedback=False, evidence_path=str(result_path)))
    path = tmp_path / 'hardware.json'
    path.write_text(json.dumps(config))
    return path, config


class LiveBoard:
    def __init__(self):
        self.boot, self.receipt, self.calls = BOOT, 1., []
        self.after_sample = lambda: None

    def request(self, path, payload=None):
        self.calls.append((path, payload))
        assert path == '/state/live' and payload is None
        self.receipt += .05
        self.after_sample()
        raw = state()
        return dict(mode='hardware', hardware_enabled=True, feedback_fresh=True,
            mode_machine=5, mode_pr=0, lowstate_age=.01,
            positions=raw['joint_positions'], velocities=raw['joint_velocities'],
            feedback_received_monotonic_s=self.receipt, board_clock_id=self.boot,
            backend_instance=INSTANCE)


def configured_reader(board, path):
    assert hasattr(api(), 'ConfiguredJointStateReader'), 'bridge still freezes startup lift'
    return api().ConfiguredJointStateReader(board, path, clock=lambda: 10.)


def test_configured_bridge_waits_for_current_boot_and_resumes_with_new_column_result(tmp_path):
    path, config = column_config(tmp_path, boot=OTHER_BOOT)
    board = LiveBoard()
    reader = configured_reader(board, path)
    with pytest.raises(ValueError, match='开机'):
        reader.poll()
    column_config(tmp_path)
    result = reader.poll()
    values = dict(zip(result['name'], result['position']))
    assert values['LZ_mt_Joint'] == values['LZ_it_Joint'] == pytest.approx(.0745)
    assert result['metadata']['lift_measured'] is False
    assert result['metadata']['lift_reference_source']['kind'] == 'column_motion_result_snapshot'
    assert result['metadata']['board_clock_id'] == BOOT
    assert board.calls == [('/state/live', None)] * 2


def test_configured_bridge_updates_height_without_restart_and_stops_on_invalidation(tmp_path):
    path, config = column_config(tmp_path)
    reader = configured_reader(LiveBoard(), path)
    assert reader.poll()['metadata']['lift_reference_m'] == .149
    config['lift_reference_source']['current_boot_verified'] = False
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='立柱'):
        reader.poll()
    column_config(tmp_path, height=.151)
    result = reader.poll()
    assert result['metadata']['lift_reference_m'] == .151
    assert dict(zip(result['name'], result['position']))['LZ_it_Joint'] == pytest.approx(.0755)


@pytest.mark.parametrize('change', [
    {'completed': False}, {'stop_confirmed': False}, {'boot_id': OTHER_BOOT},
    {'final_height_cm': 30.}, {'action': 'zero'},
])
def test_configured_bridge_requires_successful_matching_column_evidence(tmp_path, change):
    path, config = column_config(tmp_path)
    evidence = Path(config['lift_reference_source']['evidence_path'])
    result = json.loads(evidence.read_text()); result.update(change)
    evidence.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        configured_reader(LiveBoard(), path).poll()


def test_configured_bridge_does_not_publish_if_column_invalidates_during_feedback(tmp_path):
    path, config = column_config(tmp_path)
    board = LiveBoard()
    def invalidate():
        config['lift_reference_source']['current_boot_verified'] = False
        path.write_text(json.dumps(config))
    board.after_sample = invalidate
    with pytest.raises(ValueError, match='立柱'):
        configured_reader(board, path).poll()
