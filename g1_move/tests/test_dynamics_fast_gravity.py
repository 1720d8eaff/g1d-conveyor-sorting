"""Cached offline gravity computation; no hardware or scheduling claims."""
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip('pinocchio', reason='Optional isolated dynamics runtime')
from g1_move.dynamics import GravityCandidate
from g1_move.joints import UPPER_JOINTS
from g1_move.model import _resolve_joints, load_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def positions():
    return json.loads((ROOT/'config/offline_state.json').read_text())['joint_positions']


@pytest.fixture(scope='module')
def candidate():
    return GravityCandidate(load_model(ROOT, group='upper_body'))


def test_numeric_path_matches_report_and_pinocchio_for_multiple_full_poses(candidate, positions):
    for change in ({}, {'left_shoulder_roll_joint': .35, 'left_elbow_joint': 1.1},
                   {'right_shoulder_roll_joint': -.35, 'right_elbow_joint': 1.1},
                   {'Yaw_Joint': .15, 'torso_Joint': .08}):
        q = dict(positions, **change)
        result = candidate.gravity_only(q)
        report = candidate.evaluate(q)
        vector = candidate._q(q)
        data = candidate.model.createData()
        expected = candidate.pin.computeGeneralizedGravity(candidate.model, data, vector)
        assert result == pytest.approx([expected[candidate.indices[n]] for n in UPPER_JOINTS], abs=1e-12)
        assert result == pytest.approx(report['gravity_nm'], abs=1e-12)
        assert len(result) == 16 and all(type(v) is float for v in result)
        assert report['potential_energy_j'] == pytest.approx(candidate.potential_energy(q))
        assert report['verified'] is False and report['execution_allowed'] is False


def test_input_forms_and_extra_numeric_values_preserve_existing_contract(candidate, positions):
    expected = candidate.gravity_only(positions)
    sequence = [positions[n] for n in UPPER_JOINTS]
    for value in (sequence, tuple(sequence), np.asarray(sequence),
                  {'joint_positions': positions, 'provenance': 'offline'},
                  dict(positions, unused_numeric_field=123.)):
        assert candidate.gravity_only(value) == pytest.approx(expected)


@pytest.mark.parametrize('failure', ['missing', 'short', 'nan', 'inf', 'bool', 'string',
                                     'extra_nan', 'extra_bool', 'extra_string', 'fixed_bool',
                                     'fixed_changed', 'limit', 'none', 'nested_none', 'huge_int'])
def test_invalid_input_is_rejected_without_corrupting_following_calls(candidate, positions, failure):
    bad = copy.deepcopy(positions)
    if failure == 'missing': bad.pop(UPPER_JOINTS[-1])
    elif failure == 'short': bad = [0.] * 15
    elif failure == 'nan': bad[UPPER_JOINTS[0]] = float('nan')
    elif failure == 'inf': bad[UPPER_JOINTS[0]] = float('inf')
    elif failure == 'bool': bad[UPPER_JOINTS[0]] = True
    elif failure == 'string': bad[UPPER_JOINTS[0]] = '0.1'
    elif failure == 'extra_nan': bad['unknown_joint'] = float('nan')
    elif failure == 'extra_bool': bad['unknown_joint'] = False
    elif failure == 'extra_string': bad['unknown_joint'] = 'ignored?'
    elif failure == 'fixed_bool': bad['Left_Wheel_Joint'] = False
    elif failure == 'fixed_changed': bad['LZ_mt_Joint'] = .15
    elif failure == 'limit': bad['left_elbow_joint'] = 99.
    elif failure == 'none': bad = None
    elif failure == 'nested_none': bad = {'joint_positions': None}
    elif failure == 'huge_int': bad[UPPER_JOINTS[0]] = 10**400
    with pytest.raises(ValueError): candidate.gravity_only(bad)
    assert np.isfinite(candidate.gravity_only(positions)).all()


def test_cached_limits_and_station_tolerances_match_resolver(candidate, positions):
    joint = 'left_elbow_joint'
    upper = candidate.model.upperPositionLimit[candidate.indices[joint]]
    for delta in (0., 0.5e-7, 2e-7):
        value = dict(positions, **{joint: float(upper)+delta})
        if delta <= 1e-7:
            _resolve_joints(candidate.config, value)
            assert len(candidate.gravity_only(value)) == 16
        else:
            with pytest.raises(ValueError): _resolve_joints(candidate.config, value)
            with pytest.raises(ValueError): candidate.gravity_only(value)
    station = candidate.config['fixed_joint_defaults']['LZ_mt_Joint']
    for delta in (0.5e-9, 2e-9):
        value = dict(positions, LZ_mt_Joint=station+delta)
        if delta <= 1e-9:
            _resolve_joints(candidate.config, value)
            assert candidate.gravity_only(value) == pytest.approx(candidate.gravity_only(positions))
        else:
            with pytest.raises(ValueError): _resolve_joints(candidate.config, value)
            with pytest.raises(ValueError): candidate.gravity_only(value)


def test_numeric_path_does_not_parse_files_or_compute_diagnostic_energy(candidate, positions, monkeypatch):
    expected = candidate.gravity_only(positions)
    def forbidden(*args, **kwargs):
        raise AssertionError('gravity-only hot path used diagnostic file/FK work')
    monkeypatch.setattr(ET, 'parse', forbidden)
    monkeypatch.setattr(candidate, 'potential_energy', forbidden)
    monkeypatch.setattr(candidate.pin, 'neutral', forbidden)
    assert candidate.gravity_only(positions) == pytest.approx(expected)


def test_config_and_returned_values_are_detached(positions):
    config = load_model(ROOT, group='upper_body')
    value = GravityCandidate(config)
    expected = value.gravity_only(positions)
    config['fixed_joint_defaults']['LZ_mt_Joint'] = .2
    config['joint_limits']['left_elbow_joint'][0] = 999.
    returned = value.gravity_only(positions)
    returned[0] = 999.
    assert value.gravity_only(positions) == pytest.approx(expected)
    assert value.config['fixed_joint_defaults']['LZ_mt_Joint'] == .075
    detached_q = value._q(positions)
    detached_q[:] = 999.
    assert value.gravity_only(positions) == pytest.approx(expected)


def test_existing_report_payload_is_detached(positions):
    payload = {'id': 'test', 'attachment_link': 'right_grasp_tcp', 'mass_kg': .2,
               'com_m': [.01, 0, 0], 'inertia_kg_m2': [.0001, 0, 0, .0001, 0, .0001],
               'collision': {'center_m': [0, 0, 0], 'size_m': [.04, .04, .04]}, 'verified': False}
    value = GravityCandidate(load_model(ROOT, group='upper_body', payload=payload))
    result = value.evaluate(positions)
    result['payload']['com_m'][0] = 999.
    assert value.evaluate(positions)['payload']['com_m'][0] == .01


def test_concurrent_calls_serialize_pinocchio_data_and_copy_results(candidate, positions, monkeypatch):
    poses = [dict(positions, left_shoulder_roll_joint=.2+i*.01) for i in range(12)]
    expected = [candidate.gravity_only(q) for q in poses]
    compute = candidate.pin.computeGeneralizedGravity
    guard = threading.Lock()
    counts = {'active': 0, 'max_active': 0}
    def observed(*args):
        with guard:
            counts['active'] += 1
            counts['max_active'] = max(counts['active'], counts['max_active'])
        try:
            time.sleep(.001)
            return compute(*args)
        finally:
            with guard: counts['active'] -= 1
    monkeypatch.setattr(candidate.pin, 'computeGeneralizedGravity', observed)
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(candidate.gravity_only, poses))
    assert counts['max_active'] == 1
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_nonfinite_backend_result_is_rejected(candidate, positions, monkeypatch):
    monkeypatch.setattr(candidate.pin, 'computeGeneralizedGravity',
                        lambda *args: np.full(16, float('nan')))
    with pytest.raises(ValueError, match='gravity'): candidate.gravity_only(positions)


@pytest.mark.parametrize('failure', ['nan', 'bool', 'out_of_limit', 'active_default', 'unknown_default'])
def test_invalid_fixed_station_configuration_is_rejected_before_freezing(failure):
    config = load_model(ROOT, group='upper_body')
    if failure == 'nan': config['fixed_joint_defaults']['LZ_mt_Joint'] = float('nan')
    elif failure == 'bool': config['fixed_joint_defaults']['Left_Wheel_Joint'] = False
    elif failure == 'out_of_limit': config['fixed_joint_defaults']['LZ_mt_Joint'] = .3
    elif failure == 'active_default': config['fixed_joint_defaults'][UPPER_JOINTS[0]] = 0.
    elif failure == 'unknown_default': config['fixed_joint_defaults']['invented_joint'] = 0.
    with pytest.raises(ValueError): GravityCandidate(config)
