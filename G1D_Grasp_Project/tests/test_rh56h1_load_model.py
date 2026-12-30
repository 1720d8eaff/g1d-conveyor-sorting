"""Offline replacement must not retain old hand mass or invent missing data."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools/prepare_rh56h1_load_model.py'
SOURCE = ROOT / 'laptop/ros_packages/g1_d_description/g1_d.urdf'


def load_tool():
    assert TOOL.exists(), 'offline RH56H1 model preparer is missing'
    spec = importlib.util.spec_from_file_location('prepare_rh56h1_load_model', TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest(complete=False):
    # Synthetic COM/inertia/mount values test the builder, not RH56H1 hardware.
    data = {
        'schema': 'g1d_rh56h1_load_model/v1',
        'source': {'sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        'additional_mount_mass_kg': 0.0,
        'hands': {},
    }
    for side in ('left', 'right'):
        data['hands'][side] = {
            'mass_kg': 0.47, 'mass_tolerance_kg': 0.01,
            'com_in_hand_base_m': [0.1, 0.02, 0.03] if complete else None,
            'inertia_at_com_kg_m2': [0.001, 0.0, 0.0, 0.002, 0.0, 0.0025] if complete else None,
            'wrist_to_hand': {'xyz_m': [0.04, 0.003, 0.0], 'rpy_rad': [0.1, -0.2, 0.3]} if complete else None,
            'finger_posture': 'synthetic rigid payload' if complete else None,
            'hand_base_frame_definition': 'synthetic fixture XYZ axes' if complete else None,
            'mass_properties_source': 'synthetic test, not hardware data' if complete else None,
            'mount_transform_source': 'synthetic test, not hardware data' if complete else None,
        }
    return data


def test_missing_com_and_mount_produce_only_explicit_incomplete_arm_model():
    module = load_tool()
    arm_xml, candidate, report = module.prepare(SOURCE.read_bytes(), manifest())
    assert candidate is None
    assert report['static_gravity_inputs_complete'] is False
    assert report['dynamic_inputs_complete'] is False
    assert report['model_verified'] is False
    assert report['execution_allowed'] is False
    assert 'left.com_in_hand_base_m' in report['missing_fields']
    assert 'right.wrist_to_hand' in report['missing_fields']
    root = ET.fromstring(arm_xml)
    assert len(root.findall('link')) == 25
    assert len(root.findall('joint')) == 24
    assert report['robot_without_hands_mass_kg'] == pytest.approx(69.33014202)
    assert report['candidate_mass_kg'] is None
    assert root.find('.//mesh') is None  # Numeric artifact needs no missing meshes.
    assert all('_hand_' not in x.get('name', '') for x in root)


def test_replacement_removes_both_old_hands_and_preserves_arm_dynamics():
    module = load_tool()
    original = ET.fromstring(SOURCE.read_bytes())
    _, candidate, report = module.prepare(SOURCE.read_bytes(), manifest(complete=True))
    replacement = ET.fromstring(candidate)
    links = {x.get('name'): x for x in replacement.findall('link')}
    assert len(links) == 27
    assert 'left_hand_palm_link' not in links and 'right_hand_palm_link' not in links
    assert report['candidate_mass_kg'] == pytest.approx(70.27014202)
    assert report['removed_mass_kg'] == pytest.approx({'left': 0.69654599, 'right': 0.69654599})
    assert report['static_gravity_inputs_complete'] is True
    assert report['dynamic_inputs_complete'] is True
    # A supplied model still does not certify installed hardware or enable motion.
    assert report['model_verified'] is False and report['execution_allowed'] is False
    for old in original.findall('link'):
        if '_hand_' not in old.get('name'):
            new = links[old.get('name')]
            assert ET.tostring(old.find('inertial')) == ET.tostring(new.find('inertial'))
    for old in original.findall('joint'):
        if '_hand_' not in old.get('name'):
            new = replacement.find("joint[@name='%s']" % old.get('name'))
            assert ET.tostring(old) == ET.tostring(new)


def test_built_payload_contributes_gravity_with_its_mount_and_com():
    module = load_tool()
    sys.path.insert(0, str(ROOT / 'onboard/trajectory_bridge'))
    from g1_d_trajectory_bridge.gravity_shadow import GravityModel, LEFT_JOINTS
    cfg = manifest(complete=True)
    arm_xml, candidate, _ = module.prepare(SOURCE.read_bytes(), cfg)
    bare = GravityModel(arm_xml, 'torso_link', LEFT_JOINTS, {})
    loaded = GravityModel(candidate, 'torso_link', LEFT_JOINTS, {})
    q = dict(zip(LEFT_JOINTS, [0.1, 0.6, -0.2, 1.2, 0.1, -0.2, 0.3]))
    gravity = [0.3, -0.5, -9.78]
    # Jacobian torque must equal the potential gradient, including rotated payload.
    result = loaded.evaluate(q, gravity)
    assert loaded.total_mass_kg - bare.total_mass_kg == pytest.approx(0.47)
    for name in LEFT_JOINTS:
        plus, minus = dict(q), dict(q)
        plus[name] += 1e-6
        minus[name] -= 1e-6
        derivative = (loaded.evaluate(plus, gravity)['potential_j'] -
                      loaded.evaluate(minus, gravity)['potential_j']) / 2e-6
        assert result['torque_nm'][name] == pytest.approx(derivative, abs=1e-7)
    shifted = copy.deepcopy(cfg)
    shifted['hands']['left']['wrist_to_hand']['xyz_m'][0] += 0.1
    _, farther, _ = module.prepare(SOURCE.read_bytes(), shifted)
    other = GravityModel(farther, 'torso_link', LEFT_JOINTS, {})
    assert abs(other.evaluate(q, gravity)['torque_nm'][LEFT_JOINTS[1]] -
               result['torque_nm'][LEFT_JOINTS[1]]) > 0.05


@pytest.mark.parametrize('field,value', [
    ('mass_kg', -1), ('mass_kg', float('nan')),
    ('com_in_hand_base_m', [0, 0]),
    ('inertia_at_com_kg_m2', [-0.1, 0, 0, 0.1, 0, 0.1]),
    ('inertia_at_com_kg_m2', [0.001, 0, 0, 0.002, 0, 0.1]),
    ('wrist_to_hand', {'xyz_m': [0, 0, float('inf')], 'rpy_rad': [0, 0, 0]}),
])
def test_nonphysical_or_malformed_payload_rejected(field, value):
    cfg = manifest(complete=True)
    cfg['hands']['left'][field] = value
    with pytest.raises(ValueError):
        load_tool().prepare(SOURCE.read_bytes(), cfg)


def test_changed_source_cannot_reuse_official_provenance():
    with pytest.raises(ValueError, match='checksum'):
        load_tool().prepare(SOURCE.read_bytes() + b'\n', manifest())


def test_numbers_without_frame_posture_and_provenance_stay_incomplete():
    cfg = manifest(complete=True)
    for field in ('finger_posture', 'hand_base_frame_definition',
                  'mass_properties_source', 'mount_transform_source'):
        cfg['hands']['left'][field] = None
    _, candidate, report = load_tool().prepare(SOURCE.read_bytes(), cfg)
    assert candidate is None
    assert 'left.finger_posture' in report['missing_fields']
    assert report['static_gravity_inputs_complete'] is False


@pytest.mark.parametrize('mutation', ['duplicate_link', 'duplicate_joint', 'unknown_parent', 'cycle'])
def test_malformed_urdf_cannot_hide_mass_or_amputate_wrong_branch(mutation):
    root = ET.fromstring(SOURCE.read_bytes())
    if mutation == 'duplicate_link':
        root.append(copy.deepcopy(root.find("link[@name='left_wrist_yaw_link']")))
    elif mutation == 'duplicate_joint':
        root.append(copy.deepcopy(root.find("joint[@name='left_wrist_yaw_joint']")))
    elif mutation == 'unknown_parent':
        root.find("joint[@name='left_hand_palm_joint']/parent").set('link', 'absent')
    else:
        root.find("joint[@name='left_shoulder_pitch_joint']/parent").set('link', 'left_hand_palm_link')
    raw = ET.tostring(root)
    cfg = manifest(complete=True)
    cfg['source']['sha256'] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        load_tool().prepare(raw, cfg)


def test_cli_reports_incomplete_without_manufacturing_full_model(tmp_path):
    load_tool()
    cfg = manifest()
    cfg['source']['local_path'] = str(SOURCE)
    input_path = tmp_path / 'manifest.json'
    input_path.write_text(json.dumps(cfg))
    output = tmp_path / 'prepared'
    result = subprocess.run([sys.executable, str(TOOL), '--manifest', str(input_path),
                             '--output-dir', str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (output / 'g1d_without_hands.incomplete.urdf').exists()
    assert not (output / 'g1d_rh56h1.candidate.urdf').exists()
    report = json.loads((output / 'audit.json').read_text())
    assert report['status'] == 'awaiting_hand_parameters'
    # Rerunning must not overwrite an existing user-reviewed bundle.
    sentinel = output / 'audit.json'
    before = sentinel.read_bytes()
    again = subprocess.run([sys.executable, str(TOOL), '--manifest', str(input_path),
                            '--output-dir', str(output)], capture_output=True, text=True)
    assert again.returncode != 0
    assert sentinel.read_bytes() == before
