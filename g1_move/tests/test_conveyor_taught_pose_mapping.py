"""Offline SE(3) contract tests against the actual historical reference/URDF."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from g1_move.conveyor_taught_pose_mapping import (
    RAW_TO_CANDIDATE_A, TaughtReferencePoseMapping, rotation_from_quaternion)


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT.parent/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime'
REFERENCE = LEGACY/'data/references/left_grasp_manual_teach_calibration_20260909.json'
URDF = LEGACY/'laptop/ros_packages/g1_d_description/g1_d_ros.urdf'


@pytest.fixture
def mapping():
    return TaughtReferencePoseMapping(json.loads(REFERENCE.read_text()), URDF)


def pose(result):
    value = result['tcp_target_torso']
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_from_quaternion(value['quaternion_xyzw'])
    matrix[:3, 3] = value['position_m']
    return matrix


def rx(degrees):
    a = np.deg2rad(degrees)
    return np.array([[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]])


def test_actual_reference_undoes_candidate_a_and_recovers_exact_old_tcp(mapping):
    record = json.loads(REFERENCE.read_text())
    np.testing.assert_allclose(mapping.reference_raw_grasp[:3, :3] @ RAW_TO_CANDIDATE_A,
        rotation_from_quaternion(record['source_anygrasp_quaternion_xyzw']), atol=1e-12)
    np.testing.assert_allclose(pose(mapping.apply(mapping.reference_raw_grasp)), mapping.reference_tcp, atol=1e-12)
    assert mapping.fk_position_error_m < .00001
    assert mapping.fk_rotation_error_deg < .001
    assert mapping.metadata()['physical_mapping_revalidated'] is False
    assert mapping.metadata()['simulated_control_site_used'] is False


def test_rigid_world_change_rotates_tcp_offset_instead_of_reusing_world_offset(mapping):
    delta = np.eye(4)
    delta[:3, :3] = rx(15)
    delta[:3, 3] = [.03, -.02, .01]
    grasp = delta @ mapping.reference_raw_grasp
    actual = pose(mapping.apply(grasp))
    np.testing.assert_allclose(actual, delta @ mapping.reference_tcp, atol=1e-12)
    old_fixed_offset = mapping.reference_tcp[:3, 3]-mapping.reference_raw_grasp[:3, 3]
    assert np.linalg.norm(actual[:3, 3]-(grasp[:3, 3]+old_fixed_offset)) > .001


def test_parallel_jaw_half_turn_does_not_flip_the_real_hand(mapping):
    grasp = mapping.reference_raw_grasp.copy()
    grasp[:3, :3] = grasp[:3, :3] @ np.diag([1., -1., -1.])
    result = mapping.apply(grasp)
    assert result['jaw_symmetry_flipped'] is True
    np.testing.assert_allclose(pose(result), mapping.reference_tcp, atol=1e-12)


def test_closing_direction_can_change_more_than_35_degrees_with_same_approach(mapping):
    grasp = mapping.reference_raw_grasp.copy()
    grasp[:3, :3] = grasp[:3, :3] @ rx(60.)
    result = mapping.apply(grasp)
    assert result['approach_deviation_deg'] < 1e-5
    assert result['full_orientation_deviation_deg'] == pytest.approx(60.)
    assert not np.allclose(pose(result)[:3, :3], mapping.reference_tcp[:3, :3])


def test_approach_cone_is_optional_and_has_no_fixed_pose_fallback(mapping):
    grasp = mapping.reference_raw_grasp.copy()
    a = np.deg2rad(40.)
    grasp[:3, :3] = grasp[:3, :3] @ np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    assert mapping.apply(grasp)['approach_deviation_deg'] == pytest.approx(40.)
    strict = TaughtReferencePoseMapping(json.loads(REFERENCE.read_text()), URDF, max_approach_deviation_deg=35.)
    with pytest.raises(ValueError, match='reference_cone'):
        strict.apply(grasp)


def test_reference_tcp_must_match_actual_urdf_and_include_source_orientation():
    reference = json.loads(REFERENCE.read_text())
    invalid = copy.deepcopy(reference)
    invalid['endpoint_tcp_position_m_diagnostic'][0] += .002
    invalid['world_tcp_position_offset_m'][0] += .002
    with pytest.raises(ValueError, match='original real URDF'):
        TaughtReferencePoseMapping(invalid, URDF)
    del reference['source_anygrasp_quaternion_xyzw']
    with pytest.raises(KeyError):
        TaughtReferencePoseMapping(reference, URDF)
