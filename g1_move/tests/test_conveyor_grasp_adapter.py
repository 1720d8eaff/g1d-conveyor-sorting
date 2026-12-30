"""Offline numerical contract tests; no robot/renderer/network process needed."""
import json
from pathlib import Path

import numpy as np
import pytest

from g1_move.conveyor_grasp_adapter import AdapterLimits, SimGraspAdapter, closed_fingertips_local


def reference():
    return SimGraspAdapter.from_reference(np.eye(3), [0., 0., .08], [0., 0., 0.],
        {'index': [0., .025, 0.], 'middle': [.01, .025, 0.], 'thumb': [.005, -.025, 0.]})


def setup_candidate(*, yaw=0., origin=(0., 0., .025), flip=False):
    adapter = reference()
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])@adapter.reference_grasp_rotation_world
    if flip:
        rotation = rotation@np.diag([1., -1., -1.])
    row = np.r_[.9, .07, .02, .01, rotation.ravel(), origin, -1.]
    x, y = np.meshgrid(np.linspace(-.024, .024, 11), np.linspace(-.024, .024, 11))
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .025)))
    return adapter, row[None], points


def select(rows=None, *, yaw=0., origin=(0., 0., .025), flip=False):
    adapter, baseline, points = setup_candidate(yaw=yaw, origin=origin, flip=flip)
    return adapter.select(baseline if rows is None else rows, np.eye(4), points, np.zeros(3))


def test_reference_network_grasp_maps_to_existing_control_site():
    result = select()
    candidate = result['selected']
    assert result['accepted']
    np.testing.assert_allclose(np.array(candidate['T_world_tcp'])[:3, 3], [0., 0., .08], atol=1e-12)
    np.testing.assert_allclose(np.array(candidate['T_world_tcp'])[:3, :3], np.eye(3), atol=1e-12)
    assert candidate['axial_refinement_m'] == pytest.approx(.02)
    assert result['adapter']['hardware_calibrated'] is False
    assert result['adapter']['execution_allowed'] is False
    assert candidate['execution_allowed'] is False


def test_candidate_translation_and_full_orientation_remain_operative():
    baseline = select()['selected']
    translated = select(origin=(.008, -.004, .025))['selected']
    rotated = select(yaw=np.radians(12.))['selected']
    first, second, third = [np.array(c['T_world_tcp']) for c in (baseline, translated, rotated)]
    np.testing.assert_allclose(second[:3, 3]-first[:3, 3], [.008, -.004, 0.], atol=1e-12)
    assert np.linalg.norm(third[:3, :3]-first[:3, :3]) > .2
    assert rotated['orientation_error_deg'] == pytest.approx(12.)


def test_parallel_jaw_y_sign_symmetry_has_identical_hand_pose():
    first, second = select()['selected'], select(flip=True)['selected']
    assert second['jaw_symmetry_flipped'] is True
    np.testing.assert_allclose(first['T_world_tcp'], second['T_world_tcp'], atol=1e-12)


def test_observed_centre_only_refines_depth_not_transverse_network_pose():
    adapter, rows, points = setup_candidate(origin=(.006, -.003, .025))
    first = adapter.select(rows, np.eye(4), points, np.zeros(3))['selected']
    second = adapter.select(rows, np.eye(4), points, [.002, .004, -.01])['selected']
    np.testing.assert_allclose(np.array(second['T_world_effective_grasp'])[:3, 3], [.006, -.003, -.01])
    np.testing.assert_allclose(np.array(second['T_world_tcp'])[:3, 3]-np.array(first['T_world_tcp'])[:3, 3], [0., 0., -.01])


@pytest.mark.parametrize('mutation,reason', [
    (lambda r: r.__setitem__((0, 1), .11), 'opening_width_outside_profile'),
    (lambda r: r.__setitem__((0, 3), 0.), 'invalid_depth_or_height'),
    (lambda r: r.__setitem__((0, 4), 8.), 'invalid_rotation'),
    (lambda r: r.__setitem__((0, 13), 2.), 'not_associated_with_observed_surface'),
    (lambda r: r.__setitem__((0, 0), np.nan), 'non_finite_candidate'),
])
def test_invalid_or_unassociated_network_candidates_rejected(mutation, reason):
    _, rows, _ = setup_candidate()
    mutation(rows)
    result = select(rows)
    assert result['accepted'] is False and result['selected'] is None
    assert result['rejections'] == {reason: 1}


def test_orientation_outside_existing_hand_profile_rejected():
    result = select(yaw=np.radians(45.))
    assert result['rejections'] == {'orientation_incompatible_with_hand_profile': 1}


def test_camera_transform_applied_to_pose_before_mapping():
    adapter, rows, points = setup_candidate()
    transform = np.eye(4)
    transform[:3, 3] = [.4, -.2, .7]
    result = adapter.select(rows, transform, points+transform[:3, 3], transform[:3, 3])
    np.testing.assert_allclose(np.array(result['selected']['T_world_tcp'])[:3, 3], [.4, -.2, .78])


def test_no_points_no_candidates_and_invalid_reference_fail_closed():
    adapter, rows, _ = setup_candidate()
    assert adapter.select(rows, np.eye(4), np.empty((0, 3)), np.zeros(3))['reason'] == 'insufficient_observed_target_points'
    with pytest.raises(ValueError):
        SimGraspAdapter.from_reference(np.eye(3), np.zeros(3), np.zeros(3), {'index': [0, 1, 0], 'middle': [0, 1, 0], 'thumb': [0, -1, 0]})
    with pytest.raises(ValueError):
        AdapterLimits(max_orientation_deg=float('nan'))


def test_current_cad_closed_fingertip_geometry_is_finite_and_separated():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/'config/rh56h1_physics.json').read_text())
    tips = closed_fingertips_local(config)
    assert set(tips) == {'index', 'middle', 'thumb'}
    for point in tips.values():
        assert point.shape == (3,) and np.isfinite(point).all()
    span = np.linalg.norm((tips['index']+tips['middle'])/2-tips['thumb'])
    assert .03 < span < .08
