"""Known-geometry checks using real Open3D; never attach to robot hardware."""
import json
import math
import numpy as np
import pytest

pytest.importorskip('open3d')
from g1_move import perception_scene
from g1_move.core import validate_scene
from g1_move.planner import scene_to_curobo


def table_points(length=.8, width=.6, center=(.6, 0., -.2), yaw=0.):
    x, y = np.meshgrid(np.linspace(-length/2, length/2, 51), np.linspace(-width/2, width/2, 41))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    c, s = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]).T + center


def two_objects():
    theta, z = np.meshgrid(np.linspace(0, 2*np.pi, 40, endpoint=False), np.linspace(-.18, -.06, 16))
    cylinder = np.column_stack((.45+.035*np.cos(theta.ravel()), -.12+.035*np.sin(theta.ravel()), z.ravel()))
    x, y, z = np.meshgrid(np.linspace(.68, .78, 15), np.linspace(.08, .14, 10), np.linspace(-.18, -.11, 10))
    prism = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    return cylinder, prism


def test_recovers_two_non_cube_instances_and_planner_compatible_boxes():
    cylinder, prism = two_objects()
    report = perception_scene.build_scene(np.vstack((table_points(), cylinder, prism)))
    assert len(report['objects']) == 2
    assert report['support_plane']['normal_torso'] == pytest.approx([0, 0, 1], abs=.01)
    assert report['support_plane']['center_torso'][2] == pytest.approx(-.2, abs=.003)
    centers = sorted([obj['center'] for obj in report['objects']], key=lambda v: v[0])
    assert centers[0] == pytest.approx([.45, -.12, -.12], abs=.012)
    assert centers[1] == pytest.approx([.73, .11, -.145], abs=.012)
    assert report['execution_allowed'] is False
    assert report['scene']['onsite_verified'] is False
    assert report['provenance'] == 'offline_geometry'
    validate_scene(report['scene'], 'torso_link')
    assert len(scene_to_curobo(report['scene'])['cuboid']) == 3
    json.dumps(report, allow_nan=False)
    for obj in report['objects']:
        assert len(obj['points_torso']) == obj['point_count']
        assert np.asarray(obj['points_torso']).shape[1] == 3


def test_rejects_wall_and_floor_even_if_larger_than_table():
    table = table_points()
    a, b = np.meshgrid(np.linspace(-.8, .8, 80), np.linspace(-.7, .4, 60))
    wall = np.column_stack((np.full(a.size, 1.5), a.ravel(), b.ravel()))
    x, y = np.meshgrid(np.linspace(.1, 1.5, 85), np.linspace(-.9, .9, 80))
    floor = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -1.)))
    report = perception_scene.build_scene(np.vstack((wall, floor, table)))
    assert report['support_plane']['center_torso'][2] == pytest.approx(-.2, abs=.003)
    empty = perception_scene.build_scene(np.vstack((wall, floor)))
    assert empty['support_plane'] is None
    assert 'support_plane_not_found' in empty['blockers']
    assert empty['scene']['boxes'] == []


def test_translation_rotation_and_changes_invalidate_old_preview():
    original = perception_scene.build_scene(table_points())
    moved = perception_scene.build_scene(table_points(center=(.68, .04, -.17), yaw=.3))
    comparison = perception_scene.compare_scenes(original, moved)
    assert comparison['translation_m'] == pytest.approx(math.sqrt(.08**2+.04**2+.03**2), abs=.008)
    assert comparison['normal_angle_deg'] < .1
    assert comparison['yaw_axis_angle_deg'] == pytest.approx(math.degrees(.3), abs=3.)
    assert comparison['old_plan_invalidated'] is True
    assert comparison['execution_allowed'] is False
    assert perception_scene.compare_scenes(original, original)['old_plan_invalidated'] is False


def test_partial_table_does_not_claim_complete_registration_and_labels_template_assumptions():
    partial = table_points(length=.35, width=.3, center=(.45, 0., -.2))
    report = perception_scene.build_scene(partial, config={'table_template': {'length_m': .8, 'width_m': .6, 'thickness_m': .04}})
    reg = report['registration']
    assert reg['full_pose_observed'] is False
    assert reg['observability']['complete_footprint'] is False
    assert reg['observability']['in_plane_translation'] is False
    assert reg['observability']['yaw'] is False
    assert 'partial_footprint_or_unknown_boundaries' in reg['warnings']
    assert 'template_extent_assumed' in reg['assumptions']
    assert 'rectangle_180_degree_ambiguity' in reg['warnings']
    assert 'table_registration_incomplete' in report['blockers']
    assert report['scene']['boxes'][0]['size'][0] >= .8
    assert report['scene']['boxes'][0]['geometry'] == 'assumed_support_volume'


def test_square_symmetry_and_heading_hint_remain_explicit():
    square = perception_scene.build_scene(table_points(.6, .6), config={'table_template': {'length_m': .6, 'width_m': .6}})
    assert square['registration']['symmetry'] == 'square_90_degrees'
    assert 'square_90_degree_ambiguity' in square['registration']['warnings']
    hinted = perception_scene.build_scene(table_points(), config={'heading_hint_torso': [1, 0, 0]})
    assert hinted['registration']['heading_source'] == 'external_hint_unverified'
    assert hinted['registration']['full_pose_observed'] is False


@pytest.mark.parametrize('points', [np.zeros((3, 4)), [[1, 2, float('nan')]], [[1, 2, float('inf')]]])
def test_rejects_invalid_xyz_instead_of_propagating_nonfinite(points):
    with pytest.raises(ValueError):
        perception_scene.build_scene(points)


def test_empty_or_out_of_range_cloud_is_rejected_without_boxes():
    for points in (np.empty((0, 3)), np.ones((200, 3))*1000.):
        report = perception_scene.build_scene(points)
        assert report['support_plane'] is None
        assert report['scene']['boxes'] == []
        assert report['execution_allowed'] is False


def test_lost_support_or_object_change_invalidates_previous_preview():
    first = perception_scene.build_scene(np.vstack((table_points(), *two_objects())))
    empty = perception_scene.build_scene(np.empty((0, 3)))
    changed = perception_scene.build_scene(table_points())
    assert perception_scene.compare_scenes(first, empty)['old_plan_invalidated'] is True
    assert perception_scene.compare_scenes(first, changed)['objects_changed'] is True
    assert perception_scene.compare_scenes(first, changed)['old_plan_invalidated'] is True


def test_tilt_changes_normal_and_obb_still_encloses_all_observed_object_points():
    cylinder, prism = two_objects()
    points = np.vstack((table_points(), cylinder, prism))
    angle = .12
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    tilted = perception_scene.build_scene((points-[.6, 0, -.2]) @ rotation.T + [.6, 0, -.2])
    original = perception_scene.build_scene(points)
    assert tilted['support_plane']['normal_torso'] == pytest.approx([s, 0, c], abs=.005)
    assert len(tilted['objects']) == 2
    comparison = perception_scene.compare_scenes(original, tilted)
    assert comparison['normal_angle_deg'] == pytest.approx(math.degrees(.12), abs=.15)
    assert comparison['old_plan_invalidated'] is True
    from scipy.spatial.transform import Rotation
    for obj in tilted['objects']:
        box = obj['box']
        local = (np.asarray(obj['points_torso'])-box['position']) @ Rotation.from_quat(box['quaternion_xyzw']).as_matrix()
        assert np.all(np.abs(local) <= np.asarray(box['size'])/2+1e-9)


def test_planar_object_falls_back_to_positive_conservative_aabb():
    x, y = np.meshgrid(np.linspace(.4, .5, 20), np.linspace(-.12, -.04, 20))
    face = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.1)))
    report = perception_scene.build_scene(np.vstack((table_points(), face)))
    assert len(report['objects']) == 1
    obj = report['objects'][0]
    assert obj['box']['fit_method'] == 'conservative_aabb_of_observed_points'
    assert all(v > 0 for v in obj['size'])


def test_point_budget_bounds_processing_and_invalid_config_is_not_silently_accepted():
    report = perception_scene.build_scene(table_points(), config={'max_points': 700})
    assert report['diagnostics']['processed_point_count'] <= 700
    for config in ({'max_objects': 64}, {'gravity_up': [0, 0, 0]}, {'max_points': True},
                   {'table_template': {'length_m': .8}}, {'plane_distnace_m': .01}):
        with pytest.raises(ValueError):
            perception_scene.build_scene(table_points(), config=config)
    with pytest.raises(ValueError):
        perception_scene.compare_scenes(report, report, thresholds={'translation_m': float('nan')})


def test_ransac_minimum_point_threshold_cannot_be_less_than_three():
    with pytest.raises(ValueError):
        perception_scene.build_scene(table_points(), config={'min_plane_points': 2})


def test_in_place_long_object_rotation_invalidates_preview_even_with_same_center_and_size():
    cylinder, prism = two_objects()
    center = np.array([.73, .11, -.145])
    rotated = (prism-center) @ np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]) + center
    previous = perception_scene.build_scene(np.vstack((table_points(), cylinder, prism)))
    current = perception_scene.build_scene(np.vstack((table_points(), cylinder, rotated)))
    assert len(previous['objects']) == len(current['objects']) == 2
    assert current['objects'][1]['center'] == pytest.approx(previous['objects'][1]['center'], abs=.002)
    assert sorted(current['objects'][1]['size']) == pytest.approx(sorted(previous['objects'][1]['size']), abs=.003)
    change = perception_scene.compare_scenes(previous, current)
    assert change['objects_changed'] is True
    assert change['old_plan_invalidated'] is True


def test_equivalent_obb_axis_representation_does_not_invalidate_preview():
    import copy
    from scipy.spatial.transform import Rotation
    original = perception_scene.build_scene(np.vstack((table_points(), *two_objects())))
    equivalent = copy.deepcopy(original)
    for obj in equivalent['objects']:
        rotation = Rotation.from_quat(obj['box']['quaternion_xyzw']).as_matrix()
        # Swap x/y and flip z: same physical cuboid, still right handed.
        rotation = rotation[:, [1, 0, 2]] @ np.diag([1., 1., -1.])
        obj['box']['quaternion_xyzw'] = Rotation.from_matrix(rotation).as_quat().tolist()
        obj['box']['size'] = [obj['size'][1], obj['size'][0], obj['size'][2]]
        obj['size'] = obj['box']['size']
    result = perception_scene.compare_scenes(original, equivalent)
    assert result['objects_changed'] is False
    assert result['old_plan_invalidated'] is False


def test_replay_script_records_relative_motion_and_never_claims_hardware_execution(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    output = tmp_path/'scene_changes.json'
    completed = subprocess.run([sys.executable, str(root/'tools/replay_scene_changes.py'), '--output', str(output)],
                               cwd=root, text=True, capture_output=True, timeout=45)
    assert completed.returncode == 0, completed.stderr
    replay = json.loads(output.read_text())
    assert replay['all_checks_passed'] is True
    assert replay['hardware_connected'] is False
    assert replay['execution_allowed'] is False
    cases = {case['name']: case for case in replay['cases']}
    for name in ('table_height_plus_50mm', 'table_translation', 'table_yaw_20deg',
                 'table_tilt_6deg', 'robot_relative_motion', 'long_object_yaw_90deg'):
        assert cases[name]['comparison']['old_plan_invalidated'] is True
    assert cases['unchanged']['comparison']['old_plan_invalidated'] is False
    assert cases['rectangular_table_180deg_ambiguity']['comparison']['old_plan_invalidated'] is False
    assert replay['baseline']['object_count'] == 2
