"""Fine visible geometry remains observation-only, with explicit negative cases."""
import copy
import json
import math

import numpy as np
import pytest

from g1_move import vision_detail as detail
from g1_move import vision_geometry as geometry


SUPPORT = {'normal_torso': [0, 0, 1], 'offset_m': 0.,
           'axes_torso': [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
INTRINSICS = {'fx': 500., 'fy': 500., 'ppx': 320., 'ppy': 240.}
CAMERA = np.eye(4)
CAMERA[2, 3] = .5


def cuboid(dimensions=(.05, .05, .05), yaw=0.):
    length, width, height = dimensions
    x = np.linspace(-length/2, length/2, max(12, round(length/.002)+1))
    y = np.linspace(-width/2, width/2, max(12, round(width/.002)+1))
    z = np.linspace(.012, height, 18)
    xx, yy = np.meshgrid(x, y)
    top = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, height)))
    xx, zz = np.meshgrid(x, z)
    front = np.column_stack((xx.ravel(), np.full(xx.size, -width/2), zz.ravel()))
    yy, zz = np.meshgrid(y, z)
    side = np.column_stack((np.full(yy.size, -length/2), yy.ravel(), zz.ravel()))
    c, s = math.cos(yaw), math.sin(yaw)
    return np.vstack((top, front, side)) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T


def match(points, config=None, support=SUPPORT):
    config = copy.deepcopy(config or geometry.default_config())
    config['matching_enabled'] = True
    clean, diagnostics = geometry._clean_points(points)
    return detail._match_detail(clean, support, config, diagnostics, {'candidate_count': 1 if support else 2})


@pytest.mark.parametrize('yaw', [0., .31, .74])
def test_dense_cube_sizes_are_independent_observations(yaw):
    points = cuboid(yaw=yaw)
    original = points.copy()
    result = match(points)
    assert result['state'] == 'candidate', result
    assert result['observed_dimensions_mm'] == pytest.approx([50, 50, 50], abs=1)
    assert result['nominal_dimensions_mm'] == [50, 50, 50]
    assert result['complete_object_geometry'] is False
    assert result['absolute_accuracy_verified'] is False
    assert np.array_equal(points, original)
    json.dumps(result, allow_nan=False)


def test_one_missing_corner_is_allowed_only_with_four_straight_edges_and_area_evidence():
    points = cuboid()
    points = points[~((points[:, 0] >= .012) & (points[:, 1] >= .012))]
    old = geometry._match(points, SUPPORT, geometry.default_config(), {}, {'candidate_count': 1})
    assert old['state'] == 'insufficient'
    result = match(points)
    assert result['state'] == 'candidate', result
    assert result['diagnostics']['top_edges_observed'] == 4
    assert result['diagnostics']['top_rectangle_fill'] >= .85
    assert result['observed_dimensions_mm'] == pytest.approx([50, 50, 50], abs=1)


def test_only_top_or_only_side_is_insufficient():
    points = cuboid()
    for partial in (points[points[:, 2] == .05], points[points[:, 0] == -.025]):
        result = match(partial)
        assert result['state'] == 'insufficient', result
        assert result['model'] is None


def test_narrow_partial_top_does_not_get_filled_from_nominal_dimensions():
    points = cuboid()
    points = points[(points[:, 2] < .045) | (points[:, 1] < -.005)]
    result = match(points)
    assert result['state'] != 'candidate'
    assert result['nominal_dimensions_mm'] is None
    assert result['observed_dimensions_mm'][1] < 30


@pytest.mark.parametrize('dimensions', [(.08, .05, .05), (.08, .08, .08), (.05, .05, .08)])
def test_wrong_size_does_not_pass_unchanged_8mm_limit(dimensions):
    result = match(cuboid(dimensions))
    assert result['state'] == 'unmatched', result
    assert result['failure_code'] == 'dimension_tolerance_exceeded'
    assert result['model_comparisons'][0]['tolerance_mm'] == 8.


def test_cylinder_same_envelope_is_not_a_cube():
    xx, yy = np.meshgrid(np.linspace(-.025, .025, 31), np.linspace(-.025, .025, 31))
    disk = xx*xx+yy*yy <= .025**2
    top = np.column_stack((xx[disk], yy[disk], np.full(disk.sum(), .05)))
    theta, z = np.meshgrid(np.linspace(0, 2*np.pi, 96, endpoint=False), np.linspace(.012, .05, 25))
    side = np.column_stack((.025*np.cos(theta.ravel()), .025*np.sin(theta.ravel()), z.ravel()))
    result = match(np.vstack((top, side)))
    assert result['state'] in ('insufficient', 'unmatched'), result
    assert result['model'] is None


def test_mixed_cluster_cannot_be_explained_by_largest_top_alone():
    points = np.vstack((cuboid(), cuboid((.025, .025, .025)) + [.035, 0, 0]))
    result = match(points)
    assert result['state'] != 'candidate', result
    assert result['model'] is None


def test_noise_and_isolated_outliers_do_not_expand_actual_dimensions():
    rng = np.random.default_rng(57)
    points = cuboid(yaw=.24)
    points += rng.normal(scale=.0006, size=points.shape)
    points = np.vstack((points, [[.3, .4, .2], [-.4, -.3, .3]]))
    result = match(points)
    assert result['state'] == 'candidate', result
    assert result['observed_dimensions_mm'] == pytest.approx([50, 50, 50], abs=3.)
    assert result['diagnostics']['limits']['max_surface_residual_p90_mm'] == 3.5


def test_sloped_top_is_diagnosed_not_promoted_by_plane_fitting():
    points = cuboid()
    points[:, 2] += points[:, 0]*math.tan(math.radians(12))
    result = match(points)
    assert result['state'] == 'insufficient', result
    assert result['model'] is None
    assert result['diagnostics']['top_support_angle_deg'] > 8
    assert result['diagnostic_comparison_only'] is True
    assert result['model_comparisons'][0]['provisional'] is True


def test_small_top_tilt_is_measured_without_narrowing_to_a_horizontal_strip():
    points = cuboid()
    points[:, 2] += points[:, 0]*math.tan(math.radians(5))
    result = match(points)
    assert result['state'] == 'candidate', result
    assert result['observed_dimensions_mm'] == pytest.approx([50, 50, 50], abs=1.5)


def test_ambiguous_support_and_duplicate_models_remain_ambiguous():
    result = match(cuboid(), support=None)
    assert result['state'] == 'insufficient'
    assert result['failure_code'] == 'support_plane_ambiguous'
    config = geometry.default_config()
    model = copy.deepcopy(config['models'][0])
    model['id'] = 'other'
    config['models'].append(model)
    assert match(cuboid(), config)['state'] == 'ambiguous'
    # A supplied plane does not erase caller evidence that its identity is
    # ambiguous or unavailable.
    for context in ({'candidate_count': 2}, {}):
        result = detail._match_detail(cuboid(), SUPPORT, geometry.default_config(), {}, context)
        assert result['state'] == 'insufficient'
        assert result['model'] is None


def test_dense_observed_boundary_preserves_hole_and_does_not_bridge_disconnected_patches():
    xx, yy = np.meshgrid(np.arange(-.04, .0401, .002), np.arange(-.04, .0401, .002))
    keep = (xx*xx+yy*yy >= .012**2) & (np.abs(xx) >= .0041)
    points = np.column_stack((xx[keep], yy[keep], np.full(keep.sum(), .05)))
    result = detail._dense_boundary(points, CAMERA, INTRINSICS, (480, 640))
    assert result['state'] == 'available', result
    assert result['complete_contour'] is False
    vertices = np.asarray(result['points_px'])
    from scipy.spatial import cKDTree
    projected = points[:, :2]/.55*500+[320, 240]
    assert cKDTree(projected).query(vertices)[0].max() < .02
    # Boundary includes the measured hole edge, not only a global convex hull.
    radius = np.linalg.norm((vertices-[320, 240])*.55/500, axis=1)
    assert ((radius >= .011) & (radius < .016)).sum() > 10
    for edge in np.asarray(result['polylines_px']):
        assert not (min(edge[:, 0]) < 318 and max(edge[:, 0]) > 322)
    json.dumps(result, allow_nan=False)


def test_crop_gate_and_dense_boundary_apply_even_to_model_candidates(monkeypatch):
    from g1_move import vision_detail_support
    config = geometry.default_config()
    config.update(matching_enabled=True, boundary_enabled=True)
    points = cuboid()
    obj = {'id': 'cube', 'points_torso': points, 'support_plane': SUPPORT,
           'support_context': {'candidate_count': 1}, 'refinement': {'state': 'refined'}}
    monkeypatch.setattr(vision_detail_support, 'refine_objects', lambda *args: [obj])
    result = detail.analyze_detail(points, [obj], CAMERA, INTRINSICS, (480, 640), None, config)['cube']
    assert result['matching']['state'] == 'candidate'
    assert result['boundary']['state'] == 'available'
    assert result['detail_enabled'] is True
    clipped = detail.analyze_detail(points, [obj], CAMERA, INTRINSICS, (480, 640), [298, 0, 640, 480], config)['cube']
    assert clipped['matching']['state'] == 'insufficient'
    assert clipped['matching']['failure_code'] == 'observation_may_be_cropped'


def test_sparse_or_invalid_observations_have_no_dimensions():
    for points in (np.zeros((8, 3)), np.empty((0, 3)), [[0, float('nan'), 0]]):
        result = match(points)
        assert result['state'] == 'insufficient'
        assert result['observed_dimensions_mm'] is None


def center_annotation(points, *, config=None, roi=None, scene_rotation=None,
                      scene_translation=None, camera=CAMERA, with_table=True):
    """Observed cube and a real synthetic support ring, without stubbed fits."""
    values = np.arange(-.12, .1201, .003)
    xx, yy = np.meshgrid(values, values)
    table = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    rotation = np.eye(3) if scene_rotation is None else scene_rotation
    translation = np.zeros(3) if scene_translation is None else scene_translation
    measured = points @ rotation.T+translation
    table = table @ rotation.T+translation
    source = np.vstack((table, measured)) if with_table else measured
    obj = {'id': 'cube', 'points_torso': measured, 'size': [.9, .8, .7]}
    settings = copy.deepcopy(config or geometry.default_config())
    if config is None:
        settings.update(matching_enabled=True, boundary_enabled=False, detail_enabled=True)
    before = measured.copy()
    result = detail.analyze_detail(source, [obj], camera, INTRINSICS, (480, 640), roi, settings)['cube']
    assert np.array_equal(obj['points_torso'], before)
    assert obj['size'] == [.9, .8, .7]
    return result


def test_model_center_uses_observed_footprint_and_support_not_visible_centroid():
    points = cuboid()
    result = center_annotation(points)
    assert result['matching']['state'] == 'candidate', result
    assert 'model_center' in result, 'fine annotation must provide an explicit model-center result'
    center = result['model_center']
    assert center['state'] == 'available', center
    assert center['center_torso_m'] == pytest.approx([0., 0., .025], abs=.001)
    assert center['center_camera_m'] == pytest.approx([0., 0., .525], abs=.001)
    assert np.linalg.norm(np.asarray(center['center_torso_m'])-points.mean(axis=0)) > .01
    assert center['model_id'] == 'cube_5cm'
    assert center['absolute_accuracy_verified'] is False
    assert center['assumptions']
    json.dumps(result, allow_nan=False)


def test_model_center_recovers_translation_rotation_and_camera_coordinates():
    from scipy.spatial.transform import Rotation
    scene_rotation = Rotation.from_euler('xyz', [.08, -.06, .29]).as_matrix()
    scene_translation = np.array([.024, -.013, .103])
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_euler('xyz', [-.05, .03, -.21]).as_matrix()
    camera[:3, 3] = [.013, -.018, .53]
    expected_torso = scene_rotation @ [0., 0., .025]+scene_translation
    expected_camera = camera[:3, :3] @ expected_torso+camera[:3, 3]
    result = center_annotation(cuboid(yaw=.31), scene_rotation=scene_rotation,
                               scene_translation=scene_translation, camera=camera)
    assert result['matching']['state'] == 'candidate', result
    assert 'model_center' in result
    assert result['model_center']['center_torso_m'] == pytest.approx(expected_torso, abs=.0015)
    assert result['model_center']['center_camera_m'] == pytest.approx(expected_camera, abs=.0015)


def test_model_center_is_stable_when_visible_side_sampling_changes():
    points = cuboid()
    front_view = points[(points[:, 2] == .05) | (points[:, 1] == -.025)]
    side_view = points[(points[:, 2] == .05) | (points[:, 0] == -.025)]
    assert np.linalg.norm(front_view.mean(axis=0)-side_view.mean(axis=0)) > .005
    for sample in (front_view, side_view):
        result = center_annotation(sample)
        assert result['matching']['state'] == 'candidate', result
        assert 'model_center' in result
        assert result['model_center']['center_torso_m'] == pytest.approx([0, 0, .025], abs=.001)


@pytest.mark.parametrize('failure', ['wrong_size', 'only_top', 'cropped', 'no_table', 'disabled', 'duplicate'])
def test_unconfirmed_model_never_produces_a_center(failure):
    points, roi, table = cuboid(), None, True
    settings = geometry.default_config()
    settings.update(matching_enabled=True, detail_enabled=True)
    if failure == 'wrong_size':
        points = cuboid((.08, .05, .05))
    elif failure == 'only_top':
        points = points[points[:, 2] == .05]
    elif failure == 'cropped':
        roi = [298, 0, 640, 480]
    elif failure == 'no_table':
        table = False
    elif failure == 'disabled':
        settings['matching_enabled'] = False
    elif failure == 'duplicate':
        other = copy.deepcopy(settings['models'][0])
        other['id'] = 'duplicate'
        settings['models'].append(other)
    result = center_annotation(points, config=settings, roi=roi, with_table=table)
    assert result['matching']['state'] != 'candidate'
    assert 'model_center' in result
    assert result['model_center']['center_torso_m'] is None
    assert result['model_center']['center_camera_m'] is None
    assert result['model_center']['state'] != 'available'
    assert result['model_center']['reason']


def test_changing_nominal_size_does_not_rewrite_measurement_to_create_model_center():
    config = geometry.default_config()
    config.update(matching_enabled=True, detail_enabled=True)
    config['models'][0]['dimensions_cm'] = [8., 8., 8.]
    result = center_annotation(cuboid(), config=config)
    assert result['matching']['observed_dimensions_mm'] == pytest.approx([50, 50, 50], abs=1.)
    assert result['matching']['state'] == 'unmatched'
    assert 'model_center' in result
    assert result['model_center']['center_camera_m'] is None


@pytest.mark.parametrize('failure', ['provisional', 'multiple_models', 'missing_fit', 'bad_transform', 'behind_camera'])
def test_model_center_requires_unique_current_fit_and_valid_transform(failure):
    from g1_move.vision_model_center import estimate_model_center
    config = geometry.default_config()
    fit = {}
    matching = detail._match_detail(cuboid(), SUPPORT, config, {}, {'candidate_count': 1}, fit_out=fit)
    assert matching['state'] == 'candidate'
    camera = CAMERA.copy()
    if failure == 'provisional':
        matching['diagnostic_comparison_only'] = True
    elif failure == 'multiple_models':
        matching['candidate_model_ids'].append('another')
    elif failure == 'missing_fit':
        fit = {}
    elif failure == 'bad_transform':
        camera[0, 0] = 2.
    elif failure == 'behind_camera':
        camera[2, 3] = -1.
    center = estimate_model_center(fit, matching, camera)
    assert center['state'] != 'available'
    assert center['center_camera_m'] is None
    assert center['center_torso_m'] is None
    assert center['failure_code']
    json.dumps(center, allow_nan=False)


def test_model_center_failure_does_not_reuse_previous_available_frame():
    good = center_annotation(cuboid())
    bad = center_annotation(cuboid((.08, .05, .05)))
    assert good['model_center']['state'] == 'available'
    assert bad['model_center']['center_camera_m'] is None
    assert bad['model_center']['model_id'] is None
    assert good['model_center']['center_camera_m'] == pytest.approx([0., 0., .525], abs=.001)


def scene_reference_annotation(points, *, support=SUPPORT, context=None, mode='scene_reference',
                               with_table=False, roi=None):
    settings = geometry.default_config()
    settings.update(matching_enabled=True, detail_enabled=True)
    if mode is not None:
        settings['support_mode'] = mode
    source = points
    if with_table:
        xx, yy = np.meshgrid(np.arange(-.12, .1201, .003), np.arange(-.12, .1201, .003))
        source = np.vstack((points, np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))))
    return detail.analyze_detail(
        source, [{'id': 'cube', 'points_torso': points}], CAMERA, INTRINSICS, (480, 640), roi, settings,
        scene_support=support, scene_support_context={'candidate_count': 1} if context is None else context)['cube']


def test_declared_scene_reference_allows_measurement_without_local_support_ring(monkeypatch):
    from g1_move import vision_detail_support
    def unexpected_local_search(*args):
        pytest.fail('scene-reference mode must not repeat per-object local plane searches')
    monkeypatch.setattr(vision_detail_support, '_local_support', unexpected_local_search)
    result = scene_reference_annotation(cuboid())
    assert result['matching']['state'] == 'candidate', result
    assert result['matching']['observed_dimensions_mm'] == pytest.approx([50, 50, 50], abs=1.)
    assert result['model_center']['center_camera_m'] == pytest.approx([0, 0, .525], abs=.001)
    reference = result['support_reference']
    assert reference['source'] == 'user_declared_scene_reference'
    assert reference['contact_verified'] is False
    assert result['model_center']['contact_verified'] is False
    assert result['refinement']['diagnostics']['local_support_search_performed'] is False
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('context', [{'candidate_count': 0}, {'candidate_count': 2}, {}, {'candidate_count': True}])
def test_scene_reference_requires_exactly_one_current_plane_without_local_fallback(context):
    result = scene_reference_annotation(cuboid(), context=context, with_table=True)
    assert result['matching']['state'] == 'insufficient'
    assert result['matching']['observed_dimensions_mm'] is None
    assert result['model_center']['center_camera_m'] is None
    assert result['support_reference']['state'] != 'available'


@pytest.mark.parametrize('support', [None, {'normal_torso': [0, 0, 0]},
                                    {**SUPPORT, 'offset_m': float('nan')}])
def test_missing_or_invalid_scene_reference_is_not_replaced_with_good_local_table(support):
    result = scene_reference_annotation(cuboid(), support=support, with_table=True)
    assert result['matching']['state'] == 'insufficient'
    assert result['matching']['failure_code'] in ('scene_reference_missing', 'scene_reference_invalid')
    assert result['matching']['observed_dimensions_mm'] is None
    assert result['model_center']['center_camera_m'] is None
    json.dumps(result, allow_nan=False)


def test_local_mode_keeps_original_behavior_even_when_scene_reference_is_supplied():
    for mode in (None, 'local'):
        result = scene_reference_annotation(cuboid(), mode=mode)
        assert result['matching']['state'] == 'insufficient'
        assert result['model_center']['center_camera_m'] is None
    result = scene_reference_annotation(cuboid(), mode='local', with_table=True)
    assert result['matching']['state'] == 'candidate'


def test_scene_reference_does_not_bypass_wrong_dimensions_or_crop_gate():
    wrong = scene_reference_annotation(cuboid((.08, .05, .05)))
    assert wrong['matching']['state'] == 'unmatched'
    assert wrong['model_center']['center_camera_m'] is None
    clipped = scene_reference_annotation(cuboid(), roi=[298, 0, 640, 480])
    assert clipped['matching']['failure_code'] == 'observation_may_be_cropped'
    assert clipped['model_center']['center_camera_m'] is None
    # A 5 cm cube raised above the declared floor cannot use the claimed floor
    # to manufacture a valid standing-height match.
    elevated = scene_reference_annotation(cuboid()+[0, 0, .025])
    assert elevated['matching']['state'] == 'unmatched'
    assert elevated['model_center']['center_camera_m'] is None
