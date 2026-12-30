"""Geometry hypotheses use unpadded observations; no robot or sensor access."""
import copy
import json
import math

import numpy as np
import pytest

from g1_move import vision_geometry as geometry


SUPPORT = {'normal_torso': [0, 0, 1], 'offset_m': 0,
           'axes_torso': [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
INTRINSICS = {'fx': 500., 'fy': 500., 'ppx': 320., 'ppy': 240.}
CAMERA = np.eye(4)
CAMERA[2, 3] = .5


def cuboid(dimensions=(.05, .05, .05), yaw=.0):
    length, width, height = dimensions
    x = np.linspace(-length/2, length/2, max(11, round(length/.004)))
    y = np.linspace(-width/2, width/2, max(11, round(width/.004)))
    z = np.linspace(.016, height, 10)
    xx, yy = np.meshgrid(x, y)
    top = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, height)))
    xx, zz = np.meshgrid(x, z)
    front = np.column_stack((xx.ravel(), np.full(xx.size, -width/2), zz.ravel()))
    yy, zz = np.meshgrid(y, z)
    side = np.column_stack((np.full(yy.size, -length/2), yy.ravel(), zz.ravel()))
    points = np.vstack((top, front, side))
    c, s = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T


def annotate(points, *, settings=None, support=SUPPORT, roi=None, support_context=None):
    config = geometry.default_config() if settings is None else settings
    config = copy.deepcopy(config)
    if settings is None:
        config['matching_enabled'] = True
    return geometry.annotate_objects([{'id': 'object_1', 'points_torso': points,
                                       'size': [1., 2., 3.]}], support, CAMERA,
                                     INTRINSICS, [480, 640], config, roi=roi,
                                     support_context=support_context)['object_1']


def test_support_reference_mode_is_explicit_and_legacy_defaults_to_local():
    legacy = geometry.default_config()
    legacy.pop('support_mode', None)
    assert geometry.validate_config(legacy).get('support_mode') == 'local'
    assert geometry.validate_config({**legacy, 'support_mode': 'scene_reference'})['support_mode'] == 'scene_reference'
    for invalid in (True, None, 'green', 'lowest', []):
        with pytest.raises(ValueError):
            geometry.validate_config({**legacy, 'support_mode': invalid})


def test_default_is_opt_in_and_validation_returns_independent_normalized_copy():
    original = geometry.default_config()
    result = geometry.validate_config(original)
    assert result['matching_enabled'] is False
    assert result['boundary_enabled'] is False
    assert result['detail_enabled'] is False
    result['models'][0]['dimensions_cm'][0] = 90
    assert original['models'][0]['dimensions_cm'] == [5., 5., 5.]
    disabled = geometry.annotate_objects([{'id': 'x', 'points_torso': object()}], None, None, None, None, original)
    assert disabled['x']['matching']['state'] == 'disabled'
    assert disabled['x']['boundary']['state'] == 'disabled'


def test_legacy_geometry_configuration_does_not_silently_enable_detail_mode():
    legacy = geometry.default_config()
    del legacy['detail_enabled']
    original = copy.deepcopy(legacy)
    assert geometry.validate_config(legacy)['detail_enabled'] is False
    assert legacy == original
    for invalid in (1, 'true', None):
        with pytest.raises(ValueError, match='精细分析'):
            geometry.validate_config({**legacy, 'detail_enabled': invalid})


@pytest.mark.parametrize('update', [
    {'matching_enabled': 1}, {'boundary_enabled': 'false'}, {'schema_version': True},
    {'schema_version': 2}, {'unknown': 0}, {'models': {}},
])
def test_rejects_invalid_configuration_fields(update):
    config = geometry.default_config()
    config.update(update)
    with pytest.raises(ValueError):
        geometry.validate_config(config)


@pytest.mark.parametrize('update', [
    {'dimensions_cm': [5, 5, True]}, {'dimensions_cm': [5, 5, float('nan')]},
    {'dimensions_cm': [.1, .1, .1]}, {'dimensions_cm': [5, 5]},
    {'dimensions_cm': [5, 5, 6]}, {'tolerance_mm': True}, {'tolerance_mm': 16},
    {'tolerance_mm': 0}, {'tolerance_mm': float('inf')}, {'id': '../unsafe'},
    {'name': 'a\nb'}, {'name': ' '}, {'name': 'x'*65}, {'shape': 'cylinder'}, {'unexpected': 1},
])
def test_rejects_invalid_model_fields(update):
    config = geometry.default_config()
    config['models'][0].update(update)
    with pytest.raises(ValueError):
        geometry.validate_config(config)


def test_model_count_ids_and_empty_model_list():
    config = geometry.default_config()
    config['models'].append(copy.deepcopy(config['models'][0]))
    with pytest.raises(ValueError, match='id 不可重复'):
        geometry.validate_config(config)
    config['models'] *= 7
    with pytest.raises(ValueError, match='最多允许 12'):
        geometry.validate_config(config)
    config['models'] = []
    assert geometry.validate_config(config)['models'] == []


@pytest.mark.parametrize('yaw', [0, .31, .74])
def test_matches_rotated_5cm_cube_without_using_collision_padding_or_changing_points(yaw):
    points = cuboid(yaw=yaw)
    before = points.copy()
    result = annotate(points)['matching']
    assert result['state'] == 'candidate', result
    assert result['model']['id'] == 'cube_5cm'
    assert result['observed_dimensions_mm'] == pytest.approx([50, 50, 50], abs=1.)
    assert result['nominal_dimensions_mm'] == [50, 50, 50]
    assert result['complete_object_geometry'] is False
    assert result['absolute_accuracy_verified'] is False
    assert np.array_equal(points, before)
    json.dumps(result, allow_nan=False)


def test_distinguishes_wrong_dimensions_and_retains_actual_limit_evidence():
    result = annotate(cuboid((.08, .08, .08)))['matching']
    assert result['state'] == 'unmatched'
    comparison = result['model_comparisons'][0]
    assert comparison['max_dimension_error_mm'] > comparison['tolerance_mm']
    assert result['model'] is None and result['nominal_dimensions_mm'] is None


def test_cuboid_keeps_height_distinct_from_horizontal_axis_permutation():
    config = geometry.default_config()
    config['matching_enabled'] = True
    config['models'] = [{'id': 'rect', 'name': '长方体', 'shape': 'cuboid',
                         'dimensions_cm': [4, 8, 6], 'tolerance_mm': 5}]
    result = annotate(cuboid((.08, .04, .06), yaw=.33), settings=config)['matching']
    assert result['state'] == 'candidate', result
    assert result['nominal_dimensions_mm'] == [80, 40, 60]
    result = annotate(cuboid((.08, .06, .04)), settings=config)['matching']
    assert result['state'] == 'unmatched'


def test_single_top_face_and_single_side_cannot_establish_whole_model():
    points = cuboid()
    for partial in (points[points[:, 2] == .05], points[points[:, 0] == -.025]):
        result = annotate(partial)['matching']
        assert result['state'] == 'insufficient'
        assert result['model'] is None
        assert result['nominal_dimensions_mm'] is None


def test_ambiguous_or_missing_support_blocks_matching():
    result = annotate(cuboid(), support=None)['matching']
    assert result['state'] == 'insufficient'
    assert '支撑面' in result['reason']


def test_duplicate_geometry_names_remain_ambiguous():
    config = geometry.default_config()
    config['matching_enabled'] = True
    second = copy.deepcopy(config['models'][0])
    second.update(id='cube_other', name='另一相同尺寸模型')
    config['models'].append(second)
    result = annotate(cuboid(), settings=config)['matching']
    assert result['state'] == 'ambiguous'
    assert result['candidate_model_ids'] == ['cube_5cm', 'cube_other']
    assert result['model'] is None


def test_sensor_noise_and_isolated_outliers_do_not_inflate_observed_dimensions():
    points = cuboid(yaw=.31)
    points += np.random.default_rng(82).normal(scale=.0007, size=points.shape)
    points = np.vstack((points, [[.4, .3, .6], [-.4, -.3, .2]]))
    result = annotate(points)['matching']
    assert result['state'] == 'candidate', result
    assert result['observed_dimensions_mm'] == pytest.approx([50, 50, 50], abs=3.)
    assert result['diagnostics']['retained_point_count'] < len(points)


def test_support_coordinates_can_be_rigidly_rotated_and_translated():
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_euler('xyz', [.15, -.1, .4]).as_matrix()
    translation = np.array([.1, -.1, .1])
    normal = rotation[:, 2]
    support = {'normal_torso': normal.tolist(), 'offset_m': -float(normal @ translation),
               'axes_torso': rotation.T.tolist()}
    result = annotate(cuboid() @ rotation.T + translation, support=support)['matching']
    assert result['state'] == 'candidate', result
    assert result['observed_dimensions_mm'] == pytest.approx([50, 50, 50], abs=1.)


def test_boundary_only_on_axis_aligned_plane_returns_measured_points_not_an_invented_loop():
    pytest.importorskip('open3d')
    x, y = np.meshgrid(np.linspace(-.04, .04, 21), np.linspace(-.04, .04, 21))
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .05)))
    config = geometry.default_config()
    config['boundary_enabled'] = True
    result = annotate(points, settings=config)
    assert result['matching']['state'] == 'disabled'
    boundary = result['boundary']
    assert boundary['state'] == 'available', boundary
    assert len(boundary['points_px']) >= 60
    assert boundary['polylines_px'] == []
    assert boundary['complete_contour'] is False
    pixels = np.asarray(boundary['points_px'])
    projected = points[:, :2]/.55*500+[320, 240]
    from scipy.spatial import cKDTree
    distance, _ = cKDTree(projected).query(pixels)
    assert distance.max() < .02
    json.dumps(result, allow_nan=False)


def test_unknown_shape_gets_boundary_but_matching_candidate_does_not_need_boundary():
    pytest.importorskip('open3d')
    config = geometry.default_config()
    config.update(matching_enabled=True, boundary_enabled=True)
    known = annotate(cuboid(), settings=config)
    assert known['matching']['state'] == 'candidate'
    assert known['boundary']['state'] == 'disabled'
    unknown = annotate(cuboid((.08, .08, .08)), settings=config)
    assert unknown['matching']['state'] == 'unmatched'
    assert unknown['boundary']['state'] == 'available'


def test_invalid_or_sparse_points_produce_explicit_insufficient_results():
    config = geometry.default_config()
    config.update(matching_enabled=True, boundary_enabled=True)
    for points in (np.empty((0, 3)), np.zeros((8, 3)), [[1, 2, float('nan')]]):
        result = annotate(points, settings=config)
        assert result['matching']['state'] == 'insufficient'
        assert result['boundary']['state'] == 'insufficient'


def test_roi_cutting_10cm_rectangle_in_half_cannot_fabricate_5cm_cube_candidate():
    pytest.importorskip('open3d')
    points = cuboid((.10, .10, .05))
    corner = points[(points[:, 0] <= 0) & (points[:, 1] <= 0)]
    config = geometry.default_config()
    config.update(matching_enabled=True, boundary_enabled=True)
    # Without knowing the crop this partial top and two sides are consistent
    # with a smaller cuboid. The processing ROI is essential negative evidence.
    unconstrained = annotate(corner, settings=config)
    assert unconstrained['matching']['state'] == 'candidate'
    clipped = annotate(corner, settings=config, roi=[0, 0, 320, 240])
    assert clipped['matching']['state'] == 'insufficient'
    assert '裁切' in clipped['matching']['reason']
    assert clipped['matching']['model'] is None
    assert clipped['boundary']['state'] == 'available'


def test_image_edge_is_checked_even_without_explicit_roi():
    points = cuboid()+[.35, 0, 0]
    result = annotate(points)['matching']
    assert result['state'] == 'insufficient'
    assert '图像边缘' in result['reason']


def test_cylindrical_sidewalls_with_same_dimensions_are_not_a_cube():
    x, y = np.meshgrid(np.linspace(-.025, .025, 21), np.linspace(-.025, .025, 21))
    disk = x*x+y*y <= .025**2
    top = np.column_stack((x[disk], y[disk], np.full(disk.sum(), .05)))
    theta, z = np.meshgrid(np.linspace(0, 2*np.pi, 65, endpoint=False), np.linspace(.016, .05, 15))
    side = np.column_stack((.025*np.cos(theta.ravel()), .025*np.sin(theta.ravel()), z.ravel()))
    result = annotate(np.vstack((top, side)))['matching']
    assert result['state'] in ('insufficient', 'unmatched'), result
    assert result['model'] is None


def check_named(result, label):
    return next(check for check in result['checks'] if check['label'] == label)


def test_three_support_planes_explain_unexecuted_dimensions_without_claiming_size_mismatch():
    result = annotate(cuboid(), support=None, support_context={'candidate_count': 3})['matching']
    assert result['state'] == 'insufficient'
    assert result['failure_code'] == 'support_plane_ambiguous'
    assert result['reason'] == '检测到3个候选支撑面，要求唯一1个；尚未执行尺寸匹配'
    assert check_named(result, '支撑面候选数') == {
        'label': '支撑面候选数', 'actual': 3, 'limit': '= 1', 'unit': '个', 'passed': False}
    assert check_named(result, '尺寸匹配')['passed'] is None
    assert check_named(result, '尺寸匹配')['actual'] == '未执行'
    assert result['observed_dimensions_mm'] is None
    assert 'model_comparisons' not in result
    assert result['next_action']
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('context', [None, {}, {'candidate_count': None}, {'candidate_count': True}])
def test_missing_support_with_unknown_count_does_not_invent_zero_or_one(context):
    result = annotate(cuboid(), support=None, support_context=context)['matching']
    assert result['state'] == 'insufficient'
    assert result['failure_code'] == 'support_plane_missing'
    count = check_named(result, '支撑面候选数')
    assert count['actual'] is None and count['passed'] is None
    assert check_named(result, '支撑面参数')['actual'] == '缺失'
    assert check_named(result, '尺寸匹配')['passed'] is None


def test_zero_support_and_invalid_support_are_distinct_diagnostics():
    missing = annotate(cuboid(), support=None, support_context={'candidate_count': 0})['matching']
    assert missing['failure_code'] == 'support_plane_missing'
    assert check_named(missing, '支撑面候选数')['actual'] == 0
    assert '未检测到' in missing['reason']
    invalid = annotate(cuboid(), support={'normal_torso': [0, 0, 0]},
                       support_context={'candidate_count': 1})['matching']
    assert invalid['state'] == 'insufficient'
    assert invalid['failure_code'] == 'support_plane_invalid'
    assert check_named(invalid, '支撑面参数')['actual'] == '无效'
    assert check_named(invalid, '尺寸匹配')['passed'] is None


def test_point_count_and_top_side_observation_checks_report_actual_and_original_limits():
    points = np.column_stack((np.arange(8)*.001, np.zeros(8), np.full(8, .05)))
    sparse = annotate(points, support_context={'candidate_count': 1})['matching']
    assert sparse['state'] == 'insufficient'
    assert sparse['failure_code'] == 'insufficient_object_points'
    assert check_named(sparse, '有效物体点数')['actual'] == 8
    assert check_named(sparse, '有效物体点数')['limit'] == '≥ 30'
    assert check_named(sparse, '有效物体点数')['passed'] is False
    assert check_named(sparse, '尺寸匹配')['passed'] is None
    full = cuboid()
    partial = annotate(full[full[:, 2] == .05])['matching']
    assert partial['state'] == 'insufficient'
    assert partial['failure_code'] == 'insufficient_surface_observation'
    assert check_named(partial, '顶面网格覆盖率')['limit'] == '≥ 75'
    assert check_named(partial, '侧面点数')['actual'] == 0
    assert check_named(partial, '侧面点数')['limit'] == '≥ 8'
    assert check_named(partial, '侧面点数')['passed'] is False
    assert check_named(partial, '尺寸匹配')['passed'] is None


def test_crop_check_reports_distance_and_skips_dimensions():
    points = cuboid((.10, .10, .05))
    points = points[(points[:, 0] <= 0) & (points[:, 1] <= 0)]
    result = annotate(points, roi=[0, 0, 320, 240])['matching']
    assert result['state'] == 'insufficient'
    assert result['failure_code'] == 'observation_may_be_cropped'
    check = check_named(result, '物体距工作区域或图像边缘')
    assert check['actual'] <= 3 and check['limit'] == '> 3' and check['unit'] == 'px'
    assert check['passed'] is False
    assert check_named(result, '尺寸匹配')['passed'] is None


def test_dimension_failure_and_candidate_show_executed_checks_without_changing_decisions():
    wrong = annotate(cuboid((.08, .08, .08)))['matching']
    assert wrong['state'] == 'unmatched'
    assert wrong['failure_code'] == 'dimension_tolerance_exceeded'
    assert check_named(wrong, '尺寸匹配')['passed'] is True
    size = check_named(wrong, '5 cm 立方体：高度尺寸误差')
    assert size['actual'] == pytest.approx(30)
    assert size['limit'] == '≤ 8' and size['unit'] == 'mm' and size['passed'] is False
    correct = annotate(cuboid(), support_context={'candidate_count': 1})['matching']
    assert correct['state'] == 'candidate'
    assert correct['failure_code'] is None
    assert all(check['passed'] is True for check in correct['checks'])


def test_model_ambiguity_and_empty_models_have_different_dimension_execution_states():
    config = geometry.default_config()
    config['matching_enabled'] = True
    duplicate = copy.deepcopy(config['models'][0])
    duplicate['id'] = 'other_cube'
    config['models'].append(duplicate)
    ambiguous = annotate(cuboid(), settings=config)['matching']
    assert ambiguous['state'] == 'ambiguous' and ambiguous['failure_code'] == 'model_ambiguous'
    assert check_named(ambiguous, '符合尺寸公差的模型数')['actual'] == 2
    assert check_named(ambiguous, '符合尺寸公差的模型数')['passed'] is False
    assert check_named(ambiguous, '尺寸匹配')['passed'] is True
    config['models'] = []
    empty = annotate(cuboid(), settings=config)['matching']
    assert empty['state'] == 'unmatched' and empty['failure_code'] == 'no_models_configured'
    assert check_named(empty, '已配置模型数')['actual'] == 0
    assert check_named(empty, '尺寸匹配')['passed'] is None


def test_residual_early_return_reports_original_limit_and_unexecuted_dimensions(monkeypatch):
    original = geometry._measure
    def measured_with_large_residual(points, frame):
        dimensions, _, enough, diagnostics = original(points, frame)
        return dimensions, .004, enough, diagnostics
    monkeypatch.setattr(geometry, '_measure', measured_with_large_residual)
    result = annotate(cuboid())['matching']
    assert result['state'] == 'unmatched' and result['failure_code'] == 'surface_residual_exceeded'
    residual = check_named(result, '长方体表面残差 P90')
    assert residual['actual'] == 4 and residual['limit'] == '≤ 3.5' and residual['passed'] is False
    assert check_named(result, '尺寸匹配')['passed'] is None
