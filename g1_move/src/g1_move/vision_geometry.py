"""Optional, observation-only primitive hypotheses and visible surface boundaries.

This module never changes the localization centroid. A candidate is a geometric
hypothesis for a cuboid standing on the fitted support plane, not a semantic
recognition result, full reconstruction, pose estimate, or grasp command.

Boundary estimation uses Open3D's PCL-derived angular-neighbourhood algorithm:
https://www.open3d.org/docs/release/python_api/open3d.t.geometry.PointCloud.html
The returned points include visible surface margins, occlusions and depth holes;
they are deliberately not joined into an invented closed contour.
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np


def default_config():
    return {'schema_version': 1, 'matching_enabled': False, 'boundary_enabled': False,
            'detail_enabled': False, 'support_mode': 'local',
            'models': [{'id': 'cube_5cm', 'name': '5 cm 立方体', 'shape': 'cube',
                        'dimensions_cm': [5., 5., 5.], 'tolerance_mm': 8.}]}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_config(raw):
    """Validate the complete, versioned configuration without mutating it."""
    fields = {'schema_version', 'matching_enabled', 'boundary_enabled', 'models'}
    if not isinstance(raw, dict) or not fields.issubset(raw) or set(raw) - fields - {'detail_enabled', 'support_mode'}:
        raise ValueError('几何配置需要 schema_version、matching_enabled、boundary_enabled、models，可选 detail_enabled、support_mode')
    if type(raw['schema_version']) is not int or raw['schema_version'] != 1:
        raise ValueError('几何配置版本必须为整数 1')
    if any(type(raw[key]) is not bool for key in ('matching_enabled', 'boundary_enabled')):
        raise ValueError('模型匹配和边界提取开关必须为布尔值')
    if type(raw.get('detail_enabled', False)) is not bool:
        raise ValueError('精细分析开关必须为布尔值')
    if raw.get('support_mode', 'local') not in ('local', 'scene_reference'):
        raise ValueError('支撑面模式只支持 local 或 scene_reference')
    if not isinstance(raw['models'], list) or len(raw['models']) > 12:
        raise ValueError('几何模型必须为列表，最多允许 12 个模型')
    result = copy.deepcopy(raw)
    result.setdefault('detail_enabled', False)
    result.setdefault('support_mode', 'local')
    ids = set()
    for model in result['models']:
        if not isinstance(model, dict) or set(model) != {'id', 'name', 'shape', 'dimensions_cm', 'tolerance_mm'}:
            raise ValueError('每个模型必须且仅包含 id、name、shape、dimensions_cm、tolerance_mm')
        model_id = model['id']
        if not isinstance(model_id, str) or re.fullmatch(r'[A-Za-z0-9_-]{1,48}', model_id) is None:
            raise ValueError('模型 id 必须为 1–48 位字母、数字、下划线或短横线')
        if model_id in ids:
            raise ValueError('模型 id 不可重复')
        ids.add(model_id)
        name = model['name']
        if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 64
                or any(ord(character) < 32 or ord(character) == 127 for character in name)):
            raise ValueError('模型名称必须为 1–64 个字符，且不包含控制字符')
        model['name'] = name.strip()
        if model['shape'] not in ('cube', 'cuboid'):
            raise ValueError('目前模型形状仅支持 cube（立方体）和 cuboid（长方体）')
        dimensions = model['dimensions_cm']
        if (not isinstance(dimensions, list) or len(dimensions) != 3
                or any(not _number(value) or not .5 <= value <= 100 for value in dimensions)):
            raise ValueError('长、宽、高必须为 0.5–100 cm 范围内的三个有限数值')
        if model['shape'] == 'cube' and max(dimensions)-min(dimensions) > 1e-6:
            raise ValueError('立方体的长、宽、高必须相同；不同尺寸请选长方体')
        tolerance = model['tolerance_mm']
        if not _number(tolerance) or not 1 <= tolerance <= 20 or tolerance > min(dimensions)*3:
            raise ValueError('尺寸公差必须为 1–20 mm，且不得超过最小预设尺寸的 30%')
        model['dimensions_cm'] = [float(value) for value in dimensions]
        model['tolerance_mm'] = float(tolerance)
    return result


def _empty_matching():
    return {'state': 'disabled', 'reason': '模型匹配已关闭', 'model': None,
            'failure_code': 'matching_disabled', 'next_action': '开启模型匹配后再查看几何检查结果。',
            'checks': [_check('模型匹配开关', '关闭', '= 开启', '', None),
                       _skipped_dimensions('模型匹配开关未开启')],
            'observed_dimensions_mm': None, 'nominal_dimensions_mm': None,
            'complete_object_geometry': False, 'absolute_accuracy_verified': False,
            'dimension_order': 'horizontal_long_horizontal_short_support_height',
            'assumptions': ['物体为直立放在支撑面上的长方体', '用于估计尺寸的顶面未被其他物体遮挡',
                            '遮挡面和物体底部未完整观测'],
            'method': 'support_aligned_robust_extents_and_surface_consistency'}


def _check(label, actual, limit, unit, passed, reason=None):
    result = {'label': label, 'actual': actual, 'limit': limit, 'unit': unit,
              'passed': None if passed is None else bool(passed)}
    if reason:
        result['reason'] = reason
    return result


def _skipped_dimensions(reason):
    return _check('尺寸匹配', '未执行', '= 已执行', '', None, reason)


def _support_count(support_context):
    count = support_context.get('candidate_count') if isinstance(support_context, dict) else None
    return count if type(count) is int and count >= 0 else None


def _empty_boundary(reason='边界提取已关闭'):
    return {'state': 'disabled', 'polylines_px': [], 'points_px': [],
            'reason': reason, 'kind': 'observed_partial_boundary',
            'complete_contour': False, 'method': 'open3d_angular_neighbourhood_boundary'}


def _clean_points(points):
    from scipy.spatial import cKDTree
    values = np.asarray(points, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        return np.empty((0, 3)), {'reason': '物体点云不是有限的 N×3 坐标'}
    original_count = len(values)
    if len(values) > 5000:
        values = values[np.linspace(0, len(values)-1, 5000, dtype=int)]
    values = np.unique(values, axis=0)
    if len(values) < 16:
        return values, {'input_point_count': original_count, 'retained_point_count': len(values)}
    distances, _ = cKDTree(values).query(values, k=min(9, len(values)))
    neighbour_distance = np.mean(distances[:, 1:], axis=1)
    median = float(np.median(neighbour_distance))
    mad = float(np.median(np.abs(neighbour_distance-median)))
    limit = max(median*1.8, median+4*1.4826*mad, .002)
    retained = values[neighbour_distance <= limit]
    return retained, {'input_point_count': original_count, 'retained_point_count': len(retained),
                      'sampled_point_count': len(values), 'neighbour_distance_limit_mm': round(limit*1000, 3)}


def _support_frame(support):
    if not isinstance(support, dict):
        return None
    try:
        normal = np.asarray(support['normal_torso'], dtype=float)
        offset = float(support['offset_m'])
        axes = np.asarray(support['axes_torso'], dtype=float)
        if (normal.shape != (3,) or axes.shape != (3, 3) or not np.isfinite(normal).all()
                or not np.isfinite(axes).all() or not math.isfinite(offset)):
            return None
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            return None
        normal, offset = normal/norm, offset/norm
        x = axes[0]-np.dot(axes[0], normal)*normal
        if np.linalg.norm(x) < 1e-8:
            return None
        x /= np.linalg.norm(x)
        return np.column_stack((x, np.cross(normal, x), normal)), offset
    except (KeyError, TypeError, ValueError):
        return None


def _measure(points, frame):
    """Fit a horizontal rectangle to robust visible extents, never padded boxes."""
    axes, offset = frame
    local = points @ axes
    z = local[:, 2]+offset
    xy = local[:, :2]-np.median(local[:, :2], axis=0)
    best = None
    # One-degree grid over a rectangle's 90 degree symmetry; sub-degree yaw is
    # unnecessary at the current 4 mm point-cloud voxel scale.
    for degrees in range(90):
        angle = math.radians(degrees)
        rotation = np.array([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
        rotated = xy @ rotation
        low, high = np.quantile(rotated, [.02, .98], axis=0)
        area = float(np.prod(high-low))
        if best is None or area < best[0]:
            best = area, rotated, low, high, degrees
    _, xy, low, high, degrees = best
    extent = high-low
    height = float(np.quantile(z, .97))
    top = z >= height-.004
    below_top = z < height-.007
    span = float(np.quantile(z, .97)-np.quantile(z, .03))
    # Side support prevents a single top patch from being asserted as a whole
    # solid; 4x4 occupancy is intentionally a conservative visibility gate.
    grid = np.floor((xy[top]-low)/np.maximum(extent, 1e-9)*4).astype(int)
    grid = np.clip(grid, 0, 3)
    cells = set(map(tuple, grid.tolist()))
    corner_cells = {(0, 0), (0, 3), (3, 0), (3, 3)}
    top_coverage = len(cells)/16.
    corner_count = len(cells & corner_cells)
    # Distance to the measured cuboid's top or four vertical faces. Interior
    # scatter / rounded shapes should not pass on bounding dimensions alone.
    horizontal_face_distance = np.min(np.column_stack((np.abs(xy-low), np.abs(xy-high))), axis=1)
    residual = np.minimum(np.abs(z-height), horizontal_face_distance)
    all_residual_p90 = float(np.quantile(residual, .90))
    side_residual_p90 = float(np.quantile(horizontal_face_distance[below_top], .90)) if below_top.any() else 0.
    # A dense flat top must not drown out the evidence of curved sidewalls.
    residual_p90 = max(all_residual_p90, side_residual_p90)
    dimensions = [float(max(extent)), float(min(extent)), height]
    diagnostics = {'horizontal_yaw_search_deg': degrees, 'top_point_count': int(top.sum()),
                   'side_point_count': int(below_top.sum()), 'top_grid_coverage': round(top_coverage, 4),
                   'top_corner_cells_observed': corner_count, 'vertical_span_mm': round(span*1000, 3),
                   'surface_residual_p90_mm': round(residual_p90*1000, 3),
                   'all_surface_residual_p90_mm': round(all_residual_p90*1000, 3),
                   'side_surface_residual_p90_mm': round(side_residual_p90*1000, 3),
                   'limits': {'min_points': 30, 'min_top_points': 12, 'min_side_points': 8,
                              'min_top_grid_coverage': .75, 'min_top_corner_cells': 4,
                              'min_vertical_span_mm': round(max(.006, height*.2)*1000, 3),
                              'max_surface_residual_p90_mm': 3.5}}
    # These are display-only copies of the exact conditions below. In particular,
    # passed is evaluated before rounding, so diagnostics cannot change a gate.
    diagnostics['observation_checks'] = [
        _check('可见水平短边', round(float(min(extent))*1000, 3), '≥ 4', 'mm', min(extent) >= .004),
        _check('支撑面到顶面的高度', round(height*1000, 3), '≥ 4', 'mm', height >= .004),
        _check('顶面点数', int(top.sum()), '≥ 12', '点', top.sum() >= 12),
        _check('侧面点数', int(below_top.sum()), '≥ 8', '点', below_top.sum() >= 8),
        _check('顶面网格覆盖率', round(top_coverage*100, 2), '≥ 75', '%', top_coverage >= .75),
        _check('顶面角区数量', corner_count, '= 4', '个', corner_count == 4),
        _check('侧面垂直跨度', round(span*1000, 3), f'≥ {max(.006, height*.2)*1000:.3f}', 'mm',
               span >= max(.006, height*.2)),
    ]
    enough = (min(extent) >= .004 and height >= .004 and top.sum() >= 12
              and below_top.sum() >= 8 and top_coverage >= .75 and corner_count == 4
              and span >= max(.006, height*.2))
    return dimensions, residual_p90, enough, diagnostics


def _match(points, support, settings, point_diagnostics, support_context=None):
    result = _empty_matching()
    result['diagnostics'] = dict(point_diagnostics)
    count = _support_count(support_context)
    result['checks'] = [_check('支撑面候选数', count, '= 1', '个', None if count is None else count == 1,
                               '调用方未提供候选数量，不能推断为零或一个' if count is None else None)]
    frame = _support_frame(support)
    result['checks'].append(_check('支撑面参数', '有效' if frame is not None else '未唯一确定' if support is None and count is not None and count > 1 else '缺失' if support is None else '无效',
                                   '= 有效', '', frame is not None))
    if frame is None:
        if support is None and count is not None and count > 1:
            code = 'support_plane_ambiguous'
            reason = f'检测到{count}个候选支撑面，要求唯一1个；尚未执行尺寸匹配'
            action = '检查同一承载面是否被重复拟合，或区域中包含多个承载面；先确定目标所在支撑面，再比较尺寸。'
        elif support is not None:
            code = 'support_plane_invalid'
            reason = '支撑面参数无效，无法建立几何测量坐标；尚未执行尺寸匹配'
            action = '检查支撑面法线、偏移和坐标轴是否有效，重新采集后再查看结果。'
        else:
            code = 'support_plane_missing'
            detail = '未检测到候选支撑面' if count == 0 else '缺少可用支撑面'
            reason = detail+'，无法核对直立模型的高度；尚未执行尺寸匹配'
            action = '让目标及周围桌面同时处于工作区域内，检查有效深度和支撑面提取诊断。'
        result.update(state='insufficient', reason=reason, failure_code=code, next_action=action)
        result['checks'].append(_skipped_dimensions('先解决支撑面检查未通过的问题'))
        return result
    result['checks'].append(_check('有效物体点数', len(points), '≥ 30', '点', len(points) >= 30))
    if len(points) < 30:
        result.update(state='insufficient', reason=f'有效物体点不足：{len(points)}，至少需要 30 个点；尚未执行尺寸匹配',
                      failure_code='insufficient_object_points',
                      next_action='检查目标的有效深度和完整可见区域，避免遮挡及工作区域裁切，再采集画面。')
        result['checks'].append(_skipped_dimensions('有效物体点不足，未进入尺寸匹配'))
        return result
    dimensions, residual, enough, diagnostics = _measure(points, frame)
    result['observed_dimensions_mm'] = np.round(np.asarray(dimensions)*1000, 2).tolist()
    result['diagnostics'].update(diagnostics)
    result['checks'].extend(diagnostics['observation_checks'])
    if not enough:
        result.update(state='insufficient', reason='顶面覆盖或侧面高度观测不足；尚未执行尺寸匹配',
                      failure_code='insufficient_surface_observation',
                      next_action='查看未通过的顶面、角区及侧面检查；调整视角以同时看到完整顶面和足够侧面，再采集画面。')
        result['checks'].append(_skipped_dimensions('局部点云尚不足以核对完整长方体尺寸'))
        return result
    result['checks'].append(_check('长方体表面残差 P90', round(residual*1000, 3), '≤ 3.5', 'mm', residual <= .0035,
                                   '取整体表面与侧面残差 P90 的较大值'))
    if residual > .0035:
        result.update(state='unmatched', reason=f'长方体表面残差过大：P90 为 {residual*1000:.1f} mm，上限 3.5 mm；尚未执行尺寸匹配',
                      failure_code='surface_residual_exceeded',
                      next_action='查看目标点云是否混入邻近物体、深度异常或曲面；分开物体并重新采集，保持现有残差限制。')
        result['checks'].append(_skipped_dimensions('长方体表面一致性检查未通过'))
        return result
    candidates = []
    comparisons = []
    observed = np.asarray(dimensions)*1000
    for model in settings['models']:
        nominal = np.asarray(model['dimensions_cm'])*10
        nominal[:2] = sorted(nominal[:2], reverse=True)
        errors = np.abs(observed-nominal)
        comparison = {'model_id': model['id'], 'absolute_dimension_errors_mm': np.round(errors, 2).tolist(),
                      'max_dimension_error_mm': round(float(max(errors)), 2),
                      'tolerance_mm': model['tolerance_mm']}
        comparisons.append(comparison)
        for axis, error in zip(('水平长边', '水平短边', '高度'), errors):
            result['checks'].append(_check(f'{model["name"]}：{axis}尺寸误差', round(float(error), 3),
                                           f'≤ {model["tolerance_mm"]:g}', 'mm', error <= model['tolerance_mm']))
        if np.all(errors <= model['tolerance_mm']):
            candidates.append((model, nominal, comparison))
    result['model_comparisons'] = comparisons
    result['candidate_model_ids'] = [item[0]['id'] for item in candidates]
    result['checks'].append(_check('已配置模型数', len(settings['models']), '≥ 1', '个', bool(settings['models'])))
    if settings['models']:
        result['checks'].append(_check('尺寸匹配', '已执行', '= 已执行', '', True))
        result['checks'].append(_check('符合尺寸公差的模型数', len(candidates), '= 1', '个', len(candidates) == 1))
    else:
        result['checks'].append(_skipped_dimensions('未配置用于比较的几何模型'))
    if len(candidates) == 1:
        model, nominal, comparison = candidates[0]
        result.update(state='candidate', reason='观测尺寸与表面形态符合该预设候选；隐藏面及标称尺寸仍为模型假设',
                      model=copy.deepcopy(model), nominal_dimensions_mm=nominal.tolist(),
                      absolute_dimension_errors_mm=comparison['absolute_dimension_errors_mm'],
                      tolerance_mm=model['tolerance_mm'], failure_code=None,
                      next_action='候选已通过当前几何检查；继续保留多帧观测，并将标称尺寸与观测尺寸区分。')
    elif candidates:
        result.update(state='ambiguous', reason=f'同时符合 {len(candidates)} 个预设模型，当前几何观测无法区分',
                      failure_code='model_ambiguous',
                      next_action='核对重复或尺寸公差重叠的模型；相同几何尺寸无法仅靠当前形状观测区分类别。')
    else:
        reason = '尚未设置几何模型' if not settings['models'] else '观测尺寸与所有预设模型的尺寸公差均不符'
        result.update(state='unmatched', reason=reason,
                      failure_code='dimension_tolerance_exceeded' if settings['models'] else 'no_models_configured',
                      next_action=('对照各方向的尺寸误差，检查点云完整性及实际尺寸；本诊断不自动放宽公差。'
                                   if settings['models'] else '添加实际量测过长、宽、高的几何模型后重新匹配。'))
    return result


def _boundary(points, inverse_transform, intrinsics, image_shape):
    result = _empty_boundary()
    result['state'] = 'insufficient'
    if len(points) < 16:
        result['reason'] = '物体点云过少，无法估计局部表面边界'
        return result
    import open3d as o3d
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    distances, _ = cKDTree(points).query(points, k=2)
    spacing = float(np.median(distances[:, 1]))
    radius = min(.04, max(.008, spacing*3))
    cloud = o3d.t.geometry.PointCloud(o3d.core.Tensor(points.astype(np.float32)))
    cloud.estimate_normals(radius=radius, max_nn=40)
    normals = cloud.point.normals.numpy().astype(float)
    valid = np.isfinite(normals).all(axis=1) & (np.linalg.norm(normals, axis=1) > .5)
    if valid.sum() < 16:
        result['reason'] = '可靠局部法线不足，无法估计边界'
        return result
    valid_points, normals = points[valid], normals[valid]
    # Open3D 0.19's tangent construction degenerates for exact z-axis normals.
    # Select a rigid coordinate rotation; no noise is added and the boolean mask
    # indexes original measured points. This preserves all actual measurements.
    rotations = [np.eye(3)] + [Rotation.from_rotvec(vector).as_matrix() for vector in
                              ([.41, .23, .17], [.19, -.67, .31], [-.53, .36, -.27])]
    rotation = max(rotations, key=lambda value: float(np.min(np.linalg.norm((normals @ value.T)[:, :2], axis=1))))
    rotated = o3d.t.geometry.PointCloud(o3d.core.Tensor((valid_points @ rotation.T).astype(np.float32)))
    rotated.point.normals = o3d.core.Tensor((normals @ rotation.T).astype(np.float32))
    _, mask = rotated.compute_boundary_points(radius=radius, max_nn=40, angle_threshold=100.)
    boundary = valid_points[mask.numpy()]
    result['diagnostics'] = {'neighbour_radius_mm': round(radius*1000, 3), 'max_neighbours': 40,
                             'angle_threshold_deg': 100., 'estimated_spacing_mm': round(spacing*1000, 3),
                             'boundary_point_count': len(boundary), 'open3d_version': o3d.__version__}
    if not len(boundary):
        result['reason'] = '当前点云未形成可靠的局部表面边界，不能据此补全物体轮廓'
        return result
    transform = np.asarray(inverse_transform, dtype=float)
    camera = boundary @ transform[:3, :3].T + transform[:3, 3]
    camera = camera[np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)]
    if not len(camera):
        result['reason'] = '边界点无法投影到相机正前方'
        return result
    pixels = camera[:, :2]/camera[:, 2, None]*[intrinsics['fx'], intrinsics['fy']]+[intrinsics['ppx'], intrinsics['ppy']]
    height, width = image_shape[:2]
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    pixels = pixels[inside]
    if not len(pixels):
        result['reason'] = '边界点位于当前图像以外'
        return result
    if len(pixels) > 1000:
        pixels = pixels[np.linspace(0, len(pixels)-1, 1000, dtype=int)]
    result.update(state='available', points_px=np.round(pixels, 2).tolist(),
                  reason='可见表面边界点；可能包含遮挡边缘和深度孔洞，不代表完整闭合轮廓')
    return result


def _clipped_observation(points, inverse_transform, intrinsics, image_shape, roi):
    """An ROI/image crop can fabricate the missing half of a rectangle."""
    if not len(points):
        return None
    height, width = image_shape[:2]
    bounds = [0, 0, width, height] if roi is None else roi
    transform = np.asarray(inverse_transform, dtype=float)
    camera = points @ transform[:3, :3].T + transform[:3, 3]
    camera = camera[camera[:, 2] > 0]
    if not len(camera):
        return None
    pixels = camera[:, :2]/camera[:, 2, None]*[intrinsics['fx'], intrinsics['fy']]+[intrinsics['ppx'], intrinsics['ppy']]
    low, high = pixels.min(axis=0), pixels.max(axis=0)
    if (low[0] <= bounds[0]+3 or low[1] <= bounds[1]+3
            or high[0] >= bounds[2]-3 or high[1] >= bounds[3]-3
            or low[0] <= 3 or low[1] <= 3 or high[0] >= width-3 or high[1] >= height-3):
        return {'projection_bounds_px': np.round([*low, *high], 2).tolist(),
                'roi': list(bounds), 'edge_margin_px': 3,
                'minimum_edge_distance_px': round(float(min(low[0]-bounds[0], low[1]-bounds[1],
                                                            bounds[2]-high[0], bounds[3]-high[1],
                                                            low[0], low[1], width-high[0], height-high[1])), 3)}
    return None


def annotate_objects(objects, support_plane, inverse_transform, intrinsics, image_shape, settings, *,
                     roi=None, support_context=None):
    """Return annotations keyed by object id; never mutate objects or positions.

    When both features are disabled no point conversion, filtering, geometry
    computation, or Open3D import is performed. Callers may additionally skip
    this function entirely for byte-identical baseline outputs.
    """
    config = validate_config(settings)
    annotations = {}
    for obj in objects:
        matching, boundary = _empty_matching(), _empty_boundary()
        if config['matching_enabled'] or config['boundary_enabled']:
            points, diagnostics = _clean_points(obj['points_torso'])
            if config['matching_enabled']:
                clipping = _clipped_observation(points, inverse_transform, intrinsics, image_shape, roi)
                if clipping is not None:
                    matching.update(state='insufficient', reason='物体点云接近工作区域或图像边缘，可能被裁切；尚未执行尺寸匹配',
                                    failure_code='observation_may_be_cropped',
                                    next_action='扩大工作区域或调整视角，完整保留目标及周围桌面，再进行模型匹配。',
                                    diagnostics={**diagnostics, 'crop_check': clipping},
                                    checks=[_check('物体距工作区域或图像边缘', clipping['minimum_edge_distance_px'],
                                                   '> 3', 'px', False),
                                            _skipped_dimensions('先排除工作区域或图像边缘裁切')])
                else:
                    matching = _match(points, support_plane, config, diagnostics, support_context)
            if config['boundary_enabled']:
                if matching['state'] == 'candidate':
                    boundary = _empty_boundary('已获得模型候选；边界开关用于尚未匹配的物体')
                else:
                    boundary = _boundary(points, inverse_transform, intrinsics, image_shape)
        annotations[obj['id']] = {'matching': matching, 'boundary': boundary}
    return annotations
