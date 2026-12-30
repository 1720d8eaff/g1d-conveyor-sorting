"""Opt-in dense observations, local support, and measurable primitive candidates.

No nominal dimension is used to recover an unseen edge. Top edges are measured
independently, and the existing 3.5 mm surface / per-model size tolerances remain
unchanged. Projected alpha edges connect nearby observations only, including
holes and disconnected fragments; they are not a completed object contour.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .vision_geometry import (
    _boundary, _check, _clean_points, _clipped_observation, _empty_boundary,
    _empty_matching, _match, _skipped_dimensions, _support_frame,
)


def _top_layer(local, z):
    """Measure a near-horizontal plane, without assuming a model height/size.

    A fixed-height slice can cut a noisy/slightly tilted visible face into a
    narrow stripe. RANSAC therefore only proposes planes within 15 degrees of
    the support normal; independent parallelism checks still gate recognition.
    """
    values = np.sort(z[z >= np.quantile(z, .50)])
    ends = np.searchsorted(values, values + .005, side='right')
    begin = int(np.argmax(ends - np.arange(len(values))))
    layer = values[begin:ends[begin]]
    height = float(np.median(layer))
    measured = np.column_stack((local[:, :2], z))
    sample = measured[np.linspace(0, len(measured)-1, min(len(measured), 1800), dtype=int)]
    upper = sample[sample[:, 2] >= np.quantile(z, .50)]
    rng = np.random.default_rng(58)
    triples = upper[rng.integers(0, len(upper), (128, 3))]
    normals = np.cross(triples[:, 1]-triples[:, 0], triples[:, 2]-triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-9
    normals[valid] /= lengths[valid, None]
    normals[normals[:, 2] < 0] *= -1
    valid &= normals[:, 2] >= math.cos(math.radians(15))
    normals = normals[valid]
    normal, offset = np.array([0., 0., 1.]), -height
    if len(normals):
        offsets = -np.sum(triples[valid, 0]*normals, axis=1)
        scores = np.sum(np.abs(sample @ normals.T+offsets) <= .0025, axis=0)
        winner = int(np.argmax(scores))
        if scores[winner] > int(np.sum(np.abs(sample[:, 2]-height) <= .0025)):
            normal, offset = normals[winner], float(offsets[winner])
    for _ in range(2):
        inliers = np.abs(measured @ normal+offset) <= .0025
        selected = measured[inliers]
        if len(selected) < 12:
            break
        center = np.median(selected, axis=0)
        _, _, vectors = np.linalg.svd(selected-center, full_matrices=False)
        fitted = vectors[-1]
        if fitted[2] < 0:
            fitted = -fitted
        if fitted[2] < math.cos(math.radians(15)):
            break
        normal, offset = fitted, -float(np.median(selected @ fitted))
    distances = np.abs(measured @ normal+offset)
    top = distances <= .0025
    height = float(np.median(z[top]))
    return height, top, normal, offset, distances


def _measure_detail(points, frame, *, fit_out=None):
    from scipy.spatial import ConvexHull, QhullError

    axes, offset = frame
    local = points @ axes
    z = local[:, 2] + offset
    height, top_mask, top_normal, top_offset, top_distance = _top_layer(local, z)
    xy_origin = np.median(local[:, :2], axis=0)
    xy = local[:, :2] - xy_origin
    top_xy = xy[top_mask]
    best = None
    for degrees in range(90):
        angle = math.radians(degrees)
        rotation = np.array([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
        rotated_top = top_xy @ rotation
        low, high = np.quantile(rotated_top, [.02, .98], axis=0)
        area = float(np.prod(high - low))
        if best is None or area < best[0]:
            best = area, rotation, low, high, degrees
    area, rotation, low, high, degrees = best
    rotated = xy @ rotation
    top_xy = rotated[top_mask]
    extent = high - low
    try:
        hull_area = float(ConvexHull(top_xy).volume)
    except QhullError:
        hull_area = 0.
    # Quantile extents may sit just inside noisy observations, hence the cap.
    fill = min(1., hull_area / max(area, 1e-12))
    edge_spans = []
    for axis in (0, 1):
        along = 1 - axis
        for edge in (low[axis], high[axis]):
            near = np.abs(top_xy[:, axis] - edge) <= .0035
            span = (float(np.diff(np.quantile(top_xy[near, along], [.05, .95]))[0])
                    / max(extent[along], 1e-12)) if near.sum() >= 4 else 0.
            edge_spans.append(span)
    edges_observed = int(sum(span >= .45 for span in edge_spans))
    grid = np.floor((top_xy - low) / np.maximum(extent, 1e-9) * 4).astype(int)
    grid = np.clip(grid, 0, 3)
    coverage = len(set(map(tuple, grid.tolist()))) / 16.
    below = z < height - .007
    span = float(np.quantile(z, .97) - np.quantile(z, .03))
    side_count = int(below.sum())
    horizontal_residual = np.min(np.column_stack((np.abs(rotated-low), np.abs(rotated-high))), axis=1)
    all_residual = np.minimum(top_distance, horizontal_residual)
    # Points above the fitted top cannot be explained by an infinitely tall
    # side plane, even if their horizontal coordinate lies on its edge.
    signed_top_distance = local[:, :2] @ top_normal[:2] + z*top_normal[2] + top_offset
    all_residual = np.maximum(all_residual, np.maximum(signed_top_distance, 0))
    all_p90 = float(np.quantile(all_residual, .90))
    side_p90 = float(np.quantile(horizontal_residual[below], .90)) if side_count else 0.
    residual = max(all_p90, side_p90)
    top_ratio = float(top_mask.mean())
    top_tilt = math.degrees(math.acos(float(np.clip(top_normal[2], -1., 1.))))
    checks = [
        _check('可见水平短边', round(float(min(extent))*1000, 3), '≥ 4', 'mm', min(extent) >= .004),
        _check('支撑面到顶面的高度', round(height*1000, 3), '≥ 4', 'mm', height >= .004),
        _check('顶面点数', int(top_mask.sum()), '≥ 20', '点', top_mask.sum() >= 20),
        _check('顶面与支撑面夹角', round(top_tilt, 3), '≤ 8', '°', top_tilt <= 8.,
               '独立拟合顶面；较大倾斜不符合直立长方体假设'),
        _check('侧面点数', side_count, '≥ 12', '点', side_count >= 12),
        _check('顶面网格覆盖率', round(coverage*100, 2), '≥ 75', '%', coverage >= .75),
        _check('顶面矩形覆盖率', round(fill*100, 2), '≥ 85', '%', fill >= .85,
               '观测顶面凸包面积 / 独立拟合矩形面积；不补全缺失角'),
        _check('顶面直边证据', edges_observed, '= 4', '条', edges_observed == 4,
               '每边至少 4 个点，沿边观测跨度至少 45%；无需四角同时有深度'),
        _check('侧面垂直跨度', round(span*1000, 3), f'≥ {max(.006, height*.2)*1000:.3f}', 'mm',
               span >= max(.006, height*.2)),
    ]
    diagnostics = {
        'horizontal_yaw_search_deg': degrees,
        'top_layer_half_width_mm': 2.5,
        'top_plane_normal_in_support': np.round(top_normal, 6).tolist(),
        'top_support_angle_deg': round(top_tilt, 3),
        'top_point_count': int(top_mask.sum()), 'side_point_count': side_count,
        'top_point_fraction': round(top_ratio, 4),
        'top_grid_coverage': round(coverage, 4), 'top_rectangle_fill': round(fill, 4),
        'top_edges_observed': edges_observed, 'top_edge_span_ratios': np.round(edge_spans, 4).tolist(),
        'vertical_span_mm': round(span*1000, 3),
        'surface_residual_p90_mm': round(residual*1000, 3),
        'all_surface_residual_p90_mm': round(all_p90*1000, 3),
        'side_surface_residual_p90_mm': round(side_p90*1000, 3),
        'limits': {'min_points': 30, 'min_top_points': 20, 'min_side_points': 12,
                   'min_top_grid_coverage': .75, 'min_rectangle_fill': .85,
                   'min_top_edges_observed': 4, 'min_top_edge_span_ratio': .45,
                   'max_top_support_angle_deg': 8.,
                   'max_surface_residual_p90_mm': 3.5},
        'observation_checks': checks,
    }
    dimensions = [float(max(extent)), float(min(extent)), height]
    sufficient = all(item['passed'] for item in checks)
    if fit_out is not None:
        # Private, unrounded observations for the independent center stage.
        # No nominal dimension enters any of these measured quantities.
        fit_out.update(axes_torso=axes.copy(), support_offset_m=float(offset),
                       xy_origin=xy_origin.copy(), horizontal_rotation=rotation.copy(),
                       rectangle_low=low.copy(), rectangle_high=high.copy(),
                       top_normal_support=top_normal.copy(), top_offset_support=float(top_offset),
                       observed_dimensions_m=np.asarray(dimensions),
                       observation_sufficient=sufficient, surface_residual_m=float(residual))
    return dimensions, residual, sufficient, diagnostics


def _match_detail(points, support, settings, diagnostics, support_context, *, fit_out=None):
    count = support_context.get('candidate_count') if isinstance(support_context, dict) else None
    if count != 1:
        support = None
    frame = _support_frame(support)
    if frame is None or len(points) < 30:
        return _match(points, support, settings, diagnostics, support_context)
    result = _empty_matching()
    result['method'] = 'dense_local_support_visible_top_edges_and_surface_consistency'
    dimensions, residual, enough, measured = _measure_detail(points, frame, fit_out=fit_out)
    result['diagnostics'] = {**diagnostics, **measured}
    result['observed_dimensions_mm'] = np.round(np.asarray(dimensions)*1000, 2).tolist()
    result['checks'] = [_check('局部支撑面候选数', count, '= 1', '个', count == 1),
                        _check('支撑面参数', '有效', '= 有效', '', True),
                        _check('有效物体点数', len(points), '≥ 30', '点', True),
                        *measured['observation_checks']]
    result['checks'].append(_check('长方体表面残差 P90', round(residual*1000, 3), '≤ 3.5', 'mm', residual <= .0035,
                                   '取整体表面与侧面残差 P90 的较大值'))
    # Incomplete observations may still be displayed against a nominal model,
    # but this provisional comparison cannot select/confirm a model candidate.
    result['diagnostic_comparison_only'] = not enough or residual > .0035
    result['model_comparisons'] = []
    observed = np.asarray(dimensions)*1000
    for model in settings['models']:
        nominal = np.asarray(model['dimensions_cm'], dtype=float)*10
        nominal[:2] = sorted(nominal[:2], reverse=True)
        errors = np.abs(observed-nominal)
        result['model_comparisons'].append({
            'model_id': model['id'], 'absolute_dimension_errors_mm': np.round(errors, 2).tolist(),
            'max_dimension_error_mm': round(float(max(errors)), 2), 'tolerance_mm': model['tolerance_mm'],
            'provisional': result['diagnostic_comparison_only'],
        })
    if not enough:
        result.update(state='insufficient', failure_code='insufficient_surface_observation',
                      reason='独立尺寸观测不足：顶面直边、矩形覆盖或侧面跨度未通过；尚未执行尺寸匹配',
                      next_action='查看未通过的可见面检查；保留目标和周围桌面，换视角补充缺失边及侧面深度。')
        result['checks'].append(_skipped_dimensions('未观测到足够的独立尺寸证据；暂测尺寸偏差仅供诊断，不能用预设尺寸补全'))
        return result
    if residual > .0035:
        result.update(state='unmatched', failure_code='surface_residual_exceeded',
                      reason=f'长方体表面残差过大：P90 为 {residual*1000:.1f} mm，上限 3.5 mm；尚未执行尺寸匹配',
                      next_action='检查是否混入其他物体、弯曲侧面或深度异常；当前残差限制未放宽。')
        result['checks'].append(_skipped_dimensions('表面一致性未通过，不能只靠外接尺寸认定为方块'))
        return result
    candidates, comparisons = [], []
    for model in settings['models']:
        nominal = np.asarray(model['dimensions_cm'], dtype=float)*10
        nominal[:2] = sorted(nominal[:2], reverse=True)
        errors = np.abs(observed-nominal)
        comparison = {'model_id': model['id'], 'absolute_dimension_errors_mm': np.round(errors, 2).tolist(),
                      'max_dimension_error_mm': round(float(max(errors)), 2), 'tolerance_mm': model['tolerance_mm']}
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
        result['checks'].extend([_check('尺寸匹配', '已执行', '= 已执行', '', True),
                                 _check('符合尺寸公差的模型数', len(candidates), '= 1', '个', len(candidates) == 1)])
    else:
        result['checks'].append(_skipped_dimensions('未配置用于比较的几何模型'))
    if len(candidates) == 1:
        model, nominal, comparison = candidates[0]
        result.update(state='candidate', failure_code=None, model=copy.deepcopy(model),
                      reason='可见边、独立观测尺寸与表面形态符合预设候选；隐藏面仍为模型假设',
                      nominal_dimensions_mm=nominal.tolist(),
                      absolute_dimension_errors_mm=comparison['absolute_dimension_errors_mm'],
                      tolerance_mm=model['tolerance_mm'],
                      next_action='继续观察多帧一致性；观测尺寸与预设尺寸分开显示，不能据此认定完整重建或抓取成功。')
    elif candidates:
        result.update(state='ambiguous', failure_code='model_ambiguous',
                      reason=f'同时符合 {len(candidates)} 个预设模型，当前几何观测无法区分',
                      next_action='检查重复或公差重叠的模型；相同几何尺寸不能仅凭当前观测区分。')
    else:
        result.update(state='unmatched', failure_code='dimension_tolerance_exceeded' if settings['models'] else 'no_models_configured',
                      reason='观测尺寸与所有预设模型的尺寸公差均不符' if settings['models'] else '尚未设置几何模型',
                      next_action='查看各方向实测尺寸与误差；核对物体实际尺寸，不自动放宽公差。')
    return result


def _dense_boundary(points, inverse_transform, intrinsics, image_shape):
    """Local projected alpha edges retain holes without a convex-hull contour."""
    from scipy.spatial import Delaunay, QhullError, cKDTree

    result = _empty_boundary()
    result.update(state='insufficient', method='dense_observed_projected_alpha_edges')
    if len(points) < 16:
        result['reason'] = '物体实测点不足，无法提取局部可见轮廓'
        return result
    transform = np.asarray(inverse_transform, dtype=float)
    camera = points @ transform[:3, :3].T + transform[:3, 3]
    camera = camera[np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)]
    pixels = camera[:, :2]/camera[:, 2, None]*[intrinsics['fx'], intrinsics['fy']]+[intrinsics['ppx'], intrinsics['ppy']]
    height, width = image_shape[:2]
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    pixels = pixels[inside]
    _, unique = np.unique(np.round(pixels, 1), axis=0, return_index=True)
    pixels = pixels[np.sort(unique)]
    if len(pixels) < 16:
        result['reason'] = '相机前方的独立投影点不足，无法提取轮廓'
        return result
    try:
        triangles = Delaunay(pixels).simplices
    except QhullError:
        return _boundary(points, inverse_transform, intrinsics, image_shape)
    spacing = float(np.median(cKDTree(pixels).query(pixels, k=2)[0][:, 1]))
    alpha = max(1.5, min(4., spacing*1.8))
    tri = pixels[triangles]
    a = np.linalg.norm(tri[:, 1]-tri[:, 2], axis=1)
    b = np.linalg.norm(tri[:, 0]-tri[:, 2], axis=1)
    c = np.linalg.norm(tri[:, 0]-tri[:, 1], axis=1)
    cross = np.abs((tri[:, 1, 0]-tri[:, 0, 0])*(tri[:, 2, 1]-tri[:, 0, 1])
                   -(tri[:, 1, 1]-tri[:, 0, 1])*(tri[:, 2, 0]-tri[:, 0, 0]))
    radius = a*b*c / np.maximum(2*cross, 1e-12)
    retained = triangles[(cross > 1e-10) & (radius <= alpha)]
    if not len(retained):
        result['reason'] = '当前投影点未形成可靠的局部邻接；不补全跨越缺口的边界'
        return result
    edges = np.sort(np.vstack((retained[:, [0, 1]], retained[:, [1, 2]], retained[:, [0, 2]])), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    edges = edges[counts == 1]
    if len(edges) > 1500:
        edges = edges[np.linspace(0, len(edges)-1, 1500, dtype=int)]
    boundary = pixels[np.unique(edges)]
    result.update(state='available', points_px=np.round(boundary, 2).tolist(),
                  polylines_px=np.round(pixels[edges], 2).tolist(),
                  reason='密集实测点的局部可见边界，保留深度孔洞与断裂；不代表完整闭合物体轮廓',
                  diagnostics={'projection_spacing_px': round(spacing, 3), 'alpha_radius_px': round(alpha, 3),
                               'observed_projected_point_count': len(pixels), 'boundary_point_count': len(boundary),
                               'local_edge_count': len(edges)})
    return result


def _scene_reference(support, context):
    """Validate the selected same-frame plane; never pick one from a tie."""
    count = context.get('candidate_count') if isinstance(context, dict) else None
    if type(count) is not int or count < 0:
        count = None
    frame = _support_frame(support)
    reference = {'mode': 'scene_reference', 'source': 'user_declared_scene_reference',
                 'contact_verified': False, 'candidate_count': count, 'state': 'insufficient',
                 'normal_torso': None, 'offset_m': None}
    if count != 1:
        code = 'scene_reference_ambiguous' if count is not None and count > 1 else 'scene_reference_not_unique'
        reason = (f'工作区主参考面有 {count} 个候选，尚未唯一确定' if count is not None else
                  '未提供工作区主参考面的唯一性证据')
        reference.update(state='ambiguous' if count is not None and count > 1 else 'insufficient',
                         reason=reason+'；指定参考面模式不会自动切回局部支撑面。', failure_code=code)
        return None, reference
    if frame is None:
        reference.update(reason='当前帧缺少有效的工作区主参考面；指定参考面模式不会自动切回局部支撑面。',
                         failure_code='scene_reference_missing' if support is None else 'scene_reference_invalid')
        return None, reference
    axes, offset = frame
    normalized = {'normal_torso': axes[:, 2].tolist(), 'offset_m': offset,
                  'axes_torso': axes.T.tolist(), 'provenance': 'user_declared_scene_reference',
                  'contact_verified': False, 'verified': False}
    reference.update(state='available', failure_code=None, normal_torso=normalized['normal_torso'], offset_m=offset,
                     reason='按用户声明，将物体置于当帧深度拟合的工作区主参考面上进行测量；真实接触尚未独立验证。')
    return normalized, reference


def analyze_detail(points_torso, objects, inverse_transform, intrinsics, image_shape, roi, settings, *,
                   scene_support=None, scene_support_context=None):
    """Return display-only detail annotations; baseline IDs/centroids stay intact."""
    from .vision_detail_support import refine_objects
    from .vision_model_center import estimate_model_center

    annotations = {}
    support_mode = settings.get('support_mode', 'local')
    if support_mode not in ('local', 'scene_reference'):
        raise ValueError('精细支撑面模式仅支持 local 或 scene_reference')
    reference, selected_support = None, None
    if support_mode == 'scene_reference':
        selected_support, reference = _scene_reference(scene_support, scene_support_context)
        refined = refine_objects(points_torso, objects, inverse_transform, intrinsics, image_shape, roi,
                                 fit_local_support=False)
    else:
        refined = refine_objects(points_torso, objects, inverse_transform, intrinsics, image_shape, roi)
    for obj in refined:
        matching, boundary = _empty_matching(), _empty_boundary()
        center_fit = {}
        if reference is not None:
            obj['support_plane'] = selected_support
            obj['support_context'] = {'candidate_count': reference['candidate_count']}
            if selected_support is not None:
                frame = _support_frame(selected_support)
                values = np.asarray(obj['points_torso'])
                obj['points_torso'] = values[values @ frame[0][:, 2]+frame[1] > .004]
            obj['refinement'].update(
                reason=reference['reason'], support_reason=reference.get('failure_code') or 'declared_scene_reference',
                reference_source=reference['source'], contact_verified=False,
                dense_point_count=len(obj['points_torso']), local_support_search_performed=False)
        points, diagnostics = _clean_points(obj['points_torso'])
        if settings['matching_enabled']:
            clipping = _clipped_observation(points, inverse_transform, intrinsics, image_shape, roi)
            if reference is not None and reference['state'] != 'available':
                matching.update(state='insufficient', reason=reference['reason'], failure_code=reference['failure_code'],
                                next_action='保留用户指定的承载面及目标，重新采集以唯一确定工作区主参考面。',
                                diagnostics=diagnostics,
                                checks=[_check('工作区参考面候选数', reference['candidate_count'], '= 1', '个',
                                               reference['candidate_count'] == 1),
                                        _check('工作区参考面参数', '缺失或无效', '= 有效', '', False),
                                        _skipped_dimensions('用户指定的工作区参考面未确认，不回退到局部支撑面')])
            elif clipping is not None:
                matching.update(state='insufficient', failure_code='observation_may_be_cropped',
                                reason='物体点云接近工作区域或图像边缘，可能被裁切；尚未执行尺寸匹配',
                                next_action='扩大工作区域以保留目标和周围桌面，再核对尺寸。',
                                diagnostics={**diagnostics, 'crop_check': clipping},
                                checks=[_check('物体距工作区域或图像边缘', clipping['minimum_edge_distance_px'], '> 3', 'px', False),
                                        _skipped_dimensions('先排除工作区域或图像边缘裁切')])
            else:
                matching = _match_detail(points, obj.get('support_plane'), settings, diagnostics,
                                         obj.get('support_context'), fit_out=center_fit)
        if settings['boundary_enabled']:
            boundary = _dense_boundary(points, inverse_transform, intrinsics, image_shape)
        refinement = obj.get('refinement', {})
        support_state = ('available' if obj.get('support_plane') is not None else
                         'ambiguous' if (obj.get('support_context', {}).get('candidate_count') or 0) > 1 else 'insufficient')
        model_center = estimate_model_center(center_fit, matching, inverse_transform)
        if reference is not None:
            matching['support_reference'] = copy.deepcopy(reference)
            if matching['method'] == 'dense_local_support_visible_top_edges_and_surface_consistency':
                matching['method'] = 'dense_scene_reference_visible_top_edges_and_surface_consistency'
            for check in matching.get('checks', []):
                if check['label'] == '局部支撑面候选数':
                    check['label'] = '工作区参考面候选数'
            model_center.update(source='user_declared_scene_reference', contact_verified=False)
            model_center['assumptions'][0] = '用户声明物体直立置于工作区主参考面上；真实接触未独立验证'
        annotations[obj['id']] = {
            'matching': matching, 'boundary': boundary, 'detail_enabled': True,
            'model_center': model_center,
            'refinement': {'state': 'refined' if support_state == 'available' else support_state,
                           'support_state': support_state, 'reason': refinement.get('reason', '正在核对局部实测点'),
                           'diagnostics': {key: value for key, value in refinement.items() if key != 'reason'}},
        }
        if reference is not None:
            annotations[obj['id']]['support_reference'] = copy.deepcopy(reference)
    return annotations
