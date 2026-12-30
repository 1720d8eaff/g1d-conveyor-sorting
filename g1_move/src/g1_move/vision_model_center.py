"""Model-constrained centers from independently accepted, same-frame geometry.

The XY center comes from measured opposite top edges. Height uses the explicit
upright/support-contact hypothesis and nominal half-height only after independent
size and surface checks pass. No visible-centroid correction or hidden-surface
measurement is claimed, and baseline localization is never modified.
"""
from __future__ import annotations

import numpy as np


def estimate_model_center(fit, matching, inverse_transform):
    """Return an explicit unavailable result unless a unique model was accepted.

    ``fit`` is the unrounded output of this frame's free-size measurement; it is
    never reconstructed from display diagnostics or from the nominal dimensions.
    The caller must keep it paired with ``matching`` from the same observation.
    """
    result = {
        'state': 'unavailable', 'reason': '独立几何匹配尚未通过，不能输出模型约束中心',
        'center_camera_m': None, 'center_torso_m': None,
        'method': 'observed_top_footprint_support_constrained_model_center',
        'model_id': None, 'absolute_accuracy_verified': False,
        'complete_object_geometry': False, 'failure_code': 'model_not_confirmed',
        'assumptions': ['物体直立且底面贴合已确定的局部支撑面',
                        '水平中心来自已通过观测检查的相对边缘，中心高度采用已确认预设高度的一半',
                        '隐藏面仍是模型假设；绝对位置精度和机身外参尚未经本计算验证'],
    }
    if matching.get('state') == 'disabled':
        result.update(state='disabled', reason='模型匹配已关闭，模型约束中心不可用',
                      failure_code='matching_disabled')
        return result
    model = matching.get('model')
    if (matching.get('state') != 'candidate' or matching.get('diagnostic_comparison_only') is not False
            or not isinstance(model, dict) or not model.get('id')
            or matching.get('candidate_model_ids') != [model['id']]):
        result.update(reason='模型约束中心不可用：'+matching.get('reason', '缺少唯一通过的模型候选'),
                      failure_code=matching.get('failure_code') or 'model_not_confirmed')
        return result
    try:
        axes = np.asarray(fit['axes_torso'], dtype=float)
        offset = float(fit['support_offset_m'])
        origin = np.asarray(fit['xy_origin'], dtype=float)
        rotation = np.asarray(fit['horizontal_rotation'], dtype=float)
        low, high = np.asarray(fit['rectangle_low'], dtype=float), np.asarray(fit['rectangle_high'], dtype=float)
        top_normal = np.asarray(fit['top_normal_support'], dtype=float)
        top_offset = float(fit['top_offset_support'])
        observed = np.asarray(fit['observed_dimensions_m'], dtype=float)
        residual = float(fit['surface_residual_m'])
        nominal = np.asarray(model['dimensions_cm'], dtype=float)*.01
        tolerance = float(model['tolerance_mm'])*.001
        inverse = np.asarray(inverse_transform, dtype=float)
        arrays = ((axes, (3, 3)), (origin, (2,)), (rotation, (2, 2)), (low, (2,)),
                  (high, (2,)), (top_normal, (3,)), (observed, (3,)), (nominal, (3,)), (inverse, (4, 4)))
        valid = (all(value.shape == shape and np.isfinite(value).all() for value, shape in arrays)
                 and all(np.isfinite(value) for value in (offset, top_offset, residual, tolerance)))
        if not valid:
            raise ValueError('non-finite or malformed observation')
        if (not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6) or np.linalg.det(axes) <= 0
                or not np.allclose(rotation.T @ rotation, np.eye(2), atol=1e-6)
                or not np.allclose(inverse[:3, :3].T @ inverse[:3, :3], np.eye(3), atol=1e-6)
                or np.linalg.det(inverse[:3, :3]) <= 0
                or not np.allclose(inverse[3], [0, 0, 0, 1], atol=1e-8)
                or not np.all(high > low) or not np.all(nominal > 0)
                or not 0 < tolerance <= .02 or top_normal[2] <= 0
                or not np.isclose(np.linalg.norm(top_normal), 1., atol=1e-6)):
            raise ValueError('invalid geometry or transform')
        nominal[:2] = sorted(nominal[:2], reverse=True)
        if (fit.get('observation_sufficient') is not True or residual > .0035
                or np.any(np.abs(observed-nominal) > tolerance)):
            result.update(reason='独立尺寸或表面观测尚未通过，模型约束中心不可用',
                          failure_code='independent_measurement_not_accepted')
            return result
        xy = ((low+high)*.5) @ rotation.T+origin
        top_height = -float(xy @ top_normal[:2]+top_offset)/float(top_normal[2])
        if top_height <= 0 or abs(top_height-nominal[2]) > tolerance:
            result.update(reason='顶面中心处的独立高度与模型不一致，模型约束中心不可用',
                          failure_code='top_height_inconsistent')
            return result
        center_torso = np.array([xy[0], xy[1], nominal[2]*.5-offset]) @ axes.T
        top_torso = np.array([xy[0], xy[1], top_height-offset]) @ axes.T
        center_camera = inverse[:3, :3] @ center_torso+inverse[:3, 3]
        top_camera = inverse[:3, :3] @ top_torso+inverse[:3, 3]
        if not np.isfinite(center_camera).all() or center_camera[2] <= 0:
            result.update(reason='模型中心无法投影到相机正前方，当前坐标不可用',
                          failure_code='center_behind_camera')
            return result
    except (KeyError, TypeError, ValueError, OverflowError, IndexError):
        result.update(reason='缺少有效的同帧未舍入拟合坐标或相机变换，模型约束中心不可用',
                      failure_code='center_geometry_invalid')
        return result
    result.update(state='available', reason='依据实测顶面边缘、局部支撑面及已匹配的预设高度估计；尚未验证绝对中心精度',
                  center_camera_m=center_camera.tolist(), center_torso_m=center_torso.tolist(),
                  model_id=model['id'], failure_code=None,
                  observed_top_center_camera_m=top_camera.tolist(),
                  observed_dimensions_mm=(observed*1000).tolist(),
                  nominal_dimensions_mm=(nominal*1000).tolist(),
                  support_to_top_height_mm=top_height*1000,
                  top_support_disagreement_mm=abs(top_height-nominal[2])*1000)
    return result
