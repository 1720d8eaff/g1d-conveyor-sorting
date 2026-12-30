"""Pure selection of a same-frame cube center and a fixed TCP anchor.

This module does not acquire frames, estimate transforms, load configuration or
send motion. The caller retains the existing identity, timestamp, current-boot,
calibration and execution gates. An experimental offset is a *total* TCP-minus-
cube XY offset: existing bias must not be added to it again.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from numbers import Real

import numpy as np

NETWORK_MODE = 'network_candidate'
CUBE_MODE = 'cube_center_fixed_offset'
# A fresh, validated raise-to-15-cm result varies across boots by under 0.4 mm
# in the recorded column runs. Keep the profile bound to the same work height
# without requiring micrometre-exact repetition of that physical measurement.
LIFT_REFERENCE_REPEATABILITY_TOLERANCE_M = 5e-4


class LocalizationUnavailable(ValueError):
    """Invalid or unavailable localization evidence, with a stable reason code."""
    def __init__(self, reason, detail=None):
        self.reason = reason
        self.reason_code = reason
        super().__init__(detail or reason)


def _require(condition, reason, detail):
    if not condition:
        raise LocalizationUnavailable(reason, detail)


def _array(value, shape, name):
    try:
        result = np.asarray(value)
        if result.shape != shape or result.dtype.kind not in 'iuf':
            raise ValueError('shape or numeric type')
        result = result.astype(float, copy=True)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite values')
        return result
    except (TypeError, ValueError, OverflowError) as exc:
        raise LocalizationUnavailable('invalid_'+name,
            name+' must contain finite numeric values with shape '+str(shape)) from exc


def _scalar(value, name):
    _require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
             and math.isfinite(value), 'invalid_'+name, name+' must be finite numeric data')
    return float(value)


def _rotation(value, name):
    result = _array(value, (3, 3), name)
    _require(np.allclose(result.T@result, np.eye(3), atol=1e-6, rtol=0.)
             and abs(float(np.linalg.det(result))-1.) <= 1e-6,
             'invalid_'+name, name+' must be a proper SO(3) rotation')
    return result


def _transform(value, name):
    result = _array(value, (4, 4), name)
    _rotation(result[:3, :3], name+'_rotation')
    _require(np.allclose(result[3], [0., 0., 0., 1.], atol=1e-9, rtol=0.),
             'invalid_'+name, name+' must be a homogeneous rigid transform')
    return result


def _identity(value, name):
    _require(isinstance(value, dict), 'invalid_'+name, name+' must be an object')
    session, camera, seq = (value.get(k) for k in ('source_session', 'camera_serial', 'seq'))
    _require(all(isinstance(v, str) and v.strip() for v in (session, camera))
             and type(seq) is int and seq >= 0,
             'invalid_'+name+'_identity', name+' requires session, camera and nonnegative integer sequence')
    if 'sample_id' in value:
        _require(value['sample_id'] == f'{session}:{seq}', 'sample_id_mismatch',
                 name+' sample_id contradicts its frame identity')
    return session, camera, seq


def localization_mode(config):
    """Resolve the explicit mode; absent configuration retains the old route."""
    _require(isinstance(config, dict), 'invalid_localization_config', 'Configuration must be an object')
    mode = config.get('conveyor_localization_mode', NETWORK_MODE)
    _require(isinstance(mode, str) and mode in (NETWORK_MODE, CUBE_MODE),
             'unsupported_localization_mode', 'Unknown conveyor localization mode')
    return mode


def camera_center(observation, mode, *, identity=None):
    """Return a detached camera-frame center without granting execution rights.

    Legacy mode accepts the request's observed center or a lightweight packet's
    measurement.target_camera_m. It leaves legacy readiness/identity checks to
    existing callers. Cube mode accepts a ready request, a ready measurement
    packet, or an explicitly non-executable observed-only confirmation. It
    requires accepted, same-frame geometry with a supported full footprint and
    never substitutes the visible centroid when that evidence is unavailable.
    """
    localization_mode({'conveyor_localization_mode': mode})
    _require(isinstance(observation, dict), 'invalid_observation', 'Observation must be an object')
    if mode == NETWORK_MODE:
        value = observation.get('observed_object_center_camera_m')
        if value is None:
            measurement = observation.get('measurement')
            if isinstance(measurement, dict):
                value = measurement.get('target_camera_m')
            elif 'target_camera_m' in observation:
                value = observation.get('target_camera_m')
        return _array(value, (3,), 'network_center')

    confirmation_only = (observation.get('status') == 'observed_only'
        and observation.get('execution_allowed') is False
        and observation.get('source_mode') == 'continuous_target_confirmation_only')
    _require(observation.get('status') == 'ready' or confirmation_only,
             'source_not_ready', 'Cube center requires ready or explicitly non-executable confirmation data')
    source_identity = _identity(observation, 'observation')
    if identity is not None:
        _require(_identity(identity, 'identity') == source_identity,
                 'frame_identity_mismatch', 'Metadata and observation must identify the same frame')
    region = observation.get('region_observation')
    # Continuous streams keep target-local geometry alongside their measurement.
    if region is None and isinstance(observation.get('measurement'), dict):
        region = observation['measurement'].get('region_observation')
    _require(isinstance(region, dict) and region.get('accepted') is True,
             'region_not_accepted', 'Same-frame target-local support must be accepted')
    geometry = region.get('cube_geometry_shadow')
    _require(isinstance(geometry, dict), 'geometry_missing', 'Same-frame cube geometry is required')
    _require(_identity(geometry, 'geometry') == source_identity,
             'geometry_frame_identity_mismatch', 'Cube geometry must match the observation frame')
    if geometry.get('status') != 'available':
        detail = str(geometry.get('upright_square_rejection') or geometry.get('diagnostic_error')
                     or geometry.get('reason') or '方块中心尚未确定').removeprefix('ValueError: ')
        labels = {'top is tilted: v1 expects a cube resting flat': '顶面点云倾斜',
                  'top footprint is not square': '顶面轮廓不方正',
                  'top footprint outside cube size range': '顶面尺寸不符',
                  'top face is incomplete': '顶面不完整',
                  'cube_footprint_outside_observed_support': '方块底面超出观测到的带面'}
        raise LocalizationUnavailable('geometry_unavailable', labels.get(detail, detail))
    from .conveyor_cube_shadow import support_evidence_accepted
    _require(support_evidence_accepted(geometry),
             'geometry_support_unverified', 'Cube requires observed or bounded local support evidence')
    _require(geometry.get('frame_id') == 'color_optical_frame'
             and geometry.get('position_definition') == 'cube_geometric_center_shadow_not_active_target',
             'geometry_definition_mismatch', 'Expected camera-frame cube geometric center')
    center = _array(geometry.get('geometric_center_camera_m'), (3,), 'geometry_center')
    _require(center[2] > 0., 'geometry_behind_camera', 'Camera-frame cube depth must be positive')
    return center


def _profile_header(profile):
    _require(isinstance(profile, dict), 'invalid_localization_profile', 'Cube profile must be an object')
    required = dict(kind=CUBE_MODE, experimental=True, physical_calibration_verified=False,
        frame_id='AGV_link', tcp_link='left_grasp_tcp', center_definition='cube_geometric_center',
        offset_semantics='total_tcp_minus_cube_center_includes_existing_bias')
    _require(type(profile.get('schema_version')) is int and profile['schema_version'] == 1,
             'invalid_profile_schema', 'Cube profile requires integer schema_version=1')
    for key, value in required.items():
        actual = profile.get(key)
        valid = actual is value if isinstance(value, bool) else actual == value
        _require(valid, 'invalid_profile_'+key, 'Cube profile has incompatible '+key)
    return _array(profile.get('offset_agv_xy_m'), (2,), 'offset_agv_xy')


def _same(actual, expected, name, *, atol=1e-9):
    _require(np.allclose(actual, expected, atol=atol, rtol=0.),
             'profile_'+name+'_mismatch', 'Cube profile does not match current '+name)


def _json_object(value, name):
    _require(isinstance(value, dict), 'invalid_'+name, name+' must be an object')
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))
    except (TypeError, ValueError, OverflowError) as exc:
        raise LocalizationUnavailable('invalid_'+name, name+' must contain finite JSON data') from exc


def _check_profile_object_width(context, request, target):
    width = _scalar(request.get('object_width_m'), 'object_width')
    reference = _scalar(context.get('object_width_m'), 'profile_object_width')
    expected = reference
    color = request.get('object_color', request.get('color'))
    if 'object_widths_by_color_m' in context:
        widths = context['object_widths_by_color_m']
        _require(isinstance(widths, dict), 'invalid_profile_object_widths',
                 '方块定位配置缺少有效的颜色尺寸表')
        _same(_scalar(widths.get('yellow'), 'profile_yellow_width'), reference, 'reference_object_width')
        if color is not None:
            _require(isinstance(color, str) and color in widths, 'profile_object_color_mismatch',
                     f'方块定位配置没有登记目标颜色 {color!r}')
            expected = _scalar(widths[color], 'profile_color_object_width')
            if expected != reference:
                _require(request.get('object_width_source') == 'existing_measured_object_size_not_network_jaw_width',
                         'profile_object_width_source_mismatch', f'{color} 方块缺少工位实测尺寸来源')
    _require(min(width, expected, reference) > 0., 'invalid_object_width', 'Object width must be positive')
    _require(math.isclose(expected, width, abs_tol=1e-9, rel_tol=0.), 'profile_object_width_mismatch',
             f'{color or "原标定"} 方块请求边长 {width*1000:g} mm，定位配置要求 {expected*1000:g} mm')
    if isinstance(target, dict):
        if 'object_color' in target:
            _require(target['object_color'] == (color if color is not None else 'yellow'),
                     'target_object_color_mismatch', '目标颜色与产生该目标的识别请求不一致')
        if 'object_width_m' in target:
            _same(_scalar(target['object_width_m'], 'target_object_width'), width, 'target_object_width')


def validate_profile(profile, *, config, taught_profile, request, target=None):
    """Bind an experimental total XY offset to the current calibration context.

    Session and boot IDs are intentionally not profile bindings: the existing
    current-boot and per-frame checks remain responsible for them. All camera,
    geometry-size, taught-pose, bias, mount, column-height and tool contexts are
    explicit; no omitted context is filled from another run. ``target`` may be
    absent before model inference, but must be supplied by the execution caller
    once its derived tool transform is available.
    """
    offset = _profile_header(profile)
    _require(isinstance(config, dict) and isinstance(request, dict),
             'invalid_profile_context_input', 'Current configuration and request are required')
    context = profile.get('context')
    _require(isinstance(context, dict), 'profile_context_missing', 'Cube profile context is required')
    _require(isinstance(taught_profile, dict) and isinstance(context.get('taught_profile'), dict),
             'taught_profile_missing', 'Both current and recorded taught pose are required')
    recorded_taught = context['taught_profile']
    height = _scalar(taught_profile.get('height_m'), 'taught_height')
    saved_height = _scalar(recorded_taught.get('height_m'), 'profile_taught_height')
    _same(saved_height, height, 'taught_height')
    _same(_rotation(recorded_taught.get('rotation'), 'profile_taught_rotation'),
          _rotation(taught_profile.get('rotation'), 'taught_rotation'), 'taught_rotation', atol=1e-6)
    _require(config.get('conveyor_grasp_bias_frame') == context.get('bias_frame') == 'AGV_link',
             'profile_bias_frame_mismatch', 'Cube profile requires explicit AGV bias context')
    bias = [_scalar(config.get('conveyor_grasp_base_forward_offset_m'), 'forward_bias'),
            _scalar(config.get('conveyor_grasp_base_left_offset_m'), 'left_bias'),
            _scalar(config.get('conveyor_grasp_upward_offset_m', 0.), 'upward_bias')]
    _same(_array(context.get('bias_agv_m'), (3,), 'profile_bias'), bias, 'bias')
    camera = request.get('camera_serial')
    _require(isinstance(camera, str) and camera.strip() and context.get('camera_serial') == camera,
             'profile_camera_mismatch', 'Cube profile camera must match the source camera')
    _same(_transform(context.get('T_torso_camera'), 'profile_camera_mount'),
          _transform(request.get('T_torso_camera'), 'camera_mount'), 'camera_mount', atol=1e-6)
    _require(_json_object(context.get('recognition_roi'), 'profile_recognition_roi')
             == _json_object(request.get('recognition_roi'), 'recognition_roi'),
             'profile_recognition_roi_mismatch', 'Cube profile must match recognition ROI and revision')
    _check_profile_object_width(context, request, target)
    _same(_scalar(context.get('lift_reference_m'), 'profile_lift_reference'),
          _scalar(config.get('lift_reference_m'), 'lift_reference'), 'lift_reference',
          atol=LIFT_REFERENCE_REPEATABILITY_TOLERANCE_M)
    tool = _transform(context.get('T_grasp_tcp'), 'profile_tool_transform')
    if target is not None:
        _require(isinstance(target, dict), 'invalid_target', 'Target must be an object')
        mapping = target.get('mapping')
        _require(isinstance(mapping, dict), 'target_mapping_missing', 'Derived target tool mapping is required')
        _same(tool, _transform(mapping.get('T_grasp_tcp_derived'), 'target_tool_transform'),
              'tool_transform', atol=1e-6)
    result = deepcopy(profile)
    result['offset_agv_xy_m'] = offset.tolist()
    return result


def apply_cube_targets(candidates, center_agv_m, profile):
    """Replace candidate XY once, retaining already-applied taught R/Z and rank.

    This does not validate runtime calibration or authorize execution: callers
    must validate_profile against their actual request and target beforehand.
    The profile offset is total, so the already-biased input XY is discarded.
    """
    offset = _profile_header(profile)
    center = _array(center_agv_m, (3,), 'cube_center_agv')
    _require(isinstance(candidates, list), 'invalid_candidates', 'Candidates must be a list')
    result = deepcopy(candidates)
    for row in result:
        _require(isinstance(row, dict), 'invalid_candidate', 'Each candidate must be an object')
        position = _array(row.get('position_m'), (3,), 'candidate_position')
        _rotation(row.get('rotation'), 'candidate_rotation')
        position[:2] = center[:2]+offset
        row['position_m'] = position if isinstance(row['position_m'], np.ndarray) else position.tolist()
    return result
