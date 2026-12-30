"""File-only real RGB-D AnyGrasp input/target adapter; no device or model I/O.

CLI: ``prepare --snapshot DIR --output-dir NEW_DIR`` then run the returned
backend_command, then ``select --request JSON --network JSON --output JSON``.
The original licensed backend checks the license on every invocation. This
module never substitutes geometry when that backend fails. Every artifact
keeps execution_allowed=False; freshness, planning and execution belong to the
real owner. The legacy fixed torso offset/orientation is not a general TCP map.
Selection defaults to full network poses using a derived taught rigid reference;
the explicit legacy_fixed strategy preserves the former fixed-orientation route.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np

from .conveyor_recognition_roi import USE_SAVED_ROI
from .perception_io import load_observation, read_calibration, validate_transform


ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = ROOT.parent/'G1D_Grasp_Project'
MANUAL_TEACH_PATH = (LEGACY_ROOT/'tracks/predecessor_anygrasp/runtime/data/references'
                     '/left_grasp_manual_teach_calibration_20260909.json')
EXTERNAL_CONFIG = LEGACY_ROOT/'config/external_paths.json'
CONTEXT_RADIUS_M = .18
MAX_INPUT_POINTS = 12000
TARGET_REGION_MAX_DISTANCE_M = .035
MAX_PARALLEL_JAW_WIDTH_M = .1
# SDK float32(0.1) becomes 0.10000000149011612 when serialized as a float.
# Accept only numerical roundoff at that endpoint, then restore the limit.
PARALLEL_JAW_WIDTH_ROUNDOFF_M = 1e-8
MIN_TILT_DEG, MAX_TILT_DEG, DESIRED_TILT_DEG, TOP_N = 20., 55., 35., 30
SOURCE_MODE = 'real_rgbd_anygrasp_legacy_taught_mapping'
SE3_SOURCE_MODE = 'real_rgbd_anygrasp_taught_reference_se3'
POSE_MAPPING_STRATEGIES = ('taught_reference_se3', 'legacy_fixed')
# This conveyor's observed yellow cube includes H=18..21 on its warm top face.
# Keep the local profile shared by initial network input and live tracking;
# the legacy color library and all depth/support/uniqueness checks stay intact.
CONVEYOR_COLOR_HUE_RANGES = {'yellow': ((18, 37),)}
SORTING_OBJECT_COLORS = ('yellow', 'green')
NOMINAL_GREEN_CUBE_EDGE_M = .05


def _read_json(path):
    value = json.loads(Path(path).read_text(), parse_constant=lambda value:
                       (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    if not isinstance(value, dict):
        raise ValueError('JSON artifact must be an object')
    return value


def read_conveyor_cube_config():
    """Apply the sorting station's measured objects to the predecessor's profile."""
    config = _read_json(LEGACY_ROOT/'config/cube_grasp.json')
    measurements = _read_json(ROOT/'config/conveyor_cube_measurements.json')['measured_cube_edges_m']
    low, high = config['perception']['edge_range_m']
    for color, edge in measurements.items():
        if color not in SORTING_OBJECT_COLORS or type(edge) not in (int, float) or not low <= edge <= high:
            raise ValueError('工位实测方块边长或颜色无效')
    config['measured_cube_edges_m'].update(measurements)
    return config


def _write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_cube(*args, **kwargs):
    """Observe a color region for network steering, not a fitted cube/TCP.

    The standalone manual-cube fitter deliberately keeps its stricter template
    rules. Here a raised connected color cluster is associated with original
    green depth near it; unrelated global plane-search exhaustion stays in the
    diagnostics and cannot turn an otherwise established local pair invalid.
    """
    return _read_target_region(*args, **kwargs)


@lru_cache(maxsize=1)
def _local_plane_module():
    """Load the original input checks, limits and RANSAC without hardware I/O."""
    source = LEGACY_ROOT/'tracks/predecessor_anygrasp/runtime/onboard/vision/green_belt_observation.py'
    spec = importlib.util.spec_from_file_location('g1_move_local_green_support', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _local_plane_fitter():
    """Reuse the original pure RANSAC, independently of global belt shape."""
    return _local_plane_module()._plane


def _read_target_region(snapshot_path, *, color='yellow', placement_roi=USE_SAVED_ROI, live_fast=False):
    from PIL import Image
    path = Path(snapshot_path)
    observation = load_observation(path)
    metadata = observation['metadata']
    with Image.open(path/'color.png') as image:
        bgr = np.asarray(image.convert('RGB'))[:, :, ::-1].copy()
    with Image.open(path/'depth_raw.png') as image:
        depth_raw = np.asarray(image).copy()
    # Pillow may decode 16-bit grayscale PNG as mode I/int32. Validate its
    # unsigned range before recovering the native stream representation.
    if depth_raw.dtype.kind in 'ui' and depth_raw.size and depth_raw.min() >= 0 and depth_raw.max() <= 65535:
        depth_raw = depth_raw.astype(np.uint16)
    return observe_target_frame(dict(metadata=metadata, color_bgr=bgr, depth_raw=depth_raw),
                                color=color, placement_roi=placement_roi, live_fast=live_fast)


def observe_target_frame(frame, *, color='yellow', placement_roi=USE_SAVED_ROI, lift_extra_m=0., live_fast=False):
    """The same measured color/support association for a live in-memory frame.

    The default uses the persisted hardware recognition ROI; explicit None
    requests full-image analysis for offline callers. Pixels are never cropped.
    This is a target displacement measurement, never a replacement grasp pose.
    live_fast skips only the unrelated global belt-shape diagnostic. It keeps
    the original input validation, local RANSAC, every local depth/plane gate,
    and uniqueness across all color components. File preparation defaults to
    the full diagnostic, so existing saved-evidence behavior remains intact.
    Automatic discovery prioritizes a uniquely supported yellow target over
    green. Explicit colour selection keeps tracking bound to that colour.
    """
    import cv2
    from .conveyor_manual_cube import _roi
    from .conveyor_real_camera import _detector
    metadata = frame['metadata']
    bgr = np.asarray(frame['color_bgr']).copy()
    raw = np.asarray(frame['depth_raw'])
    if (bgr.dtype != np.uint8 or raw.dtype != np.uint16
            or bgr.ndim != 3 or bgr.shape != (*raw.shape, 3)):
        raise ValueError('RGB-D dimensions or native types invalid')
    depth = raw.astype(float)*metadata['depth_scale_m_per_unit']
    if type(lift_extra_m) not in (int, float) or not math.isfinite(lift_extra_m) or not 0 <= lift_extra_m <= .06:
        raise ValueError('Invalid explicit lift observation height')
    session, seq = metadata.get('source_session'), metadata.get('seq')
    if not isinstance(session, str) or not session or type(seq) is not int or seq < 0:
        raise ValueError('快照缺少有效的采集会话或帧序号')
    result = dict(status='waiting', reason='等待颜色目标与局部绿色支撑面的明确对应', object_color='unknown',
        source_session=session, seq=seq, sample_id=f'{session}:{seq}',
        camera_serial=metadata.get('camera_serial'),
        capture_timestamp_ms=metadata.get('depth_timestamp_ms'),
        capture_clock_domain=metadata.get('depth_timestamp_domain'), execution_allowed=False)
    if placement_roi is USE_SAVED_ROI:
        from .conveyor_recognition_roi import read_settings, source_matches
        settings = read_settings()
        result['recognition_roi'] = settings
        if not source_matches(settings, metadata, depth.shape):
            result.update(reason='识别区绑定的相机或分辨率已改变，请重新框选',
                          reason_code='recognition_roi_source_mismatch', failure_stage='recognition_roi')
            return result
        placement_roi = settings['roi']
    roi = _roi(placement_roi, depth.shape)
    if roi is not None:
        x0, y0, x1, y1 = roi
        selected = np.zeros(depth.shape, bool); selected[y0:y1, x0:x1] = True
        bgr[~selected] = 0
    if type(live_fast) is not bool:
        raise ValueError('live_fast must be an explicit boolean')
    if live_fast:
        original = _local_plane_module()
        try:
            # Global detection used to supply these checks even when its shape
            # result was not required. Retain them exactly, without fitting up
            # to four global planes in every unrelated green component.
            original._inputs(bgr, depth, metadata['color_intrinsics'])
        except (ValueError, TypeError, OverflowError) as exc:
            report = original._report('invalid', str(exc))
        else:
            report = original._report('not_evaluated', 'global_shape_diagnostic_skipped_for_live_target')
            report['global_shape_evaluated'] = False
    else:
        report = _detector()(bgr, depth, metadata['color_intrinsics'])
    result['belt_evidence'] = report  # Never label omitted shape work as detected.
    if report.get('status') == 'invalid':
        result.update(reason='RGB-D 输入无效：'+str(report.get('reason')),
                      reason_code='invalid_rgbd', failure_stage='input')
        return result
    config = read_conveyor_cube_config()
    cfg = config['perception']
    colors = SORTING_OBJECT_COLORS if color == 'auto' else (color,)
    if any(name not in SORTING_OBJECT_COLORS or name not in config['colors'] for name in colors):
        raise ValueError('未配置该目标颜色')
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    limits = report['limits']
    green = cv2.inRange(hsv, tuple(limits['hsv_lower']), tuple(limits['hsv_upper'])) > 0
    valid = (depth >= cfg['min_depth_m']) & (depth <= cfg['max_depth_m'])
    v, u = np.indices(depth.shape)
    intrinsics = metadata['color_intrinsics']
    fx, fy, cx, cy = [intrinsics[k] for k in ('fx', 'fy', 'ppx', 'ppy')]
    points = np.stack(((u-cx)*depth/fx, (v-cy)*depth/fy, depth), axis=-1)
    checked = {}

    def associate(name, support_color):
        observation = _observe_color_region(name, result.copy(), config, hsv, valid, support_color,
            points, u, v, (fx, fy, cx, cy), lift_extra_m)
        checked[name] = observation['reason_code']
        return observation

    def selected(observation):
        if color == 'auto':
            observation['color_selection'] = dict(policy='yellow_first', checked=checked)
            if observation['reason_code'] == 'no_color_component':
                observation['reason'] = '未发现有实测高度和带面支撑的黄色或绿色目标'
        return observation

    if color == 'green':
        return associate('green', green)
    yellow = associate('yellow', green)
    # A unique supported yellow wins immediately. Multiple supported yellows
    # retain their ambiguity. A nearby raised green object can contaminate
    # the old belt-purity check even with a completely visible yellow cube.
    if yellow['status'] == 'ready' or yellow['reason_code'] == 'multiple_supported_objects':
        return selected(yellow)
    failed_support = any(row['reason'] == 'local_green_depth_does_not_support_plane'
                         for row in yellow['association_diagnostics'])
    if color == 'yellow' and not failed_support:
        return yellow
    other = associate('green', green)
    if failed_support and other['status'] == 'ready':
        # Exclude only the uniquely associated neighbour's measured pixels.
        # Locked yellow confirmation uses the same samples and thresholds.
        retried = associate('yellow', green & ~other['_pixel_mask'])
        if retried['status'] == 'ready':
            retried['region_observation']['green_neighbor_excluded_from_support'] = True
            return selected(retried)
        if retried['reason_code'] == 'multiple_supported_objects':
            return selected(retried)
        checked['yellow'] = yellow['reason_code']
    if color == 'auto' and (other['status'] == 'ready' or other['reason_code'] == 'multiple_supported_objects'
                            or yellow['reason_code'] == 'no_color_component'):
        return selected(other)
    return selected(yellow)


def _observe_color_region(color, result, config, hsv, valid, green, points, u, v,
                          projection, lift_extra_m):
    """Associate one colour with the measured belt, sharing only immutable frame inputs."""
    import cv2
    cfg = config['perception']
    report = result['belt_evidence']
    limits = report['limits']
    fx, fy, cx, cy = projection
    color_mask = np.zeros(valid.shape, np.uint8)
    for low, high in CONVEYOR_COLOR_HUE_RANGES.get(color, config['colors'][color]):
        color_mask |= cv2.inRange(hsv, (low, cfg['saturation_min'], cfg['value_min']), (high, 255, 255))
    if color == 'green':
        # The cube and belt can have identical HSV values and form one enormous
        # color component. Fit the dominant observed green support plane first,
        # then form components only from green pixels with raised *measured*
        # depth. A flat green mark, depth hole, or the belt itself stays out.
        support = _local_plane_fitter()(points[green & valid]) if int((green & valid).sum()) >= limits['min_valid_depth_points'] else None
        if support is None:
            result.update(reason='绿色目标附近没有可用的绿色支撑深度',
                          reason_code='green_support_plane_unavailable', failure_stage='support_association')
            return result
        _, normal, offset, _, _ = support
        height = points@normal+offset
        raised = valid & (height > cfg['edge_range_m'][0]/2) & (height < cfg['edge_range_m'][1]+.015+lift_extra_m)
        color_mask &= raised.astype(np.uint8)*255
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask)
    components = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= cfg['min_component_pixels']]
    associations, diagnostics = [], []
    shadow_support_by_component = {}
    for component in components:
        component_mask = labels == component
        pixels = cv2.erode(component_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        x, y, width, height_px = [int(value) for value in stats[component, :4]]
        info = dict(color_component_id=component, accepted=False,
                    color_pixels=int(stats[component, cv2.CC_STAT_AREA]),
                    valid_color_depth_points=int((pixels & valid).sum()),
                    pixel_bounds=[x, y, x+width, y+height_px])
        diagnostics.append(info)
        if int((pixels & valid).sum()) < cfg['min_points']:
            info['reason'] = 'insufficient_color_depth'; continue
        center = points[pixels & valid].mean(axis=0)
        # Find an observed local plane around the target, not a long-belt model.
        # Global components may be fragmented by lighting or partly clipped.
        spatial = np.linalg.norm(points-center, axis=2) <= .15
        # For a green cube this component was already separated from the
        # dominant belt by independent measured height. Its own top and sides
        # cannot be belt samples in the subsequent local support/purity fit.
        # Keep every other green sample, including off-plane depth outliers.
        support_color = green & ~component_mask if color == 'green' else green
        seed = support_color & valid & spatial
        pixel_near = ((np.abs(u-(fx*center[0]/center[2]+cx)) <= fx*.15/center[2])
                      & (np.abs(v-(fy*center[1]/center[2]+cy)) <= fy*.15/center[2]))
        color_count = int((support_color & pixel_near).sum())
        depth_fraction = float((support_color & pixel_near & valid).sum()/color_count) if color_count else 0.
        info['local_valid_depth_fraction'] = depth_fraction
        if int(seed.sum()) < limits['min_valid_depth_points'] or depth_fraction < limits['min_valid_depth_fraction']:
            info['reason'] = 'insufficient_local_green_depth'; continue
        fitted = _local_plane_fitter()(points[seed])
        if fitted is None:
            info['reason'] = 'local_plane_not_supported'; continue
        _, normal, offset, _, _ = fitted
        # Any orthonormal plane axes suffice for a support hull; there is no
        # conveyor long-axis or full-footprint claim in this private path.
        axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
        first = np.cross(normal, axis); first /= np.linalg.norm(first)
        axes = np.column_stack((first, np.cross(normal, first)))
        height = points@normal+offset
        foreground = pixels & valid & (height > cfg['edge_range_m'][0]/2) & (height < cfg['edge_range_m'][1]+.015+lift_extra_m)
        info['region_points'] = int(foreground.sum())
        if int(foreground.sum()) < cfg['min_points']:
            info['reason'] = 'insufficient_raised_color_depth'; continue
        center = points[foreground].mean(axis=0)
        xy = (points-center)@axes
        spans = np.quantile(xy[foreground], .98, axis=0)-np.quantile(xy[foreground], .02, axis=0)
        if float(max(spans)) > cfg['edge_range_m'][1]+.03:
            info['reason'] = 'color_cluster_too_extended_for_this_object_trial'; continue
        # Purity includes all remaining local support pixels, so outliers
        # count against the fit. RANSAC inliers alone cannot establish purity.
        nearby = support_color & valid & spatial & (np.linalg.norm(xy, axis=2) <= .10)
        residual = np.abs(height[nearby])
        on_plane = residual <= limits['plane_distance_m']
        n = int(on_plane.sum())
        fraction = float(on_plane.mean()) if len(on_plane) else 0.
        rms = float(np.sqrt(np.mean(residual[on_plane]**2))) if n else None
        info.update(local_green_points=len(residual), local_plane_points=n,
                    local_plane_inlier_fraction=fraction, local_plane_rms_m=rms)
        if (n < limits['min_valid_depth_points'] or fraction < limits['min_plane_inlier_fraction']
                or rms is None or rms > limits['max_plane_rms_m']):
            info['reason'] = 'local_green_depth_does_not_support_plane'; continue
        local_hull = cv2.convexHull(xy[nearby][on_plane].astype(np.float32))
        if cv2.pointPolygonTest(local_hull, (0., 0.), False) < 0:
            info['reason'] = 'no_local_green_support_under_color_cluster'; continue
        info.update(accepted=True, reason='same_frame_color_cluster_with_local_green_support')
        shadow_support_by_component[component] = points[nearby][on_plane]
        x, y, width, height_px = [int(value) for value in stats[component, :4]]
        associations.append(dict(target_camera_m=center.tolist(),
            target_definition='visible_color_cluster_centroid_not_true_cube_center_or_tcp',
            width_m=float(config['measured_cube_edges_m'].get(color, NOMINAL_GREEN_CUBE_EDGE_M)),
            width_source=('existing_measured_object_size_not_network_jaw_width' if color in config['measured_cube_edges_m']
                          else 'nominal_green_cube_size_unverified_not_network_jaw_width'),
            pixel_bounds=[x, y, x+width, y+height_px], belt_normal_camera=normal.tolist(),
            support_plane_offset_m=float(offset), observed_top_center_camera_m=None, _pixel_mask=foreground,
            region_observation=dict(scope='same_frame_color_cluster_associated_green_support',
                support_basis='independent_target_local_green_depth_fit',
                global_belt_status=report['status'], global_belt_reason=report['reason'],
                global_belt_shape_required=False, local_seed_radius_m=.15, local_radius_m=.10,
                **info)))
    result['association_diagnostics'] = diagnostics
    from .conveyor_color_fragments import group_supported_fragments
    original_count = len(associations)
    associations, fragment_evidence = group_supported_fragments(
        associations, points, valid, cfg, limits, lift_extra_m=lift_extra_m)
    result.update(color_component_count=len(components), supported_color_fragment_count=original_count,
                  supported_object_count=len(associations), fragment_grouping=fragment_evidence)
    if len(associations) != 1:
        if len(associations) > 1:
            result.update(reason='检测到多个有深度及支撑的颜色目标，尚未确定抓取哪一个',
                          reason_code='multiple_supported_objects', failure_stage='target_selection')
            # Diagnostic summaries only. No candidate is selected here and
            # the existing ambiguity classification is unchanged.
            result['supported_candidates'] = [
                {key: item[key] for key in ('target_camera_m', 'target_definition',
                    'width_m', 'pixel_bounds', 'belt_normal_camera',
                    'support_plane_offset_m', 'region_observation') if key in item}
                for item in associations]
        elif not components:
            result.update(reason='画面中未分割出指定颜色目标', reason_code='no_color_component',
                          failure_stage='color_segmentation')
        else:
            codes = list(dict.fromkeys(info['reason'] for info in diagnostics))
            descriptions = {'insufficient_color_depth': '颜色已找到，但目标有效深度不足',
                'insufficient_local_green_depth': '颜色已找到，但附近绿色支撑面的有效深度不足',
                'local_plane_not_supported': '颜色已找到，但附近深度无法建立支撑平面',
                'insufficient_raised_color_depth': '颜色已找到，但未观测到足够高于支撑面的目标深度',
                'color_cluster_too_extended_for_this_object_trial': '颜色区域范围超过本次物体实验尺寸',
                'local_green_depth_does_not_support_plane': '颜色已找到，但局部绿色深度不符合平面',
                'no_local_green_support_under_color_cluster': '颜色已找到，但目标下方没有观测到绿色支撑'}
            result.update(reason='；'.join(descriptions.get(code, code) for code in codes),
                          reason_code=codes[0] if len(codes) == 1 else 'multiple_association_failures',
                          failure_stage='depth' if codes == ['insufficient_color_depth'] else 'support_association')
        return result
    result.update(associations[0], status='ready', object_color=color,
                  reason='同帧颜色目标与局部绿色支撑关联通过',
                  reason_code='target_observed', failure_stage=None)
    # Optional geometry uses the uniquely associated target only. It neither
    # selects among objects nor replaces the visible-centroid tracking anchor.
    try:
        from .conveyor_cube_shadow import cube_geometry_shadow
        shadow_center = np.asarray(result['target_camera_m'])
        shadow_normal = np.asarray(result['belt_normal_camera'])
        shadow_offset = float(result['support_plane_offset_m'])
        # A merged color object retains its accepted anchor component/plane.
        # Reuse that plane's already measured inliers; do not refit the belt
        # or repeat full-image green projection in this diagnostic branch.
        support_points = shadow_support_by_component[result['region_observation']['color_component_id']]
        # RGB edges can mix a cube pixel with adjacent belt/background depth.
        # Keep the original points for every successful fit. The normal path
        # already removes one RGB edge pixel; a 5x5 RGB erosion supplies one
        # further pixel for the tilt-only retry without expanding depth holes.
        rgb_interior = cv2.erode((color_mask > 0).astype(np.uint8),
                                 np.ones((5, 5), np.uint8)) > 0
        interior_mask = rgb_interior & result['_pixel_mask']
        shadow = cube_geometry_shadow(target_points=points[result['_pixel_mask']],
            target_interior_points=points[interior_mask],
            support_points=support_points, normal=shadow_normal, plane_offset=shadow_offset,
            visible_centroid=shadow_center, color=color, config=config)
    except Exception as exc:
        shadow = dict(status='unavailable', diagnostic_only=True, execution_allowed=False,
                      active_target_unchanged=True, physical_geometry_verified=False,
                      reason='cube_shadow_fit_unavailable', diagnostic_error=f'{type(exc).__name__}: {exc}')
    shadow.update(source_session=result['source_session'], seq=result['seq'], camera_serial=result['camera_serial'])
    result['region_observation'] = {**result['region_observation'], 'cube_geometry_shadow': shadow}
    return result


def _manual_mapping():
    value = _read_json(MANUAL_TEACH_PATH)
    if (value.get('artifact_type') != 'g1_left_grasp_manual_teach_calibration'
            or value.get('frame_id') != 'torso_link' or value.get('tcp_link') != 'left_grasp_tcp'):
        raise ValueError('旧示教映射坐标或类型不符')
    offset = np.asarray(value['world_tcp_position_offset_m'], dtype=float)
    quaternion = np.asarray(value['endpoint_tcp_quaternion_xyzw'], dtype=float)
    source = np.asarray(value['source_anygrasp_position_m'], dtype=float)
    endpoint = np.asarray(value['endpoint_tcp_position_m_diagnostic'], dtype=float)
    if (offset.shape != (3,) or quaternion.shape != (4,) or source.shape != (3,) or endpoint.shape != (3,)
            or not np.isfinite(np.r_[offset, quaternion, source, endpoint]).all()
            or not np.allclose(endpoint-source, offset, atol=1e-9, rtol=0)
            or not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-6)):
        raise ValueError('旧示教映射数值不一致')
    return {'source_file': str(MANUAL_TEACH_PATH), 'source_run': value.get('source_run'),
            'frame_id': 'torso_link', 'tcp_link': 'left_grasp_tcp',
            'world_tcp_position_offset_m': offset.tolist(),
            'endpoint_tcp_quaternion_xyzw': quaternion.tolist(),
            'type': 'legacy_anygrasp_translation_plus_taught_torso_offset_and_fixed_orientation',
            'general_T_grasp_tcp': False, 'physical_mapping_revalidated': False}


def _runtime_command(source, output):
    config = _read_json(EXTERNAL_CONFIG)['laptop']
    python = Path(config['anygrasp_python']).expanduser()
    if not python.is_absolute():
        python = EXTERNAL_CONFIG.parent.parent/python
    if not python.is_file():
        raise ValueError('配置的 AnyGrasp Python 不存在')
    return [str(python), '-s', str(ROOT/'tools/run_anygrasp_backend.py'),
            '--input', str(source), '--output', str(output),
            '--external-config', str(EXTERNAL_CONFIG), '--num-grasps', '64', '--seed', '0']


def _identity(target):
    return {key: target.get(key) for key in ('source_session', 'seq', 'sample_id', 'camera_serial',
                                           'capture_timestamp_ms', 'capture_clock_domain')}


def _center_width(value):
    center = np.asarray(value['observed_object_center_camera_m'], dtype=float)
    raw_width = value['object_width_m']
    width = float(raw_width)
    if (center.shape != (3,) or not np.isfinite(center).all() or center[2] <= 0
            or isinstance(raw_width, bool) or not math.isfinite(width) or not .04 <= width <= .06):
        raise ValueError('目标区域位置或尺寸无效')
    return center, width


def prepare_real_anygrasp(snapshot_path, output_dir, *, camera_to_torso=None,
                          color='yellow', placement_roi=USE_SAVED_ROI, live_fast=False):
    """Save a same-frame, region-steered network request, without running it.

    A 0.18 m sphere retains measured scene context around the observed cluster.
    Its visible centroid is used only for association and later stationary
    observation comparison. It is never used as the TCP/grasp translation.
    Both ready and waiting responses are saved as request.json (status_path).
    A fresh output directory is required for each capture/attempt.
    Online callers may explicitly omit the unrelated global belt-shape
    diagnostic; the CLI retains it by default. Target geometry and network
    points still use the same local checks and recorded RGB-D frame.
    """
    folder = Path(output_dir).expanduser().resolve()
    request_path, input_path, network_path = folder/'request.json', folder/'input.npz', folder/'network.json'
    for path in (request_path, input_path, network_path):
        if path.exists():
            raise FileExistsError(f'拒绝覆盖已有 AnyGrasp 证据: {path}')
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(schema_version=1, status='waiting', reason='等待同帧目标', request_id=uuid4().hex,
                  request_path=str(request_path), status_path=str(request_path),
                  snapshot_path=str(Path(snapshot_path).expanduser().resolve()),
                  source_mode=SOURCE_MODE, input_npz_path=None, network_result_path=str(network_path),
                  backend_command=None, execution_allowed=False, geometric_fallback_used=False,
                  freshness_verified=False, total_age_known=False,
                  observed_object_center_camera_m=None, object_width_m=None,
                  source_session=None, seq=None, sample_id=None, color=color,
                  object_color='unknown')
    try:
        target = _read_cube(snapshot_path, color=color, placement_roi=placement_roi,
                            live_fast=live_fast)
        result.update(_identity(target))
        result['object_color'] = target.get('object_color', 'unknown')
        result['recognition_roi'] = deepcopy(target.get('recognition_roi'))
        if 'color_selection' in target:
            result['color_selection'] = target['color_selection']
        if target.get('status') != 'ready':
            result['reason'] = target.get('reason', '等待唯一可见方块')
            result['segmentation_status'] = deepcopy(target)
            _write_new(request_path, result)
            return result
        if target.get('object_color') not in SORTING_OBJECT_COLORS:
            raise ValueError('目标颜色尚未识别')
        result['color'] = target['object_color']
        if camera_to_torso is None:
            calibration = read_calibration(ROOT/'config/grasp_calibration.json')
            matrix = validate_transform(calibration['T_torso_camera'])
            calibration_source = calibration['calibration_source']
            serial = calibration.get('camera_serial')
            if serial and target.get('camera_serial') != serial:
                raise ValueError('RGBD 相机序列号与现用外参来源不符')
        else:
            matrix = validate_transform(camera_to_torso)
            calibration_source = 'explicit_caller_camera_to_torso'
        observation = load_observation(snapshot_path)
        metadata = observation['metadata']
        if any(metadata.get(key) != target.get(key) for key in ('source_session', 'seq')):
            raise ValueError('目标分割与点云不是同一采集帧')
        center = np.asarray(target['target_camera_m'], dtype=float)
        normal = np.asarray(target['belt_normal_camera'], dtype=float)
        width = float(target['width_m'])
        if (center.shape != (3,) or normal.shape != (3,) or not np.isfinite(np.r_[center, normal, width]).all()
                or not .04 <= width <= .06 or not np.isclose(np.linalg.norm(normal), 1., atol=1e-6)):
            raise ValueError('分割目标几何无效')
        points, colors = observation['points_camera'], observation['colors']
        intrinsics = metadata['color_intrinsics']
        pixels = np.rint(points[:, :2]/points[:, 2, None]*[intrinsics['fx'], intrinsics['fy']]
                         +[intrinsics['ppx'], intrinsics['ppy']]).astype(int)
        x0, y0, x1, y1 = target['pixel_bounds']
        distance = np.linalg.norm(points-center, axis=1)
        region = ((pixels[:, 0] >= x0) & (pixels[:, 0] < x1)
                  & (pixels[:, 1] >= y0) & (pixels[:, 1] < y1))
        region &= target['_pixel_mask'][pixels[:, 1], pixels[:, 0]]
        context = distance <= CONTEXT_RADIUS_M
        points, colors, region = points[context], colors[context], region[context]
        if int(region.sum()) < 70:
            raise ValueError('同帧方块区域深度点不足')
        if len(points) > MAX_INPUT_POINTS:
            object_ids, other_ids = np.flatnonzero(region), np.flatnonzero(~region)
            object_count = min(len(object_ids), 4000)
            other_count = min(len(other_ids), MAX_INPUT_POINTS-object_count)
            chosen = np.sort(np.r_[object_ids[np.linspace(0, len(object_ids)-1, object_count, dtype=int)],
                                   other_ids[np.linspace(0, len(other_ids)-1, other_count, dtype=int)]
                                   if other_count else np.empty(0, int)])
            points, colors, region = points[chosen], colors[chosen], region[chosen]
        input_metadata = dict(schema_version=1, request_id=result['request_id'],
            frame='color_optical_frame', units='metres', provenance='recorded_real_single_stream_rgbd',
            source_mode=SOURCE_MODE, **_identity(target), snapshot_path=result['snapshot_path'],
            target_role='region_segmentation_only_not_tcp', color=target['object_color'],
            object_color=target['object_color'],
            pixel_bounds=target['pixel_bounds'], context_radius_m=CONTEXT_RADIUS_M,
            recognition_roi=deepcopy(target.get('recognition_roi')),
            execution_allowed=False)
        mapping = _manual_mapping()
        command = _runtime_command(input_path, network_path)
        with input_path.open('xb') as stream:
            np.savez_compressed(stream, points=np.ascontiguousarray(points, dtype=np.float32),
                colors=np.ascontiguousarray(colors, dtype=np.float32), region=np.asarray(region, dtype=bool),
                metadata=json.dumps(input_metadata, allow_nan=False))
        result.update(status='ready', reason='已保存同帧目标区域与邻域点云，等待有授权的 AnyGrasp 推理',
            input_npz_path=str(input_path), input_content_sha256=_digest(input_path),
            input_metadata=input_metadata, backend_command=command,
            backend_environment_remove=['PYTHONPATH', 'PYTHONHOME'],
            backend_environment_overrides={'PYTHONNOUSERSITE': '1', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'},
            observed_object_center_camera_m=center.tolist(), object_width_m=width,
            observed_object_position_definition=target['target_definition'],
            object_width_source=target['width_source'],
            region_observation=target['region_observation'],
            global_belt_evidence=target['belt_evidence'],
            observed_top_center_camera_m=target['observed_top_center_camera_m'],
            observed_object_pixel_bounds=target['pixel_bounds'], belt_normal_camera=normal.tolist(),
            support_plane_offset_m=float(target['support_plane_offset_m']),
            T_torso_camera=matrix.tolist(), camera_transform_source=calibration_source,
            mapping=mapping, context_radius_m=CONTEXT_RADIUS_M,
            input_points=len(points), target_region_points=int(region.sum()),
            target_region_max_distance_m=TARGET_REGION_MAX_DISTANCE_M,
            limitations=['仅为人工静置方块实验的同帧网络输入；不是一般动态抓取或执行批准',
                         '可见颜色簇质心仅用于目标区域及新帧静止比较，不是真实方块中心；TCP 位置必须来自网络输出',
                         '邻域点云不包含全部场景，后续机械臂和整手碰撞检查仍由真实执行链负责'])
        if target['object_color'] == 'green' and target['width_source'].startswith('nominal_'):
            result['limitations'].append('绿色方块边长仅采用名义 0.05 m；本机尚无绿色方块实测尺寸，不能据此声称物理抓取已验证。')
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        result.update(status='waiting', reason='等待可用的同帧网络输入', diagnostic_error=f'{type(exc).__name__}: {exc}')
    _write_new(request_path, result)
    return result


def select_real_anygrasp_target(request_path, network_result_path, *, output_path=None,
                               pose_mapping='taught_reference_se3', tilt_range_deg=None):
    """Validate the unchanged visual input and apply the selected TCP mapping.

    The predecessor first-frame ranking is reproduced without importing its
    server (that import loads a model and opens a socket). There is no previous
    pose state, smoothing, cached target, fallback or execution authorization.
    """
    result = dict(schema_version=1, status='blocked', reason='没有可用的本帧网络抓取目标',
        source_mode=SE3_SOURCE_MODE if pose_mapping == 'taught_reference_se3' else SOURCE_MODE,
        pose_mapping_strategy=pose_mapping, request_path=str(Path(request_path).resolve()),
        network_result_path=str(Path(network_result_path).resolve()), tcp_target_torso=None,
        execution_allowed=False, physical_grasp_verified=False, geometric_fallback_used=False,
        freshness_verified=False, total_age_known=False)
    try:
        if pose_mapping not in POSE_MAPPING_STRATEGIES:
            raise ValueError('Unknown real grasp pose mapping strategy')
        tilt_min, tilt_max = (MIN_TILT_DEG, MAX_TILT_DEG) if tilt_range_deg is None else tilt_range_deg
        if (type(tilt_min) not in (int, float) or type(tilt_max) not in (int, float)
                or not math.isfinite(tilt_min) or not math.isfinite(tilt_max)
                or not 0. <= tilt_min < tilt_max <= 90.):
            raise ValueError('invalid_downward_tilt_range')
        preferred_tilt = DESIRED_TILT_DEG if tilt_range_deg is None else (tilt_min+tilt_max)/2.
        request, network = _read_json(request_path), _read_json(network_result_path)
        result.update(_identity(request), request_id=request.get('request_id'),
                      snapshot_path=request.get('snapshot_path'),
                      object_color=request.get('object_color', 'unknown'))
        if request.get('status') != 'ready' or request.get('source_mode') != SOURCE_MODE:
            raise ValueError('原请求尚未具备网络输入')
        source_metadata = request.get('input_metadata')
        if (not isinstance(source_metadata, dict) or _identity(request) != _identity(source_metadata)
                or request.get('object_color') != source_metadata.get('object_color')
                or request.get('color') != source_metadata.get('color')
                or not isinstance(request.get('source_session'), str) or not request['source_session']
                or type(request.get('seq')) is not int or request['seq'] < 0
                or request.get('sample_id') != f"{request['source_session']}:{request['seq']}"
                or request.get('request_id') != source_metadata.get('request_id')):
            raise ValueError('请求与输入点云的采集身份不一致')
        if (network.get('backend') != 'anygrasp' or network.get('frame') != 'color_optical_frame'
                or network.get('grasp_frame') != 'graspnet_parallel_jaw'
                or network.get('execution_allowed') is not False):
            raise ValueError('网络类型、坐标系或证据边界不符')
        runtime = network.get('runtime', {})
        if not isinstance(runtime, dict) or not all(runtime.get(key) is True for key in ('license_checked', 'license_passed',
                    'model_checkpoint_loaded', 'model_inference_verified', 'sdk_collision_detection')):
            raise ValueError('本次 AnyGrasp 授权、模型推理或点云碰撞过滤未通过')
        source = Path(request['input_npz_path']).resolve()
        if (Path(network['input_file']).resolve() != source
                or network.get('input_metadata') != request['input_metadata']
                or _digest(source) != request['input_content_sha256']):
            raise ValueError('网络结果与本次输入文件或采集帧不一致')
        with np.load(source, allow_pickle=False) as cloud:
            if json.loads(cloud['metadata'].item()) != request['input_metadata']:
                raise ValueError('输入点云的元数据不一致')
            points, region = cloud['points'], cloud['region']
            if region.dtype != np.bool_ or region.shape != (len(points),) or not region.any():
                raise ValueError('输入缺少目标区域')
            target_points = np.asarray(points[region], dtype=float)
        if target_points.ndim != 2 or target_points.shape[1] != 3 or not np.isfinite(target_points).all():
            raise ValueError('目标点云存在无效值')
        mapping = _manual_mapping()
        if mapping != request['mapping']:
            raise ValueError('准备后旧示教映射发生变化')
        pose_adapter = None
        if pose_mapping == 'taught_reference_se3':
            from .conveyor_taught_pose_mapping import TaughtReferencePoseMapping
            pose_adapter = TaughtReferencePoseMapping(_read_json(MANUAL_TEACH_PATH),
                LEGACY_ROOT/'tracks/predecessor_anygrasp/runtime/laptop/ros_packages/g1_d_description/g1_d_ros.urdf')
        transform = validate_transform(request['T_torso_camera'])
        center, width = _center_width(request)
        candidates = network.get('candidates')
        if not isinstance(candidates, list):
            raise ValueError('网络候选不是列表')
        usable, rejections = [], []
        scored = []
        for candidate in candidates:
            try:
                score = candidate['score']
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                    raise ValueError('invalid_score')
                scored.append((float(score), candidate))
            except (ValueError, KeyError, TypeError):
                rejections.append({'reason': 'invalid_candidate_score'})
        ranked = sorted(scored, key=lambda entry: entry[0], reverse=True)
        for score, candidate in (ranked[:TOP_N] if tilt_range_deg is None else ranked):
            try:
                pose = validate_transform(candidate['T_camera_grasp'])
                translation = pose[:3, 3]
                if translation[2] <= 0:
                    raise ValueError('candidate_behind_camera')
                region_distance = float(np.linalg.norm(target_points-translation, axis=1).min())
                if (region_distance > TARGET_REGION_MAX_DISTANCE_M
                        or np.linalg.norm(translation-center) > width*.9+.010):
                    raise ValueError('candidate_outside_same_frame_object_region')
                approach_torso = transform[:3, :3]@pose[:3, 0]
                tilt = math.degrees(math.acos(float(np.clip(-approach_torso[2], -1., 1.))))
                if tilt < tilt_min-1e-8 or tilt > tilt_max+1e-8:
                    raise ValueError('candidate_outside_requested_downward_tilt')
                raw_jaw_width = float(candidate['width_m'])
                if (not math.isfinite(raw_jaw_width)
                        or not 0 < raw_jaw_width <= MAX_PARALLEL_JAW_WIDTH_M+PARALLEL_JAW_WIDTH_ROUNDOFF_M):
                    raise ValueError('invalid_parallel_jaw_width')
                jaw_width = min(raw_jaw_width, MAX_PARALLEL_JAW_WIDTH_M)
                quality = math.exp(-.5*((tilt-preferred_tilt)/10.)**2)
                rank = 2.*score+1.15*quality
                torso_pose = transform@pose
                if pose_adapter is not None:
                    adaptation = pose_adapter.apply(torso_pose)
                else:
                    adaptation = dict(tcp_target_torso=dict(frame_id='torso_link', tcp_link='left_grasp_tcp',
                        position_m=(torso_pose[:3, 3]+np.asarray(mapping['world_tcp_position_offset_m'])).tolist(),
                        quaternion_xyzw=mapping['endpoint_tcp_quaternion_xyzw']),
                        pose_mapping_strategy='legacy_fixed')
                usable.append(dict(id=candidate.get('id'), score=score, tilt_deg=tilt,
                    rank=rank, T_camera_grasp=pose.tolist(), width_m=jaw_width, raw_width_m=raw_jaw_width,
                    distance_to_observed_target_region_m=region_distance, pose_adaptation=adaptation))
                if tilt_range_deg is not None and len(usable) >= TOP_N:
                    break
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                rejections.append({'id': candidate.get('id'), 'reason': str(exc)})
        result['candidate_rejections'] = rejections
        if not usable:
            counts = dict(Counter(row['reason'] for row in rejections))
            result.update(failure_stage='candidate_selection', rejection_counts=counts)
            labels = {
                'candidate_outside_requested_downward_tilt': f'倾角超出 {tilt_min:g}–{tilt_max:g}°',
                'invalid_parallel_jaw_width': '宽度无效或超过 10 cm',
                'candidate_outside_same_frame_object_region': '不属于本帧目标区域',
                'candidate_behind_camera': '候选位于相机后方',
                'invalid_score': '候选评分无效',
                'invalid_candidate_score': '候选评分无效',
            }
            details = [f'{labels[key]}（{count} 个）' for key, count in counts.items() if key in labels]
            other = sum(count for key, count in counts.items() if key not in labels)
            if other:
                details.append(f'抓姿数据或映射校验未通过（{other} 个）')
            summary = '；'.join(details) if details else '网络未提供候选'
            raise ValueError(f'抓姿候选筛选未通过：{summary}；尚未进入运动规划')
        order = lambda candidate: (candidate['pose_adaptation'].get('approach_deviation_deg', 0.) <= 35.,
            candidate['rank'], -candidate['pose_adaptation'].get('full_orientation_deviation_deg', 0.))
        selected = max(usable, key=order)
        torso_pose = transform@np.asarray(selected['T_camera_grasp'])
        planning_candidates = []
        for candidate in sorted(usable, key=order, reverse=True):
            adapted = candidate['pose_adaptation']
            mapped = adapted['tcp_target_torso']
            def same_pose(row):
                previous = row['tcp_target_torso']
                position_distance = np.linalg.norm(np.asarray(mapped['position_m'])-np.asarray(previous['position_m']))
                dot = abs(float(np.dot(mapped['quaternion_xyzw'], previous['quaternion_xyzw'])))
                angle = 2.*math.acos(float(np.clip(dot, 0., 1.)))
                return position_distance < .002 and angle < math.radians(2.)
            if any(same_pose(row) for row in planning_candidates):
                continue
            planning_candidates.append(dict(id=candidate['id'], rank=candidate['rank'],
                tilt_deg=candidate['tilt_deg'],
                tcp_target_torso=mapped, pose_adaptation=adapted))
            if len(planning_candidates) == 8:
                break
        if pose_adapter is not None:
            mapping = {**mapping, **pose_adapter.metadata()}
        result.update(status='ready', reason='本帧网络候选已映射到真实 TCP，等待真实路径检查',
            planning_candidates=planning_candidates,
            selected_candidate=selected, network_grasp_position_torso_m=torso_pose[:3, 3].tolist(),
            tcp_target_torso=selected['pose_adaptation']['tcp_target_torso'],
            object_width_m=width, candidate_parallel_jaw_width_m=selected['width_m'], mapping=mapping,
            observed_object_center_camera_m=center.tolist(),
            observed_object_position_definition=request.get('observed_object_position_definition'),
            region_observation=request.get('region_observation'),
            selection_policy={'source': str(LEGACY_ROOT/'tracks/predecessor_anygrasp/runtime/laptop/anygrasp/server_slanted_stable.py'),
                'tilt_range_deg': [tilt_min, tilt_max], 'preferred_tilt_deg': preferred_tilt,
                'top_n_by_network_score': TOP_N, 'temporal_smoothing': False, 'continuity_term': 0.},
            limitations=[('以单次历史示教推导刚体抓姿映射；已核对原URDF参考，未做多姿态实体标定'
                          if pose_adapter is not None else '这是原 AnyGrasp 位置加示教 torso 偏移/固定姿态，不是通用 T_grasp_tcp'),
                         '许可与网络输出不授权执行；新帧目标静止比较、真实姿态和路径检查由调用方负责',
                         '未声明手接触、抓稳、抬升或实体抓取成功'])
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        result.update(status='blocked', reason=str(exc), diagnostic_error=f'{type(exc).__name__}: {exc}',
                      tcp_target_torso=None)
    if output_path is not None:
        result['output_path'] = str(Path(output_path).resolve())
        _write_new(output_path, result)
    return result


def compare_stationary_observation(old_request, new_request, max_displacement_m=.01):
    """Compare distinct frames only for this static-cube, fixed-camera trial."""
    result = dict(passed=False, execution_allowed=False, scope='manual_stationary_cube_fixed_camera_only',
                  displacement_m=None, reason='需要同相机、同会话的更新目标帧')
    try:
        old = _read_json(old_request) if isinstance(old_request, (str, Path)) else old_request
        new = _read_json(new_request) if isinstance(new_request, (str, Path)) else new_request
        if not isinstance(old, dict) or not isinstance(new, dict):
            raise ValueError('静置复核需要两份请求记录')
        if (isinstance(max_displacement_m, bool) or not isinstance(max_displacement_m, (int, float))
                or not math.isfinite(max_displacement_m) or not 0 < max_displacement_m <= .01):
            raise ValueError('本次静置复核阈值必须在 0–10 mm 内')
        if any(v.get('status') != 'ready' or v.get('source_mode') != SOURCE_MODE for v in (old, new)):
            return result
        if (not old.get('source_session') or old['source_session'] != new.get('source_session')
                or not old.get('camera_serial') or old['camera_serial'] != new.get('camera_serial')
                or type(old.get('seq')) is not int or type(new.get('seq')) is not int or new['seq'] <= old['seq']
                or old.get('color') != new.get('color')
                or old.get('observed_object_position_definition') != new.get('observed_object_position_definition')
                or not np.allclose(validate_transform(old['T_torso_camera']), validate_transform(new['T_torso_camera']), atol=1e-10, rtol=0)):
            return result
        (a, old_width), (b, new_width) = [_center_width(v) for v in (old, new)]
        distance = float(np.linalg.norm(b-a))
        passed = distance <= max_displacement_m and abs(old_width-new_width) <= .005
        result.update(passed=bool(passed), displacement_m=distance, max_displacement_m=float(max_displacement_m),
                      old_sample_id=old.get('sample_id'), new_sample_id=new.get('sample_id'),
                      reason='新帧目标位置在本次静置容差内' if passed else '目标移动或尺寸改变，回到观察等待')
    except (ValueError, TypeError, KeyError, OSError) as exc:
        result['reason'] = str(exc)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--snapshot', required=True, type=Path)
    prepare.add_argument('--output-dir', required=True, type=Path)
    prepare.add_argument('--color', default='yellow')
    prepare.add_argument('--placement-roi', nargs=4, type=int)
    prepare.add_argument('--live-fast', action='store_true',
                         help='Skip global belt-shape diagnostics; retain same-frame local target checks')
    select = commands.add_parser('select')
    select.add_argument('--request', required=True, type=Path)
    select.add_argument('--network', required=True, type=Path)
    select.add_argument('--output', required=True, type=Path)
    select.add_argument('--pose-mapping', choices=POSE_MAPPING_STRATEGIES, default='taught_reference_se3')
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            result = prepare_real_anygrasp(args.snapshot, args.output_dir, color=args.color,
                placement_roi=args.placement_roi if args.placement_roi is not None else USE_SAVED_ROI,
                live_fast=args.live_fast)
        else:
            result = select_real_anygrasp_target(args.request, args.network, output_path=args.output,
                                               pose_mapping=args.pose_mapping)
    except (OSError, ValueError, TypeError) as exc:
        result = {'status': 'blocked', 'reason': str(exc), 'execution_allowed': False, 'geometric_fallback_used': False}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result['status'] in ('ready', 'waiting') else 1


if __name__ == '__main__':
    raise SystemExit(main())
