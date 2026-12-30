"""Explicit single-frame cube experiment; no network fallback or device access.

Reuse the predecessor's green-plane observer and cube_grasp's HSV/top-face fit.
The intermediate fitting frame is the observed belt plane, not a configured
table or robot frame. A result is a cube centre, never an AnyGrasp pose or TCP.
The caller owns capture freshness, distinct-frame stability, TF and planning.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from .conveyor_real_camera import _detector
from .perception_io import observation_from_rgbd, validate_transform


LEGACY_ROOT = Path(__file__).resolve().parents[3] / 'G1D_Grasp_Project'
SOURCE_MODE = 'manual_cube_geometry_taught_orientation'


@lru_cache(maxsize=1)
def _cube_module():
    # Load only the existing pure geometry package, without ROS or a launcher.
    name = '_g1_move_manual_cube_legacy'
    source = LEGACY_ROOT/'cube_grasp/__init__.py'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, source, submodule_search_locations=[str(source.parent)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(name+'.perception')


def _waiting(reason, **fields):
    return dict(status='waiting', reason=reason, source_mode=SOURCE_MODE,
                frame_id='color_optical_frame', target_camera_m=None,
                target_torso_m=None, observed_top_center_camera_m=None,
                width_m=None, pixel_bounds=None, execution_allowed=False,
                physical_grasp_verified=False, freshness_verified=False,
                total_age_known=False, **fields)


def _roi(value, shape):
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(v) is not int for v in value)):
        raise ValueError('放置区需要四个整数像素坐标')
    x0, y0, x1, y1 = value
    if not 0 <= x0 < x1 <= shape[1] or not 0 <= y0 < y1 <= shape[0]:
        raise ValueError('放置区超出图像范围')
    return list(value)


def _belt_frame(belt, bgr, depth, intrinsics):
    """Reconstruct the accepted patch's original green/depth support hull."""
    geometry = belt['geometry']
    normal = np.asarray(geometry['normal_camera'], dtype=float)
    origin = np.asarray(geometry['center_camera_m'], dtype=float)
    first = np.asarray(geometry['long_axis_camera'], dtype=float)
    offset = float(geometry['plane_offset_m'])
    if (normal.shape != (3,) or origin.shape != (3,) or first.shape != (3,)
            or not np.isfinite(np.r_[normal, origin, first, offset]).all()
            or not np.isclose(np.linalg.norm(normal), 1., atol=1e-6)):
        raise ValueError('带面几何无效')
    first = first-normal*np.dot(first, normal)
    if np.linalg.norm(first) < 1e-8:
        raise ValueError('带面长轴无效')
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    axes = np.column_stack((first, second, normal))
    origin -= normal*(np.dot(normal, origin)+offset)
    transform = np.eye(4)
    transform[:3, :3] = axes.T
    transform[:3, 3] = -axes.T@origin
    v, u = np.indices(depth.shape)
    fx, fy, cx, cy = [float(intrinsics[k]) for k in ('fx', 'fy', 'ppx', 'ppy')]
    points = np.stack(((u-cx)*depth/fx, (v-cy)*depth/fy, depth), axis=-1)
    limits = belt['limits']
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, tuple(limits['hsv_lower']), tuple(limits['hsv_upper'])) > 0
    x0, y0, x1, y1 = belt['pixel_bounds']
    mask &= (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    mask &= (depth >= limits['depth_range_m'][0]) & (depth <= limits['depth_range_m'][1])
    mask &= np.abs(points@normal+offset) <= limits['plane_distance_m']
    if int(mask.sum()) < limits['min_valid_depth_points']:
        raise ValueError('带面原始深度支撑不足')
    support = (points[mask]-origin)@axes
    hull = cv2.convexHull(support[:, :2].astype(np.float32))
    pixel_hull = cv2.convexHull(np.column_stack((u[mask], v[mask])).astype(np.int32))
    visible = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(visible, pixel_hull, 1)
    low, high = np.min(support[:, :2], axis=0), np.max(support[:, :2], axis=0)
    table = {'top_z_m': 0., 'center_xyz_m': [*((low+high)/2), -.005],
             'size_xyz_m': [*(high-low), .01], 'yaw_rad': 0.}
    return transform, axes, origin, hull, visible, points, table


def read_manual_cube_target(snapshot_path, *, color='yellow', placement_roi=None,
                            camera_to_torso=None, cube_edge_m=.0495):
    """Read saved single-stream RGB-D and return ``ready`` or ``waiting``.

    ``placement_roi`` is an explicit user placement region in original pixels.
    It masks both detectors before analysis, without changing their thresholds;
    it must still contain a sufficiently large observed green patch. Ambiguous
    or incomplete green-plane searches remain waiting. No result is cached.
    ``camera_to_torso`` may be the inherited camera transform already in use;
    it changes coordinates only and cannot validate a grasp/TCP or freshness.
    The default 49.5 mm edge is the existing measured yellow-cube value.
    """
    evidence = {'snapshot_path': str(snapshot_path), 'source_session': None,
                'seq': None, 'sample_id': None, 'color': color,
                'target_definition': 'cube_geometric_center_not_grasp_tcp'}
    try:
        path = Path(snapshot_path)
        metadata = json.loads((path/'metadata.json').read_text())
        session, seq = metadata.get('source_session'), metadata.get('seq')
        if not isinstance(session, str) or not 1 <= len(session) <= 128 or type(seq) is not int or seq < 0:
            raise ValueError('快照缺少有效的采集会话或帧序号')
        evidence.update(source_session=session, seq=seq, sample_id=f'{session}:{seq}',
                        camera_serial=metadata.get('camera_serial'),
                        capture_timestamp_ms=metadata.get('depth_timestamp_ms'),
                        capture_clock_domain=metadata.get('depth_timestamp_domain'))
        if isinstance(cube_edge_m, bool) or not isinstance(cube_edge_m, (int, float)) or not math.isfinite(cube_edge_m) or not .04 <= cube_edge_m <= .06:
            raise ValueError('本实验只接受明确配置的 4–6 cm 方块')
        transform_torso = None if camera_to_torso is None else validate_transform(camera_to_torso)
        with Image.open(path/'color.png') as image:
            rgb = np.asarray(image)
        with Image.open(path/'depth_raw.png') as image:
            raw = np.asarray(image)
        # The established validator rejects dimensions, scale and distortion
        # mismatches before any same-pixel projection is attempted.
        observation_from_rgbd(rgb, raw, metadata)
        roi = _roi(placement_roi, raw.shape)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        if roi is not None:
            x0, y0, x1, y1 = roi
            selected = np.zeros(raw.shape, bool)
            selected[y0:y1, x0:x1] = True
            bgr[~selected] = 0
        evidence['placement_roi'] = roi
        depth = raw.astype(float)*metadata['depth_scale_m_per_unit']
        belt = _detector()(bgr, depth, metadata['color_intrinsics'])
        evidence['belt_evidence'] = belt
        if belt['status'] != 'detected':
            return _waiting('等待放置区内唯一且完整通过检查的绿色带面', **evidence)
        config = json.loads((LEGACY_ROOT/'config/cube_grasp.json').read_text())
        if color not in config['colors']:
            raise ValueError('未配置该方块颜色')
        plane_transform, axes, origin, hull, visible, points, table = _belt_frame(
            belt, bgr, depth, metadata['color_intrinsics'])
        config = deepcopy(config)
        config['colors'] = {color: config['colors'][color]}
        config['measured_cube_edges_m'] = {color: float(cube_edge_m)}
        config['T_torso_color_optical'] = plane_transform.tolist()
        candidate_bgr = bgr.copy()
        candidate_bgr[visible == 0] = 0
        v, u = np.indices(raw.shape)
        valid = (depth >= config['perception']['min_depth_m']) & (depth <= config['perception']['max_depth_m'])
        cubes, rejected = _cube_module().detect_cubes(
            candidate_bgr, points[valid], np.column_stack((u[valid], v[valid])),
            config, {'work_table': table})
        evidence['cube_diagnostics'] = {'accepted_count': len(cubes), 'rejected': rejected}
        if len(cubes) != 1 or rejected:
            return _waiting('等待带面上唯一、顶面清楚的指定颜色方块', **evidence)
        cube = cubes[0]
        local = np.asarray(cube['center_m'])
        yaw, half = cube['yaw_rad'], cube['edge_m']/2
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        corners = np.array([[-half, -half], [-half, half], [half, half], [half, -half]])@rotation.T+local[:2]
        if any(cv2.pointPolygonTest(hull, tuple(float(x) for x in corner), False) < 0 for corner in corners):
            return _waiting('方块完整底面尚未落在已观测绿色带面范围内', **evidence)
        center_camera = origin+axes@local
        top_camera = origin+axes@np.array([local[0], local[1], cube['top_z_m']])
        x, y, width, height = cube['bbox_xywh']
        result = _waiting('', **evidence)
        result.update(status='ready', reason='同帧绿色带面上的指定颜色方块顶面拟合通过',
                      target_camera_m=center_camera.tolist(), observed_top_center_camera_m=top_camera.tolist(),
                      width_m=float(cube['edge_m']), pixel_bounds=[x, y, x+width, y+height],
                      observed_top_span_m=cube['visible_top_span_m'], observed_top_points=cube['top_points'],
                      observed_top_coverage=cube['top_coverage'], observed_height_m=float(cube['top_z_m']),
                      belt_normal_camera=axes[:, 2].tolist(), cube_yaw_in_belt_rad=float(yaw),
                      cube_edge_m=float(cube_edge_m), position_method='same_frame_belt_relative_top_fit',
                      grasp_tcp_adaptation_required=True, anygrasp_offset_applied=False,
                      assumptions=['方块以指定边长直立放在当前观测绿色平面上；中心由可见顶面减半边长得到',
                                   '这是方块几何中心，抓取姿态和 TCP 偏移须由独立实验适配提供',
                                   '文件读取不证明实时新鲜度或稳定性；调用方须绑定新采集帧与后续复核'])
        if transform_torso is not None:
            result['target_torso_m'] = (transform_torso[:3, :3]@center_camera+transform_torso[:3, 3]).tolist()
            result['observed_top_center_torso_m'] = (transform_torso[:3, :3]@top_camera+transform_torso[:3, 3]).tolist()
        return result
    except (OSError, ValueError, KeyError, TypeError, IndexError, ImportError) as exc:
        return _waiting('等待有效的同帧方块观测', diagnostic_error=f'{type(exc).__name__}: {exc}', **evidence)
