"""Display-only measured RGB-D points, independent of object/model truth.

One valid depth pixel produces at most one displayed point. Missing or hidden
surfaces are never completed. The orange mask is a color candidate and is not
itself a confirmed localization or a network-specific inference input.
"""
from __future__ import annotations

import json
import math
from numbers import Integral

import numpy as np


CAPTURE_FIELDS = frozenset(('rgb', 'depth', 'camera_position', 'camera_rotation',
                            'fovy_deg', 'capture_time_s'))
LIMITATIONS = [
    'Display samples the delivered sensor RGB-D; it is not a network-specific job input.',
    'Orange largest-component points are color candidates; localization is reported separately.',
    'Only visible pixels with valid depth are projected; no hole filling or hidden-surface completion.',
    'Rendered RGB-D and optional sensor degradation have not established real-camera accuracy.',
]


def _scalar(value, name, *, positive=False):
    array = np.asarray(value)
    if (array.shape != () or array.dtype.kind not in 'fiu'
            or not math.isfinite(float(array)) or (positive and float(array) < 0.)):
        raise ValueError(f'{name} must be a finite numeric scalar')
    return float(array)


def _budget(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def _largest_component(mask):
    """Same 8-neighbour rule as prepare_conveyor_grasp_cloud.py, no ML import."""
    visited = np.zeros(mask.shape, dtype=bool)
    height, width = mask.shape
    best = []
    for row, column in zip(*np.nonzero(mask)):
        if visited[row, column]:
            continue
        stack = [(int(row), int(column))]
        visited[row, column] = True
        component = []
        while stack:
            y, x = stack.pop()
            component.append((y, x))
            for yy in range(max(0, y-1), min(height, y+2)):
                for xx in range(max(0, x-1), min(width, x+2)):
                    if mask[yy, xx] and not visited[yy, xx]:
                        visited[yy, xx] = True
                        stack.append((yy, xx))
        if len(component) > len(best):
            best = component
    result = np.zeros(mask.shape, dtype=bool)
    if best:
        indices = np.asarray(best, dtype=int)
        result[indices[:, 0], indices[:, 1]] = True
    return result


def _subsample(indices, budget):
    count = min(len(indices), budget)
    if count == 0:
        return indices[:0]
    if count == len(indices):
        return indices
    return indices[np.linspace(0, len(indices)-1, count, dtype=np.int64)]


def _observation_at_capture(observation, timestamp):
    if observation is None:
        return None, 'no_observation'
    if not isinstance(observation, dict):
        return None, 'invalid_observation'
    try:
        measured_at = _scalar(observation['capture_time_s'], 'observation timestamp', positive=True)
    except (KeyError, TypeError, ValueError):
        return None, 'invalid_observation_timestamp'
    if abs(measured_at-timestamp) > 1e-9:
        return None, 'observation_timestamp_mismatch'
    if (observation.get('prediction_only') is True
            or observation.get('measurement_source') in ('prediction', 'predicted')
            or observation.get('source') in ('prediction', 'predicted', 'occlusion_prediction')):
        return None, 'observation_is_prediction_not_measurement'
    if (observation.get('source') not in (None, 'measured', 'visual', 'reacquired_visual', 'camera', 'rgbd')
            or observation.get('object_ground_truth_consumed') is True):
        return None, 'observation_source_not_measured'
    if observation.get('valid') is False:
        return None, 'observation_invalid'
    try:
        position = np.asarray(observation['position_m'], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None, 'invalid_observation_position'
    if position.shape != (3,) or not np.isfinite(position).all():
        return None, 'invalid_observation_position'
    confirmed = observation.get('track_confirmed', False)
    if type(confirmed) is not bool:
        return None, 'invalid_observation_confirmation'
    return dict(position_m=position.tolist(), capture_time_s=measured_at,
                track_confirmed=confirmed, source='measured'), None


def build_observation_cloud(capture, observation=None, sensor=None,
                            max_scene_points=3000, max_target_points=1500):
    """Project a capture into a finite JSON world cloud, target samples first.

    ``max_scene_points`` is the total display budget, including at most
    ``max_target_points`` color-candidate points. Background samples exclude the
    entire target mask, so no pixel is duplicated or relabelled as background.
    Sampling is deterministic in image row-major order.

    Invalid image/pose inputs raise ValueError; no capture or no usable depth
    returns an unavailable empty cloud. Mismatched or predicted observations are
    omitted with an explicit reason while the actual frame remains displayable.
    """
    scene_budget = _budget(max_scene_points, 'max_scene_points')
    target_budget = _budget(max_target_points, 'max_target_points')
    if sensor is not None and not isinstance(sensor, dict):
        raise ValueError('sensor must be a JSON diagnostics object or None')
    # Copy finite JSON diagnostics, without keeping references to sensor state.
    try:
        sensor_copy = json.loads(json.dumps(sensor or {}, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError('sensor diagnostics must be finite JSON data') from error
    output = dict(available=False, reason='capture_unavailable', capture_time_s=None,
        frame_id=None, frame='world', units='metres', points_world_m=[], colors_rgb=[],
        target_mask=[], observation=None, observation_reason='no_capture',
        target_mask_status='no_color_candidate', sensor=sensor_copy,
        counts=dict(valid_depth_pixels=0, rendered_pixels=0, target_points=0,
                    display_points=0, observed_target_pixels=0),
        sampling=dict(method='deterministic row-major linspace without replacement',
                      max_scene_points=scene_budget, max_target_points=target_budget,
                      order='target then background; no repeated pixels'),
        object_ground_truth_consumed=False, surface_completion=False,
        network_specific_job_input=False, execution_allowed=False,
        limitations=list(LIMITATIONS))
    if capture is None:
        return output
    if not isinstance(capture, dict) or set(capture) != CAPTURE_FIELDS:
        raise ValueError('capture must contain only the six RGB-D capture fields')
    rgb, depth = np.asarray(capture['rgb']), np.asarray(capture['depth'])
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('rgb must be an H x W x 3 uint8 image')
    if depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError('depth must be an H x W floating image in metres')
    height, width = depth.shape
    if min(height, width) < 2:
        raise ValueError('RGB-D dimensions must be at least 2 x 2')
    position = np.asarray(capture['camera_position'], dtype=float)
    rotation = np.asarray(capture['camera_rotation'], dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError('camera_position must contain three finite world coordinates')
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6, rtol=0)):
        raise ValueError('camera_rotation must be a proper world-from-OpenGL rotation')
    fovy = _scalar(capture['fovy_deg'], 'fovy_deg')
    if not 0. < fovy < 180.:
        raise ValueError('fovy_deg must be strictly between 0 and 180')
    timestamp = _scalar(capture['capture_time_s'], 'capture_time_s', positive=True)
    measured, observation_reason = _observation_at_capture(observation, timestamp)
    valid = np.isfinite(depth) & (depth > .05) & (depth < 3.)
    color = rgb.astype(np.float64)
    red, green, blue = (color[..., channel] for channel in range(3))
    orange = ((red > 55) & (green > 20) & (red > 1.35*green)
              & (green > 1.35*blue) & (green > .24*red) & valid)
    target = _largest_component(orange)
    target_indices = _subsample(np.flatnonzero(target), min(target_budget, scene_budget))
    background_indices = _subsample(np.flatnonzero(valid & ~target), scene_budget-len(target_indices))
    indices = np.r_[target_indices, background_indices]
    rows, columns = np.unravel_index(indices, depth.shape)
    z = depth[rows, columns].astype(np.float64)
    focal = height/2./math.tan(math.radians(fovy)/2.)
    # MuJoCo depth is optical forward distance. Its camera axes are OpenGL:
    # +X right, +Y up, -Z forward. No cube model enters this projection.
    camera_points = np.column_stack(((columns-(width-1)/2.)*z/focal,
                                    -(rows-(height-1)/2.)*z/focal, -z))
    points = camera_points@rotation.T+position
    if not np.isfinite(points).all():
        raise ValueError('Camera projection produced non-finite coordinates')
    if len(indices) == 0:
        measured = None
        observation_reason = 'no_displayable_depth_points'
    mask_status = ('confirmed_same_frame_detection' if target.any() and measured and measured['track_confirmed']
                   else 'candidate_mask_not_confirmed_detection' if target.any() else 'no_color_candidate')
    output.update(available=bool(len(indices)), reason=None if len(indices) else
                  'no_valid_depth_pixels' if not valid.any() else 'display_point_budget_empty',
                  capture_time_s=timestamp, frame_id=str(timestamp),
                  points_world_m=points.tolist(), colors_rgb=rgb[rows, columns].tolist(),
                  target_mask=target[rows, columns].tolist(), observation=measured,
                  observation_reason=observation_reason, target_mask_status=mask_status,
                  image_size_wh=[width, height], depth_filter_m=[.05, 3.],
                  camera_axes='MuJoCo OpenGL x right, y up, z backward',
                  counts=dict(valid_depth_pixels=int(np.count_nonzero(valid)), rendered_pixels=int(height*width),
                              target_points=int(len(target_indices)), display_points=int(len(indices)),
                              observed_target_pixels=int(np.count_nonzero(target))))
    return output
