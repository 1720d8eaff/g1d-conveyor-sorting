"""Bind offline grasp proposals to a fresh cube scene for the existing planner.

This module supplies targets, never trajectories or hardware commands. The live
runtime must still validate the measured start, full hand/arm path and endpoint.
"""
import time

import numpy as np

from cube_grasp.adaptive import compare_adaptive_scenes
from cube_grasp.core import check_hand_width, finite, rz
from graspnet_offline.planning import quaternion
from graspnet_offline.rh56h1_adapter import adapt_bundle, load_hand_profile, transform

# Same five-minute capture budget as contact registration. The live runtime also
# reacquires the scene before planning finishes and again before execution.
SOURCE_MAX_AGE_S = 300.


def _bound_scene(bundle, calibration, observation, config, now, require_fresh, scene_camera_serial):
    source = bundle.get('source_observation')
    if (not isinstance(source, dict) or
            source.get('schema') != 'g1d_grasp_source_observation_v1' or
            source.get('frame_id') != 'torso_link' or source.get('missing_fields')):
        raise ValueError('missing same-frame source observation; regenerate candidates')
    color = observation['selected_color']
    if source.get('color') != color:
        raise ValueError('source target color differs from current observation')
    if (source.get('calibration_verified') is not True or
            source.get('camera_to_torso_status') != 'verified'):
        raise ValueError('source camera/scene calibration is unverified; regenerate candidates')
    serial = calibration['camera'].get('serial')
    if not serial or source.get('camera_serial') != serial:
        raise ValueError('source camera serial differs from verified adapter calibration')
    if not scene_camera_serial or serial != scene_camera_serial:
        raise ValueError('source camera differs from active scene camera calibration')
    # Live camera startup separately checks its serial against the scene
    # calibration; compare_adaptive_scenes below binds that same settings set.
    if 'camera_serial' in observation and observation['camera_serial'] != serial:
        raise ValueError('current camera serial differs from source camera')
    for value in (source.get('T_torso_camera'), config['T_torso_color_optical']):
        if not np.allclose(transform(value), transform(calibration['camera']['T_parent_child']),
                           atol=1e-8, rtol=0.):
            raise ValueError('source/current camera transform differs from adapter calibration')
    captured = source.get('captured_unix_s')
    if type(captured) not in (float, int) or not np.isfinite(captured) or captured <= 0:
        raise ValueError('missing or invalid source capture time')
    if require_fresh:
        age = float(finite(now, ()))-captured
        if not -config['tracking']['future_tolerance_s'] <= age <= SOURCE_MAX_AGE_S:
            raise ValueError('stale source capture time or unsynchronized camera clock; recapture')
    rejected = source.get('geometry_rejected')
    if not isinstance(rejected, dict) or color in rejected or 'scene' in rejected:
        raise ValueError('source target/scene geometry is ambiguous or rejected')
    cubes = source.get('cubes')
    if not isinstance(cubes, list) or not cubes:
        raise ValueError('source cube geometry is missing')
    colors = [c['color'] for c in cubes]
    if len(set(colors)) != len(colors) or colors.count(color) != 1:
        raise ValueError('source cube colors are ambiguous')
    selected = next(c for c in cubes if c['color'] == color)
    if source.get('cube') != selected or not isinstance(source.get('scene'), dict):
        raise ValueError('source target does not match its full scene')
    if not source.get('settings_sha256'):
        raise ValueError('source scene calibration identity is missing')
    compare_adaptive_scenes(dict(selected_color=color, cubes=cubes,
        scene=source['scene'], settings_sha256=source['settings_sha256']), observation, config)
    return next(c for c in observation['cubes'] if c['color'] == color)


def graspnet_options(bundle, calibration, observation, config, *, scene_camera_serial, now=None,
                     require_fresh_source=True):
    """Return calibrated, source-bound targets in score order, or fail closed.

    ``require_fresh_source=False`` is only for reloading an already frozen plan;
    it still checks the source against that plan's saved observation. Execution
    must compare the saved observation with a newly acquired live observation.
    """
    for name in ('camera', 'tcp', 'hand_geometry'):
        item = calibration.get(name, {})
        if item.get('status') != 'verified' or not item.get('evidence'):
            raise ValueError(name+' verification missing; measured evidence required')
    adapted = adapt_bundle(bundle, calibration, load_hand_profile())
    cube = _bound_scene(bundle, calibration, observation, config,
                        time.time() if now is None else now, require_fresh_source, scene_camera_serial)
    camera_rotation = transform(calibration['camera']['T_parent_child'])[:3, :3]
    cube_rotation = rz(float(finite(cube['yaw_rad'], ())))
    edge = float(finite(cube['edge_m'], ()))
    options, failures = [], []
    for candidate in adapted['candidates']:
        raw = candidate['source_candidate']
        reasons = candidate['candidate_blockers']+candidate['calibration_blockers']
        if raw['source'] == 'cube_geometry_side_proxy':
            reasons = reasons+['geometry-only display proxy is not a grasp proposal']
        draft = candidate['tcp_draft']
        if reasons or draft is None or draft['torso_grasp'] is None:
            failures.append(f"{candidate['candidate_id']}: "+', '.join(reasons or ['TCP missing']))
            continue
        # GraspNet width includes jaw clearance; it is not the object thickness.
        # A cube's support-function width along unit n is edge*sum(abs(R^T*n)).
        closing = camera_rotation @ np.asarray(candidate['closing_axis_camera'])
        width = edge*float(np.abs(cube_rotation.T @ closing).sum())
        try:
            width = check_hand_width(width, config)
            if width > candidate['candidate_aperture_m']+1e-9:
                raise ValueError('directional cube thickness exceeds candidate aperture')
        except ValueError as exc:
            failures.append(f"{candidate['candidate_id']}: {exc}")
            continue
        def target(value):
            return dict(position_m=value['position_m'],
                        quaternion_xyzw=quaternion(value['rotation_matrix']).tolist())
        options.append(dict(branch=candidate['candidate_id'], candidate_id=candidate['candidate_id'],
            **target(draft['torso_grasp']), pregrasp=target(draft['torso_pregrasp']),
            object_width_m=width, score=raw.get('model_score') or 0.))
    if not options:
        raise ValueError('no usable GraspNet targets: '+'; '.join(failures[:8]))
    return sorted(options, key=lambda option: (-option['score'], option['candidate_id']))
