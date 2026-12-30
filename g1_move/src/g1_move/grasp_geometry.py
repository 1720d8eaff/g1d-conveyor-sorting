"""Conservative static hand-envelope collision screening, with no hardware I/O.

The default RH56H1 geometry covers one source CAD posture. It is not an
articulated hand model or a measured TCP registration. A clear proxy result
never certifies execution readiness or clearance of unobserved scene regions.
"""
from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path

import numpy as np

from .grasp_calibration import _number, _offline, _text
from .perception_io import validate_transform

DEFAULT_GEOMETRY = Path(__file__).resolve().parents[2] / 'config/grasp_hand_geometry.json'


def _metres(value, *, required=False):
    if (required or 'units' in value) and value.get('units') != 'metres':
        raise ValueError('geometry and scene units must be metres; missing required or conflicting units are rejected')


def _vector(value, name):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} requires 3 finite coordinates') from error
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f'{name} requires 3 finite coordinates')
    return result


def _bounds(value):
    if not isinstance(value, dict):
        raise ValueError('box requires min_m and max_m')
    _metres(value)
    low, high = _vector(value.get('min_m'), 'min_m'), _vector(value.get('max_m'), 'max_m')
    if np.any(low >= high):
        raise ValueError('box min_m must be less than max_m')
    return low, high


def _corners(low, high):
    return np.array(list(itertools.product(*zip(low, high))))


def _transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _inside(points, low, high):
    return np.all((points >= low - 1e-12) & (points <= high + 1e-12), axis=1)


def _overlap(low, high, other_low, other_high):
    return bool(np.all(low <= other_high + 1e-12) and np.all(other_low <= high + 1e-12))


def _obb_aabb_overlap(hand_corners, rotation, low, high):
    """Separating-axis OBB/AABB test, including touching surfaces as collision."""
    other = _corners(low, high)
    world_axes = np.eye(3)
    axes = [*world_axes, *rotation.T]
    axes.extend(np.cross(a, b) for a in world_axes for b in rotation.T)
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-10:
            continue
        axis = axis / norm
        left, right = hand_corners @ axis, other @ axis
        if left.max() < right.min() - 1e-12 or right.max() < left.min() - 1e-12:
            return False
    return True


def check_hand_geometry(payload: dict) -> dict:
    """Check explicit hand poses and conservative continuous rigid sweeps.

    Poses use T_scene_hand in geometry.frame, or T_scene_tcp with explicit
    T_tcp_hand. Scene boxes/clouds and contact regions share payload.frame.
    Contact permission requires target ID, a finger component, all checked pose
    IDs, and an enclosing region. Palm and environment contact are never exempt.
    """
    _offline(payload)
    _metres(payload)
    frame = _text(payload.get('frame'), 'frame')
    hand = _text(payload.get('hand'), 'hand')
    target_id = _text(payload.get('target_id'), 'target_id')
    raw_geometry = payload.get('geometry')
    geometry = (json.loads(DEFAULT_GEOMETRY.read_text(encoding='utf-8')) if raw_geometry is None
                else copy.deepcopy(raw_geometry))
    _offline(geometry)
    _metres(geometry, required=True)
    if geometry.get('hand') != hand or geometry.get('frame') != payload.get('hand_frame'):
        raise ValueError('hand and hand_frame must match the explicit geometry binding')
    if not isinstance(geometry.get('source'), dict):
        raise ValueError('geometry requires traceable source metadata')
    padding = _number(payload.get('padding_m', .003), 'padding_m')
    if padding < 0 or padding > .1:
        raise ValueError('padding_m must be between 0 and 0.1 m')
    components = []
    component_ids = set()
    for component in geometry.get('components', []):
        name = _text(component.get('id'), 'component id')
        if name in component_ids:
            raise ValueError('duplicate geometry component id')
        component_ids.add(name)
        if component.get('kind') not in {'palm', 'palm_thumb', 'finger', 'wrist', 'unknown'}:
            raise ValueError('geometry component kind must be palm, palm_thumb, finger, wrist or unknown')
        low, high = _bounds(component)
        components.append(dict(id=name, kind=component['kind'], low=low-padding, high=high+padding))
    if not components:
        raise ValueError('geometry requires at least one explicit component')
    poses = []
    interpolation_origin = None
    T_origin_hand = np.eye(4)
    pose_ids = set()
    raw_poses = payload.get('poses')
    if not isinstance(raw_poses, list) or not raw_poses:
        raise ValueError('poses must contain at least one explicit hand pose')
    for pose in raw_poses:
        name = _text(pose.get('id'), 'pose id')
        if name in pose_ids:
            raise ValueError('duplicate pose id')
        pose_ids.add(name)
        if ('T_scene_hand' in pose) == ('T_scene_tcp' in pose):
            raise ValueError('each pose requires exactly one T_scene_hand or T_scene_tcp')
        origin = 'hand' if 'T_scene_hand' in pose else 'tcp'
        if interpolation_origin is not None and interpolation_origin != origin:
            raise ValueError('path must not mix hand and TCP interpolation origins')
        interpolation_origin = origin
        if 'T_scene_hand' in pose:
            transform = validate_transform(pose['T_scene_hand'])
        else:
            if payload.get('T_tcp_hand') is None:
                raise ValueError('TCP poses require explicit T_tcp_hand; raw CAD registration cannot be inferred')
            T_origin_hand = validate_transform(payload['T_tcp_hand'])
            transform = validate_transform(pose['T_scene_tcp']) @ T_origin_hand
        poses.append((name, transform))
    obstacles = []
    for kind, key in [('box', 'scene_boxes'), ('points', 'point_clouds')]:
        values = payload.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f'{key} must be a list')
        for raw in values:
            _metres(raw)
            name = _text(raw.get('id'), 'obstacle id')
            role = raw.get('role')
            if role not in {'target', 'environment'} or (role == 'target' and name != target_id):
                raise ValueError('obstacle role must be environment or match explicit target_id')
            obstacle = dict(id=name, role=role, kind=kind)
            if kind == 'box':
                obstacle['low'], obstacle['high'] = _bounds(raw)
            else:
                points = np.asarray(raw.get('points_scene'), dtype=float)
                if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
                    raise ValueError('points_scene must be nonempty finite Nx3')
                obstacle['points'] = points
            obstacles.append(obstacle)
    policy = payload.get('contact_policy', {})
    if not isinstance(policy, dict):
        raise ValueError('contact_policy must be an object')
    allowed_components = policy.get('allowed_component_ids', [])
    allowed_poses = policy.get('allowed_pose_ids', [])
    if (not isinstance(allowed_components, list) or not set(allowed_components) <= component_ids
            or not isinstance(allowed_poses, list) or not set(allowed_poses) <= pose_ids):
        raise ValueError('contact policy references unknown component or pose IDs')
    regions = [_bounds(region) for region in policy.get('regions_scene', [])]
    if policy and policy.get('target_id') != target_id:
        raise ValueError('contact policy target_id must match request target_id')
    collisions, allowed_contacts, checks = [], [], []

    def contact_permitted(component, obstacle, ids):
        return (obstacle['role'] == 'target' and obstacle['id'] == target_id
                and component['kind'] == 'finger' and component['id'] in allowed_components
                and all(name in allowed_poses for name in ids))

    def check(component, ids, low, high, *, matrix=None):
        check_type = 'pose' if matrix is not None else 'swept'
        checks.append(dict(check=check_type, pose_ids=ids, component_id=component['id'],
                           bounds_scene_m=dict(min_m=low.tolist(), max_m=high.tolist())))
        corners = _transform(_corners(component['low'], component['high']), matrix) if matrix is not None else None
        for obstacle in obstacles:
            event = dict(check=check_type, pose_ids=ids, component_id=component['id'],
                         component_kind=component['kind'], obstacle_id=obstacle['id'], obstacle_role=obstacle['role'])
            permitted = contact_permitted(component, obstacle, ids)
            if obstacle['kind'] == 'box':
                if not _overlap(low, high, obstacle['low'], obstacle['high']):
                    continue
                if matrix is not None and not _obb_aabb_overlap(corners, matrix[:3, :3], obstacle['low'], obstacle['high']):
                    continue
                overlap_low = np.maximum(low, obstacle['low'])
                overlap_high = np.minimum(high, obstacle['high'])
                allowed = permitted and any(np.all(overlap_low >= rlow) and np.all(overlap_high <= rhigh)
                                             for rlow, rhigh in regions)
                event.update(obstacle_kind='box', reason='explicit_target_contact' if allowed else 'envelope_box_intersection')
                (allowed_contacts if allowed else collisions).append(event)
            else:
                points = obstacle['points']
                if matrix is not None:
                    local = (points - matrix[:3, 3]) @ matrix[:3, :3]
                    hit = _inside(local, component['low'], component['high'])
                else:
                    hit = _inside(points, low, high)
                selected = points[hit]
                if not len(selected):
                    continue
                allowed = np.zeros(len(selected), dtype=bool)
                if permitted:
                    for rlow, rhigh in regions:
                        allowed |= _inside(selected, rlow, rhigh)
                for mask, destination, reason in [(allowed, allowed_contacts, 'explicit_target_contact'),
                                                   (~allowed, collisions, 'envelope_point_intersection')]:
                    if np.any(mask):
                        destination.append(dict(**event, obstacle_kind='points', reason=reason,
                                                point_count=int(mask.sum()), sample_points_scene=selected[mask][:3].tolist()))

    for component in components:
        corners = _corners(component['low'], component['high'])
        for name, matrix in poses:
            moved = _transform(corners, matrix)
            check(component, [name], moved.min(0), moved.max(0), matrix=matrix)
        radius = float(np.linalg.norm(_transform(corners, T_origin_hand), axis=1).max())
        for (first_id, first), (second_id, second) in zip(poses, poses[1:]):
            cosine = np.clip((np.trace(first[:3, :3].T @ second[:3, :3]) - 1)/2, -1., 1.)
            theta = float(np.arccos(cosine))
            # Each corner follows a circular arc plus linear translation. Its
            # deviation from the endpoint chord is at most r*(1-cos(theta/2)).
            # Enclosing endpoint corners plus this margin covers the full rigid
            # shortest-rotation sweep, including between sampled endpoints.
            arc_margin = radius * (1 - np.cos(theta/2))
            moved = np.concatenate([_transform(corners, first), _transform(corners, second)])
            check(component, [first_id, second_id], moved.min(0)-arc_margin, moved.max(0)+arc_margin)
    blockers = ['offline_only', 'geometry_unverified', 'static_source_posture_only',
                'articulation_incomplete', 'tcp_mesh_registration_unverified', 'scene_coverage_unverified']
    if collisions:
        blockers.append('hand_proxy_collision')
    if not obstacles:
        blockers.append('scene_obstacles_missing')
    return dict(schema_version=1, kind='hand_geometry_review', frame=frame, hand=hand, units='metres',
                hand_frame=geometry['frame'], target_id=target_id, geometry_source=copy.deepcopy(geometry['source']),
                provenance=_text(payload.get('provenance', 'offline_geometry_review'), 'provenance'),
                geometry_verified=False, articulation_complete=False, execution_allowed=False,
                collision_free_for_proxy=not collisions, collision_count=len(collisions),
                collisions=collisions, allowed_contacts=allowed_contacts, checks=checks,
                pose_count=len(poses), segment_count=max(0, len(poses)-1), padding_m=padding,
                sweep_model='linear_declared_origin_translation_and_shortest_SO3_rotation_conservative_AABB',
                interpolation_origin=interpolation_origin,
                scene_obstacle_count=len(obstacles), blockers=blockers)
