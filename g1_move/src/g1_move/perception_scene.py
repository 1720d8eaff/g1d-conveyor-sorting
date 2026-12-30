"""Offline Open3D geometry in metres and torso_link; no sensor/control I/O.

A fitted plane observes a normal and height. Its visible footprint is not a
registered whole table, even when an optional size/heading template is supplied.
"""
from __future__ import annotations

import copy
import math
import numpy as np

from .core import quaternion, validate_scene, vector


DEFAULT_CONFIG = {
    'gravity_up': [0., 0., 1.],
    'coordinate_range_m': [0.05, 3.0],
    'support_height_range_m': [-0.6, 0.35],
    'max_points': 60000,
    'voxel_size_m': 0.004,
    'plane_distance_m': 0.006,
    'ransac_iterations': 500,
    'max_planes': 8,
    'min_plane_points': 150,
    'min_normal_alignment': 0.94,
    'min_support_extent_m': 0.18,
    'min_support_area_m2': 0.04,
    'object_height_range_m': [0.015, 0.5],
    'footprint_margin_m': 0.025,
    'cluster_eps_m': 0.025,
    'cluster_min_points': 12,
    'min_object_points': 30,
    'max_objects': 63,
    'collision_padding_m': 0.01,
    'min_box_extent_m': 0.005,
    'table_template': {'length_m': None, 'width_m': None, 'thickness_m': 0.05},
    'heading_hint_torso': None,
    'random_seed': 0,
}


def _config(config):
    result = copy.deepcopy(DEFAULT_CONFIG)
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError('config must be a dictionary')
        unknown = set(config) - set(result)
        if unknown:
            raise ValueError(f'unknown perception settings: {sorted(unknown)}')
        for key, value in config.items():
            if key == 'table_template':
                if not isinstance(value, dict) or set(value) - set(result[key]):
                    raise ValueError('invalid table_template')
                result[key].update(value)
            else:
                result[key] = value
    for key in ('max_points', 'ransac_iterations', 'max_planes', 'min_plane_points',
                'cluster_min_points', 'min_object_points', 'max_objects', 'random_seed'):
        if type(result[key]) is not int or result[key] < (0 if key == 'random_seed' else 1):
            raise ValueError(f'{key} must be a positive integer')
    if not 3 <= result['max_points'] <= 200000 or result['max_objects'] > 63:
        raise ValueError('point/object budget exceeds offline limits')
    if result['min_plane_points'] < 3:
        raise ValueError('RANSAC needs at least three plane points')
    if result['max_planes'] > 32 or result['ransac_iterations'] > 10000:
        raise ValueError('RANSAC budget exceeds offline limits')
    for key in ('voxel_size_m', 'plane_distance_m', 'min_support_extent_m',
                'min_support_area_m2', 'cluster_eps_m', 'min_box_extent_m'):
        if not _finite_number(result[key]) or result[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('footprint_margin_m', 'collision_padding_m'):
        if not _finite_number(result[key]) or result[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if not _finite_number(result['min_normal_alignment']) or not 0 < result['min_normal_alignment'] <= 1:
        raise ValueError('min_normal_alignment must be in (0, 1]')
    for key in ('coordinate_range_m', 'support_height_range_m', 'object_height_range_m'):
        values = np.asarray(result[key], dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or values[0] >= values[1]:
            raise ValueError(f'{key} must contain increasing finite limits')
        result[key] = values.tolist()
    if result['coordinate_range_m'][0] < 0 or result['object_height_range_m'][0] <= result['plane_distance_m']:
        raise ValueError('invalid range or object/table separation')
    result['gravity_up'] = _unit_vector(result['gravity_up'], 'gravity_up').tolist()
    if result['heading_hint_torso'] is not None:
        result['heading_hint_torso'] = _unit_vector(result['heading_hint_torso'], 'heading_hint_torso').tolist()
    template = result['table_template']
    if (template['length_m'] is None) != (template['width_m'] is None):
        raise ValueError('table template needs both length_m and width_m')
    for key, value in template.items():
        if value is None and key != 'thickness_m':
            continue
        if not _finite_number(value) or value <= 0:
            raise ValueError(f'table_template.{key} must be finite and positive')
    return result


def _finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _unit_vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all() or np.linalg.norm(result) < 1e-9:
        raise ValueError(f'{name} must be a finite nonzero 3-vector')
    return result / np.linalg.norm(result)


def _empty_report(count):
    return {
        'schema_version': 1, 'frame': 'torso_link', 'provenance': 'offline_geometry',
        'execution_allowed': False,
        'scene': {'schema_version': 1, 'frame': 'torso_link', 'revision': 0,
                  'onsite_verified': False, 'boxes': [], 'execution_allowed': False,
                  'provenance': 'offline_geometry'},
        'support_plane': None,
        'registration': {
            'status': 'unavailable', 'full_pose_observed': False,
            'observability': {'normal': False, 'height': False,
                              'in_plane_translation': False, 'yaw': False,
                              'complete_footprint': False},
            'symmetry': 'unknown', 'heading_source': 'unobserved',
            'assumptions': [], 'warnings': [],
        },
        'objects': [], 'blockers': [],
        'diagnostics': {'input_point_count': count},
    }


def _plane_geometry(points, normal, hint=None):
    origin = points.mean(axis=0)
    projected = points - np.outer((points-origin) @ normal, normal)
    if hint is None:
        _, vectors = np.linalg.eigh(np.cov(projected.T))
        x = vectors[:, -1]
        x -= np.dot(x, normal) * normal
        x /= np.linalg.norm(x)
        if x[np.argmax(np.abs(x))] < 0:
            x = -x
    else:
        x = np.asarray(hint) - np.dot(hint, normal) * normal
        if np.linalg.norm(x) < 1e-6:
            raise ValueError('heading_hint_torso is parallel to support normal')
        x /= np.linalg.norm(x)
    y = np.cross(normal, x)
    rotation = np.column_stack((x, y, normal))
    local = (projected-origin) @ rotation
    low, high = local.min(axis=0), local.max(axis=0)
    center = origin + rotation @ ((low+high)/2)
    return center, rotation, high[:2]-low[:2]


def _quaternion(rotation):
    # Open3D gives a proper rotation; scipy is already an Open3D dependency.
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(rotation).as_quat().tolist()


def _object_box(o3d, points, cfg, name):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    try:
        # Degenerate (e.g. single visible face) clouds use a conservative AABB.
        if np.linalg.matrix_rank(points-points.mean(axis=0), tol=1e-6) < 3:
            raise ValueError('degenerate observed cluster')
        rotation = np.array(cloud.get_oriented_bounding_box().R, copy=True)
        method = 'open3d_obb_of_observed_points'
    except (RuntimeError, ValueError):
        rotation = np.eye(3)
        method = 'conservative_aabb_of_observed_points'
    local = points @ rotation
    low, high = local.min(axis=0), local.max(axis=0)
    center = rotation @ ((low+high)/2)
    size = np.maximum(high-low, cfg['min_box_extent_m']) + 2*cfg['collision_padding_m']
    return {'name': name, 'position': center.tolist(), 'size': size.tolist(),
            'quaternion_xyzw': _quaternion(rotation), 'geometry': 'observed_cluster',
            'fit_method': method, 'complete_object_geometry': False}


def build_scene(points_torso, *, config=None):
    """Extract a local support plane and objects from finite Nx3 torso XYZ metres.

    Invalid shape/nonfinite coordinates raise ValueError. Insufficient/unsuitable
    geometry returns a report with blockers. No I/O, hardware import or execution
    is performed. Source depth units/extrinsics must be checked by the caller.
    """
    cfg = _config(config)
    points = np.asarray(points_torso, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('points_torso must be finite Nx3 XYZ in metres')
    report = _empty_report(len(points))
    distances = np.linalg.norm(points, axis=1)
    limits = cfg['coordinate_range_m']
    points = points[(distances >= limits[0]) & (distances <= limits[1])]
    report['diagnostics']['range_valid_point_count'] = len(points)
    if len(points) < cfg['min_plane_points']:
        report['blockers'] = ['insufficient_valid_points', 'support_plane_not_found']
        return report
    # Cap before voxelization as well as before DBSCAN, bounding both runtime and
    # memory. Uniform seeded sampling avoids spatial ordering/stride bias.
    if len(points) > cfg['max_points']:
        selection = np.random.default_rng(cfg['random_seed']).choice(len(points), cfg['max_points'], replace=False)
        points = points[np.sort(selection)]
    import open3d as o3d
    o3d.utility.random.seed(cfg['random_seed'])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud = cloud.voxel_down_sample(cfg['voxel_size_m'])
    points = np.asarray(cloud.points)
    report['diagnostics'].update({'processed_point_count': len(points), 'open3d_version': o3d.__version__,
                                  'source_depth_validity': 'caller_responsibility',
                                  'point_budget': cfg['max_points']})
    up = np.asarray(cfg['gravity_up'])
    remaining = cloud
    candidates, rejected = [], []
    for _ in range(cfg['max_planes']):
        if len(remaining.points) < cfg['min_plane_points']:
            break
        model, inliers = remaining.segment_plane(distance_threshold=cfg['plane_distance_m'], ransac_n=3,
                                                 num_iterations=cfg['ransac_iterations'])
        if len(inliers) < cfg['min_plane_points']:
            break
        plane_points = np.asarray(remaining.points)[inliers]
        remaining = remaining.select_by_index(inliers, invert=True)
        coefficients = np.asarray(model, dtype=float)
        coefficients /= np.linalg.norm(coefficients[:3])
        if np.dot(coefficients[:3], up) < 0:
            coefficients = -coefficients
        normal = coefficients[:3]
        alignment = float(normal @ up)
        height = float(plane_points.mean(axis=0) @ up)
        reasons = []
        if alignment < cfg['min_normal_alignment']:
            reasons.append('normal_not_gravity_aligned')
        if not cfg['support_height_range_m'][0] <= height <= cfg['support_height_range_m'][1]:
            reasons.append('support_height_outside_configured_range')
        if reasons:
            rejected.append({'point_count': len(inliers), 'height_m': height,
                             'normal_alignment': alignment, 'reasons': reasons})
            continue
        center, rotation, extent = _plane_geometry(plane_points, normal, cfg['heading_hint_torso'])
        if min(extent) < cfg['min_support_extent_m'] or np.prod(extent) < cfg['min_support_area_m2']:
            rejected.append({'point_count': len(inliers), 'observed_extent_m': extent.tolist(),
                             'observed_area_m2': float(np.prod(extent)),
                             'reasons': ['support_footprint_too_small']})
            continue
        residual = plane_points @ normal + coefficients[3]
        candidates.append({'normal_torso': normal.tolist(), 'offset_m': float(coefficients[3]),
                           'center_torso': center.tolist(), 'observed_extent_m': extent.tolist(),
                           'axes_torso': rotation.T.tolist(), 'inlier_count': len(inliers),
                           'rmse_m': float(np.sqrt(np.mean(residual**2))),
                           'normal_alignment': alignment, 'height_along_gravity_m': height})
    report['diagnostics']['rejected_planes'] = rejected
    report['diagnostics']['eligible_support_planes'] = len(candidates)
    if not candidates:
        report['blockers'] = ['support_plane_not_found']
        return report
    # Only compare candidates that passed gravity, height, size and point gates.
    support = max(candidates, key=lambda plane: plane['inlier_count'])
    report['support_plane'] = support
    normal, center = np.asarray(support['normal_torso']), np.asarray(support['center_torso'])
    rotation = np.asarray(support['axes_torso']).T
    extent = np.asarray(support['observed_extent_m'])
    template = cfg['table_template']
    dimensions = extent.copy()
    assumptions = ['support_thickness_assumed', 'support_volume_center_from_visible_patch_assumed']
    warnings = ['partial_footprint_or_unknown_boundaries', 'unseen_table_geometry_not_reconstructed',
                'table_legs_and_understructure_not_observed', 'object_boxes_only_cover_observed_points']
    if template['length_m'] is not None:
        dimensions = np.maximum(dimensions, [template['length_m'], template['width_m']])
        assumptions.append('template_extent_assumed')
        aspect = max(template['length_m'], template['width_m'])/min(template['length_m'], template['width_m'])
    else:
        aspect = max(extent)/min(extent)
    square = aspect <= 1.05
    warnings.append('square_90_degree_ambiguity' if square else 'rectangle_180_degree_ambiguity')
    if cfg['heading_hint_torso'] is not None:
        assumptions.append('heading_hint_assumed')
    if len(candidates) > 1:
        warnings.append('multiple_eligible_support_planes')
        report['blockers'].append('support_plane_selection_ambiguous')
    report['registration'] = {
        'status': 'local_plane_fit_only', 'full_pose_observed': False,
        'observability': {'normal': True, 'height': True, 'in_plane_translation': False,
                          'yaw': False, 'complete_footprint': False},
        'symmetry': 'square_90_degrees' if square else 'rectangle_180_degrees',
        'heading_source': 'external_hint_unverified' if cfg['heading_hint_torso'] is not None else 'visible_patch_principal_axis',
        'assumptions': assumptions, 'warnings': warnings,
    }
    report['blockers'].append('table_registration_incomplete')
    thickness, padding = template['thickness_m'], cfg['collision_padding_m']
    report['scene']['boxes'].append({
        'name': 'support_surface', 'position': (center-normal*thickness/2).tolist(),
        'size': [float(dimensions[0]+2*padding), float(dimensions[1]+2*padding), thickness+2*padding],
        'quaternion_xyzw': _quaternion(rotation), 'geometry': 'assumed_support_volume',
        'extent_source': 'assumed_template_enclosing_visible_patch' if template['length_m'] is not None else 'visible_patch_only',
        'complete_table_geometry': False,
    })
    heights = points @ normal + support['offset_m']
    local = (points-center) @ rotation
    above = (heights >= cfg['object_height_range_m'][0]) & (heights <= cfg['object_height_range_m'][1])
    footprint = np.all(np.abs(local[:, :2]) <= extent/2+cfg['footprint_margin_m'], axis=1)
    object_points = points[above & footprint]
    report['diagnostics']['above_support_point_count'] = len(object_points)
    if len(object_points) >= cfg['min_object_points']:
        object_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(object_points))
        labels = np.asarray(object_cloud.cluster_dbscan(eps=cfg['cluster_eps_m'],
                                                        min_points=cfg['cluster_min_points'], print_progress=False))
        clusters = [object_points[labels == label] for label in sorted(set(labels.tolist()) - {-1})]
        clusters = [cluster for cluster in clusters if len(cluster) >= cfg['min_object_points']]
        clusters.sort(key=lambda cluster: tuple(cluster.mean(axis=0)))
        report['diagnostics']['detected_object_count'] = len(clusters)
        report['diagnostics']['unclustered_above_support_point_count'] = int(np.sum(labels == -1))
        if len(clusters) > cfg['max_objects']:
            report['blockers'].append('object_budget_exceeded_scene_incomplete')
        for i, cluster in enumerate(clusters[:cfg['max_objects']], 1):
            name = f'object_{i:03d}'
            box = _object_box(o3d, cluster, cfg, name)
            report['scene']['boxes'].append(box)
            report['objects'].append({'id': name, 'points_torso': cluster.tolist(), 'point_count': len(cluster),
                                      'center': box['position'], 'size': box['size'],
                                      'bounds': {'min': cluster.min(axis=0).tolist(), 'max': cluster.max(axis=0).tolist()},
                                      'box': copy.deepcopy(box), 'geometry': 'observed_cluster'})
    validate_scene(report['scene'], 'torso_link')
    return report


def _centered_box_corners(box):
    from scipy.spatial.transform import Rotation
    size = np.asarray(vector(box.get('size'), 3, 'object box size'))
    if np.any(size <= 0):
        raise ValueError('object box size must be positive')
    rotation = Rotation.from_quat(quaternion(box.get('quaternion_xyzw'))).as_matrix()
    signs = np.asarray([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return (signs * size/2) @ rotation.T


def _box_geometry_change(previous, current):
    # Symmetric corner-set Hausdorff distance detects rotations of elongated
    # boxes but is invariant to sign/permutation changes of equivalent OBB axes.
    a, b = _centered_box_corners(previous), _centered_box_corners(current)
    distances = np.linalg.norm(a[:, None, :]-b[None, :, :], axis=2)
    return float(max(distances.min(axis=0).max(), distances.min(axis=1).max()))


def compare_scenes(previous, current, thresholds=None):
    """Compare visible geometry; mark stale previews without stopping/executing.

    Translation is the change of *visible patch* center, not proven whole-table
    motion. Yaw compares an unoriented PCA axis (modulo 180 degrees), and cannot
    resolve square-table symmetry or certify unchanged unobserved geometry.
    """
    limits = {'translation_m': .02, 'normal_angle_deg': 3., 'extent_change_m': .03,
              'yaw_axis_angle_deg': 5., 'object_translation_m': .02, 'object_size_change_m': .03,
              'object_box_geometry_change_m': .02}
    if thresholds is not None:
        if not isinstance(thresholds, dict) or set(thresholds)-set(limits):
            raise ValueError('unknown scene comparison threshold')
        limits.update(thresholds)
    if any(not _finite_number(value) or value < 0 for value in limits.values()):
        raise ValueError('comparison thresholds must be finite and nonnegative')
    result = {'schema_version': 1, 'provenance': 'offline_geometry', 'execution_allowed': False,
              'comparison_scope': 'observed_geometry_only', 'unobserved_changes_excluded': False,
              'translation_m': None, 'normal_angle_deg': None, 'extent_change_m': None,
              'yaw_axis_angle_deg': None, 'observability_changed': False, 'objects_changed': False,
              'old_plan_invalidated': False, 'object_changes': [], 'reasons': [], 'thresholds': limits}
    a, b = previous.get('support_plane'), current.get('support_plane')
    if a is None or b is None:
        result['old_plan_invalidated'] = True
        result['reasons'].append('support_plane_unavailable')
        return result
    result['translation_m'] = float(np.linalg.norm(np.asarray(b['center_torso'])-a['center_torso']))
    dot = np.dot(_unit_vector(a['normal_torso'], 'normal'), _unit_vector(b['normal_torso'], 'normal'))
    result['normal_angle_deg'] = float(np.degrees(np.arccos(np.clip(dot, -1., 1.))))
    result['extent_change_m'] = float(np.max(np.abs(np.asarray(b['observed_extent_m'])-a['observed_extent_m'])))
    dot = np.dot(_unit_vector(a['axes_torso'][0], 'axis'), _unit_vector(b['axes_torso'][0], 'axis'))
    result['yaw_axis_angle_deg'] = float(np.degrees(np.arccos(np.clip(abs(dot), 0., 1.))))
    for key in ('translation_m', 'normal_angle_deg', 'extent_change_m', 'yaw_axis_angle_deg'):
        if result[key] > limits[key]:
            result['reasons'].append(f'{key}_exceeds_threshold')
    ra, rb = previous.get('registration', {}), current.get('registration', {})
    result['observability_changed'] = any(ra.get(key) != rb.get(key) for key in ('observability', 'symmetry', 'heading_source', 'assumptions', 'warnings'))
    if result['observability_changed']:
        result['reasons'].append('observability_changed')
    oa, ob = previous.get('objects', []), current.get('objects', [])
    changed = len(oa) != len(ob)
    old_by_id = {obj['id']: obj for obj in oa}
    new_by_id = {obj['id']: obj for obj in ob}
    if set(old_by_id) != set(new_by_id):
        changed = True
    for identifier in sorted(set(old_by_id) & set(new_by_id)):
        old, new = old_by_id[identifier], new_by_id[identifier]
        displacement = float(np.linalg.norm(np.asarray(new['center'])-old['center']))
        # Box-axis order has no physical meaning; side lengths are compared as a set.
        size_change = float(np.max(np.abs(np.sort(new['size'])-np.sort(old['size']))))
        geometry_change = _box_geometry_change(old['box'], new['box']) if old.get('box') and new.get('box') else None
        object_changed = (displacement > limits['object_translation_m'] or size_change > limits['object_size_change_m']
                          or geometry_change is None or geometry_change > limits['object_box_geometry_change_m'])
        result['object_changes'].append({'id': identifier, 'center_displacement_m': displacement,
                                         'size_change_m': size_change, 'box_geometry_change_m': geometry_change,
                                         'changed': bool(object_changed), 'orientation_fully_observable': False})
        changed = changed or object_changed
    result['objects_changed'] = bool(changed)
    if changed:
        result['reasons'].append('observed_objects_changed')
    result['old_plan_invalidated'] = bool(result['reasons'])
    return result
