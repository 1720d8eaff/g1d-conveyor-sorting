"""Estimate a cube center in a single, already associated RGB-D frame."""
from __future__ import annotations

from copy import deepcopy
import math
import time

import numpy as np


# The green samples supplied here cover only the target's nearby visible belt.
# A camera-depth gap may cut that patch short even while the 5 cm cube is on
# the belt. Permit a bounded extrapolation from its observed support hull;
# retain the actual (unextended) hull distances in every diagnostic.
MAX_LOCAL_SUPPORT_EXTENSION_M = .02


def support_evidence_accepted(geometry):
    """Validate an honest observed or bounded local-support claim.

    This is still image evidence, not a measured physical conveyor boundary.
    A raw ``full_footprint_within_observed_hull=False`` must never be silently
    relabelled as full support merely because the center is visible.
    """
    if not isinstance(geometry, dict):
        return False
    if geometry.get('full_footprint_within_observed_hull') is True:
        return True
    if geometry.get('full_footprint_within_bounded_support_extension') is not True:
        return False
    distances = geometry.get('footprint_hull_corner_distances_m')
    center_distance = geometry.get('observed_hull_center_distance_m')
    limit = geometry.get('bounded_support_extension_limit_m')
    required = geometry.get('bounded_support_extension_required_m')
    area = geometry.get('observed_hull_area_m2')
    fit = geometry.get('fit')
    edge = fit.get('edge_m') if isinstance(fit, dict) else None
    if (not isinstance(distances, list) or len(distances) != 4
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in distances)
            or type(center_distance) not in (int, float) or not math.isfinite(center_distance)
            or type(limit) not in (int, float) or not math.isfinite(limit)
            or type(required) not in (int, float) or not math.isfinite(required)
            or type(area) not in (int, float) or not math.isfinite(area)
            or type(edge) not in (int, float) or not math.isfinite(edge) or edge <= 0.
            or limit != MAX_LOCAL_SUPPORT_EXTENSION_M
            or geometry.get('support_semantics') !=
               'footprint_within_2cm_extension_of_observed_local_green_hull'):
        return False
    return (center_distance >= 0. and -limit <= min(distances) < 0.
            and math.isclose(required, -min(distances), abs_tol=1e-9)
            and area >= 2.*edge*edge)


def _points(value, name):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError(name+' must be finite N-by-3 camera points')
    return points


def _top_slab_diagnostic(local_points, config):
    """Small metrics for a rejected tilt frame; never authorizes a fit."""
    cfg = config['perception']
    if len(local_points) < 3:
        return dict(point_count=len(local_points))
    top_z = float(np.quantile(local_points[:, 2], .85))
    slab = local_points[np.abs(local_points[:, 2]-top_z) <= cfg['top_slab_m']]
    result = dict(point_count=len(local_points), top_slab_count=len(slab),
                  top_quantile_z_m=top_z)
    if len(slab) >= 3:
        design = np.column_stack((slab[:, :2], np.ones(len(slab))))
        plane = np.linalg.lstsq(design, slab[:, 2], rcond=None)[0]
        residual = design@plane-slab[:, 2]
        result.update(top_slab_raw_tilt_rad=math.atan(float(np.linalg.norm(plane[:2]))),
                      top_slab_raw_rms_m=float(np.sqrt(np.mean(residual**2))),
                      top_slab_height_p10_p90_m=np.quantile(slab[:, 2], [.1, .9]).tolist())
    return result


def _refined_support_plane(support, original_normal):
    """Independent same-frame green-plane check used only after tilt failure."""
    center = np.mean(support, axis=0)
    centered = support-center
    covariance = centered.T@centered/len(centered)
    values, vectors = np.linalg.eigh(covariance)
    refined = vectors[:, 0]
    if float(refined@original_normal) < 0.:
        refined = -refined
    angle = math.acos(float(np.clip(refined@original_normal, -1., 1.)))
    rms = math.sqrt(max(0., float(values[0])))
    spans = np.sqrt(np.maximum(values[1:], 0.)).tolist()
    diagnostic = dict(normal_camera=refined.tolist(),
                      plane_offset_m=-float(refined@center),
                      difference_from_local_fit_rad=angle,
                      plane_rms_m=rms, planar_spreads_m=spans)
    # A narrow strip cannot establish a stable new normal; a large angular
    # jump or rough surface is not a reliable belt-plane correction.
    diagnostic['reliable'] = (angle <= .18 and rms <= .003
                              and spans[0] >= .015 and spans[1] >= .03)
    accepted = angle >= .02 and diagnostic['reliable']
    return diagnostic, accepted


def cube_geometry_shadow(*, target_points, support_points, normal, plane_offset,
                         visible_centroid, color, config, target_interior_points=None,
                         _allow_support_normal_retry=True, _upright_edge_m=None):
    """Estimate geometry for a target selected upstream; fail if its center is ambiguous.

    Inputs must come from one already uniquely associated target frame. Support
    points are the observed local green plane inliers. Their hull bridges the
    naturally occluded area under the cube; it is not a physical belt boundary.
    A bounded 2 cm footprint extension is explicit and never called full
    observed support. A rejected tilt first tries the original fitter on
    interior RGB pixels and a refitted belt plane. Only then may a cube of
    measured size use its visible sides to locate the center.
    """
    started = time.perf_counter()
    result = dict(schema_version=1, status='unavailable', diagnostic_only=True,
                  execution_allowed=False, active_target_unchanged=True,
                  physical_geometry_verified=False, frame_id='color_optical_frame',
                  position_definition='cube_geometric_center_shadow_not_active_target',
                  method='existing_cube_top_fit_with_local_observed_green_hull',
                  geometric_center_camera_m=None, full_footprint_within_observed_hull=False,
                  full_footprint_within_bounded_support_extension=False,
                  support_semantics='footprint_inside_observed_convex_hull_not_dense_or_physical_support')
    try:
        import cv2
        from .conveyor_manual_cube import _cube_module
        points = _points(target_points, 'target_points')
        support = _points(support_points, 'support_points')
        interior = (_points(target_interior_points, 'target_interior_points')
                    if target_interior_points is not None else None)
        normal = np.asarray(normal, dtype=float)
        centroid = np.asarray(visible_centroid, dtype=float)
        if (normal.shape != (3,) or centroid.shape != (3,)
                or not np.isfinite(normal).all() or not np.isfinite(centroid).all()
                or abs(float(np.linalg.norm(normal))-1.) > 1e-6
                or isinstance(plane_offset, bool) or not math.isfinite(float(plane_offset))):
            raise ValueError('invalid accepted plane or visible centroid')
        if len(support) < 3:
            raise ValueError('insufficient observed green support points')
        result.update(visible_centroid_camera_m=centroid.tolist(),
                      target_point_count=len(points), observed_green_point_count=len(support))
        origin = centroid-normal*(float(centroid@normal)+float(plane_offset))
        first = np.cross(normal, np.eye(3)[int(np.argmin(np.abs(normal)))])
        first /= np.linalg.norm(first)
        axes = np.column_stack((first, np.cross(normal, first), normal))
        local_support = (support-origin)@axes
        hull = cv2.convexHull(local_support[:, :2].astype(np.float32))
        if len(hull) < 3 or float(cv2.contourArea(hull)) <= 1e-10:
            raise ValueError('observed green support hull has no area')
        low, high = local_support[:, :2].min(axis=0), local_support[:, :2].max(axis=0)
        result.update(observed_support_bounds_local_m=[low.tolist(), high.tolist()],
                      support_normal_camera=normal.tolist(),
                      support_plane_offset_m=float(plane_offset))
        # The original fitter needs a rectangular domain. This rectangle is
        # only the observed hull's bound; the stricter hull test follows below.
        table = dict(top_z_m=0., center_xyz_m=[*((low+high)/2), -.005],
                     size_xyz_m=[*(high-low), .01], yaw_rad=0.)
        fitter = _cube_module()
        expanded_table = dict(table)
        # The legacy fitter's table guard runs before it reports its measured
        # top. Give that guard room to finish, then apply the explicit local
        # green-hull evidence check below. This does not move the fitted cube.
        expanded_table['size_xyz_m'] = [float(v+2*MAX_LOCAL_SUPPORT_EXTENSION_M)
                                        for v in table['size_xyz_m'][:2]]+[.01]

        def fit_local(local_points):
            constrained_fit = None
            if _upright_edge_m is not None:
                from .conveyor_upright_cube import fit_upright_cube
                constrained_fit = fit_upright_cube(local_points, edge_m=_upright_edge_m, config=config)
                constrained_fit['color'] = color

            def validated(bounds):
                geometry = dict(work_table=bounds)
                if constrained_fit is None:
                    return fitter.fit_cube(local_points, color, deepcopy(config), geometry)
                return fitter.validate_cube(constrained_fit, config, geometry)

            try:
                return validated(table), False
            except ValueError as exc:
                if str(exc) != 'cube footprint outside modeled table':
                    raise
                return validated(expanded_table), True

        local_points = (points-origin)@axes
        try:
            fit, table_retry = fit_local(local_points)
        except ValueError as exc:
            if _upright_edge_m is not None or str(exc) != 'top is tilted: v1 expects a cube resting flat':
                raise
            result['rejected_top_slab_diagnostic'] = _top_slab_diagnostic(local_points, config)
            interior_error = exc
            interior_recovered = False
            if interior is not None and len(interior) >= config['perception']['min_points']:
                local_interior = (interior-origin)@axes
                result['interior_top_slab_diagnostic'] = _top_slab_diagnostic(local_interior, config)
                try:
                    fit, table_retry = fit_local(local_interior)
                except ValueError as rejected_interior:
                    interior_error = rejected_interior
                else:
                    interior_recovered = True
                    result.update(top_edge_retry=True, top_edge_retry_input_points=len(points),
                                  top_edge_retry_interior_points=len(interior),
                                  original_fit_error=str(exc))
            if not interior_recovered:
                if _allow_support_normal_retry:
                    refined, usable = _refined_support_plane(support, normal)
                    result['same_frame_support_plane_refit'] = refined
                    if usable:
                        rescued = cube_geometry_shadow(target_points=points,
                            target_interior_points=interior, support_points=support,
                            normal=np.asarray(refined['normal_camera']),
                            plane_offset=refined['plane_offset_m'],
                            visible_centroid=centroid, color=color, config=config,
                            _allow_support_normal_retry=False)
                        if rescued['status'] == 'available':
                            rescued.update(support_normal_retry=True,
                                previous_support_normal_camera=normal.tolist(),
                                support_plane_refit=refined,
                                original_fit_error=str(exc))
                            return rescued
                        result['support_normal_retry_rejection'] = (
                            rescued.get('diagnostic_error') or rescued.get('reason'))
                    edge = config.get('measured_cube_edges_m', {}).get(color)
                    if (edge is not None and refined['reliable']
                            and result.get('support_normal_retry_rejection') != 'cube_footprint_outside_observed_support'):
                        upright = cube_geometry_shadow(
                            target_points=points, support_points=support,
                            normal=refined['normal_camera'], plane_offset=refined['plane_offset_m'],
                            visible_centroid=centroid, color=color, config=config,
                            _allow_support_normal_retry=False, _upright_edge_m=edge)
                        if upright['status'] == 'available':
                            upright.update(method='belt_parallel_measured_square', upright_square_retry=True,
                                           original_fit_error=str(exc), support_plane_refit=refined,
                                           rejected_top_slab_diagnostic=result['rejected_top_slab_diagnostic'])
                            return upright
                        result['upright_square_rejection'] = upright.get('diagnostic_error') or upright['reason']
                raise interior_error
        if table_retry:
            result['local_support_table_retry'] = True
        result['fit'] = deepcopy(fit)
        fit_transform = np.eye(4)
        fit_transform[:3, :3], fit_transform[:3, 3] = axes, origin
        result.update(fit_frame_id='local_support_plane',
                      T_camera_fit_frame=fit_transform.tolist())
        local_center = np.asarray(fit['center_m'], dtype=float)
        half, yaw = float(fit['edge_m'])/2., float(fit['yaw_rad'])
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                             [math.sin(yaw), math.cos(yaw)]])
        corners = np.array([[-half,-half], [-half,half], [half,half], [half,-half]])@rotation.T+local_center[:2]
        distances = [float(cv2.pointPolygonTest(hull, tuple(float(v) for v in corner), True))
                     for corner in corners]
        center_distance = float(cv2.pointPolygonTest(
            hull, tuple(float(v) for v in local_center[:2]), True))
        full_inside = min(distances) >= 0.
        hull_area = float(cv2.contourArea(hull))
        bounded_inside = (not full_inside and center_distance >= 0.
                          and min(distances) >= -MAX_LOCAL_SUPPORT_EXTENSION_M
                          and hull_area >= 2.*float(fit['edge_m'])**2)
        result.update(footprint_hull_corner_distances_m=distances,
                      observed_hull_center_distance_m=center_distance,
                      bounded_support_extension_limit_m=MAX_LOCAL_SUPPORT_EXTENSION_M,
                      observed_hull_area_m2=hull_area,
                      full_footprint_within_observed_hull=full_inside,
                      full_footprint_within_bounded_support_extension=bounded_inside,
                      bounded_support_extension_required_m=max(0., -min(distances)))
        if not (full_inside or bounded_inside):
            result['reason'] = 'cube_footprint_outside_observed_support'
            return result
        center = origin+axes@local_center
        top = origin+axes@np.array([local_center[0],local_center[1],fit['top_z_m']])
        result.update(status='available', reason=('top_fit_and_observed_footprint_supported'
                      if full_inside else 'top_fit_and_bounded_local_support_extension'),
                      geometric_center_camera_m=center.tolist(),
                      top_center_camera_m=top.tolist(),
                      geometric_minus_visible_centroid_m=(center-centroid).tolist(),
                      support_semantics=('footprint_inside_observed_convex_hull_not_dense_or_physical_support'
                          if full_inside else 'footprint_within_2cm_extension_of_observed_local_green_hull'))
    except Exception as exc:
        # This is deliberately a non-authoritative side calculation. Even an
        # optional dependency failure must not remove an existing active target.
        result.update(status='unavailable', reason='cube_shadow_fit_unavailable',
                      diagnostic_error=f'{type(exc).__name__}: {exc}')
    finally:
        result['processing_ms'] = (time.perf_counter()-started)*1000.
    return result
