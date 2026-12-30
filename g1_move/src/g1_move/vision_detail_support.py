"""Bounded, same-frame point recovery and per-object local support evidence.

This optional vision-only analysis never edits baseline objects, chooses a model,
uses expected object dimensions, fills missing depth, or opens hardware I/O.
"""
from __future__ import annotations

from copy import deepcopy
import math
import numpy as np


_RECOVERY_RADIUS = .006
_VOXEL = .002
_PLANE_DISTANCE = .003


def _voxel_observations(points, size=_VOXEL):
    """Keep a real observation per cell, rather than synthesising a centroid."""
    if not len(points):
        return np.empty((0, 3), dtype=float)
    _, indices = np.unique(np.floor(points / size).astype(np.int64), axis=0,
                           return_index=True)
    return points[np.sort(indices)].copy()


def _fit_plane(points):
    center = np.mean(points, axis=0)
    _, _, vectors = np.linalg.svd(points - center, full_matrices=False)
    normal = vectors[-1]
    if normal[2] < 0:
        normal = -normal
    return normal, -float(center @ normal)


def _patch_consistency(points, center_xy):
    """Compare independently fitted surface patches at the target center.

    A thin diagonal RANSAC band can bridge two horizontal steps with a tiny
    global residual. Independent quadrants retain the true local slopes and
    extrapolate different center heights, exposing that otherwise hidden gap.
    Regression uncertainty grows when a patch is narrow or far from the target.
    """
    relative = points[:, :2] - center_xy
    quadrant = (relative[:, 0] >= 0).astype(int) + 2 * (relative[:, 1] >= 0)
    patches = []
    for index in range(4):
        patch = points[quadrant == index]
        if len(patch) < 24 or np.min(np.ptp(patch[:, :2], axis=0)) < .012:
            continue
        xy = patch[:, :2] - center_xy
        design = np.c_[xy, np.ones(len(patch))]
        coefficients, _, rank, _ = np.linalg.lstsq(design, patch[:, 2], rcond=None)
        if rank != 3:
            continue
        residual = patch[:, 2] - design @ coefficients
        variance = float(residual @ residual) / max(1, len(patch)-3)
        covariance = variance * np.linalg.inv(design.T @ design)
        patches.append({'height_m': float(coefficients[2]),
                        'standard_error_m': float(np.sqrt(max(0, covariance[2, 2]))),
                        'point_count': len(patch)})
    inconsistent = []
    for index, first in enumerate(patches):
        for second in patches[index+1:]:
            difference = abs(first['height_m'] - second['height_m'])
            uncertainty = 3 * math.hypot(first['standard_error_m'], second['standard_error_m'])
            # Four millimetres is an observation-consistency bound, not a claim
            # of depth accuracy. Large fit uncertainty cannot prove continuity.
            if difference > .004 + uncertainty:
                inconsistent.append(difference)
    sufficient = len(patches) >= 3 and max((p['standard_error_m'] for p in patches), default=1.) <= .002
    return {'consistent': sufficient and not inconsistent, 'patch_count': len(patches),
            'regional_evidence_sufficient': sufficient,
            'patch_center_heights_mm': [round(p['height_m']*1000, 3) for p in patches],
            'patch_center_standard_errors_mm': [round(p['standard_error_m']*1000, 3) for p in patches],
            'maximum_inconsistent_gap_mm': round(max(inconsistent, default=0)*1000, 3)}


def _plane_candidates(points, center_xy, diagnostics=None, footprint_xy=None):
    """Extract a few local horizontal surfaces with deterministic bounded RANSAC."""
    from scipy.spatial import ConvexHull, QhullError
    rng = np.random.default_rng(24)
    remaining = points
    candidates = []
    for _ in range(4):
        if len(remaining) < 45:
            break
        triples = remaining[rng.integers(0, len(remaining), (64, 3))]
        normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
        length = np.linalg.norm(normals, axis=1)
        valid = length > 1e-9
        normals[valid] /= length[valid, None]
        normals[normals[:, 2] < 0] *= -1
        valid &= normals[:, 2] >= .94
        normals = normals[valid]
        if not len(normals):
            break
        offsets = -np.sum(triples[valid, 0] * normals, axis=1)
        residual = np.abs(remaining @ normals.T + offsets)
        counts = np.sum(residual <= _PLANE_DISTANCE, axis=0)
        winner = int(np.argmax(counts))
        inlier = residual[:, winner] <= _PLANE_DISTANCE
        if int(inlier.sum()) < 45:
            break
        fitted = remaining[inlier]
        normal, offset = _fit_plane(fitted)
        if normal[2] < .94:
            break
        inlier = np.abs(remaining @ normal + offset) <= _PLANE_DISTANCE
        fitted = remaining[inlier]
        # Reserve the sensor-noise band around an extracted surface so
        # RANSAC cannot turn its residual tail into another parallel plane.
        # Only the tighter 3 mm inliers participate in the fitted plane.
        remaining = remaining[np.abs(remaining @ normal + offset) > .006]
        if len(fitted) < 45:
            continue
        normal, offset = _fit_plane(fitted)
        try:
            hull = ConvexHull(fitted[:, :2])
            # The target's footprint must be locally bracketed by this surface.
            # A remote rail or one isolated strip is not a second support plane.
            gap = float(np.max(hull.equations[:, :2] @ center_xy + hull.equations[:, 2]))
            area = float(hull.volume)
            footprint_gap = (float(np.max(hull.equations[:, :2] @ footprint_xy.T + hull.equations[:, 2, None]))
                             if footprint_xy is not None else gap)
        except QhullError:
            continue
        # The observed footprint must be bracketed too: center-only coverage
        # can incorrectly certify a block straddling the edge of a step.
        if gap > .015 or footprint_gap > .003 or area < .001:
            continue
        # A convex hull can bridge sparse outliers on the far side of a rail.
        # Require substantial evidence on two opposite direction pairs; a
        # strip on only one side does not establish support under the target.
        relative = fitted[:, :2] - center_xy
        sectors = ((np.arctan2(relative[:, 1], relative[:, 0]) + np.pi) / (np.pi / 4)).astype(int) % 8
        counts = np.bincount(sectors, minlength=8)
        occupied = counts >= max(12, .05 * len(fitted))
        if np.count_nonzero(occupied[:4] & occupied[4:]) < 2:
            continue
        consistency = _patch_consistency(fitted, center_xy)
        if not consistency['consistent']:
            if diagnostics is not None:
                diagnostics.setdefault('rejected_inconsistent_surfaces', []).append(consistency)
            continue
        candidates.append({'points': fitted, 'normal': normal, 'offset': offset,
                           'hull_gap_m': gap, 'area_m2': area,
                           'patch_consistency': consistency})
    # Join only locally adjacent, mutually coplanar observed fragments. This
    # handles RANSAC splitting depth noise without collapsing genuine tiers.
    from scipy.spatial import cKDTree
    groups = []
    for candidate in candidates:
        merged = False
        for group in groups:
            n, d = group['normal'], group['offset']
            nc, dc = candidate['normal'], candidate['offset']
            height = lambda nn, dd: -(center_xy @ nn[:2] + dd) / nn[2]
            if n @ nc < math.cos(math.radians(6)) or abs(height(n, d) - height(nc, dc)) > .006:
                continue
            if np.quantile(np.abs(candidate['points'] @ n + d), .75) > .008:
                continue
            nearest = cKDTree(group['points'][:, :2]).query(candidate['points'][:, :2], k=1)[0]
            if float(np.median(nearest)) > .008:
                continue
            union = np.concatenate((group['points'], candidate['points']))
            nu, du = _fit_plane(union)
            if np.quantile(np.abs(union @ nu + du), .9) > .005:
                continue
            consistency = _patch_consistency(union, center_xy)
            if not consistency['consistent']:
                continue
            group.update(points=union, normal=nu, offset=du, patch_consistency=consistency,
                         merged_fragments=group.get('merged_fragments', 1) + 1)
            merged = True
            break
        if not merged:
            groups.append(candidate.copy())
    return groups


def _local_support(points, seed, object_bounds):
    lo, hi = np.quantile(seed[:, :2], [.02, .98], axis=0)
    center_xy = (lo + hi) / 2
    outer = np.all((points[:, :2] >= lo - .065) & (points[:, :2] <= hi + .065), axis=1)
    inner = np.all((points[:, :2] >= lo - .008) & (points[:, :2] <= hi + .008), axis=1)
    local = points[outer & ~inner]
    # Every baseline object has its own exclusion footprint. A neighbouring
    # block's top must not become this object's table support candidate.
    keep = np.ones(len(local), dtype=bool)
    for other_lo, other_hi in object_bounds:
        keep &= ~np.all((local[:, :2] >= other_lo - .005) &
                        (local[:, :2] <= other_hi + .005), axis=1)
    local = _voxel_observations(local[keep], .004)
    if len(local) > 2500:
        local = local[np.linspace(0, len(local)-1, 2500, dtype=int)]
    diagnostic = {'ring_point_count': len(local), 'ring_outer_margin_mm': 65,
                  'ring_inner_margin_mm': 8, 'plane_tolerance_mm': 3,
                  'plane_merge_resolution_mm': 6,
                  'normal_reference': 'torso_z_inherited_unverified_extrinsics'}
    if len(local) < 60:
        return None, {'candidate_count': 0}, {**diagnostic, 'support_reason': 'local_support_points_insufficient',
                                                   'reason': '物体周围可用桌面点不足，未确定局部支撑面'}
    footprint = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]])
    surfaces = _plane_candidates(local, center_xy, diagnostic, footprint)
    eligible = []
    for surface in surfaces:
        heights = seed @ surface['normal'] + surface['offset']
        # No model size enters this criterion: it only associates a surface
        # underneath the observed cluster and rejects a plane above it.
        if float(np.quantile(heights, .05)) >= .004 and float(np.median(heights)) <= .3:
            eligible.append(surface)
    context = {'candidate_count': len(eligible)}
    diagnostic['reason'] = ('已用物体周围实测点确定局部支撑面' if len(eligible) == 1 else
                            '物体周围仍存在多个可解释支撑面，暂不进行尺寸匹配' if eligible else
                            '物体周围未观察到足够明确的承载面')
    diagnostic.update(candidate_heights_m=[round(float(-(center_xy @ s['normal'][:2] + s['offset']) / s['normal'][2]), 6)
                                            for s in eligible],
                      support_reason='unique_local_support' if len(eligible) == 1 else
                                     'local_support_ambiguous' if eligible else 'local_support_not_observed')
    if len(eligible) != 1:
        rejected = diagnostic.get('rejected_inconsistent_surfaces', [])
        if not eligible and rejected:
            discontinuous = any(item['maximum_inconsistent_gap_mm'] > 0 for item in rejected)
            diagnostic.update(support_reason='local_support_discontinuous' if discontinuous else 'local_support_regional_evidence_insufficient',
                              reason='局部平面各区域的高度不一致，可能存在台阶或多层承载面；未确定支撑面' if discontinuous else
                                     '局部平面缺少足够的独立区域观测，尚不能确认承载面连续')
        return None, context, diagnostic
    surface = eligible[0]
    normal, offset, fitted = surface['normal'], surface['offset'], surface['points']
    x = np.array([1., 0., 0.]); x -= (x @ normal) * normal; x /= np.linalg.norm(x)
    axes = np.array([x, np.cross(normal, x), normal])
    center = fitted.mean(axis=0)
    rmse = float(np.sqrt(np.mean((fitted @ normal + offset)**2)))
    support = {'normal_torso': normal.tolist(), 'offset_m': float(offset),
               'axes_torso': axes.tolist(), 'center_torso': center.tolist(),
               'inlier_count': len(fitted), 'rmse_m': rmse,
               'provenance': 'same_frame_local_support_ring', 'verified': False}
    diagnostic.update(patch_consistency=surface['patch_consistency'], support_inlier_count=len(fitted), support_rmse_mm=round(rmse*1000, 3),
                      merged_fragments=surface.get('merged_fragments', 1))
    return support, context, diagnostic


def refine_objects(points_torso, objects, inverse_transform, intrinsics, image_shape, roi, *,
                   fit_local_support=True):
    """Return independent objects with denser observed points and local support.

    The camera arguments keep the common analysis contract; no projective or
    model-based extrusion is performed. Only source points within 6 mm of a
    uniquely nearest baseline cluster are recovered. Original IDs and baseline
    localization fields are preserved; downstream measurement must use
    ``points_torso``, not the baseline's padded collision ``size`` field.
    ``fit_local_support=False`` only recovers points; the caller must separately
    validate and apply its explicitly selected scene reference, without fallback.
    """
    from scipy.spatial import cKDTree
    points = np.asarray(points_torso, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('points_torso must be finite Nx3 observed points')
    copies = deepcopy(list(objects))
    if not copies:
        return copies
    seeds = [np.asarray(obj['points_torso'], dtype=float) for obj in copies]
    if any(seed.ndim != 2 or seed.shape[1] != 3 or not np.isfinite(seed).all() for seed in seeds):
        raise ValueError('object points must be finite Nx3 observed points')
    nonempty = [(index, seed) for index, seed in enumerate(seeds) if len(seed)]
    if not nonempty:
        for obj in copies:
            obj.update(points_torso=np.empty((0, 3)), support_plane=None,
                       support_context={'candidate_count': 0},
                       refinement={'support_reason': 'empty_object', 'dense_point_count': 0})
        return copies
    # A single nearest-neighbour index prevents assigning raw points twice.
    all_seed = np.concatenate([seed for _, seed in nonempty])
    owners = np.concatenate([np.full(len(seed), index, dtype=int) for index, seed in nonempty])
    distance, nearest = cKDTree(all_seed).query(points, k=1, distance_upper_bound=_RECOVERY_RADIUS)
    valid = np.isfinite(distance)
    assigned = np.full(len(points), -1, dtype=int)
    assigned[valid] = owners[nearest[valid]]
    bounds = [tuple(np.quantile(seed[:, :2], [.02, .98], axis=0)) for _, seed in nonempty]
    for index, (obj, seed) in enumerate(zip(copies, seeds)):
        if not len(seed):
            obj.update(points_torso=np.empty((0, 3)), support_plane=None,
                       support_context={'candidate_count': 0}, refinement={'support_reason': 'empty_object'})
            continue
        observed = _voxel_observations(points[assigned == index])
        if fit_local_support:
            support, context, diagnostic = _local_support(points, seed, bounds)
        else:
            support, context = None, {'candidate_count': None}
            diagnostic = {'local_support_search_performed': False,
                          'support_reason': 'scene_reference_selected',
                          'reason': '已恢复当前帧的密集实测点；由调用方核对用户指定的工作区参考面'}
        # A valid local support removes points belonging to the supporting
        # surface; it does not extrapolate the object's unobserved lower part.
        if support is not None:
            heights = observed @ np.asarray(support['normal_torso']) + support['offset_m']
            observed = observed[heights > .004]
        obj.update(points_torso=observed, support_plane=support, support_context=context,
                   refinement={**diagnostic, 'input_point_count': len(seed),
                               'dense_point_count': len(observed), 'voxel_size_mm': 2,
                               'recovery_radius_mm': 6, 'source': 'same_frame_observed_points',
                               'missing_surfaces_filled': False})
    return copies
