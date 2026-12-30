"""Fit a known upright cube in coordinates where the measured belt is z=0."""
import math

import numpy as np


def _square_at_yaw(top_xy, side_xy, edge, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    top = top_xy @ rotation
    sides = side_xy @ rotation
    low, high = np.quantile(top, [.02, .98], axis=0)
    center = (low + high) / 2
    half = edge / 2
    anchored = [False, False]
    # A vertical face supplies an edge coordinate independently of any
    # missing top pixels. It must extend along the edge, not just hit a corner.
    for axis in range(2):
        delta = sides[:, axis] - center[axis]
        near = np.abs(np.abs(delta) - half) <= .13 * edge
        positive = near & (delta > 0.)
        negative = near & (delta < 0.)
        face, sign = (positive, 1.) if positive.sum() >= negative.sum() else (negative, -1.)
        if face.sum() >= max(10, .13 * len(sides)):
            cross_span = np.ptp(np.quantile(sides[face, 1-axis], [.05, .95]))
            if cross_span >= .45 * edge:
                center[axis] = np.median(sides[face, axis]) - sign * half
                anchored[axis] = True
    side_error = np.abs(np.abs(sides - center) - half).min(axis=1)
    top_outside = np.maximum(np.abs(top - center) - half, 0.).max(axis=1)
    cost = np.minimum(side_error, .16 * edge).mean() + 3. * top_outside.mean()
    return cost, center @ rotation.T, rotation, high - low, anchored, side_error, top_outside


def _estimate(top, sides, edge, cfg):
    if len(top) < cfg['min_top_points'] or len(sides) < cfg['min_top_points']:
        raise ValueError('顶面或侧面有效深度不足')
    # Use a bounded sample for the orientation search; final edges use all
    # measured points. Equivalent square yaws differ by pi/2.
    sampled_top = top[::max(1, math.ceil(len(top) / 600)), :2]
    sampled_sides = sides[::max(1, math.ceil(len(sides) / 400)), :2]

    def best_angle(degrees):
        return min(degrees, key=lambda d: _square_at_yaw(sampled_top, sampled_sides,
                                                         edge, math.radians(d))[0])

    coarse = best_angle(range(-45, 45, 5))
    degrees = best_angle(range(coarse-2, coarse+3))
    yaw = (math.radians(degrees) + math.pi/4) % (math.pi/2) - math.pi/4
    _, center, rotation, spans, anchored, side_error, outside = _square_at_yaw(
        top[:, :2], sides[:, :2], edge, yaw)
    if not any(anchored) or any(not observed and span < .88*edge
                                for observed, span in zip(anchored, spans)):
        raise ValueError('缺少能在两个方向约束中心的边缘')
    if (min(spans) < cfg['measured_edge_min_visible_fraction']*edge
            or max(spans) > edge + cfg['measured_edge_max_footprint_excess_m']
            or np.quantile(side_error, .85) > .10*edge or np.quantile(outside, .98) > .07*edge):
        raise ValueError('可见顶面与侧边不符合方块尺寸')
    return center, rotation, yaw, spans, anchored


def _walls_confirm_upright(points, local_xy, edge, top_slope, cfg):
    # A tilted rigid cube tilts its side faces with its top. Measure each
    # visible face independently in the middle half of the object's height.
    # In square coordinates x(z) or y(z) has the opposite slope to top z(x,y).
    middle = (points[:, 2] >= .20*edge) & (points[:, 2] <= .74*edge)
    wall_slopes = []
    for axis in range(2):
        near = (middle & (np.abs(np.abs(local_xy[:, axis]) - edge/2) < .10*edge)
                & (np.abs(local_xy[:, 1-axis]) < .37*edge))
        positive = near & (local_xy[:, axis] > 0.)
        negative = near & (local_xy[:, axis] < 0.)
        mask = positive if positive.sum() > negative.sum() else negative
        if mask.sum() < cfg['min_top_points']:
            return False
        height = points[mask, 2]
        across = local_xy[mask, 1-axis]
        if (np.ptp(np.quantile(across, [.03, .97])) < .36*edge
                or np.ptp(np.quantile(height, [.03, .97])) < .40*edge):
            return False
        design = np.column_stack((height - edge/2, across, np.ones(len(height))))
        target = local_xy[mask, axis]
        plane, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        rms = float(np.sqrt(np.mean((design @ plane - target)**2)))
        if rank < 3 or abs(plane[1]) > .17 or rms > cfg['top_plane_residual_m']/2:
            return False
        wall_slopes.append(plane[0])

    wall_slopes = np.asarray(wall_slopes)
    max_slope = math.tan(cfg['top_normal_tilt_rad'])
    # Require substantially better agreement with vertical walls than with
    # walls perpendicular to the apparent slanted top. Close calls reobserve.
    measured = float(np.linalg.norm(wall_slopes))
    complementary_error = float(np.linalg.norm(wall_slopes + top_slope))
    return measured < max_slope and complementary_error > 1.5 * measured


def _check_top(points, center, rotation, edge, cfg):
    # Use interior cell medians across the observed top, independent of slab
    # selection. This prevents an oblique slice of a genuinely tilted surface
    # from passing just because the fitting template itself is horizontal.
    local = (points[:, :2] - center) @ rotation / edge
    cells = np.floor((local/.68 + .5) * 4).astype(int)
    interior = []
    for i in range(4):
        for j in range(4):
            cell = points[(cells[:, 0] == i) & (cells[:, 1] == j)]
            if len(cell) >= 3:
                interior.append(np.median(cell, axis=0))
    if len(interior) < 11:
        raise ValueError('方块顶面内部覆盖不足')
    interior = np.asarray(interior)
    origin = np.mean(interior[:, :2], axis=0)
    design = np.column_stack((interior[:, :2] - origin, np.ones(len(interior))))
    slope, _, rank, _ = np.linalg.lstsq(design, interior[:, 2], rcond=None)
    tilt = math.atan(math.hypot(*slope[:2]))
    rms = float(np.sqrt(np.mean((interior[:, 2] - design @ slope)**2)))
    if rank < 3 or rms > cfg['top_plane_residual_m']:
        raise ValueError('方块顶面内部深度与平放模型不符')
    if abs(slope[2] - edge) > cfg['measured_edge_height_tolerance_m']:
        raise ValueError('顶面离带高度与已知边长不符')
    wall_confirmation = False
    if tilt > cfg['top_normal_tilt_rad']:
        # A coherent oblique top is evidence in its own right. Only noisy
        # depth, still close to the expected height across the interior, may
        # use two independently visible upright walls to resolve this case.
        height_error = np.quantile(np.abs(interior[:, 2] - edge), .90)
        tolerance = cfg['measured_edge_height_tolerance_m']
        if rms > cfg['top_plane_residual_m']/6 and height_error <= tolerance:
            wall_confirmation = _walls_confirm_upright(points, local*edge, edge,
                                                        slope[:2] @ rotation, cfg)
        if not wall_confirmation:
            raise ValueError('方块顶面深度倾斜且侧面无法独立确认直立')
    return tilt, rms, wall_confirmation


def fit_upright_cube(local_points, *, edge_m, config):
    """Estimate a belt-local geometric center from top and vertical side evidence.

    Validate a measured size and height before using the upright model. Ambiguous
    centers raise ValueError so a caller can request another observation.
    """
    cfg = config['perception']
    edge = float(edge_m)
    points = np.asarray(local_points, dtype=float)
    lo, hi = cfg['edge_range_m']
    if not lo <= edge <= hi or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('方块边长或深度数据格式无效')
    if len(points) < cfg['min_points'] or not np.isfinite(points).all():
        raise ValueError('方块有效深度不足')
    heights = points[:, 2]
    tolerance = cfg['measured_edge_height_tolerance_m']
    if abs(np.quantile(heights, .85) - edge) > tolerance:
        raise ValueError('顶面离带高度与已知边长不符')
    top = points[(heights >= edge - 1.5*tolerance) & (heights <= edge + tolerance)]
    sides = points[(heights >= .20*edge) & (heights <= .74*edge)]
    center, rotation, yaw, spans, anchored = _estimate(top, sides, edge, cfg)
    tilt, rms, walls_upright = _check_top(points, center, rotation, edge, cfg)

    # Perturb the side height interval and tighten the top slab. An edge
    # defined by depth holes or a slanted strip tends to move with the slice.
    inner_top = top[np.abs(top[:, 2] - edge) <= tolerance]
    inner_sides = sides[(sides[:, 2] >= .29*edge) & (sides[:, 2] <= .64*edge)]
    other_center, _, _, _, _ = _estimate(inner_top, inner_sides, edge, cfg)
    spread = float(np.linalg.norm(other_center - center))
    if spread > cfg['top_plane_residual_m']:
        raise ValueError('改变深度取样后方块中心不稳定')
    top_local = (top[:, :2] - center) @ rotation / edge
    bins = np.floor((top_local + .5)*6).astype(int)
    inside = ((bins >= 0) & (bins < 6)).all(axis=1)
    coverage = len(np.unique(bins[inside], axis=0))/36
    if coverage < cfg['minimum_top_coverage']:
        raise ValueError('可见顶面覆盖不足')
    return dict(center_m=[float(center[0]), float(center[1]), edge/2], edge_m=edge,
                yaw_rad=yaw, top_z_m=edge, top_points=len(top), top_coverage=coverage,
                visible_top_span_m=spans.tolist(), edge_source='measured',
                center_slice_shift_m=spread, side_anchored_axes=anchored,
                interior_tilt_rad=tilt, interior_plane_rms_m=rms, upright_walls_confirmed=walls_upright)
