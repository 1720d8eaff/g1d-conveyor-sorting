"""Observe a plausible green conveyor patch in aligned RGB-D, without motion.

Only OpenCV and NumPy are used. No camera, network, ROS, robot calibration,
torso transform, table model, TCP, grasp offset, or trajectory is read/changed.
The result is a visible green planar patch, not conveyor identity, horizontal
orientation, complete edges, collision clearance, or authorization to move.
Freshness and consecutive distinct frames are the caller's responsibility.

Fixed observation limits (also returned in every report): OpenCV HSV H 35..100,
S >= 65, V >= 35; 5 px morphological closing groups color fragments but never
adds depth samples. Components need 400 original green pixels, 300 valid depth
pixels and 30% valid coverage, with depth 0.20..1.20 m. Deterministic 128-trial
RANSAC uses at most 6000 points and a 6 mm distance threshold; plane seeds need
20% support in the remaining component. Up to four planes
per color component are separated by depth; connected plane inliers define a
pixel convex hull. The original green/depth evidence inside that hull must
have at least 70% plane inliers and <= 3.5 mm inlier RMS. No hull pixel supplies
synthetic depth. Visible in-plane 2..98 percentile extents
need long >= 0.25 m, short 0.06..0.45 m, area >= 0.015 m2, aspect >= 1.7.
These deliberately broad patch limits are not measured physical belt bounds.
Multiple qualifying components remain ambiguous, including coplanar ones.
"""
from __future__ import annotations

import cv2
import numpy as np


LIMITS = {
    "hsv_lower": [35, 65, 35], "hsv_upper": [100, 255, 255],
    "closing_kernel_px": 5, "min_green_pixels": 400,
    "depth_range_m": [.20, 1.20], "min_valid_depth_points": 300,
    "min_valid_depth_fraction": .30, "max_fitting_points": 6000,
    "ransac_trials": 128, "max_planes_per_color_component": 4, "plane_distance_m": .006,
    "min_plane_seed_fraction": .20,
    "min_plane_inlier_fraction": .70, "max_plane_rms_m": .0035,
    "extent_quantiles": [.02, .98], "min_long_extent_m": .25,
    "short_extent_range_m": [.06, .45], "min_observed_area_m2": .015,
    "min_aspect_ratio": 1.7,
}


def _report(status, reason, candidates=None):
    return {"status": status, "reason": reason, "candidates": candidates or [],
            "frame_id": "color_optical_frame", "execution_allowed": False,
            "limits": {key: list(value) if isinstance(value, list) else value
                       for key, value in LIMITS.items()}}


def _inputs(bgr, depth_m, intrinsics):
    bgr, depth = np.asarray(bgr), np.asarray(depth_m)
    if (bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3
            or min(bgr.shape[:2]) < 1):
        raise ValueError("color_must_be_nonempty_uint8_bgr")
    if depth.shape != bgr.shape[:2] or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError("depth_must_be_aligned_floating_point_metres")
    if not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError("depth_contains_nonfinite_or_negative_values")
    if not isinstance(intrinsics, dict):
        raise ValueError("intrinsics_must_be_a_dictionary")
    values = [intrinsics.get(key) for key in ("fx", "fy", "ppx", "ppy")]
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
           for value in values):
        raise ValueError("missing_or_invalid_intrinsic")
    fx, fy, cx, cy = [float(value) for value in values]
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError("invalid_focal_length_or_principal_point")
    # Omitted coefficients mean the caller supplies rectified aligned pixels.
    coeffs = np.asarray(intrinsics.get("coeffs", [0.] * 5), dtype=float)
    if coeffs.ndim != 1 or not np.isfinite(coeffs).all() or np.any(np.abs(coeffs) > 1e-10):
        raise ValueError("nonzero_or_invalid_distortion_requires_rectification")
    return bgr, depth, (fx, fy, cx, cy)


def _least_squares_plane(points):
    center = points.mean(axis=0)
    centered = points - center
    values, axes = np.linalg.eigh(centered.T @ centered / len(points))
    if values[1] <= 1e-10:
        return None
    normal = axes[:, 0]
    if normal @ center > 0:
        normal = -normal  # Face the camera; no gravity/torso assumption.
    return normal, -float(normal @ center)


def _plane(points):
    rng = np.random.default_rng(0)
    if len(points) > LIMITS["max_fitting_points"]:
        points = points[rng.choice(len(points), LIMITS["max_fitting_points"], replace=False)]
    best, best_count = None, 0
    for _ in range(LIMITS["ransac_trials"]):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length <= 1e-10:
            continue
        normal /= length
        residual = np.abs(np.einsum("ij,j->i", points - a, normal))
        inliers = residual <= LIMITS["plane_distance_m"]
        count = int(inliers.sum())
        if count > best_count:
            best, best_count = inliers, count
    if best is None or best_count < LIMITS["min_valid_depth_points"]:
        return None
    for _ in range(3):
        fitted = _least_squares_plane(points[best])
        if fitted is None:
            return None
        normal, offset = fitted
        residual = np.abs(np.einsum("ij,j->i", points, normal) + offset)
        best = residual <= LIMITS["plane_distance_m"]
        if int(best.sum()) < LIMITS["min_valid_depth_points"]:
            return None
    return points[best], normal, offset, float(np.sqrt(np.mean(residual[best] ** 2))), len(points)


def _surface_masks(depth, camera, color_mask):
    """Separate metric planes even when belt and clutter touch in color space."""
    v, u = np.where(color_mask & (depth >= LIMITS["depth_range_m"][0])
                    & (depth <= LIMITS["depth_range_m"][1]))
    fx, fy, cx, cy = camera
    z = depth[v, u].astype(np.float64)
    points = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    active = np.ones(len(points), dtype=bool)
    masks = []
    kernel = np.ones((LIMITS["closing_kernel_px"],) * 2, np.uint8)
    for _ in range(LIMITS["max_planes_per_color_component"]):
        if int(active.sum()) < LIMITS["min_valid_depth_points"]:
            return masks, False
        fitted = _plane(points[active])
        if fitted is None:
            return masks, False
        inliers, normal, offset, _, sample_count = fitted
        if len(inliers) / sample_count < LIMITS["min_plane_seed_fraction"]:
            return masks, False
        on_plane = active & (np.abs(np.einsum("ij,j->i", points, normal) + offset)
                             <= LIMITS["plane_distance_m"])
        active[on_plane] = False
        projected = np.zeros(depth.shape, dtype=np.uint8)
        projected[v[on_plane], u[on_plane]] = 255
        grouped = cv2.morphologyEx(projected, cv2.MORPH_CLOSE, kernel)
        count, labels, _, _ = cv2.connectedComponentsWithStats(grouped)
        for index in range(1, count):
            rows, cols = np.where((labels == index) & (projected > 0))
            if len(rows) < LIMITS["min_valid_depth_points"]:
                continue
            hull = cv2.convexHull(np.column_stack((cols, rows)).astype(np.int32))
            hull_mask = np.zeros(depth.shape, dtype=np.uint8)
            cv2.fillConvexPoly(hull_mask, hull, 1)
            # Re-evaluate ORIGINAL points, including outliers inside the hull.
            # Fitting only RANSAC-selected inliers would make purity tautological.
            mask = color_mask & (hull_mask > 0)
            if int(mask.sum()) >= LIMITS["min_green_pixels"]:
                masks.append((mask, normal, offset))
    return masks, int(active.sum()) >= LIMITS["min_valid_depth_points"]


def _candidate(depth, camera, mask, component_id, expected_plane=None):
    v, u = np.where(mask)
    count = len(u)
    candidate = {"id": int(component_id), "accepted": False, "reasons": [],
                 "green_pixel_count": count,
                 "pixel_bounds": [int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1]}
    valid = (depth[v, u] >= LIMITS["depth_range_m"][0]) & (depth[v, u] <= LIMITS["depth_range_m"][1])
    candidate["valid_depth_points"] = int(valid.sum())
    candidate["valid_depth_fraction"] = float(valid.mean())
    if valid.sum() < LIMITS["min_valid_depth_points"] or valid.mean() < LIMITS["min_valid_depth_fraction"]:
        candidate["reasons"].append("insufficient_observed_depth")
        return candidate
    v, u = v[valid], u[valid]
    z = depth[v, u].astype(np.float64)
    fx, fy, cx, cy = camera
    points = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    fitted = _plane(points)
    if fitted is None:
        candidate["reasons"].append("plane_not_supported")
        return candidate
    inliers, normal, offset, rms, sample_count = fitted
    candidate.update(inlier_count=len(inliers), fitting_point_count=sample_count,
                     plane_inlier_fraction=float(len(inliers) / sample_count), plane_rms_m=rms)
    if len(inliers) / sample_count < LIMITS["min_plane_inlier_fraction"]:
        candidate["reasons"].append("nonplanar_or_multiple_depth_surfaces")
    if rms > LIMITS["max_plane_rms_m"]:
        candidate["reasons"].append("plane_residual_exceeded")
    if expected_plane is not None:
        source_normal, source_offset = expected_plane
        source_residual = np.abs(np.einsum("ij,j->i", inliers, source_normal) + source_offset)
        if np.mean(source_residual <= LIMITS["plane_distance_m"]) < LIMITS["min_plane_inlier_fraction"]:
            candidate["reasons"].append("localized_fit_changed_plane")
    center = inliers.mean(axis=0)
    centered = inliers - center
    _, axes = np.linalg.eigh(centered.T @ centered / len(inliers))
    long_axis = axes[:, -1]
    if long_axis[np.argmax(np.abs(long_axis))] < 0:
        long_axis = -long_axis
    short_axis = np.cross(normal, long_axis)
    xy = np.column_stack((centered @ long_axis, centered @ short_axis))
    low, high = np.quantile(xy, LIMITS["extent_quantiles"], axis=0)
    long_extent, short_extent = [float(value) for value in high - low]
    area = long_extent * short_extent
    candidate.update(observed_extents_m=[long_extent, short_extent], observed_area_m2=area)
    if (long_extent < LIMITS["min_long_extent_m"]
            or not LIMITS["short_extent_range_m"][0] <= short_extent <= LIMITS["short_extent_range_m"][1]
            or area < LIMITS["min_observed_area_m2"]):
        candidate["reasons"].append("visible_metric_extent_insufficient_or_inconsistent")
    if short_extent <= 0 or long_extent / short_extent < LIMITS["min_aspect_ratio"]:
        candidate["reasons"].append("elongated_surface_not_observed")
    candidate["accepted"] = not candidate["reasons"]
    if candidate["accepted"]:
        height, width = depth.shape
        x1, y1, x2, y2 = candidate["pixel_bounds"]
        candidate["geometry"] = {
            "frame_id": "color_optical_frame", "normal_camera": normal.tolist(),
            "plane_offset_m": offset, "center_camera_m": center.tolist(),
            "long_axis_camera": long_axis.tolist(), "short_axis_camera": short_axis.tolist(),
            "observed_extents_m": [long_extent, short_extent], "plane_rms_m": rms,
            "complete_footprint": False,
            "image_boundary_clipped": x1 == 0 or y1 == 0 or x2 == width or y2 == height,
            "metric_calibration_verified": False, "execution_allowed": False,
        }
    return candidate


def detect_green_belt(bgr, depth_m, intrinsics: dict) -> dict:
    """Return JSON-safe visible-patch diagnostics; never authorize robot motion.

    depth_m is floating-point optical Z in metres, aligned to BGR pixels.
    Missing depth is zero. Intrinsics are for those same color pixels; omitted
    distortion coefficients assert rectified input. Invalid input is reported,
    not silently coerced from raw depth units or another coordinate frame.
    """
    try:
        bgr, depth, camera = _inputs(bgr, depth_m, intrinsics)
    except (ValueError, TypeError, OverflowError) as exc:
        return _report("invalid", str(exc))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, tuple(LIMITS["hsv_lower"]), tuple(LIMITS["hsv_upper"]))
    grouped = cv2.morphologyEx(green, cv2.MORPH_CLOSE,
                             np.ones((LIMITS["closing_kernel_px"],) * 2, np.uint8))
    count, labels, _, _ = cv2.connectedComponentsWithStats(grouped)
    candidates, incomplete = [], False
    for component_id in range(1, count):
        mask = (labels == component_id) & (green > 0)
        if np.count_nonzero(mask) < LIMITS["min_green_pixels"]:
            continue
        patches, exhausted = _surface_masks(depth, camera, mask)
        incomplete |= exhausted
        for patch, normal, offset in patches or [(mask, None, None)]:
            candidate = _candidate(depth, camera, patch, len(candidates) + 1,
                                   None if normal is None else (normal, offset))
            candidate["color_region_id"] = int(component_id)
            candidates.append(candidate)
    accepted = [candidate for candidate in candidates if candidate["accepted"]]
    if incomplete:
        return _report("ambiguous", "plane_search_budget_exhausted", candidates)
    if len(accepted) > 1:
        return _report("ambiguous", "multiple_plausible_green_surfaces", candidates)
    if not accepted:
        return _report("not_found", "no_green_region" if not candidates else "no_geometrically_valid_green_surface", candidates)
    result = _report("detected", "one_visible_green_planar_patch", candidates)
    result["geometry"] = dict(accepted[0]["geometry"])
    result["pixel_bounds"] = list(accepted[0]["pixel_bounds"])
    return result
