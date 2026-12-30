"""HSV components + registered native-depth point cloud + horizontal top fit.

No model weights. The RGB image and depth vertices must come from one frameset.
Side-face depth must not be mistaken for the centre of the cube.
"""
import math

import cv2
import numpy as np

from .core import finite, validate_cube, yaw_delta, rz


def registered_color_points(depth_vertices, texture_uv, rotation, translation, shape):
    """RealSense vertices are depth-optical; texture coordinates refer to color.

    SDK extrinsics.rotation is column-major, unlike numpy's default reshape.
    Return color-optical points and corresponding integer RGB coordinates.
    """
    p = finite(depth_vertices)
    uv = np.asarray(texture_uv, dtype=float)
    r = finite(rotation).reshape(3, 3, order="F")
    t = finite(translation, (3,))
    if p.ndim != 2 or p.shape[1] != 3 or uv.shape != (len(p), 2):
        raise ValueError("invalid registered cloud shape")
    h, w = shape[:2]
    good = np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] < 1) & (uv[:, 1] >= 0) & (uv[:, 1] < 1) & (p[:, 2] > 0)
    points = p[good] @ r.T + t
    pixels = np.floor(uv[good] * [w, h]).astype(int)
    return points, pixels


def fit_cube(points_torso, color, config, geometry):
    cfg = config["perception"]
    points = finite(points_torso)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < cfg["min_points"]:
        raise ValueError("too few object depth points")
    table = geometry["work_table"]
    table_plane = table.get("plane_abc")
    table_z = (float(np.dot(finite(table_plane, (3,)), np.r_[np.median(points[:, :2], axis=0), 1]))
               if table_plane is not None else table["top_z_m"])
    known_edge = config.get("measured_cube_edges_m", {}).get(color)
    lo, hi = cfg["edge_range_m"]
    # The upper quantile discards side faces; a plane fit and top footprint
    # check subsequently reject a partial side-only or tilted object.
    top_z = float(np.quantile(points[:, 2], .85))
    if not lo-cfg["table_height_tolerance_m"] <= top_z-table_z <= hi+cfg["table_height_tolerance_m"]:
        raise ValueError("top height outside cube range")
    top = points[np.abs(points[:, 2]-top_z) <= cfg["top_slab_m"]]
    if len(top) < cfg["min_top_points"]:
        raise ValueError("top surface is occluded or depth is sparse")
    # Refit after removing isolated depth outliers in the horizontal plane.
    for _ in range(2):
        a = np.column_stack((top[:, :2], np.ones(len(top))))
        top_plane = np.linalg.lstsq(a, top[:, 2], rcond=None)[0]
        residual = np.abs(a@top_plane-top[:, 2])
        top = top[residual <= cfg["top_plane_residual_m"]]
        if len(top) < cfg["min_top_points"]:
            raise ValueError("top plane does not fit")
    if math.atan(float(np.linalg.norm(top_plane[:2]))) > cfg["top_normal_tilt_rad"]:
        raise ValueError("top is tilted: v1 expects a cube resting flat")
    rect = cv2.minAreaRect(top[:, :2].astype(np.float32))
    corners = cv2.boxPoints(rect)
    side = corners[1]-corners[0]
    yaw = yaw_delta(math.atan2(float(side[1]), float(side[0])), 0.)
    local = top @ rz(yaw)
    low, high = np.quantile(local[:, :2], [.01, .99], axis=0)
    dimensions = high-low
    if not np.all(dimensions >= lo) or not np.all(dimensions <= hi):
        raise ValueError("top footprint outside cube size range")
    if min(dimensions)/max(dimensions) < cfg["square_ratio_min"]:
        raise ValueError("top footprint is not square")
    center_xy = (rz(yaw) @ np.r_[.5*(low+high), 0])[:2]
    z = float(np.r_[center_xy, 1] @ top_plane)
    if table_plane is not None:
        table_z = float(np.dot(finite(table_plane, (3,)), np.r_[center_xy, 1]))
    if known_edge is not None:
        known_edge = float(known_edge)
        if abs(z-table_z-known_edge) > cfg["measured_edge_height_tolerance_m"]:
            raise ValueError("measured cube size disagrees with top/table height")
        if (np.min(dimensions) < known_edge*cfg["measured_edge_min_visible_fraction"] or
            np.max(dimensions) > known_edge+cfg["measured_edge_max_footprint_excess_m"]):
            raise ValueError("visible top footprint inconsistent with measured cube size")
        edge = known_edge
    else:
        edge = float(np.mean(dimensions))
    # Occupancy distinguishes a complete top face from a line/strip of side depth.
    cells = np.floor((local[:, :2]-low)/dimensions*6).astype(int)
    cells = np.clip(cells, 0, 5)
    coverage = len(np.unique(cells, axis=0))/36
    if coverage < cfg["minimum_top_coverage"]:
        raise ValueError("top face is incomplete")
    result = {"color": color, "center_m": [float(center_xy[0]), float(center_xy[1]), z-edge/2],
              "edge_m": edge, "yaw_rad": yaw, "top_z_m": z,
              "top_points": len(top), "top_coverage": coverage,
              "visible_top_span_m": dimensions.tolist(),
              "edge_source": "measured" if known_edge is not None else "depth_footprint"}
    return validate_cube(result, config, geometry)


def detect_cubes(bgr, points_color, pixels, config, geometry):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    cfg = config["perception"]
    rotation = np.array(config["T_torso_color_optical"])
    depth_good = (points_color[:, 2] >= cfg["min_depth_m"]) & (points_color[:, 2] <= cfg["max_depth_m"])
    points_color, pixels = points_color[depth_good], pixels[depth_good]
    points = points_color @ rotation[:3, :3].T + rotation[:3, 3]
    table = geometry["work_table"]
    table_rotation = rz(float(table.get("yaw_rad", 0.)))[:2, :2]
    local_xy = (points[:, :2]-table["center_xyz_m"][:2]) @ table_rotation
    plane = table.get("plane_abc")
    reference_z = (points[:, :2] @ finite(plane, (3,))[:2] + float(plane[2])
                   if plane is not None else table["top_z_m"])
    foreground = ((np.abs(local_xy[:, 0]) <= table["size_xyz_m"][0]/2) &
                  (np.abs(local_xy[:, 1]) <= table["size_xyz_m"][1]/2) &
                  (points[:, 2] > reference_z+cfg["edge_range_m"][0]/2) &
                  (points[:, 2] < reference_z+cfg["edge_range_m"][1]+.015))
    support = np.zeros(hsv.shape[:2], np.uint8)
    support[pixels[foreground, 1], pixels[foreground, 0]] = 255
    # Fill only the sampling gaps. Plane-height gating splits a green cube from
    # a green tabletop before connected components are constructed.
    support = cv2.dilate(support, np.ones((5, 5), np.uint8))
    cubes, rejected = [], {}
    for color, intervals in config["colors"].items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in intervals:
            mask |= cv2.inRange(hsv, (low, cfg["saturation_min"], cfg["value_min"]), (high, 255, 255))
        mask &= support
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        components = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= cfg["min_component_pixels"]]
        fitted, failures, failed_points = [], [], []
        for component in components:
            # Erosion suppresses silhouette registration/foreground-background mixing.
            component_mask = cv2.erode((labels == component).astype(np.uint8), np.ones((3, 3), np.uint8))
            selected = component_mask[pixels[:, 1], pixels[:, 0]] > 0
            candidate = points[selected & foreground]
            if len(candidate):
                candidate_local = (candidate[:, :2]-table["center_xyz_m"][:2]) @ table_rotation
                candidate_reference_z = (candidate[:, :2] @ finite(plane, (3,))[:2] + float(plane[2])
                                         if plane is not None else table["top_z_m"])
                in_workspace = ((np.abs(candidate_local[:, 0]) <= table["size_xyz_m"][0]/2) &
                                (np.abs(candidate_local[:, 1]) <= table["size_xyz_m"][1]/2) &
                                (candidate[:, 2] >= candidate_reference_z-.015) &
                                (candidate[:, 2] <= candidate_reference_z+cfg["edge_range_m"][1]+.015))
                if not np.any(in_workspace):
                    continue
                candidate = candidate[in_workspace]
            # Table-colored mats/walls may be large components. Reject a component
            # only as background if its entire cloud is below the object-height band.
            if len(candidate) and np.quantile(candidate[:, 2], .95) < table["top_z_m"] + cfg["edge_range_m"][0]/2:
                continue
            try:
                cube = fit_cube(candidate, color, config, geometry)
                cube["bbox_xywh"] = [int(x) for x in stats[component, :4]]
                fitted.append(cube)
            except ValueError as exc:
                failures.append(str(exc))
                failed_points.append(candidate.copy())
        if len(fitted) > 1:
            rejected[color] = "duplicate color: v1 requires one cube per color"
        elif failures:
            # A measured cube can split into a valid top and an incomplete side.
            # Ignore only failed components wholly contained in that cube, with
            # 3 mm depth-fit allowance. Independent/unknown components still veto.
            same_cube = False
            if len(fitted) == 1 and fitted[0].get("edge_source") == "measured":
                fitted_cube = fitted[0]
                bound = fitted_cube["edge_m"] / 2 + .003
                same_cube = all(
                    len(fragment) > 0 and np.all(np.abs(
                        (fragment - np.asarray(fitted_cube["center_m"]))
                        @ rz(fitted_cube["yaw_rad"])) <= bound)
                    for fragment in failed_points)
            if same_cube:
                cubes.extend(fitted)
                continue
            rejected[color] = "; ".join(failures[:3])
        elif fitted:
            cubes.extend(fitted)
    return cubes, rejected
