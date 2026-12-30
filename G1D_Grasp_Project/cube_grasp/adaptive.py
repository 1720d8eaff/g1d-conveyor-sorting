"""Per-frameset tabletop model. No ROS or robot commands.

The camera observes the green work surface, while a one-time calibration
describes its physical width and the rigid relationship to the white support.
Unknown regions are never treated as observed free space.
"""
import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .core import (FRAME, MAX_PACKET_BYTES, StableScene, compare_scenes,
                   digest, finite, read_json, rz, validate_cube, yaw_delta)

ADAPTIVE_SCHEMA = "g1d_color_cubes_adaptive_v2"


def load_adaptive_settings(root, *, require_verified=False):
    root = Path(root)
    config = read_json(root / "config/cube_grasp.json")
    calibration = read_json(root / "config/cube_scene_calibration.json")
    if config.get("schema_version") != 1 or calibration.get("schema_version") != 1:
        raise ValueError("unsupported adaptive calibration schema")
    if require_verified and (not calibration.get("verified") or
            calibration.get("camera_to_torso_status") != "verified"):
        raise ValueError("camera and table calibration are not verified for motion")
    if not isinstance(calibration.get("calibration_id"), str) or not calibration["calibration_id"]:
        raise ValueError("missing calibration identity")
    work, support = calibration["work_surface"], calibration["support_surface"]
    for item, keys in ((work, ("width_m", "collision_thickness_m", "collision_length_m", "collision_padding_m")),
                       (support, ("near_edge_extension_m", "top_below_work_m", "collision_depth_m",
                                  "collision_thickness_m", "collision_length_m", "collision_padding_m"))):
        for key in keys:
            value = float(finite(item[key], ()))
            if value <= 0:
                raise ValueError(f"invalid calibration {key}")
    if not .1 <= work["width_m"] <= .4 or not .02 <= support["top_below_work_m"] <= .15:
        raise ValueError("calibrated table dimensions outside supported range")
    transform = finite(config["T_torso_color_optical"], (4, 4))
    if (not np.allclose(transform[3], [0, 0, 0, 1]) or
            not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5) or
            np.linalg.det(transform[:3, :3]) < 0.99):
        raise ValueError("invalid camera extrinsics")
    return config, calibration, digest({"config": config, "calibration": calibration})


def plane_z(table, xy):
    a, b, c = finite(table["plane_abc"], (3,))
    x, y = finite(xy, (2,))
    return float(a*x+b*y+c)


def _orientation(yaw, a, b):
    normal = np.array([-a, -b, 1.], dtype=float)
    normal /= np.linalg.norm(normal)
    x_axis = np.array([math.cos(yaw), math.sin(yaw), 0.])
    x_axis -= normal*np.dot(normal, x_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    r = np.column_stack((x_axis, y_axis, normal))
    # Our tabletop tilt is small, so the positive-trace branch is sufficient.
    w = math.sqrt(1+np.trace(r))/2
    q = [(r[2, 1]-r[1, 2])/(4*w), (r[0, 2]-r[2, 0])/(4*w),
         (r[1, 0]-r[0, 1])/(4*w), w]
    return normal, [float(v) for v in q]


def _surface(identifier, center_xy, top_z, yaw, normal, quaternion, width, length, thickness):
    center = np.r_[center_xy, top_z]-normal*thickness/2
    return {"id": identifier, "frame_id": FRAME,
            "size_xyz_m": [float(width), float(length), float(thickness)],
            "center_xyz_m": center.tolist(), "top_z_m": float(top_z),
            "yaw_rad": float(yaw), "quaternion_xyzw": quaternion}


def estimate_scene(bgr, points_color, pixels, config, calibration):
    """Fit a near-horizontal green plane and its long axis from a single frameset.

    The returned collision solids are intentionally wider/longer than the
    observed work surface. Candidate safety additionally requires local visible
    depth around the target, so an inferred edge alone never grants clearance.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    transform = finite(config["T_torso_color_optical"], (4, 4))
    points_color = finite(points_color)
    pixels = np.asarray(pixels, dtype=int)
    if points_color.ndim != 2 or points_color.shape[1] != 3 or pixels.shape != (len(points_color), 2):
        raise ValueError("invalid registered color cloud")
    green = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in config["colors"]["green"]:
        green |= cv2.inRange(hsv, (lo, 75, 45), (hi, 255, 255))
    depth_ok = ((points_color[:, 2] >= config["perception"]["min_depth_m"]) &
                (points_color[:, 2] <= config["perception"]["max_depth_m"]))
    selected = depth_ok & (green[pixels[:, 1], pixels[:, 0]] > 0)
    cloud = points_color[selected] @ transform[:3, :3].T + transform[:3, 3]
    cloud_pixels = pixels[selected]
    if len(cloud) < 1200:
        raise ValueError("too few green tabletop depth points")
    # The broadest 5 mm height mode is the surface. Cube tops and reflections
    # may share hue, but must not drive the plane estimate.
    counts, edges = np.histogram(cloud[:, 2], bins=np.arange(-.6, .4, .005))
    peak = int(np.argmax(counts))
    if counts[peak] < 300:
        raise ValueError("no dominant green tabletop height")
    seed_z = (edges[peak]+edges[peak+1])/2
    band = np.abs(cloud[:, 2]-seed_z) <= .012
    plane_points, plane_pixels = cloud[band], cloud_pixels[band]
    for _ in range(3):
        if len(plane_points) < 1000:
            raise ValueError("green tabletop plane too sparse")
        design = np.c_[plane_points[:, :2], np.ones(len(plane_points))]
        a, b, c = np.linalg.lstsq(design, plane_points[:, 2], rcond=None)[0]
        residual = np.abs(plane_points[:, 2]-design @ [a, b, c])
        keep = residual <= .006
        plane_points, plane_pixels = plane_points[keep], plane_pixels[keep]
    if len(plane_points) < 1000 or math.atan(math.hypot(a, b)) > .04:
        raise ValueError("green tabletop plane is sparse or tilted")
    # A green cube or another green item at a similar height must not expand
    # the table's physical edge. Retain only the largest connected surface.
    plane_mask = np.zeros(hsv.shape[:2], np.uint8)
    plane_mask[plane_pixels[:,1],plane_pixels[:,0]] = 255
    connected = cv2.morphologyEx(plane_mask, cv2.MORPH_CLOSE, np.ones((9,9),np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
    if count < 2:
        raise ValueError("green tabletop surface is disconnected")
    largest = 1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    keep = labels[plane_pixels[:,1],plane_pixels[:,0]] == largest
    plane_points = plane_points[keep]
    if len(plane_points) < 1000:
        raise ValueError("largest green tabletop surface too sparse")
    design = np.c_[plane_points[:,:2],np.ones(len(plane_points))]
    a,b,c = np.linalg.lstsq(design,plane_points[:,2],rcond=None)[0]
    residual = plane_points[:, 2]-(np.c_[plane_points[:, :2], np.ones(len(plane_points))] @ [a, b, c])
    rms = float(np.sqrt(np.mean(residual**2)))
    if rms > .0035:
        raise ValueError("green tabletop plane is too noisy")
    xy = plane_points[:, :2]
    centered = xy-xy.mean(axis=0)
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered/len(centered))
    if eigenvalues[1] < 2*eigenvalues[0] or eigenvalues[0] <= 0:
        raise ValueError("green tabletop long axis is ambiguous")
    long_axis = axes[:, 1]
    if long_axis[1] < 0:
        long_axis = -long_axis
    yaw = math.atan2(-long_axis[0], long_axis[1])
    x_axis, y_axis = np.array([math.cos(yaw), math.sin(yaw)]), long_axis
    local_x, local_y = xy @ x_axis, xy @ y_axis
    x_span = np.quantile(local_x, .99)-np.quantile(local_x, .01)
    y_span = np.quantile(local_y, .99)-np.quantile(local_y, .01)
    if not .08 <= x_span <= .35 or y_span < .30:
        raise ValueError("green tabletop visible area too small or distorted")
    # Per-strip high quantiles suppress isolated depth and color outliers.
    strip_edges = np.linspace(np.quantile(local_y, .08), np.quantile(local_y, .92), 7)
    far_samples = []
    for lo, hi in zip(strip_edges[:-1], strip_edges[1:]):
        strip = local_x[(local_y >= lo) & (local_y < hi)]
        if len(strip) >= 100:
            far_samples.append(float(np.quantile(strip, .985)))
    if len(far_samples) < 4 or np.ptp(far_samples) > .025:
        raise ValueError("green tabletop far edge inconsistent")
    far = float(np.median(far_samples))
    work = calibration["work_surface"]
    support = calibration["support_surface"]
    near = far-float(work["width_m"])
    visible_y = [float(v) for v in np.quantile(local_y, [.01, .99])]
    # Length is deliberately broad in the robot's reachable lateral corridor.
    y_center = float(np.mean(visible_y))
    normal, quaternion = _orientation(yaw, a, b)
    work_xy = x_axis*((far+near)/2)+y_axis*y_center
    work_top = float(a*work_xy[0]+b*work_xy[1]+c)
    pad = float(work["collision_padding_m"])
    work_surface = _surface("work_table", work_xy, work_top, yaw, normal, quaternion,
                            work["width_m"]+2*pad, work["collision_length_m"],
                            work["collision_thickness_m"])
    support_near = near-float(support["near_edge_extension_m"])
    support_far = support_near+float(support["collision_depth_m"])
    support_xy = x_axis*((support_near+support_far)/2)+y_axis*y_center
    support_top = float(a*support_xy[0]+b*support_xy[1]+c-support["top_below_work_m"])
    pad = float(support["collision_padding_m"])
    support_surface = _surface("support_table", support_xy, support_top, yaw, normal, quaternion,
                               support["collision_depth_m"]+2*pad,
                               support["collision_length_m"], support["collision_thickness_m"])
    scene = {"work_table": {**work_surface, "plane_abc": [float(a),float(b),float(c)]},
            "support_table": support_surface,
            "quality": {"plane_points": int(len(plane_points)), "plane_rms_m": rms,
                        "visible_span_m": [float(x_span),float(y_span)],
                        "visible_y_range_m": visible_y, "inferred_near_x_m": near,
                        "observed_far_x_m": far, "far_edge_spread_m": float(np.ptp(far_samples))}}
    return scene, plane_points


def validate_adaptive_cube(cube, scene, config, calibration, table_cloud=None, *, min_ring_hits=8):
    """Reject an object near an inferred edge or without nearby observed plane."""
    table = scene["work_table"]
    validate_cube(cube, config, {"work_table": table})
    edge = float(cube["edge_m"])
    yaw = table["yaw_rad"]
    x_axis, y_axis = np.array([math.cos(yaw),math.sin(yaw)]), np.array([-math.sin(yaw),math.cos(yaw)])
    center = finite(cube["center_m"], (3,))[:2]
    local_x, local_y = float(center @ x_axis), float(center @ y_axis)
    near, far = scene["quality"]["inferred_near_x_m"], scene["quality"]["observed_far_x_m"]
    margin = edge/2+.025
    visible_lo, visible_hi = scene["quality"]["visible_y_range_m"]
    if (local_x-margin < near or local_x+margin > far or
            local_y-margin < visible_lo or local_y+margin > visible_hi):
        raise ValueError("cube too close to tabletop boundary or outside observed region")
    if table_cloud is not None:
        sample = finite(table_cloud)[::max(1,len(table_cloud)//12000), :2]
        if len(sample) < 100:
            raise ValueError("insufficient observed tabletop around cube")
        ring = margin*np.array([[1,0],[-1,0],[0,1],[0,-1],[.7,.7],[-.7,.7],[.7,-.7],[-.7,-.7]])
        hits = 0
        for point in center+ring[:,0,None]*x_axis+ring[:,1,None]*y_axis:
            hits += float(np.min(np.sum((sample-point)**2,axis=1))) <= .018**2
        cube["table_ring_hits"] = int(hits)
        if hits < min_ring_hits:
            raise ValueError(f"insufficient observed tabletop around cube ({hits}/8)")
    return cube


def decode_adaptive_packet(raw, config, calibration, expected_digest, now):
    if len(raw) > MAX_PACKET_BYTES:
        raise ValueError("oversized observation")
    packet = json.loads(raw)
    if packet.get("schema") != ADAPTIVE_SCHEMA or packet.get("frame_id") != FRAME:
        raise ValueError("adaptive observation schema/frame mismatch")
    if packet.get("settings_sha256") != expected_digest:
        raise ValueError("board/laptop calibration differs")
    age = now-float(finite(packet["capture_unix_s"], ()))
    if not -config["tracking"]["future_tolerance_s"] <= age <= config["tracking"]["max_age_s"]:
        raise ValueError("stale adaptive scene or unsynchronized clocks")
    if not isinstance(packet.get("session"), str) or not 1 <= len(packet["session"]) <= 80:
        raise ValueError("invalid camera session")
    if type(packet.get("seq")) is not int or packet["seq"] < 0:
        raise ValueError("invalid frame sequence")
    if not isinstance(packet.get("cubes"), list) or not isinstance(packet.get("rejected"), dict):
        raise ValueError("invalid observation collections")
    if len(packet["cubes"]) > len(config["colors"]):
        raise ValueError("too many cubes")
    scene = packet.get("scene")
    if scene is None and packet["cubes"] == [] and "scene" in packet["rejected"]:
        return packet
    if not isinstance(scene, dict):
        raise ValueError("missing observed tabletop scene")
    if packet.get("scene_sha256") != digest(scene):
        raise ValueError("observed scene digest mismatch")
    for key in ("work_table", "support_table"):
        table = scene[key]
        if table["id"] != key or table["frame_id"] != FRAME:
            raise ValueError("invalid observed tabletop id/frame")
        size = finite(table["size_xyz_m"], (3,))
        finite(table["center_xyz_m"], (3,))
        finite(table["quaternion_xyzw"], (4,))
        if np.any(size <= 0):
            raise ValueError("invalid observed tabletop dimensions")
        if abs(np.linalg.norm(table["quaternion_xyzw"])-1) > .001:
            raise ValueError("invalid observed tabletop rotation")
    quality = scene["quality"]
    if (quality["plane_points"] < 1000 or
            float(finite(quality["plane_rms_m"], ())) > .0035 or
            float(finite(quality["far_edge_spread_m"], ())) > .025):
        raise ValueError("observed tabletop quality insufficient")
    # A packet hash identifies the observation, but does not establish that its
    # two collision solids were built from the approved physical dimensions.
    work, support = scene["work_table"], scene["support_table"]
    work_cal, support_cal = calibration["work_surface"], calibration["support_surface"]
    expected_sizes = (
        [work_cal["width_m"]+2*work_cal["collision_padding_m"],
         work_cal["collision_length_m"], work_cal["collision_thickness_m"]],
        [support_cal["collision_depth_m"]+2*support_cal["collision_padding_m"],
         support_cal["collision_length_m"], support_cal["collision_thickness_m"]],
    )
    for table, expected_size in zip((work, support), expected_sizes):
        if not np.allclose(table["size_xyz_m"], expected_size, atol=1e-6, rtol=0):
            raise ValueError("observed tabletop dimensions differ from calibration")
    a, b, c = finite(work["plane_abc"], (3,))
    yaw = float(finite(work["yaw_rad"], ()))
    x_axis = np.array([math.cos(yaw), math.sin(yaw)])
    y_axis = np.array([-math.sin(yaw), math.cos(yaw)])
    near = float(finite(quality["inferred_near_x_m"], ()))
    far = float(finite(quality["observed_far_x_m"], ()))
    visible_y = finite(quality["visible_y_range_m"], (2,))
    if (abs(far-near-work_cal["width_m"]) > .001 or
            visible_y[1]-visible_y[0] < .30 or
            math.atan(math.hypot(a,b)) > .04):
        raise ValueError("observed tabletop extent/plane inconsistent")
    y_center = float(np.mean(visible_y))
    normal, quaternion = _orientation(yaw, a, b)
    work_xy = x_axis*((near+far)/2)+y_axis*y_center
    support_near = near-support_cal["near_edge_extension_m"]
    support_xy = x_axis*(support_near+support_cal["collision_depth_m"]/2)+y_axis*y_center
    expected_centers = (
        np.r_[work_xy, a*work_xy[0]+b*work_xy[1]+c]-normal*work_cal["collision_thickness_m"]/2,
        np.r_[support_xy, a*support_xy[0]+b*support_xy[1]+c-support_cal["top_below_work_m"]]
        -normal*support_cal["collision_thickness_m"]/2,
    )
    for table, expected_center in zip((work, support), expected_centers):
        if (np.linalg.norm(finite(table["center_xyz_m"], (3,))-expected_center) > .002 or
                abs(yaw_delta(float(finite(table["yaw_rad"], ())), yaw)) > .002 or
                np.linalg.norm(finite(table["quaternion_xyzw"], (4,))-quaternion) > .003):
            raise ValueError("observed tabletop pose differs from calibrated construction")
    colors = [validate_adaptive_cube(c, scene, config, calibration)["color"] for c in packet["cubes"]]
    if calibration.get("verified") and any(c.get("table_ring_hits") != 8 for c in packet["cubes"]):
        raise ValueError("approved motion scene requires 8/8 observed tabletop ring points")
    if len(set(colors)) != len(colors) or set(colors) & set(packet["rejected"]):
        raise ValueError("ambiguous cube colors")
    return packet


class AdaptiveStableScene(StableScene):
    def __init__(self, config):
        # Live tabletop fitting adds variable processing time. A 250 ms
        # receive-gap gate repeatedly reset ten-frame windows at measured
        # 320–360 ms intervals. Keep each packet's independent 700 ms age
        # limit and all pose/spread gates; only tolerate this receive jitter.
        adaptive_config = copy.deepcopy(config)
        adaptive_config["tracking"]["max_gap_s"] = max(
            float(adaptive_config["tracking"]["max_gap_s"]), .5)
        super().__init__(adaptive_config)

    def snapshot(self, color, monotonic):
        result = super().snapshot(color, monotonic)
        history = [p["scene"] for p, _ in self.samples]
        for key in ("work_table", "support_table"):
            centers = np.array([s[key]["center_xyz_m"] for s in history])
            angles = np.array([s[key]["yaw_rad"] for s in history])
            if (np.max(np.linalg.norm(centers[:,None]-centers[None,:],axis=-1)) > .012 or
                    np.ptp(angles) > .04):
                raise ValueError("tabletop scene not stable")
        return result


def compare_adaptive_scenes(before, after, config):
    compare_scenes(before, after, config)
    for key in ("work_table", "support_table"):
        old, new = before["scene"][key], after["scene"][key]
        if (np.linalg.norm(finite(old["center_xyz_m"])-finite(new["center_xyz_m"])) > .005 or
                abs(yaw_delta(old["yaw_rad"], new["yaw_rad"])) > .015):
            raise ValueError(f"{key} moved; replan")
    if before["settings_sha256"] != after["settings_sha256"]:
        raise ValueError("calibration changed; replan")
