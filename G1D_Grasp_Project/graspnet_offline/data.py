"""RGB-D input and common parallel-jaw candidate contract (metres)."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def deproject(depth, intrinsics, scale):
    depth = np.asarray(depth)
    if depth.ndim != 2 or not np.issubdtype(depth.dtype, np.integer):
        raise ValueError("depth must be a 2-D raw integer image, not a coloured preview")
    fx, fy, cx, cy = [float(intrinsics[k]) for k in ("fx", "fy", "ppx", "ppy")]
    if not np.isfinite([fx, fy, cx, cy, scale]).all() or min(fx, fy, scale) <= 0:
        raise ValueError("invalid intrinsics/depth scale")
    if any(abs(float(c)) > 1e-10 for c in intrinsics.get("coeffs", [])):
        raise ValueError("nonzero distortion requires explicit rectification")
    v, u = np.indices(depth.shape)
    z = depth.astype(np.float32) * scale
    return np.stack(((u-cx)*z/fx, (v-cy)*z/fy, z), axis=-1).astype(np.float32)


def load_snapshot(directory, *, verify_artifacts=True):
    """Load aligned RGB-D; retain file hashes by default for dataset consumers."""
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    bgr = cv2.imread(str(directory / "color.png"))
    depth = cv2.imread(str(directory / "depth_raw.png"), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        raise ValueError("missing/unreadable color.png or depth_raw.png")
    if list(bgr.shape) != metadata["color_shape"] or list(depth.shape) != metadata["depth_shape"]:
        raise ValueError("snapshot shapes differ from metadata")
    if bgr.shape[:2] != depth.shape:
        raise ValueError("depth must be aligned to colour")
    xyz = deproject(depth, metadata["color_intrinsics"], metadata["depth_scale_m_per_unit"])
    good = (xyz[..., 2] >= .2) & (xyz[..., 2] <= 1.2)
    v, u = np.where(good)
    if len(u) < 100:
        raise ValueError("too few valid depth points in 0.2–1.2 m range")
    return dict(bgr=bgr, xyz=xyz, points=xyz[good], colors=bgr[good, ::-1]/255.,
                pixels=np.c_[u, v], intrinsics=metadata["color_intrinsics"],
                metadata=metadata, depth=depth,
                hashes=({n: sha256(directory/n) for n in ("color.png", "depth_raw.png", "metadata.json")}
                        if verify_artifacts else None))


def validate_rows(rows):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 17:
        raise ValueError("GraspNet candidates must have shape N x 17")
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite candidate")
    if len(rows):
        r = rows[:, 4:13].reshape(-1, 3, 3)
        if not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-4):
            raise ValueError("candidate rotation is not orthonormal")
        if not np.allclose(np.linalg.det(r), 1, atol=1e-4):
            raise ValueError("candidate rotation is not right-handed")
        if np.any(rows[:, 1:4] <= 0) or np.any(rows[:, 1] > .1001):
            raise ValueError("invalid parallel-jaw dimensions")
    return rows


def export_candidates(rows, source, checks=None, *, source_observation=None):
    rows = validate_rows(rows)
    result = []
    for i, row in enumerate(rows):
        result.append(dict(candidate_id=i, source=source,
            position_m=row[13:16].tolist(), rotation_matrix=row[4:13].reshape(3, 3).tolist(),
            width_m=float(row[1]), height_m=float(row[2]), depth_m=float(row[3]),
            model_score=float(row[0]) if source == "graspnet" else None,
            checks={k: bool(v[i]) for k, v in (checks or {}).items()}))
    return dict(schema="g1d_offline_parallel_jaw_candidates_v1", frame_id="color_optical_frame",
        units="metres", rotation_convention="columns are gripper axes in camera frame",
        gripper_axes="+x approach, y closing, z finger height",
        camera_axes="+x right, +y down, +z forward",
        position_semantics="GraspNet gripper origin; not RH56H1 TCP or object centre",
        execution_allowed=False, rh56h1_adapted=False,
        source_observation=source_observation, candidates=result)


def target_mask(data, color, config, scene=None):
    """Colour/depth ROI independent of cube shape-fit acceptance; not ground truth."""
    hsv = cv2.cvtColor(data["bgr"], cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in config["colors"][color]:
        mask |= cv2.inRange(hsv, (lo, 90, 55), (hi, 255, 255))
    if color == "green":
        if scene is None:
            raise ValueError("green target cannot be separated from table without a plane")
        t = np.asarray(config["T_torso_color_optical"])
        pc = data["xyz"] @ t[:3, :3].T + t[:3, 3]
        a, b, c = scene["work_table"]["plane_abc"]
        height = pc[..., 2] - (a*pc[..., 0]+b*pc[..., 1]+c)
        mask[(height < .018) | (height > .10)] = 0
    valid = (data["xyz"][..., 2] >= .2) & (data["xyz"][..., 2] <= 1.2)
    mask[~valid] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    components = [i for i in range(1, n) if 100 <= stats[i, cv2.CC_STAT_AREA] <= 15000]
    if len(components) != 1:
        raise ValueError(f"target ROI ambiguous/missing: {len(components)} colour components")
    return labels == components[0]


def geometric_rows(cube, transform):
    """Four side grasps derived from existing cube pose, not verified hand templates."""
    rows = []
    t = np.asarray(transform)
    for branch in range(4):
        yaw = cube["yaw_rad"] + branch*np.pi/2
        approach = np.array([np.cos(yaw), np.sin(yaw), 0.])
        closing = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        rotation = t[:3, :3].T @ np.column_stack((approach, closing, [0., 0., 1.]))
        origin_torso = np.asarray(cube["center_m"]) - approach*.01
        origin = t[:3, :3].T @ (origin_torso-t[:3, 3])
        rows.append(np.r_[0., cube["edge_m"]+.008, .02, .02, rotation.ravel(), origin, -1.])
    return validate_rows(np.asarray(rows))
