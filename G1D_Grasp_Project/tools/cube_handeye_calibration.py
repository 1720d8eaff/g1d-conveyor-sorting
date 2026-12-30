#!/usr/bin/env python3
"""Fit a D435-to-torso transform from a rigid AprilTag on the left arm.

The marker's location on the arm need not be measured. At each stationary pose,
record the camera snapshot and the matching torso_link -> left_grasp_tcp TF.
This tool only reads those records and emits an unapproved candidate bundle.
It never commands the robot or changes active configuration.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cube_grasp.core import digest, read_json


def marker_point(snapshot, marker_id=0):
    snapshot = Path(snapshot)
    meta = read_json(snapshot / "metadata.json")
    color = cv2.imread(str(snapshot / "color.png"))
    depth = cv2.imread(str(snapshot / "depth_raw.png"), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None or depth.dtype != np.uint16:
        raise ValueError(f"missing aligned color/depth snapshot: {snapshot}")
    if depth.shape != color.shape[:2]:
        raise ValueError("color and depth image dimensions differ")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(color)
    hits = [c.reshape(4, 2) for c, i in zip(corners, [] if ids is None else ids.reshape(-1)) if int(i) == marker_id]
    if len(hits) != 1:
        raise ValueError(f"expected one AprilTag 36h11 ID {marker_id}, found {len(hits)}")
    uv = np.mean(hits[0], axis=0)
    u, v = np.rint(uv).astype(int)
    if not 5 <= u < depth.shape[1] - 5 or not 5 <= v < depth.shape[0] - 5:
        raise ValueError("tag center too close to image edge")
    patch = depth[v - 5:v + 6, u - 5:u + 6]
    valid = patch[patch > 0].astype(float) * meta["depth_scale_m_per_unit"]
    if len(valid) < 85:
        raise ValueError("tag center depth coverage below 70%")
    z = float(np.median(valid))
    mad = float(np.median(np.abs(valid - z)))
    if not .2 <= z <= 1.2 or mad > .004:
        raise ValueError(f"tag center depth unreliable: z={z:.3f} m, MAD={mad:.3f} m")
    intr = meta["color_intrinsics"]
    point = [(float(uv[0]) - intr["ppx"]) * z / intr["fx"],
             (float(uv[1]) - intr["ppy"]) * z / intr["fy"], z]
    return {"camera_optical_m": point, "pixel_uv": uv.tolist(),
            "depth_m": z, "depth_mad_m": mad,
            "camera_serial": meta["camera_serial"]}


def _transform(value):
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("T_torso_tcp must be a finite 4x4 homogeneous transform")
    if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-3) or abs(np.linalg.det(T[:3, :3]) - 1) > 1e-3:
        raise ValueError("T_torso_tcp rotation is not orthonormal")
    return T


def fit_handeye_positions(camera_points, tcp_transforms, initial_camera_transform):
    """Solve R*camera + t = R_tcp*marker_in_tcp + t_tcp."""
    P = np.asarray(camera_points, dtype=float)
    T = np.asarray(tcp_transforms, dtype=float)
    if P.ndim != 2 or P.shape[1] != 3 or T.shape != (len(P), 4, 4) or len(P) < 8:
        raise ValueError("at least eight matched 3-D camera/TCP poses are required")
    if np.linalg.matrix_rank(P - P.mean(axis=0), tol=.01) < 2:
        raise ValueError("camera tag positions have insufficient spatial spread")
    R0 = _transform(initial_camera_transform)[:3, :3]
    # For fixed camera rotation, translation and marker-to-TCP offset are linear.
    A = np.concatenate([np.tile(np.eye(3), (len(P), 1, 1)), -T[:, :3, :3]], axis=2).reshape(-1, 6)
    if np.linalg.matrix_rank(A, tol=.01) < 6:
        raise ValueError("wrist orientation diversity is insufficient to separate camera and marker offsets")
    rhs = (T[:, :3, 3] - (R0 @ P.T).T).reshape(-1)
    linear = np.linalg.lstsq(A, rhs, rcond=None)[0]
    x = np.r_[np.zeros(3), linear]

    def residual(state):
        Rdelta = cv2.Rodrigues(state[:3])[0]
        return ((Rdelta @ R0 @ P.T).T + state[3:6] -
                np.einsum("nij,j->ni", T[:, :3, :3], state[6:9]) - T[:, :3, 3]).reshape(-1)

    for _ in range(60):
        e = residual(x)
        J = np.empty((len(e), 9))
        for j in range(9):
            step = 1e-6
            trial = x.copy()
            trial[j] += step
            J[:, j] = (residual(trial) - e) / step
        delta = np.linalg.lstsq(J, -e, rcond=None)[0]
        if np.linalg.norm(delta) < 1e-10:
            break
        scale = 1.
        while scale >= 1 / 128 and np.linalg.norm(residual(x + scale * delta)) >= np.linalg.norm(e):
            scale /= 2
        x += scale * delta
    e = residual(x).reshape(-1, 3)
    R = cv2.Rodrigues(x[:3])[0] @ R0
    matrix = np.eye(4)
    matrix[:3, :3] = R
    matrix[:3, 3] = x[3:6]
    # A poorly conditioned solution can have small residuals yet be inaccurate.
    J = np.empty((3 * len(P), 9))
    base = residual(x)
    for j in range(9):
        trial = x.copy()
        trial[j] += 1e-6
        J[:, j] = (residual(trial) - base) / 1e-6
    singular = np.linalg.svd(J, compute_uv=False)
    report = {"rms_m": float(np.sqrt(np.mean(np.sum(e * e, axis=1)))),
              "max_error_m": float(np.max(np.linalg.norm(e, axis=1))),
              "per_pose_error_m": np.linalg.norm(e, axis=1).tolist(),
              "jacobian_condition": float(singular[0] / singular[-1]),
              "marker_in_tcp_m": x[6:9].tolist(),
              "pose_count": len(P)}
    return matrix, report


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def current_tcp_transform():
    """Read recent ROS TF while the arm is stationary; never command motion."""
    import time
    import rclpy
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = rclpy.create_node("cube_handeye_record_tf")
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.2)
            if buffer.can_transform("torso_link", "left_grasp_tcp", Time()):
                result = buffer.lookup_transform("torso_link", "left_grasp_tcp", Time())
                stamp = result.header.stamp.sec * 1_000_000_000 + result.header.stamp.nanosec
                age = (node.get_clock().now().nanoseconds - stamp) / 1e9
                if not 0 <= age <= 2:
                    raise RuntimeError(f"robot TF is stale by {age:.1f} s; start the board state chain")
                q = result.transform.rotation
                xyzw = np.array([q.x, q.y, q.z, q.w], dtype=float)
                xyzw /= np.linalg.norm(xyzw)
                x, y, z, w = xyzw
                R = np.array([
                    [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                    [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                    [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
                ])
                T = np.eye(4)
                T[:3, :3] = R
                p = result.transform.translation
                T[:3, 3] = [p.x, p.y, p.z]
                return T.tolist(), stamp
        raise RuntimeError("no torso_link -> left_grasp_tcp TF within 15 s")
    finally:
        del listener
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="inspect AprilTag center depth in one saved snapshot")
    sample.add_argument("--snapshot", type=Path, required=True)
    record = commands.add_parser("record-tf", help="append a stationary snapshot and fresh robot TCP TF to a manifest")
    record.add_argument("--snapshot", type=Path, required=True)
    record.add_argument("--manifest", type=Path, required=True)
    solve = commands.add_parser("solve", help="emit an unapproved calibration candidate from static arm poses")
    solve.add_argument("--manifest", type=Path, required=True)
    solve.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sample":
        print(json.dumps(marker_point(args.snapshot), indent=2))
        return
    if args.command == "record-tf":
        import time
        captured = float(read_json(args.snapshot / "metadata.json")["captured_unix_s"])
        snapshot_age = time.time() - captured
        if not 0 <= snapshot_age <= 90:
            raise ValueError(f"snapshot age {snapshot_age:.1f} s exceeds 90 s; capture a new stationary pose")
        point = marker_point(args.snapshot)
        calibration = read_json(ROOT / "config/cube_scene_calibration.json")
        if point["camera_serial"] != calibration["camera_serial"]:
            raise ValueError("snapshot came from a different D435 serial")
        T, stamp = current_tcp_transform()
        manifest = read_json(args.manifest) if args.manifest.exists() else {"schema": "cube_handeye_positions_v1", "samples": []}
        if any(Path(s["snapshot"]).resolve() == args.snapshot.resolve() for s in manifest["samples"]):
            raise ValueError("snapshot already recorded")
        manifest["samples"].append({"snapshot": str(args.snapshot.resolve()),
                                    "T_torso_tcp": T, "tf_stamp_ns": stamp,
                                    "snapshot_captured_unix_s": captured})
        temporary = args.manifest.with_suffix(args.manifest.suffix + ".tmp")
        write(temporary, manifest)
        temporary.replace(args.manifest)
        print(f"RECORDED pose {len(manifest['samples'])}: tag={point['camera_optical_m']} manifest={args.manifest}")
        return
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("output directory already exists; calibration artifacts are immutable")
    source = read_json(args.manifest)
    calibration = read_json(ROOT / "config/cube_scene_calibration.json")
    camera = read_json(ROOT / "config/cube_grasp.json")
    points, transforms, details = [], [], []
    for item in source["samples"]:
        point = marker_point(Path(item["snapshot"]))
        if point["camera_serial"] != calibration["camera_serial"]:
            raise ValueError("snapshot came from a different D435 serial")
        points.append(point["camera_optical_m"])
        transforms.append(_transform(item["T_torso_tcp"]))
        details.append({"snapshot": item["snapshot"], **point})
    matrix, report = fit_handeye_positions(points, transforms, camera["T_torso_color_optical"])
    if report["rms_m"] > .008 or report["max_error_m"] > .015 or report["jacobian_condition"] > 500:
        raise SystemExit("hand-eye residual/observability failed: require <=8 mm RMS, <=15 mm max, condition <=500")
    camera["T_torso_color_optical"] = matrix.tolist()
    calibration.update(verified=False, camera_to_torso_status="solved_pending_physical_review",
                       calibration_id="cube_handeye_" + digest(source)[:12])
    report.update(status="candidate_only", method="AprilTag center depth + robot TCP FK",
                  source_sha256=digest(source), source_samples=details,
                  created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  instructions="Review reprojection, table overlay and measured clearances at two setups before approval.")
    output.mkdir(parents=True)
    write(output / "cube_grasp.json", camera)
    write(output / "cube_scene_calibration.json", calibration)
    write(output / "calibration_report.json", report)
    print(f"CALIBRATION_BUNDLE={output}\nRMS_M={report['rms_m']:.4f} MAX_M={report['max_error_m']:.4f}")
    print("Candidate only. Active config and running processes were not changed.")


if __name__ == "__main__":
    main()
