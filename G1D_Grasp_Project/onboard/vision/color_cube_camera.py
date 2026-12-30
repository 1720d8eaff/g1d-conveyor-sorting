#!/usr/bin/env python3
"""Native-depth RealSense color-cube producer. No ROS or AnyGrasp imports."""
import argparse
import json
from pathlib import Path
import socket
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from cube_grasp.core import FRAME, MAX_PACKET_BYTES, digest
from cube_grasp.adaptive import (ADAPTIVE_SCHEMA, estimate_scene,
    load_adaptive_settings, validate_adaptive_cube)
from cube_grasp.perception import registered_color_points, detect_cubes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="show RGB detections locally")
    args = parser.parse_args()
    import pyrealsense2 as rs
    cfg, calibration, settings_hash = load_adaptive_settings(ROOT)
    camera = cfg["camera"]
    pipeline, rs_config = rs.pipeline(), rs.config()
    if camera["serial"]:
        rs_config.enable_device(camera["serial"])
    rs_config.enable_stream(rs.stream.depth, camera["width"], camera["height"], rs.format.z16, camera["fps"])
    rs_config.enable_stream(rs.stream.color, camera["width"], camera["height"], rs.format.bgr8, camera["fps"])
    cloud = rs.pointcloud()
    destination = (cfg["network"]["destination_ip"], cfg["network"]["port"])
    session, last_number, seq = str(uuid.uuid4()), -1, 0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    started = False
    try:
        profile = pipeline.start(rs_config)
        started = True
        camera_serial = profile.get_device().get_info(rs.camera_info.serial_number)
        if calibration["camera_serial"] and camera_serial != calibration["camera_serial"]:
            raise RuntimeError("D435 serial differs from one-time calibration")
        print(f"Color cube camera ready. destination={destination} settings={settings_hash}", flush=True)
        last_log = 0.
        while True:
            frames = pipeline.wait_for_frames(timeout_ms=2000)
            depth, color = frames.get_depth_frame(), frames.get_color_frame()
            if not depth or not color or depth.get_frame_number() <= last_number:
                continue
            last_number = depth.get_frame_number()
            captured = time.time()
            bgr = np.asanyarray(color.get_data())
            cloud.map_to(color)
            points = cloud.calculate(depth)
            stride = camera["stride"]
            vertices = np.asanyarray(points.get_vertices()).view(np.float32).reshape(-1, 3)[::stride]
            uv = np.asanyarray(points.get_texture_coordinates()).view(np.float32).reshape(-1, 2)[::stride]
            ex = depth.profile.get_extrinsics_to(color.profile)
            pc, pixels = registered_color_points(vertices, uv, ex.rotation, ex.translation, bgr.shape)
            try:
                scene, tabletop_points = estimate_scene(bgr, pc, pixels, cfg, calibration)
                cubes, rejected = detect_cubes(bgr, pc, pixels, cfg, scene)
                safe_cubes = []
                for cube in cubes:
                    try:
                        safe_cubes.append(validate_adaptive_cube(
                            cube, scene, cfg, calibration, tabletop_points,
                            min_ring_hits=8 if calibration["verified"] else 6))
                    except ValueError as exc:
                        rejected[cube["color"]] = str(exc)
                cubes = safe_cubes
            except ValueError as exc:
                scene, cubes, rejected = None, [], {"scene": str(exc)}
            seq += 1
            packet = {"schema": ADAPTIVE_SCHEMA, "frame_id": FRAME, "session": session, "seq": seq,
                      "capture_unix_s": captured, "settings_sha256": settings_hash,
                      "scene": scene, "scene_sha256": digest(scene) if scene else None,
                      "cubes": cubes, "rejected": rejected}
            raw = json.dumps(packet, allow_nan=False, separators=(",", ":")).encode()
            if len(raw) > MAX_PACKET_BYTES:
                raise RuntimeError("observation exceeds UDP contract")
            sock.sendto(raw, destination)
            if time.monotonic()-last_log > 3:
                print(json.dumps({"scene_quality": scene["quality"] if scene else None,
                                  "cubes": cubes, "rejected": rejected}, ensure_ascii=False), flush=True)
                last_log = time.monotonic()
            if args.preview:
                for cube in cubes:
                    x, y, w, h = cube["bbox_xywh"]
                    cv2.rectangle(bgr, (x, y), (x+w, y+h), (255, 255, 255), 2)
                    cv2.putText(bgr, f'{cube["color"]} {cube["edge_m"]*1000:.0f}mm', (x, max(15,y-5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
                cv2.imshow("Color cubes (no motion)", bgr)
                if cv2.waitKey(1) & 255 == 27:
                    break
    finally:
        if started:
            pipeline.stop()
        sock.close()
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
