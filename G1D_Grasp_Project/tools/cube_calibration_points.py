#!/usr/bin/env python3
"""Turn measured tabletop landmark pixels in a saved D435 snapshot into 3-D pairs.

Input JSON: {"landmarks":[{"pixel_uv":[u,v],"torso_link_m":[x,y,z]}, ...]}.
The robot-frame positions must be independently measured; this tool does not
infer them from the camera or silently fill missing depth.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def build(snapshot, landmarks):
    meta = json.loads((snapshot/"metadata.json").read_text())
    depth = cv2.imread(str(snapshot/"depth_raw.png"), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16:
        raise ValueError("saved aligned 16-bit depth_raw.png is required")
    intr = meta["color_intrinsics"]
    camera, torso = [], []
    for item in landmarks["landmarks"]:
        u, v = item["pixel_uv"]
        if type(u) is not int or type(v) is not int or not 3 <= u < depth.shape[1]-3 or not 3 <= v < depth.shape[0]-3:
            raise ValueError("landmark pixel outside valid image area")
        patch = depth[v-2:v+3,u-2:u+3]
        values = patch[patch > 0].astype(float)*meta["depth_scale_m_per_unit"]
        if len(values) < 12 or np.ptp(values) > .012:
            raise ValueError(f"landmark depth sparse or inconsistent at {(u,v)}")
        z = float(np.median(values))
        if not .2 <= z <= 1.2:
            raise ValueError("landmark depth outside calibrated camera range")
        p = [(u-intr["ppx"])*z/intr["fx"], (v-intr["ppy"])*z/intr["fy"], z]
        q = np.asarray(item["torso_link_m"], dtype=float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("each landmark needs an independently measured torso_link_m")
        camera.append(p)
        torso.append(q.tolist())
    if len(camera) < 6:
        raise ValueError("at least six landmarks are required")
    return {"camera_optical_m":camera,"torso_link_m":torso,
            "source_snapshot":str(snapshot.resolve()),"camera_serial":meta["camera_serial"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; refuse to overwrite calibration measurements")
    value = build(args.snapshot, json.loads(args.landmarks.read_text()))
    args.output.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    print(f"CORRESPONDENCES={args.output.resolve()}")


if __name__ == "__main__":
    main()
