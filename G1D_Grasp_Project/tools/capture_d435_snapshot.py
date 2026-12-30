#!/usr/bin/env python3
"""Save aligned D435 color/depth snapshots; no robot commands."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import termios
import time
import tty


@contextmanager
def single_key_input():
    """Read q/w without Enter and restore the terminal even after an error."""
    if not sys.stdin.isatty():
        raise RuntimeError("continuous capture requires an interactive terminal (SSH: use -t)")
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)


def save_snapshot(output, color_frame, depth_frame, profile, rs, cv2, np):
    """Write one complete RGB-D frameset in the existing snapshot format."""
    color = np.asanyarray(color_frame.get_data())
    depth = np.asanyarray(depth_frame.get_data())
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    scaled = np.clip((depth.astype(np.float32) * depth_scale - 0.2) / 1.0, 0, 1)
    preview = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)
    preview[depth == 0] = 0
    intr = color_frame.profile.as_video_stream_profile().intrinsics
    metadata = {
        "captured_unix_s": time.time(),
        "camera_serial": profile.get_device().get_info(rs.camera_info.serial_number),
        "color_shape": list(color.shape),
        "depth_shape": list(depth.shape),
        "depth_scale_m_per_unit": depth_scale,
        "color_intrinsics": {
            "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
            "model": str(intr.model), "coeffs": list(intr.coeffs),
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(output / "color.png"), color):
        raise RuntimeError("failed to write color.png")
    if not cv2.imwrite(str(output / "depth_raw.png"), depth):
        raise RuntimeError("failed to write depth_raw.png")
    if not cv2.imwrite(str(output / "depth_preview.png"), preview):
        raise RuntimeError("failed to write depth_preview.png")
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"SNAPSHOT_DIR={output}", flush=True)


def next_frames(pipeline, align, count):
    frames = None
    for _ in range(count):
        frames = align.process(pipeline.wait_for_frames(timeout_ms=3000))
    depth_frame = frames.get_depth_frame()
    color_frame = frames.get_color_frame()
    if not depth_frame or not color_frame:
        raise RuntimeError("D435 did not provide both color and depth frames")
    return color_frame, depth_frame


def collect(pipeline, align, profile, output, rs, cv2, np):
    output.mkdir(parents=True, exist_ok=True)
    with single_key_input() as fd:
        print("相机已就绪：按 q 拍照，按 w 退出。", flush=True)
        while True:
            key = os.read(fd, 1).lower()
            if key == b"w" or not key:
                print("已退出拍照。", flush=True)
                return
            if key != b"q":
                continue
            try:
                color, depth = next_frames(pipeline, align, 3)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                index = 1
                target = output / f"d435_{stamp}_{index:03d}"
                while target.exists():
                    index += 1
                    target = output / f"d435_{stamp}_{index:03d}"
                save_snapshot(target, color, depth, profile, rs, cv2, np)
            except (OSError, RuntimeError) as exc:
                print(f"拍照失败：{exc}；可继续按 q 重试，或按 w 退出。", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="single shot: new snapshot directory; --continuous: parent collection directory")
    parser.add_argument("--continuous", action="store_true", help="q saves a snapshot; w exits")
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    if args.continuous and not sys.stdin.isatty():
        parser.error("--continuous requires an interactive terminal (SSH: use -t)")
    if not args.continuous and output.exists():
        parser.error(f"snapshot directory already exists: {output}")

    import cv2
    import numpy as np
    import pyrealsense2 as rs

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)
    try:
        align = rs.align(rs.stream.color)
        if args.continuous:
            next_frames(pipeline, align, 30)  # Camera auto exposure warm-up.
            collect(pipeline, align, profile, output, rs, cv2, np)
        else:
            color, depth = next_frames(pipeline, align, 30)
            save_snapshot(output, color, depth, profile, rs, cv2, np)
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
