#!/usr/bin/env python3
"""Build the observation-only board patch for the current cube version."""
import hashlib
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "CUBE_VERSION",
    "config/cube_grasp.json",
    "config/cube_scene_calibration.json",
    "config/processes_cube_board.json",
    "cube_grasp/__init__.py",
    "cube_grasp/core.py",
    "cube_grasp/perception.py",
    "cube_grasp/adaptive.py",
    "onboard/vision/color_cube_camera.py",
)


def main():
    version = (ROOT/"CUBE_VERSION").read_text().strip()
    output = ROOT/"dist"/f"cube_{version}_adaptive_observe_board_patch.tar.gz"
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    manifest = []
    with tarfile.open(output, "w:gz") as bundle:
        for name in FILES:
            path = ROOT/name
            manifest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")
            bundle.add(path, arcname=name, recursive=False)
        data = ("\n".join(manifest)+"\n").encode()
        entry = tarfile.TarInfo("ADAPTIVE_BOARD_PATCH.sha256")
        entry.size, entry.mode = len(data), 0o644
        bundle.addfile(entry, io.BytesIO(data))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix+".sha256").write_text(f"{digest}  {output.name}\n")
    print(f"PATCH={output}\nSHA256={digest}")


if __name__ == "__main__":
    main()
