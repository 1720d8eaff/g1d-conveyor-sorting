#!/usr/bin/env python3
"""Build a board-side transfer archive without deploying it."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
PREFIX = Path("G1D_Grasp_Project")

INCLUDE = [
    Path("VERSION"),
    Path("g1d-board-start"),
    Path("g1d-hand-board-start"),
    Path("tracks/predecessor_anygrasp/board-start"),
    Path("tracks/predecessor_anygrasp/FIELD_BRINGUP.md"),
    Path("tracks/predecessor_anygrasp/OPERATIONS.md"),
    Path("tracks/predecessor_anygrasp/OFFLINE_REPRODUCTION.md"),
    Path("tracks/predecessor_anygrasp/LICENSE_SETUP.md"),
    Path("tracks/shared/hand-board-start"),
    Path("config/processes_board.json"),
    Path("config/processes_hand_board.json"),
    Path("config/endpoint_feedback_v2.json"),
    Path("config/onboard_source_provenance.json"),
    Path("config/safety.json"),
    Path("tools/process_supervisor.py"),
    Path("tools/collect_onboard_scripts.sh"),
    Path("onboard/startup"),
    Path("onboard/state"),
    Path("onboard/state_snapshot_20260827"),
    Path("onboard/height"),
    Path("onboard/trajectory_bridge"),
    Path("onboard/vision"),
    Path("hand/onboard"),
    Path("docs/BOARD_DEPLOYMENT.md"),
    Path("docs/START_ENTRY_DEPENDENCIES.md"),
    Path("docs/SCRIPT_INVENTORY.md"),
    Path("docs/SAFETY.md"),
]


def build_bundle(root, output, include=INCLUDE):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing bundle: {output}")
    files = set()
    for relative in include:
        source = root / relative
        if not source.exists():
            raise FileNotFoundError(f"missing board bundle input: {relative}")
        for path in ([source] if source.is_file() else source.rglob("*")):
            rel = path.relative_to(root)
            if (path.is_file() and not path.is_symlink()
                    and not set(rel.parts) & {"__pycache__", ".git", ".pytest_cache", "license"}
                    and path.suffix not in {".pyc", ".log", ".pt", ".pth", ".onnx", ".engine", ".lic"}):
                files.add(path)
    manifest = {
        "schema": "g1d_board_source_bundle_v1", "execution_allowed": False,
        "files": [{"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size}
                  for path in sorted(files)],
        "external_dependencies": [
            "Board ROS Foxy, built ros2_ws, Unitree SDK and installed start_g1_control",
            "Board tv_jetson environment with torch, ultralytics and pyrealsense2",
            "Original YOLO model /home/unitree/best.pt (retained on robot)",
            "Board CycloneDDS config, service_interfaces and physical D435/RH56H1",
            "AnyGrasp SDK, license and checkpoint remain on the laptop; not in this bundle",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz", format=tarfile.PAX_FORMAT) as archive:
        for path in sorted(files):
            archive.add(path, arcname=str(PREFIX / path.relative_to(root)), recursive=False)
        content = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
        entry = tarfile.TarInfo(str(PREFIX / "BOARD_BUNDLE.json"))
        entry.size, entry.mode = len(content), 0o644
        archive.addfile(entry, io.BytesIO(content))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    version = (ROOT / "VERSION").read_text().strip()
    output = args.output or ROOT / "dist" / f"G1D_Grasp_Project_board_{version}.tar.gz"
    manifest = build_bundle(ROOT, output)
    print(json.dumps({"bundle": str(output), "files": len(manifest["files"]),
                      "execution_allowed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
