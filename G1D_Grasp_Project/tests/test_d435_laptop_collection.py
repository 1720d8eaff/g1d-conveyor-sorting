"""Laptop-side D435 transfer contract: only complete snapshots become visible."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from tools.collect_d435_to_laptop import copy_snapshot


def test_completed_remote_snapshot_is_published_under_requested_local_folder(tmp_path, monkeypatch):
    remote = tmp_path / "board" / "d435_20261013_001"
    remote.mkdir(parents=True)
    for name in ("color.png", "depth_raw.png", "depth_preview.png"):
        (remote / name).write_bytes(b"png data")
    (remote / "metadata.json").write_text(
        json.dumps({"camera_serial": "D435-test", "depth_scale_m_per_unit": 0.001})
    )

    def fake_scp(command, **kwargs):
        assert command[0] == "scp"
        assert command[-2] == "unitree@192.168.123.164:/tmp/g1d-photo-TEST/d435_20261013_001"
        shutil.copytree(remote, Path(command[-1]) / remote.name)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_scp)
    destination = tmp_path / "photo"
    saved = copy_snapshot(
        "unitree@192.168.123.164",
        "/tmp/g1d-photo-TEST/d435_20261013_001",
        destination,
    )

    assert saved == destination / "d435_20261013_001"
    assert sorted(path.name for path in saved.iterdir()) == [
        "color.png", "depth_preview.png", "depth_raw.png", "metadata.json"
    ]
    assert json.loads((saved / "metadata.json").read_text())["camera_serial"] == "D435-test"
    assert not list(destination.glob(".d435-transfer-*"))


def test_incomplete_download_does_not_publish_a_snapshot(tmp_path, monkeypatch):
    def fake_scp(command, **kwargs):
        staged = Path(command[-1]) / "d435_20261013_002"
        staged.mkdir()
        (staged / "color.png").write_bytes(b"partial")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_scp)
    destination = tmp_path / "photo"
    with pytest.raises(RuntimeError, match="incomplete"):
        copy_snapshot(
            "unitree@192.168.123.164",
            "/tmp/g1d-photo-TEST/d435_20261013_002",
            destination,
        )
    assert list(destination.iterdir()) == []


def test_q_downloads_one_board_capture_and_w_stops(tmp_path, monkeypatch):
    from tools.collect_d435_to_laptop import collect_photos

    board = tmp_path / "board"
    board.mkdir()
    calls = []

    def fake_remote(command, **kwargs):
        calls.append(command)
        if command[0] == "ssh" and command[-1] == "mktemp -d /tmp/g1d-photo-XXXXXXXX":
            return subprocess.CompletedProcess(command, 0, stdout="/tmp/g1d-photo-TEST\n")
        if command[0] == "ssh" and "capture_d435_snapshot.py --output-dir" in command[-1]:
            remote_dir = command[-1].split("--output-dir ", 1)[1].strip("'\"")
            captured = board / Path(remote_dir).name
            captured.mkdir()
            for name in ("color.png", "depth_raw.png", "depth_preview.png"):
                (captured / name).write_bytes(b"png data")
            (captured / "metadata.json").write_text(
                json.dumps({"camera_serial": "D435-test", "depth_scale_m_per_unit": 0.001})
            )
            return subprocess.CompletedProcess(command, 0, stdout=f"SNAPSHOT_DIR={remote_dir}\n")
        if command[0] == "scp" and "-r" in command:
            remote_dir = command[-2].split(":", 1)[1]
            shutil.copytree(board / Path(remote_dir).name, Path(command[-1]) / Path(remote_dir).name)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_remote)
    output = tmp_path / "photo"
    collect_photos("unitree@192.168.123.164", output, iter((b"q", b"w")))

    snapshots = list(output.glob("d435_*"))
    assert len(snapshots) == 1
    assert (snapshots[0] / "color.png").read_bytes() == b"png data"
    assert (snapshots[0] / "metadata.json").is_file()
    assert sum(command[0] == "scp" and "-r" in command for command in calls) == 1


def test_corrupt_metadata_keeps_board_copy_for_recovery(tmp_path, monkeypatch):
    from tools.collect_d435_to_laptop import collect_photos

    cleanup_commands = []

    def fake_remote(command, **kwargs):
        if command[0] == "ssh" and command[-1] == "mktemp -d /tmp/g1d-photo-XXXXXXXX":
            return subprocess.CompletedProcess(command, 0, stdout="/tmp/g1d-photo-TEST\n")
        if command[0] == "scp" and "-r" in command:
            remote_dir = command[-2].split(":", 1)[1]
            staged = Path(command[-1]) / Path(remote_dir).name
            staged.mkdir()
            for name in ("color.png", "depth_raw.png", "depth_preview.png"):
                (staged / name).write_bytes(b"png data")
            (staged / "metadata.json").write_text("{broken")
        if command[0] == "ssh" and command[-1].startswith("rm -rf"):
            cleanup_commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_remote)
    output = tmp_path / "photo"
    collect_photos("unitree@192.168.123.164", output, iter((b"q", b"w")))

    assert not list(output.glob("d435_*"))
    assert cleanup_commands == []
