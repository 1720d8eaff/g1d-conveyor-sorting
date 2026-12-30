"""Hardware-free checks for the terminal capture loop and saved RGB-D format."""

from contextlib import contextmanager
import json
from types import SimpleNamespace

import cv2
import numpy as np

from tools import capture_d435_snapshot as capture


class Frame:
    def __init__(self, pixels, intrinsics=None):
        self.pixels = pixels
        self.profile = SimpleNamespace(
            as_video_stream_profile=lambda: SimpleNamespace(intrinsics=intrinsics)
        )

    def get_data(self):
        return self.pixels


def test_q_saves_distinct_snapshots_and_w_exits(tmp_path, monkeypatch, capsys):
    intrinsics = SimpleNamespace(
        fx=400.0, fy=400.0, ppx=1.0, ppy=1.0, model="none", coeffs=[0.0] * 5
    )
    color = Frame(np.full((3, 4, 3), 80, dtype=np.uint8), intrinsics)
    depth = Frame(np.full((3, 4), 1000, dtype=np.uint16))
    device = SimpleNamespace(
        first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: 0.001),
        get_info=lambda _key: "D435-test",
    )
    profile = SimpleNamespace(get_device=lambda: device)
    rs = SimpleNamespace(camera_info=SimpleNamespace(serial_number="serial_number"))
    keys = iter((b"q", b"q", b"w"))

    @contextmanager
    def fake_terminal():
        yield 0

    monkeypatch.setattr(capture, "single_key_input", fake_terminal)
    monkeypatch.setattr(capture.os, "read", lambda _fd, _length: next(keys))
    monkeypatch.setattr(capture, "next_frames", lambda *_args: (color, depth))
    capture.collect(None, None, profile, tmp_path, rs, cv2, np)

    folders = sorted(path for path in tmp_path.iterdir() if path.is_dir())
    assert len(folders) == 2
    assert folders[0] != folders[1]
    for folder in folders:
        assert cv2.imread(str(folder / "color.png")).shape == (3, 4, 3)
        saved_depth = cv2.imread(str(folder / "depth_raw.png"), cv2.IMREAD_UNCHANGED)
        assert saved_depth.dtype == np.uint16
        assert np.all(saved_depth == 1000)
        assert (folder / "depth_preview.png").is_file()
        metadata = json.loads((folder / "metadata.json").read_text())
        assert metadata["camera_serial"] == "D435-test"
        assert metadata["depth_scale_m_per_unit"] == 0.001
        assert metadata["color_intrinsics"]["fx"] == 400.0
    assert capsys.readouterr().out.count("SNAPSHOT_DIR=") == 2
