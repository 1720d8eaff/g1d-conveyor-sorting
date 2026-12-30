"""Reproduce the existing writer lock hazard with no SDK or hardware access."""
import importlib.util
from pathlib import Path
import threading

import pytest

path = Path(__file__).resolve().parents[1] / "tools/benchmark_command_writer.py"
spec = importlib.util.spec_from_file_location("benchmark_command_writer", path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize("stage", ["crc", "publish"])
def test_existing_transport_lock_blocks_reader_even_when_transport_releases_gil(stage):
    """The block is caused by the command lock, independently of CPU/GIL load."""
    entered, release, read_started, read_done = [threading.Event() for _ in range(4)]

    class CRC:
        def Crc(self, cmd):
            if stage == "crc":
                entered.set()
                assert release.wait(2.)
            return 0

    class Publisher:
        def Write(self, cmd):
            if stage == "publish":
                entered.set()
                assert release.wait(2.)

    writer = bench.load_writer()(Publisher(), CRC(), bench.command())

    def read():
        read_started.set()
        writer.get_targets()
        writer.get_shoulder_command()
        read_done.set()

    reader = threading.Thread(target=read, daemon=True)
    try:
        writer.start()
        assert entered.wait(1.)
        reader.start()
        assert read_started.wait(1.)
        assert not read_done.wait(.17), "reader unexpectedly bypassed the publish lock"
        writer._stop.set()
        release.set()
        assert read_done.wait(1.)
    finally:
        writer._stop.set()
        release.set()
        assert writer.stop()
        reader.join(1.)
    writer.raise_if_failed()


def test_loader_ignores_all_backend_imports_and_top_level_calls(tmp_path):
    source = bench.BACKEND.read_text(encoding="utf-8")
    poisoned = tmp_path / "backend.py"
    poisoned.write_text("raise AssertionError('module setup executed')\n"
                        "import definitely_missing_robot_sdk\n" + source, encoding="utf-8")
    writer = bench.load_writer(poisoned)(bench.FakePublisher(), bench.FakeCRC(), bench.command())
    assert writer.get_targets()[16] == 0.
    assert writer.get_shoulder_command()["kp"] == 40.
