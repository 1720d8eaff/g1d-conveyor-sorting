"""Transport isolation/progress checks with fake publishers only."""
import importlib.util
from pathlib import Path
import threading
import time

import pytest

from g1_move.command_writer import create_command_writer_class

spec = importlib.util.spec_from_file_location(
    "writer_bench", Path(__file__).resolve().parents[1] / "tools/benchmark_command_writer.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class CRC:
    def __init__(self): self.values = []
    def Crc(self, cmd):
        value = round(sum(m.q + m.tau for m in cmd.motor_cmd)*1000)
        self.values.append(value)
        return value


class Publisher:
    def __init__(self):
        self.frames = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False
    def Write(self, cmd):
        self.frames.append(cmd)
        self.entered.set()
        if self.block: self.release.wait(3.)
        return True


def make_writer(publisher=None, **kwargs):
    publisher = publisher or Publisher()
    crc = CRC()
    cls = create_command_writer_class(bench.load_writer(), **kwargs)
    return cls(publisher, crc, bench.command()), publisher, crc


def wait_for(condition):
    deadline = time.perf_counter() + 1.
    while time.perf_counter() < deadline:
        if condition(): return
        time.sleep(.001)
    raise AssertionError("condition did not become true")


def test_blocked_publish_does_not_block_read_or_update_and_preserves_in_flight_frame():
    writer, publisher, crc = make_writer()
    publisher.block = True
    done = threading.Event()
    try:
        writer.start()
        assert publisher.entered.wait(1.)
        old = publisher.frames[0]
        def change():
            writer.update_targets({16: .1})
            writer.update_shoulder_command(.2, .3, expected_kp=40., expected_kd=1.)
            assert writer.get_targets()[16] == .2
            assert writer.get_shoulder_command()["tau"] == .3
            done.set()
        update = threading.Thread(target=change, daemon=True)
        update.start()
        assert done.wait(.1), "transport lock blocked command access"
        assert old.motor_cmd[16].q == 0.
        assert old.motor_cmd[16].tau == 0.
        publisher.block = False
        publisher.release.set()
        wait_for(lambda: any(frame.motor_cmd[16].q == .2 for frame in publisher.frames))
        new = next(frame for frame in publisher.frames if frame.motor_cmd[16].q == .2)
        assert new is not old
        assert new.motor_cmd[16].tau == .3
        assert new.crc == 500
    finally:
        publisher.release.set()
        assert writer.stop()


def test_same_frame_crc_is_cached_and_changed_frame_gets_new_crc():
    writer, publisher, crc = make_writer()
    try:
        writer.start()
        wait_for(lambda: len(publisher.frames) >= 5)
        assert len(crc.values) == 1
        writer.update_targets({16: .1})
        wait_for(lambda: any(frame.motor_cmd[16].q == .1 for frame in publisher.frames))
        wait_for(lambda: len(publisher.frames) >= 10)
        assert crc.values == [0, 100]
        assert all(frame.crc == round(frame.motor_cmd[16].q*1000) for frame in publisher.frames)
    finally:
        assert writer.stop()


def test_invalid_shoulder_update_preserves_command_and_snapshot():
    writer, _, _ = make_writer()
    before = writer._send_snapshot
    with pytest.raises(ValueError, match="gains"):
        writer.update_shoulder_command(.2, .3, expected_kp=41., expected_kd=1.)
    assert writer._send_snapshot is before
    assert writer.get_shoulder_command()["q"] == 0.


def test_stuck_send_progress_faults_even_while_thread_alive():
    now = [10.]
    writer, publisher, _ = make_writer(clock=lambda: now[0])
    publisher.block = True
    try:
        writer.start()
        assert publisher.entered.wait(1.)
        assert writer.is_running()
        now[0] += .151
        health = writer.get_publish_health()
        assert health["in_flight"]
        assert health["completed_count"] == 0
        with pytest.raises(RuntimeError, match="发送.*超时"):
            writer.raise_if_failed()
    finally:
        publisher.release.set()
        assert writer.stop()


def test_successful_send_records_duration_and_intervals():
    writer, publisher, _ = make_writer()
    try:
        writer.start()
        wait_for(lambda: len(publisher.frames) >= 5)
        health = writer.get_publish_health()
        assert health["completed_count"] >= 4
        assert health["last_completed_monotonic"] >= health["started_monotonic"]
        assert health["max_duration_s"] >= 0.
        assert health["max_interval_s"] > 0.
        assert health["last_success_age_s"] < .15
        writer.raise_if_failed()
    finally:
        assert writer.stop()


def test_stop_cannot_claim_success_while_publish_is_blocked():
    writer, publisher, _ = make_writer()
    publisher.block = True
    try:
        writer.start()
        assert publisher.entered.wait(1.)
        assert writer.stop() is False
        assert writer.is_running()
    finally:
        publisher.release.set()
        assert writer.stop()
    assert not writer.is_running()


def test_publisher_exception_is_preserved():
    class BrokenPublisher(Publisher):
        def Write(self, cmd): raise OSError("fake publish failure")
    writer, _, _ = make_writer(BrokenPublisher())
    try:
        writer.start()
        wait_for(lambda: not writer.is_running())
        with pytest.raises(RuntimeError, match="fake publish failure"):
            writer.raise_if_failed()
        health = writer.get_publish_health()
        assert health["completed_count"] == 0
        assert health["in_flight"] is False
        assert health["last_error"]
    finally:
        assert writer.stop()


@pytest.mark.parametrize("result", [False, None, 1])
def test_only_explicit_publish_success_updates_completion(result):
    class UnconfirmedPublisher(Publisher):
        def Write(self, cmd): return result
    writer, _, _ = make_writer(UnconfirmedPublisher())
    try:
        writer.start()
        wait_for(lambda: not writer.is_running())
        with pytest.raises(RuntimeError, match="未确认发送成功"):
            writer.raise_if_failed()
        health = writer.get_publish_health()
        assert health["completed_count"] == 0
        assert health["in_flight"] is False
        assert health["last_error"]
    finally:
        assert writer.stop()


def test_late_completion_is_latched_without_stopping_the_hold_stream():
    now = [10.]
    class SlowFirstPublisher(Publisher):
        def Write(self, cmd):
            if not self.frames: now[0] += .2
            return super().Write(cmd)
    writer, publisher, _ = make_writer(SlowFirstPublisher(), clock=lambda: now[0])
    try:
        writer.start()
        wait_for(lambda: len(publisher.frames) >= 4)
        health = writer.get_publish_health()
        assert health["max_duration_s"] == pytest.approx(.2)
        assert health["max_interval_s"] == pytest.approx(.2)
        assert health["last_success_age_s"] == 0.
        with pytest.raises(RuntimeError, match="发送.*超时"):
            writer.raise_if_failed()
        assert writer.is_running()
        previous = len(publisher.frames)
        wait_for(lambda: len(publisher.frames) > previous)
        with pytest.raises(RuntimeError, match="发送.*超时"):
            writer.raise_if_failed()
    finally:
        assert writer.stop()


def test_completion_gap_is_latched_even_when_individual_writes_are_fast():
    stamps = iter([10., 10., 10.001, 10.2, 10.201])
    def clock(): return next(stamps, 10.201)
    writer, publisher, _ = make_writer(clock=clock)
    try:
        writer.start()
        wait_for(lambda: len(publisher.frames) >= 4)
        health = writer.get_publish_health()
        assert health["max_duration_s"] == pytest.approx(.001)
        assert health["max_interval_s"] == pytest.approx(.2)
        with pytest.raises(RuntimeError, match="发送.*超时"):
            writer.raise_if_failed()
        assert writer.is_running()
    finally:
        assert writer.stop()


def test_all_target_input_copies_only_changed_slot_and_preserves_complete_old_frame():
    import copy
    cmd = bench.command()
    cmd.mode_pr, cmd.mode_machine, cmd.reserve = 0, 5, [17, 23, 31, 47]
    for index, motor in enumerate(cmd.motor_cmd):
        motor.q = index/1024.
        motor.dq = index/2048.
        motor.tau = -index/512.
        motor.reserve = [index+71]
    cls = create_command_writer_class(bench.load_writer())
    writer = cls(Publisher(), CRC(), cmd)
    old = writer._send_snapshot
    old_saved = copy.deepcopy(old)
    targets = writer.get_targets()
    assert len(targets) == 16
    targets[16] += .125
    writer.update_targets(targets)
    new = writer._send_snapshot
    assert new is not old
    assert new.motor_cmd is not old.motor_cmd
    assert old == old_saved
    assert new.reserve == old.reserve
    assert new.reserve is not cmd.reserve
    assert new.mode_pr == old.mode_pr and new.mode_machine == old.mode_machine
    for index in range(35):
        motor = new.motor_cmd[index]
        assert motor.reserve == old.motor_cmd[index].reserve
        assert motor.reserve is not cmd.motor_cmd[index].reserve
        if index == 16:
            assert motor is not old.motor_cmd[index]
            expected = dict(old.motor_cmd[index].__dict__, q=targets[16])
            assert motor.__dict__ == expected
        else:
            assert motor is old.motor_cmd[index]
    assert writer.get_targets() == targets
    first = new
    writer.update_shoulder_command(targets[16]+.25, .75, expected_kp=40., expected_kd=1.)
    last = writer._send_snapshot
    assert last.motor_cmd[16] is not first.motor_cmd[16]
    assert first.motor_cmd[16].q == targets[16]
    assert first.motor_cmd[16].tau == old.motor_cmd[16].tau
    assert last.motor_cmd[16].q == targets[16]+.25
    assert last.motor_cmd[16].tau == .75
    assert old == old_saved


def test_identical_updates_preserve_snapshot_and_do_not_recompute_crc():
    writer, publisher, crc = make_writer()
    try:
        writer.start()
        wait_for(lambda: len(publisher.frames) >= 3)
        snapshot = writer._send_snapshot
        for _ in range(3):
            writer.update_targets(writer.get_targets())
            writer.update_shoulder_command(0., 0., expected_kp=40., expected_kd=1.)
            assert writer._send_snapshot is snapshot
        previous = len(publisher.frames)
        wait_for(lambda: len(publisher.frames) >= previous+3)
        assert crc.values == [0]
    finally:
        assert writer.stop()
