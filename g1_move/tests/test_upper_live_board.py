"""Reviewed upper policy through the actual board adapter, with no robot I/O."""
import copy
import threading
from types import SimpleNamespace

import pytest

from g1_move.command_writer import create_command_writer_class
from g1_move.gravity_runtime import GravityRuntime
from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.precision_feedback import make_precision_cache_class
from g1_move.precision_strategy import UpperPrecisionStrategy
from g1_move.teleop_board import create_backend_class
from g1_move.upper_commissioning import LEFT, ReviewedUpperPilot
from test_command_writer import CRC, Publisher, bench
from test_precision_board_integration import push
from test_precision_feedback import OriginalCacheFacade
from test_teleop_board import Base, Clock
from test_upper_commissioning import NOW, config as reviewed_config


class FakeGravityWorker:
    """Synthetic 2 Nm gravity with real lifecycle and deliberately late replies."""
    def __init__(self, context, clock):
        self.context, self.clock = copy.deepcopy(context), clock
        self.closed, self.delay = False, False
        self.entered, self.release = threading.Event(), threading.Event()
        self.requests = 0

    def snapshot(self):
        return dict(pid=123, startup_ms=837., closed=self.closed, broken=False,
                    worker_id="isolated", backend="synthetic", python="3.11", returncode=None)

    def __call__(self, *, state, context):
        self.requests += 1
        if self.delay:
            self.entered.set()
            assert self.release.wait(3.)
        return dict(context=copy.deepcopy(context),
                    sample_monotonic=state["sample_monotonic"],
                    computed_monotonic=self.clock(), positions=dict(state["positions"]),
                    gravity_nm={n: 2. if n == LEFT else 0. for n in UPPER_JOINTS},
                    gravity_frame="AGV_link", backend="synthetic", source="isolated fake worker")

    def close(self):
        self.closed = True
        self.release.set()


@pytest.fixture
def live_board(tmp_path):
    clock, workers = Clock(), []
    python, script = tmp_path / "python", tmp_path / "worker.py"
    python.touch()
    script.touch()
    startup = SimpleNamespace(delay=False, entered=threading.Event(), release=threading.Event())

    def factory(argv, *, context, **kwargs):
        if startup.delay:
            startup.entered.set()
            assert startup.release.wait(3.)
        worker = FakeGravityWorker(context, clock)
        workers.append(worker)
        return worker

    runtime = GravityRuntime(dict(worker_python=str(python), worker_script=str(script),
        bundle=str(tmp_path), runtime=None), provider_factory=factory)
    policy = ReviewedUpperPilot(reviewed_config(), use_marker=tmp_path / "review.used.json",
                                utcnow=lambda: NOW)
    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=Base))
    b = cls(clock=clock, start_monitor=False, precision_policy=policy,
        precision_strategy=UpperPrecisionStrategy(runtime), gravity_runtime=runtime,
        preflight=lambda: dict(lowcmd_publishers=0, lowcmd_subscriptions=1,
                               preflight_monotonic=clock()))
    b.arm(dict(epoch=b._control.epoch, physical_ready=True))
    b._mode_thread.join(1.)
    assert b._state == "ARMED"
    seed = bench.command()
    for name in UPPER_JOINTS:
        seed.motor_cmd[MOTOR_INDICES[name]].kp, seed.motor_cmd[MOTOR_INDICES[name]].kd = policy._gains(name)
    publisher = Publisher()
    writer = create_command_writer_class(bench.load_writer())(publisher, CRC(), seed)
    writer.update_targets(b._writer.get_targets())
    writer.is_running = lambda: True
    writer.raise_if_failed = lambda: None
    b._writer, b._high_level_released = writer, True
    b._cache = make_precision_cache_class(OriginalCacheFacade, clock=clock)()
    b.q[MOTOR_INDICES[LEFT]] -= .05
    for _ in range(165):
        push(b, clock)
        b.monitor_once()
    assert b.precision_status()["entry"]["qualified"]
    payload = dict(epoch=b._control.epoch, reviewed_profile_id=policy.describe()["profile_id"])
    h = SimpleNamespace(board=b, clock=clock, runtime=runtime, workers=workers, startup=startup,
                        writer=writer, publisher=publisher, payload=payload)
    yield h
    startup.release.set()
    for worker in workers:
        worker.release.set()
    runtime.close()
    b._diagnostics.close()
    assert not publisher.frames


def launch(call):
    result = {}

    def run():
        try:
            result["value"] = call()
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def finish(thread):
    thread.join(3.)
    assert not thread.is_alive()


def start(h):
    h.board.precision_prepare(dict(h.payload))
    response = h.board.precision_begin(dict(h.payload, physical_ready=True))
    push(h.board, h.clock, dt=.001)
    h.board.monitor_once()  # One unchanged hold synchronization, before transfer.
    return response


def test_preparation_never_writes_and_transfer_waits_for_manual_tracking(live_board):
    h = live_board
    before = h.writer.get_joint_command_snapshot()
    with pytest.raises(ValueError, match="准备重力"):
        h.board.precision_begin(dict(h.payload, physical_ready=True))
    assert h.workers == []
    result = h.board.precision_prepare(dict(h.payload))
    assert result["accepted"] and result["precision_runtime"]["prepared"]
    assert h.writer.get_joint_command_snapshot() == before
    assert h.workers[0].requests == 0
    response = h.board.precision_begin(dict(h.payload, physical_ready=True))
    assert response["accepted"] and h.writer.get_joint_command_snapshot() == before
    push(h.board, h.clock, dt=.001)
    h.board.monitor_once()
    for _ in range(600):
        push(h.board, h.clock)
        h.board.monitor_once()
        status = h.board.precision_status()
        assert status["active"], status
        if status["phase"] == "ready_to_track":
            break
    assert status["phase"] == "ready_to_track"
    transferred = h.writer.get_joint_command_snapshot()["commands"]
    assert transferred[LEFT]["q"] == pytest.approx(before["commands"][LEFT]["q"]-.05)
    assert transferred[LEFT]["tau"] == pytest.approx(2.)
    for name in UPPER_JOINTS:
        if name != LEFT:
            assert transferred[name] == before["commands"][name]
    for _ in range(10):
        push(h.board, h.clock)
        h.board.monitor_once()
    assert h.board.precision_status()["phase"] == "ready_to_track"
    assert h.writer.get_joint_command_snapshot()["commands"] == transferred
    h.board.precision_tracking(dict(h.payload, run_id=response["run_id"], physical_ready=True))
    push(h.board, h.clock)
    h.board.monitor_once()
    tracking = h.writer.get_joint_command_snapshot()["commands"]
    assert h.board.precision_status()["phase"] == "tracking"
    assert tracking[LEFT]["q"] > transferred[LEFT]["q"]
    assert tracking[LEFT]["tau"] == pytest.approx(2.)
    assert not h.publisher.frames


def test_stop_during_prepare_returns_and_late_startup_is_never_available(live_board):
    h = live_board
    h.startup.delay = True
    before = h.writer.get_joint_command_snapshot()
    preparing, result = launch(lambda: h.board.precision_prepare(dict(h.payload)))
    assert h.startup.entered.wait(1.)
    reader, read_result = launch(h.board.snapshot)
    stopper, stop_result = launch(lambda: h.board.command(dict(action="stop")))
    try:
        reader.join(.5)
        stopper.join(.5)
        assert not reader.is_alive(), "state read waited for cold model startup"
        assert not stopper.is_alive(), "STOP waited for cold model startup"
        assert "error" not in read_result and "error" not in stop_result
        assert h.board._state == "RECOVERY_REQUIRED"
        assert not h.runtime.snapshot()["prepared"]
        assert h.writer.get_joint_command_snapshot() == before
    finally:
        h.startup.release.set()
        finish(preparing)
        finish(reader)
        finish(stopper)
    assert "error" in result and "value" not in result
    h.runtime.close()
    assert h.workers[0].closed
    assert not h.runtime.snapshot()["prepared"]
    assert h.writer.get_joint_command_snapshot() == before


def test_stop_interrupts_worker_and_late_prediction_cannot_commit(live_board):
    h = live_board
    start(h)
    before = h.writer.get_joint_command_snapshot()
    worker = h.workers[0]
    worker.delay = True
    push(h.board, h.clock)
    ticking, tick_result = launch(h.board.monitor_once)
    assert worker.entered.wait(1.)
    stopper, stop_result = launch(lambda: h.board.command(dict(action="stop")))
    try:
        stopper.join(.5)
        assert not stopper.is_alive(), "STOP waited for gravity prediction"
        assert "error" not in stop_result
        finish(ticking)
        assert "error" not in tick_result
        assert worker.closed
        assert not h.runtime.snapshot()["prepared"]
        assert not h.board._precision.active
        assert h.board._state == "RECOVERY_REQUIRED"
        assert h.writer.get_joint_command_snapshot() == before
    finally:
        worker.release.set()
        finish(ticking)
        finish(stopper)


def test_bounded_raw_feedback_admits_and_completes_transfer_without_changing_inactive_commands(live_board):
    h = live_board
    wrist = "left_wrist_pitch_joint"
    index = MOTOR_INDICES[wrist]
    anchor = h.board.q[index]
    h.board._precision._reset_history()
    for i in range(165):
        h.board.dq[index] = .056 if i % 2 else -.056
        h.board.dq[MOTOR_INDICES[LEFT]] = .04 if i % 20 == 0 else 0.
        h.board.q[index] = anchor + (.00004 if i % 2 else -.00004)
        push(h.board, h.clock)
        h.board.monitor_once()
    raw = h.board.precision_feedback()
    assert not raw["raw_static"]["qualified"]
    entry = h.board.precision_status()["entry"]
    assert entry["qualified"] and entry["entry_kind"] == "bounded_support_transfer"
    assert entry["evidence"]["joints"][wrist]["raw_dq_peak_abs_rad_s"] == .056
    assert entry["evidence"]["joints"][LEFT]["raw_dq_peak_abs_rad_s"] == .04
    assert not entry["physical_stop_verified"] and not entry["identification_verified"]
    before = h.writer.get_joint_command_snapshot()["commands"]
    start(h)
    for i in range(600):
        # The inactive raw spike may fall between owner reads; its complete
        # interval remains checked even though strict raw-static is false.
        h.board.dq[index] = .056 if i % 2 else -.056
        h.board.dq[MOTOR_INDICES[LEFT]] = .04 if i < 400 and i % 20 == 0 else 0.
        push(h.board, h.clock, dt=.005)
        h.board.dq[index] = 0.
        h.board.dq[MOTOR_INDICES[LEFT]] = 0.
        push(h.board, h.clock, dt=.015)
        h.board.monitor_once()
        status = h.board.precision_status()
        assert status["active"], status
        if status["phase"] == "ready_to_track":
            break
    assert status["phase"] == "ready_to_track"
    candidate = status["candidate"]
    assert candidate["initial_residual_bias_nm"] == candidate["current_residual_bias_nm"]
    assert not candidate["integral_enabled"]
    assert candidate["ideal_torque_before_nm"] == pytest.approx(candidate["ideal_torque_after_nm"], abs=1e-12)
    after = h.writer.get_joint_command_snapshot()["commands"]
    for name in UPPER_JOINTS:
        if name != LEFT:
            assert after[name] == before[name]
    assert after[LEFT]["tau"] == pytest.approx(2.)


@pytest.mark.parametrize("defect", ["selected_speed", "inactive_speed", "encoder_span"])
def test_bounded_entry_retains_all_raw_window_rejections(live_board, defect):
    h = live_board
    wrist = "left_wrist_pitch_joint"
    h.board._precision._reset_history()
    for i in range(165):
        name = LEFT if defect == "selected_speed" else wrist
        index = MOTOR_INDICES[name]
        old_q, old_dq = h.board.q[index], h.board.dq[index]
        if i == 140:
            if defect == "encoder_span":
                h.board.q[index] += .00101
            else:
                h.board.dq[index] = .075001
        push(h.board, h.clock)
        h.board.monitor_once()
        h.board.q[index], h.board.dq[index] = old_q, old_dq
    entry = h.board.precision_status()["entry"]
    assert not entry["qualified"]
    evidence = entry["evidence"]["joints"][LEFT if defect == "selected_speed" else wrist]
    reason = "encoder_position_span_exceeds_budget" if defect == "encoder_span" else "raw_speed_peak_exceeds_declared_limit"
    assert reason in evidence["reasons"]
    h.board.precision_prepare(dict(h.payload))
    with pytest.raises(ValueError):
        h.board.precision_begin(dict(h.payload, physical_ready=True))
    assert not h.board.precision_status()["active"]


@pytest.mark.parametrize("name,speed", [(LEFT, .075001), ("left_wrist_pitch_joint", .075001)])
def test_transfer_rejects_intervening_raw_speed_spike_after_recovery(live_board, name, speed):
    h = live_board
    start(h)
    before = h.writer.get_joint_command_snapshot()
    index = MOTOR_INDICES[name]
    h.board.dq[index] = speed
    push(h.board, h.clock, dt=.005)
    h.board.dq[index] = 0.
    push(h.board, h.clock, dt=.015)
    h.board.monitor_once()
    status = h.board.precision_status()
    assert not status["active"] and status["requires_recovery"]
    assert name + " raw interval speed exceeded" in status["reason"]
    assert h.writer.get_joint_command_snapshot() == before
