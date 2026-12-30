#!/usr/bin/env python3
"""Bounded, wall-clock upper-control benchmark with no robot SDK or network.

Production BoardBackend, PrecisionExperimentOwner, raw cache, strategy and CAS
writer run unchanged. Only the hardware base, LowState source, CRC and publisher
are replaced. Positions remain a fixture, not a simulated or measured plant.
Python 3.8 standard library parent; optional real dynamics subprocess.
"""
import argparse
import ast
import copy
from datetime import datetime, timedelta, timezone
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

from g1_move.command_writer import create_command_writer_class
from g1_move.gravity_runtime import GravityRuntime
from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.precision_feedback import make_precision_cache_class
from g1_move.precision_strategy import UpperPrecisionStrategy
from g1_move.teleop_board import create_backend_class
from g1_move.upper_commissioning import LEFT, ReviewedUpperPilot


def load_definitions(path):
    """AST-load only audited definitions; never run backend imports/startup."""
    names = {"LowStateCache", "write_command", "ContinuousCommandWriter"}
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError("backend source lacks the three expected definitions")
    ns = dict(threading=threading, time=time, math=math, Any=Any, Dict=Dict,
              List=List, Optional=Optional, Tuple=Tuple, LowState_=object,
              ChannelPublisher=object, CRC=object, CONTROL_DT=.002,
              CONTROL_INDICES=[12, 14] + list(range(15, 29)))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(count=0, p50_ms=None, p95_ms=None, p99_ms=None, max_ms=None)
    def pct(p):
        return values[min(len(values)-1, math.ceil(len(values)*p)-1)] * 1000
    return dict(count=len(values), p50_ms=statistics.median(values)*1000,
                p95_ms=pct(.95), p99_ms=pct(.99), max_ms=values[-1]*1000,
                over_50ms=sum(value > .05 for value in values))


class Timings:
    def __init__(self):
        self.events = {}

    def wrap(self, obj, name, label=None):
        original = getattr(obj, name)
        events = self.events.setdefault(label or name, [])
        def measured(*args, **kwargs):
            start = time.monotonic()
            try:
                return original(*args, **kwargs)
            finally:
                events.append((start, time.monotonic()-start))
        setattr(obj, name, measured)


class NoHardwareBase:
    """Only the base resource/state contract; no ARM or SDK methods exist."""
    def __init__(self, interface="offline"):
        self._state_lock = threading.RLock()
        self._execution_lock = threading.Lock()
        self._mode_operation_lock = threading.Lock()
        self._state = "DISARMED"
        self._writer = self._lowcmd_publisher = None
        self._execution_thread = self._active_goal_id = None
        self._cancel_event = threading.Event()
        self._shutdown_requested = threading.Event()

    def _check_running_safety(self, writer):
        # SDK/hardware-specific checks are outside this isolated benchmark.
        pass

    def _require_recovery(self):
        self._state = "RECOVERY_REQUIRED"
        return "offline benchmark retained its last fake-publisher command"


class CountingPublisher:
    def __init__(self):
        self.frames = 0
        self.stamps = []

    def Write(self, command):
        self.frames += 1
        self.stamps.append(time.monotonic())
        return True


class NoCRC:
    def Crc(self, command):
        return 0


class FixtureGravity:
    """Fallback only: return fixture gravity, no learned/control algorithm."""
    def __init__(self, gravity):
        self.gravity = gravity
        self.closed = False

    def snapshot(self):
        return dict(pid=None, startup_ms=0., closed=self.closed, broken=False,
                    returncode=None, backend="fixed fixture; no dynamics worker",
                    worker_id="fixture", python=sys.version.split()[0])

    def __call__(self, *, state, context):
        return dict(context=dict(context), positions=dict(state["positions"]),
                    sample_monotonic=state["sample_monotonic"],
                    computed_monotonic=time.monotonic(),
                    gravity_nm=dict(self.gravity), gravity_frame="AGV_link",
                    backend="fixture", source="fixed offline fixture, no plant")

    def close(self):
        self.closed = True


def fixture(path):
    saved = json.loads(path.read_text())
    experiment = saved.get("precision_experiment", saved)
    candidate = experiment["candidate"]
    packet = candidate["gravity_prediction"]
    commands = copy.deepcopy(experiment["last_committed_snapshot"]["commands"])
    for name, target in candidate["original_nominal_targets"].items():
        commands[name]["q"] = target
    for command in commands.values():
        command["tau"] = 0.
    return commands, dict(packet["positions"]), dict(packet["gravity_nm"])


def run(args):
    definitions = load_definitions(args.backend_source)
    commands, positions, gravity = fixture(args.fixture)
    timers, stop = Timings(), threading.Event()
    threads, errors, gc_events, gc_starts = [], [], [], {}
    loop_rows, publications = [], CountingPublisher()
    workload = dict(lowstate=0, live_snapshots=0, full_snapshots=0,
                    live_bytes=0, full_bytes=0)
    now = datetime.now(timezone.utc)
    configuration = json.loads(args.candidate.read_text())
    configuration.update(activation="reviewed_manual_session",
        profile_id="offline-benchmark-" + now.strftime("%Y%m%dT%H%M%S%fZ"),
        review=dict(reference="isolated fake-publisher timing fixture; not robot authorization",
                    reviewed_at=now.isoformat()),
        expires_at=(now+timedelta(hours=1)).isoformat())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gc_enabled_at_start = gc.isenabled()
    def gc_callback(phase, info):
        generation = info["generation"]
        if phase == "start":
            gc_starts[generation] = time.monotonic()
        elif generation in gc_starts:
            started = gc_starts.pop(generation)
            gc_events.append(dict(start=started, duration_s=time.monotonic()-started,
                                  generation=generation, collected=info.get("collected")))
    gc.callbacks.append(gc_callback)
    runtime = board = writer = None
    terminal = None
    begin_time = ready_time = None
    reason, completed = "not started", False
    wall_started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="g1-upper-offline-") as temporary:
        scratch = Path(temporary)
        try:
            policy = ReviewedUpperPilot(configuration, use_marker=scratch / "offline.used.json")
            if args.runtime_config:
                runtime = GravityRuntime(args.runtime_config)
            else:
                config = dict(worker_python=str(Path(sys.executable).resolve()),
                              worker_script=str(Path(__file__).resolve()),
                              bundle=str(scratch), runtime=None)
                runtime = GravityRuntime(config, provider_factory=lambda *a, **k: FixtureGravity(gravity))
            strategy = UpperPrecisionStrategy(runtime)
            cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=NoHardwareBase))
            board = cls(start_monitor=False, precision_policy=policy,
                        precision_strategy=strategy, gravity_runtime=runtime,
                        diagnostics_dir=scratch / "diagnostics")
            board._cache = make_precision_cache_class(definitions["LowStateCache"])()
            command = SimpleNamespace(crc=0, motor_cmd=[SimpleNamespace(
                q=0., dq=0., kp=0., kd=0., tau=0., mode=0) for _ in range(35)])
            for name, motor in commands.items():
                command.motor_cmd[MOTOR_INDICES[name]] = SimpleNamespace(**motor)
            writer = create_command_writer_class(definitions["ContinuousCommandWriter"])(
                publications, NoCRC(), command)
            board._writer, board._lowcmd_publisher = writer, publications
            writer.start()
            # This only installs an in-process fixture; NoHardwareBase cannot ARM.
            board._state, board._high_level_released = "ARMED", True
            board._configure_arm_origin()
            initial_commands = writer.get_joint_command_snapshot()["commands"]
            for name in ("_raw", "_check_raw_interval", "_capture_active",
                         "prepare_step", "commit_step", "tick"):
                timers.wrap(board._precision, name, "owner." + name)
            timers.wrap(board, "precision_feedback", "board.precision_feedback")
            # The owner captured its callable during construction.
            timers.wrap(board._cache, "precision_snapshot", "cache.precision_snapshot")
            timers.wrap(board._cache, "callback", "cache.callback")
            timers.wrap(policy, "authorize", "policy.authorize")
            timers.wrap(writer, "compare_and_update_joint_commands", "writer.CAS")
            timers.wrap(strategy, "_predict", "strategy.gravity_predict")
            timers.wrap(strategy, "step", "strategy.step")
            timers.wrap(runtime, "predict", "runtime.predict")

            def launch(name, call):
                def guarded():
                    try:
                        call()
                    except Exception as exc:
                        errors.append(dict(thread=name, error=type(exc).__name__ + ": " + str(exc)))
                        stop.set()
                thread = threading.Thread(target=guarded, name=name, daemon=True)
                threads.append(thread)
                thread.start()

            def periodic(period, operation):
                deadline = time.monotonic()
                while not stop.is_set():
                    operation()
                    deadline += period
                    delay = deadline-time.monotonic()
                    if delay < -period:
                        deadline = time.monotonic()
                        delay = 0.
                    stop.wait(max(0., delay))

            msg = SimpleNamespace(motor_state=[SimpleNamespace(q=0., dq=0., motorstate=0)
                for _ in range(35)], mode_machine=5, mode_pr=0, tick=0)
            for name, value in positions.items():
                msg.motor_state[MOTOR_INDICES[name]].q = value
            def feedback():
                msg.tick += 2
                board._cache.callback(msg)
                workload["lowstate"] += 1
            launch("synthetic-lowstate", lambda: periodic(.002, feedback))
            if not board._cache.wait(1.):
                raise RuntimeError("synthetic LowState source did not start")

            def monitor():
                while not stop.is_set():
                    at = time.monotonic()
                    controller = board._precision._controller
                    previous_commit = controller.last_now if controller is not None else None
                    board.monitor_once()
                    after = time.monotonic()
                    controller = board._precision._controller
                    loop_rows.append(dict(start=at, duration_s=after-at,
                        phase=board._precision._phase,
                        commits=board._precision._commits,
                        elapsed_from_previous_commit_s=(at-previous_commit
                            if previous_commit is not None else None),
                        completion_from_previous_commit_s=(after-previous_commit
                            if previous_commit is not None else None),
                        last_accepted_monotonic=(controller.last_now if controller else None)))
                    if args.schedule == "fixed_delay":
                        stop.wait(.01)
                    else:
                        stop.wait(max(0., .01-(after-at)))
            launch("production-monitor-once", monitor)

            def polling(detail, interval):
                kind = "full" if detail else "live"
                log_path = args.output.with_name(args.output.stem + "." + kind + ".jsonl")
                with log_path.open("w") as stream:
                    def poll():
                        started = time.monotonic()
                        payload = json.dumps(board.snapshot(precision_detail=detail),
                                             ensure_ascii=False, separators=(",", ":"))
                        stream.write(payload + "\n")
                        stream.flush()
                        workload[kind + "_snapshots"] += 1
                        workload[kind + "_bytes"] += len(payload.encode("utf-8"))
                        timers.events.setdefault("poll." + kind, []).append(
                            (started, time.monotonic()-started))
                    periodic(interval, poll)
            launch("live-snapshot-20Hz", lambda: polling(False, .05))
            launch("full-snapshot-10Hz", lambda: polling(True, .1))
            payload = dict(epoch=board._control.epoch,
                           reviewed_profile_id=policy.describe()["profile_id"])
            prepared = board.precision_prepare(dict(payload))
            entry_deadline = time.monotonic() + 8.
            while not stop.is_set() and time.monotonic() < entry_deadline:
                with board._teleop_lock:
                    qualified = board._precision._entry.get("qualified")
                if qualified:
                    break
                stop.wait(.05)
            else:
                raise RuntimeError("bounded synthetic hold admission did not qualify")
            response = board.precision_begin(dict(payload, physical_ready=True))
            begin_time = time.monotonic()
            deadline = begin_time + args.duration
            while not stop.is_set() and time.monotonic() < deadline:
                with board._teleop_lock:
                    phase = board._precision._phase
                    active = board._precision._active
                    phase_reason = board._precision._reason
                if not active:
                    reason = phase_reason
                    break
                if phase == "ready_to_track":
                    if ready_time is None:
                        ready_time = time.monotonic()
                    if time.monotonic()-ready_time >= .5:
                        completed, reason = True, "A ready_to_track; no B requested"
                        break
                stop.wait(.025)
            else:
                reason = "benchmark duration reached" if not stop.is_set() else "worker thread failed"
            terminal = board.snapshot()
            final_commands = writer.get_joint_command_snapshot()["commands"]
            inactive_changes = [name for name in UPPER_JOINTS
                                if name != LEFT and final_commands[name] != initial_commands[name]]
            report = dict(schema="upper_control_wallclock_benchmark/v1",
                passed=completed and not errors and not inactive_changes,
                schedule=args.schedule, reason=reason, ready_to_track=completed,
                begin_to_ready_s=ready_time-begin_time if ready_time is not None else None,
                runtime_preparation=prepared, response=response, terminal=terminal,
                initial_left_command=initial_commands[LEFT], final_left_command=final_commands[LEFT],
                inactive_command_changes=inactive_changes)
        except Exception as exc:
            report = dict(schema="upper_control_wallclock_benchmark/v1", passed=False,
                          schedule=args.schedule, reason=type(exc).__name__ + ": " + str(exc),
                          terminal=board.snapshot() if board is not None and hasattr(board, "_cache") else None)
        finally:
            stop.set()
            for thread in threads:
                thread.join(2.)
            if writer is not None:
                try:
                    if not writer.stop():
                        errors.append(dict(thread="cleanup", error="fake publisher writer did not stop"))
                except Exception as exc:
                    errors.append(dict(thread="cleanup", error="writer: " + str(exc)))
            if runtime is not None:
                try:
                    runtime.close()
                except Exception as exc:
                    errors.append(dict(thread="cleanup", error="gravity runtime: " + str(exc)))
            if board is not None:
                try:
                    board._diagnostics.close()
                except Exception as exc:
                    errors.append(dict(thread="cleanup", error="diagnostics: " + str(exc)))
            gc.callbacks.remove(gc_callback)
    active_rows = [row for row in loop_rows if begin_time is not None and row["start"] >= begin_time]
    accepted = []
    for row in active_rows:
        stamp = row["last_accepted_monotonic"]
        if stamp is not None and (not accepted or stamp != accepted[-1]):
            accepted.append(stamp)
    intervals = [b["start"]-a["start"] for a, b in zip(active_rows, active_rows[1:])]
    misses = [(a["start"], b["start"]) for a, b in zip(active_rows, active_rows[1:])
              if b["start"]-a["start"] > .05]
    gc_overlap = [event for event in gc_events if any(
        event["start"] < b and event["start"]+event["duration_s"] > a for a, b in misses)]
    report.update(
        hardware_execution=False, sdk_imported=False, dds_initialized=False,
        robot_commands_sent=0, physical_arm_called=False,
        gravity_mode="real subprocess" if args.runtime_config else "fixed fixture",
        fixture=str(args.fixture.resolve()), wall_s=time.monotonic()-wall_started,
        workload=workload, errors=errors, threads_alive=[t.name for t in threads if t.is_alive()],
        publisher_frame_count=publications.frames,
        publish_interval=distribution([b-a for a, b in zip(publications.stamps, publications.stamps[1:])]),
        monitor_active_interval=distribution(intervals),
        monitor_active_duration=distribution([r["duration_s"] for r in active_rows]),
        accepted_update_interval=distribution([b-a for a, b in zip(accepted, accepted[1:])]),
        attempt_completion_since_previous_commit=distribution([
            row["completion_from_previous_commit_s"] for row in active_rows
            if row["completion_from_previous_commit_s"] is not None]),
        monitor_active_rows=active_rows,
        phase_costs={key: distribution([duration for start, duration in events
                     if begin_time is not None and start >= begin_time])
                     for key, events in timers.events.items()},
        gc=dict(enabled_at_start=gc_enabled_at_start, unchanged=True,
                collections=gc_events, duration=distribution([e["duration_s"] for e in gc_events]),
                collections_overlapping_monitor_50ms_gaps=gc_overlap),
        evidence_limits=[
            "Real wall clock and unchanged production control guards; no hard realtime guarantee.",
            "Fixed encoder positions and zero velocities, no physical plant or actual DDS traffic.",
            "Counting publisher and no-op CRC exclude SDK/network serialization costs.",
            "Live/full snapshot serialization and file writes imitate application load; no actual HTTP.",
            "Hardware-specific base safety and ARM transitions are not tested.",
            "Timing wrappers add overhead; phase costs are inclusive and overlap, not additive.",
            "GC overlap is correlation, not proof of a deadline failure cause.",
            "No B or hardware trial is started; fixture review markers exist only in temporary storage."])
    report["passed"] = bool(report["passed"] and not errors and not report["threads_alive"])
    experiment = (report.get("terminal") or {}).get("precision_experiment", {})
    report["step_timing_tail"] = experiment.get("step_timing", {}).get("samples", [])[-3:]
    report["last_step_timing"] = experiment.get("last_step_timing") or (
        report["step_timing_tail"][-1] if report["step_timing_tail"] else None)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(output=str(args.output.resolve()), passed=report["passed"],
        schedule=args.schedule, reason=report["reason"],
        begin_to_ready_s=report.get("begin_to_ready_s"),
        monitor_active_interval=report["monitor_active_interval"],
        monitor_active_duration=report["monitor_active_duration"],
        accepted_update_interval=report["accepted_update_interval"],
        last_step_timing=report["last_step_timing"], errors=errors,
        threads_alive=report["threads_alive"]), ensure_ascii=False))
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("--backend-source", type=Path,
                        default=ROOT / ".deps/board_backend/trajectory_backend.py")
    parser.add_argument("--candidate", type=Path,
                        default=ROOT / "config/commissioning/left_roll_gravity.candidate.json")
    parser.add_argument("--schedule", choices=("fixed_delay", "periodic"), default="periodic")
    parser.add_argument("--duration", type=float, default=25.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not 1. <= args.duration <= 30.:
        parser.error("--duration must be between 1 and 30 seconds")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
