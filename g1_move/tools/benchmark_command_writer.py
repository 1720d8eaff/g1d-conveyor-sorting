#!/usr/bin/env python3
"""Offline command-lock contention benchmark; never imports Unitree or DDS.

Only ContinuousCommandWriter and write_command are AST-loaded from the local
backend snapshot. Fake CRC and publisher operations deliberately consume time;
these timings are scenarios, not measurements of the robot SDK or network.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / ".deps/board_backend/trajectory_backend.py"


def load_writer(path=BACKEND):
    """Load two audited definitions, skipping every import and backend setup."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    names = {"write_command", "ContinuousCommandWriter"}
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError("backend snapshot does not contain the expected writer definitions")
    namespace = dict(threading=threading, time=time, math=math, Any=Any, Dict=Dict,
                     Optional=Optional, ChannelPublisher=object, CRC=object,
                     CONTROL_DT=.002, CONTROL_INDICES=[12, 14] + list(range(15, 29)))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["ContinuousCommandWriter"]


def command():
    return SimpleNamespace(crc=0, motor_cmd=[SimpleNamespace(
        q=0., dq=0., kp=40., kd=1., tau=0., mode=1) for _ in range(35)])


def consume(seconds, mode):
    if seconds <= 0:
        return
    if mode == "sleep":
        time.sleep(seconds)
    else:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            pass


class FakeCRC:
    def __init__(self, seconds=0., mode="busy"):
        self.seconds, self.mode = seconds, mode
        self.elapsed = []

    def Crc(self, cmd):
        start = time.perf_counter()
        consume(self.seconds, self.mode)
        self.elapsed.append(time.perf_counter() - start)
        return 0


class FakePublisher:
    def __init__(self, seconds=0., mode="sleep"):
        self.seconds, self.mode = seconds, mode
        self.elapsed, self.stamps = [], []

    def Write(self, cmd):
        start = time.perf_counter()
        consume(self.seconds, self.mode)
        self.elapsed.append(time.perf_counter() - start)
        self.stamps.append(time.perf_counter())
        return True


def summary(seconds):
    if not seconds:
        return dict(count=0, median_ms=None, p95_ms=None, max_ms=None)
    values = sorted(seconds)
    return dict(count=len(values), median_ms=statistics.median(values)*1000,
                p95_ms=values[math.ceil(.95*len(values))-1]*1000,
                max_ms=values[-1]*1000)


def benchmark(*, duration=.6, crc_ms=0., write_ms=0., crc_mode="busy", write_mode="sleep",
              writer_class=None):
    """Use the exact writer methods and bound the test by stopping its loop.

    The reader intentionally imitates the monitor's two consecutive getters.
    A separate stop timer prevents writer unfair-lock starvation from making
    this synthetic run unbounded. It never interrupts a real motor command.
    """
    crc = FakeCRC(crc_ms/1000, crc_mode)
    publisher = FakePublisher(write_ms/1000, write_mode)
    writer = (writer_class or load_writer())(publisher, crc, command())
    reads, targets, shoulders = [], [], []
    started = time.perf_counter()
    cpu_started = time.process_time()
    deadline = started + duration
    timer = threading.Timer(duration, writer._stop.set)
    timer.daemon = True
    timer.start()
    try:
        writer.start()
        while time.perf_counter() < deadline:
            before = time.perf_counter()
            writer.get_targets()
            mid = time.perf_counter()
            writer.get_shoulder_command()
            after = time.perf_counter()
            targets.append(mid-before)
            shoulders.append(after-mid)
            reads.append(after-before)
            writer._stop.wait(.01)
    finally:
        stopped = writer.stop()
        timer.cancel()
    elapsed = time.perf_counter()-started
    cpu = time.process_time()-cpu_started
    writer.raise_if_failed()
    return dict(
        variant="snapshot" if writer_class is not None else "original",
        scenario=dict(duration_s=duration, crc_ms=crc_ms, write_ms=write_ms,
                      crc_mode=crc_mode, write_mode=write_mode),
        writer_stopped=stopped, wall_s=elapsed, cpu_fraction_one_core=cpu/elapsed,
        write_count=len(publisher.stamps), average_write_hz=len(publisher.stamps)/elapsed,
        crc=summary(crc.elapsed), write=summary(publisher.elapsed),
        write_interval=summary([b-a for a, b in zip(publisher.stamps, publisher.stamps[1:])]),
        target_read=summary(targets), shoulder_read=summary(shoulders),
        combined_read=summary(reads),
        combined_reads_over_150ms=sum(value > .15 for value in reads))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=.6)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-snapshot", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not .1 <= args.duration <= 10:
        parser.error("--duration must be between 0.1 and 10 seconds")
    scenarios = [dict(), dict(crc_ms=2.5), dict(write_ms=2.5),
                 dict(write_ms=2.5, write_mode="busy")]
    cases = [benchmark(duration=args.duration, **case) for case in scenarios]
    if args.compare_snapshot:
        sys.path.insert(0, str(ROOT / "src"))
        from g1_move.command_writer import create_command_writer_class
        snapshot_writer = create_command_writer_class(load_writer())
        cases.extend(benchmark(duration=args.duration, writer_class=snapshot_writer, **case)
                     for case in scenarios)
    report = dict(schema_version=1, hardware_execution=False,
                  sdk_imported=False, dds_initialized=False,
                  source=str(BACKEND),
                  evidence_note="Synthetic lock-contention scenarios only; no real SDK, DDS, or robot timing.",
                  cases=cases)
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
