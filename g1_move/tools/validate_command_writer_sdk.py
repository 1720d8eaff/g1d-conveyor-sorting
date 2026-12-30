#!/usr/bin/env python3
"""Pure SDK CRC/IDL validation. No channel setup, DDS publish, or robot access.

The publisher below only calls LowCmd.serialize(). Source writer definitions
are AST-loaded without importing their backend module. All byte validation is
performed after timing stops; no timing here measures network transport.
"""
import argparse
import copy
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
from benchmark_command_writer import BACKEND, load_writer, summary
from g1_move.command_writer import create_command_writer_class


def seed_reserved(obj, offset):
    """Exercise reserved fields when present in this installed SDK schema."""
    if hasattr(obj, "reserve"):
        value = obj.reserve
        if isinstance(value, (list, tuple)):
            obj.reserve = [offset+i for i in range(len(value))]
        elif isinstance(value, int):
            obj.reserve = offset


def make_template(factory):
    cmd = factory()
    if len(cmd.motor_cmd) != 35:
        raise ValueError("expected a 35-slot Unitree HG LowCmd")
    cmd.mode_pr = 0
    cmd.mode_machine = 5
    seed_reserved(cmd, 0x10200)
    for index, motor in enumerate(cmd.motor_cmd):
        motor.mode = 1
        motor.q = (index-17)/1024.
        motor.dq = (index+1)/4096.
        motor.tau = -(index+1)/2048.
        motor.kp = float(index+4)
        motor.kd = (index+1)/64.
        seed_reserved(motor, 0x20300+index*8)
    shoulder = cmd.motor_cmd[16]
    shoulder.q, shoulder.tau, shoulder.kp, shoulder.kd = 0., 0., 40., 1.
    return cmd


class TimedCRC:
    def __init__(self, crc):
        self.crc = crc
        self.elapsed = []

    def Crc(self, cmd):
        start = time.perf_counter()
        result = self.crc.Crc(cmd)
        self.elapsed.append(time.perf_counter()-start)
        return result


class SerializationOnlyPublisher:
    """Never creates a channel. Captures bytes and object references in RAM."""
    def __init__(self):
        self.records = []
        self.elapsed = []
        self.stamps = []

    def Write(self, cmd):
        start = time.perf_counter()
        raw = bytes(cmd.serialize())
        done = time.perf_counter()
        self.records.append((raw, cmd))
        self.elapsed.append(done-start)
        self.stamps.append(done)
        return True


def validate_frames(records, template, issued, crc_factory):
    """Compare all serialized bytes, with independent original-SDK CRC calls.

    The reconstructed template verifies the other 34 motors, all non-q/tau
    fields in motor 16, headers and reserved fields; SDK serialization decides
    the complete wire layout. Stored references are expected to stay immutable.
    """
    crc = crc_factory()
    mismatches, values = [], set()
    for index, (raw, frame) in enumerate(records):
        clone = copy.deepcopy(frame)
        clone.crc = crc.Crc(clone)
        recomputed = bytes(clone.serialize())
        motor = frame.motor_cmd[16]
        sequence = int(round(float(motor.q)*1024))
        expected_pair = issued.get(sequence)
        reason = []
        if recomputed != raw:
            reason.append("deepcopy_original_sdk_crc_full_bytes_mismatch")
        if expected_pair is None or (motor.q, motor.tau) != expected_pair:
            reason.append("q_tau_not_one_issued_atomic_pair")
        else:
            expected = copy.deepcopy(template)
            expected.motor_cmd[16].q, expected.motor_cmd[16].tau = expected_pair
            expected.crc = crc.Crc(expected)
            if bytes(expected.serialize()) != raw:
                reason.append("template_all_fields_full_bytes_mismatch")
        if reason and len(mismatches) < 10:
            mismatches.append(dict(frame_index=index, reasons=reason))
        values.add(sequence)
    return dict(passed=bool(records) and not mismatches,
                checked_frame_count=len(records), distinct_commands=len(values),
                serialized_bytes_compared=sum(len(raw) for raw, _ in records),
                recompute_crc_on_deepcopy=True, compare_complete_template_bytes=True,
                all_motor_slots=35, q_tau_atomic_pairs_checked=True,
                first_mismatches=mismatches)


def run_case(writer_class, crc_factory, command_factory, *, variant, update_hz, duration):
    template = make_template(command_factory)
    publisher, crc = SerializationOnlyPublisher(), TimedCRC(crc_factory())
    writer = writer_class(publisher, crc, copy.deepcopy(template))
    issued = {0: (0., 0.)}
    reads, updates = [], []
    started, cpu_started = time.perf_counter(), time.process_time()
    deadline = started+duration
    stopper = threading.Timer(duration, writer._stop.set)
    stopper.daemon = True
    stopper.start()
    next_tick, sequence = started, 0
    try:
        writer.start()
        while time.perf_counter() < deadline and not writer._stop.is_set():
            before = time.perf_counter()
            writer.get_targets()
            writer.get_shoulder_command()
            reads.append(time.perf_counter()-before)
            if update_hz and not writer._stop.is_set():
                sequence += 1
                pair = (sequence/1024., -sequence/512.)
                issued[sequence] = pair
                before = time.perf_counter()
                writer.update_shoulder_command(*pair, expected_kp=40., expected_kd=1.)
                updates.append(time.perf_counter()-before)
            next_tick += .01
            wait = next_tick-time.perf_counter()
            if wait > 0:
                writer._stop.wait(wait)
            else:
                next_tick = time.perf_counter()
    finally:
        stopped = writer.stop()
        stopper.cancel()
    wall, cpu = time.perf_counter()-started, time.process_time()-cpu_started
    error = None
    try:
        writer.raise_if_failed()
    except Exception as exc:
        error = str(exc)
    result = dict(variant=variant, workload="static" if not update_hz else "updates_100hz",
                  requested_duration_s=duration, requested_update_hz=update_hz,
                  wall_s=wall, cpu_s=cpu, cpu_fraction_one_core=cpu/wall,
                  write_count=len(publisher.records), average_write_hz=len(publisher.records)/wall,
                  update_count=len(updates), achieved_update_hz=len(updates)/wall,
                  read_latency=summary(reads), update_latency=summary(updates),
                  crc_latency=summary(crc.elapsed), serialize_latency=summary(publisher.elapsed),
                  write_interval=summary([b-a for a, b in zip(publisher.stamps, publisher.stamps[1:])]),
                  writer_stopped=stopped, writer_error=error)
    if hasattr(writer, "get_publish_health"):
        result["publish_health"] = writer.get_publish_health()
    # Neither copying nor validation below is included in measured CPU/wall.
    if variant == "snapshot":
        result["frame_validation"] = validate_frames(publisher.records, template, issued, crc_factory)
    return result


def run_suite(backend, crc_factory, command_factory, duration=2.):
    original = load_writer(backend)
    snapshot = create_command_writer_class(original)
    return [run_case(writer, crc_factory, command_factory, variant=variant,
                     update_hz=update_hz, duration=duration)
            for variant, writer in [("original", original), ("snapshot", snapshot)]
            for update_hz in [0, 100]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, default=BACKEND)
    parser.add_argument("--duration", type=float, default=2., help="seconds per timing case")
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or not .1 <= args.duration <= 10.:
        parser.error("--duration must be between 0.1 and 10 seconds")
    report = dict(schema_version=1, hardware_execution=False, dds_initialized=False,
                  network_publishing=False, backend_definitions=str(args.backend),
                  evidence_note="Pure original-SDK CRC and IDL serialization only; no network or robot validation. "
                                "Every case has a stop timer; frame validation occurs after timing stops.")
    incidental = io.StringIO()
    try:
        with contextlib.redirect_stdout(incidental):
            from unitree_sdk2py.utils.crc import CRC
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            report["sdk_imported"] = True
            report["cases"] = run_suite(args.backend, CRC, unitree_hg_msg_dds__LowCmd_, args.duration)
        report["passed"] = all(case["writer_stopped"] and case["writer_error"] is None
                               and case.get("frame_validation", {"passed": True})["passed"]
                               for case in report["cases"])
    except Exception as exc:
        report.update(passed=False, error=type(exc).__name__+": "+str(exc))
    if incidental.getvalue():
        report["incidental_stdout"] = incidental.getvalue()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
