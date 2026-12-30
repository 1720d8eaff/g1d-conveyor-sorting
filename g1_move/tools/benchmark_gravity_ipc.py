#!/usr/bin/env python3
"""Benchmark one same-host gravity worker using stored poses and synthetic clocks.

No robot connection or control: joint velocities are zero fixtures and each
stored pose receives a new local monotonic timestamp for protocol evaluation.
This is numerical/IPC validation, not replay evidence of a new physical trial.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

from g1_move.gravity_ipc import GravityProcessProvider
from g1_move.joints import UPPER_JOINTS


def finite(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("fixture values must be finite non-boolean numbers")
    return float(value)


def distribution(values):
    if not values:
        return None
    ordered = sorted(values)

    def percentile(fraction):
        index = (len(ordered) - 1) * fraction
        lower = int(index)
        return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)]
                                 - ordered[lower]) * (index - lower)

    return dict(count=len(values), p50_ms=percentile(.5), p95_ms=percentile(.95),
                p99_ms=percentile(.99), max_ms=ordered[-1], min_ms=ordered[0])


def read_fixtures(path):
    fixture = json.loads(path.read_text())
    if (fixture.get("schema_version") != 1 or fixture.get("joint_names") != UPPER_JOINTS
            or fixture.get("execution_allowed") is not False
            or fixture.get("verified") is not False):
        raise ValueError("fixtures require the exact unverified offline 16-joint schema")
    poses = fixture.get("poses")
    if not isinstance(poses, list) or not 1 <= len(poses) <= 32:
        raise ValueError("fixtures must contain between 1 and 32 poses")
    for pose in poses:
        positions = pose.get("joint_positions")
        expected = pose.get("expected_gravity_nm")
        if not isinstance(positions, dict) or set(positions) != set(UPPER_JOINTS):
            raise ValueError("every fixture needs exactly 16 joint positions")
        if not isinstance(expected, list) or len(expected) != 16:
            raise ValueError("every fixture needs 16 expected gravity torques")
        for value in list(positions.values()) + expected:
            finite(value)
    return fixture


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-python", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--project-root", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--runtime", type=Path,
                        help="Optional existing worker binary-dependency runtime, separate from model bundle")
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--model-revision",
                        help="Expected worker model ID; defaults to fixtures.model_id")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.iterations <= 2000 or not 0 <= args.warmup <= 100:
        parser.error("iterations must be 1..2000 and warmup must be 0..100")
    if args.output.exists():
        parser.error("output already exists; choose a new filename")
    try:
        fixture = read_fixtures(args.fixtures)
        revision = args.model_revision or fixture.get("model_id")
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("provide --model-revision or fixtures.model_id")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    context = dict(epoch=1, model_revision=revision,
                   payload_revision="offline_ipc_benchmark_no_object")
    source_flag = "--bundle" if args.bundle else "--project-root"
    source_path = (args.bundle or args.project_root).resolve()
    command = [str(args.worker_python.absolute()), "-B",
               str(ROOT / "tools" / "gravity_worker.py"), source_flag, str(source_path)]
    if args.runtime:
        command.extend(["--runtime", str(args.runtime.resolve())])
    poses = fixture["poses"]
    report = dict(schema_version=1, artifact_type="same_host_gravity_ipc_benchmark",
        created_utc=datetime.now(timezone.utc).isoformat(),
        scope="Stored poses with fresh synthetic local timing; no new measured robot state or control.",
        parent_python=sys.version, parent_executable=sys.executable,
        worker_python=str(args.worker_python.absolute()), machine=platform.machine(),
        runtime=None if args.runtime is None else str(args.runtime.resolve()),
        platform=platform.platform(), context=context,
        model_source=dict(option=source_flag, path=str(source_path)),
        fixture_path=str(args.fixtures.resolve()), fixture_pose_count=len(poses),
        requested_iterations=args.iterations, requested_warmup=args.warmup,
        completed_iterations=0, completed_warmup=0, numeric_checks=0,
        request_timeout_s=.05, max_state_age_s=.1, numeric_tolerance_nm=1e-7,
        numeric_pass=False, passed=False, failure=None, cleanup_failure=None,
        startup_ms=None, startup_attempt_ms=None, request_timing=None,
        worker=None, worker_after_close=None, numeric_results=[],
        transport="one private same-host Unix socketpair; no robot or network service",
        state_provenance="fixture positions, zero synthetic velocity, fresh local monotonic timestamps",
        timing_boundary="state construction plus complete serialized request, worker calculation, response and client packet validation; excludes reference-fixture comparison and file output",
        execution_allowed=False, robot_commands_sent=0, physical_precision_verified=False,
        hard_realtime_claim=False, automatic_retry=False)
    numeric = [dict(pose_id=pose["pose_id"], provenance=pose.get("provenance"),
                    comparisons=0, max_error_nm=0., passed=True) for pose in poses]
    timings = []
    provider = None
    phase, iteration, pose_index = "startup", None, None
    started = time.monotonic()
    startup_started = started

    def evaluate(index, measured=False):
        pose = poses[index]
        tick = time.perf_counter_ns()
        sampled = time.monotonic()
        state = dict(sample_monotonic=sampled, now_monotonic=sampled,
                     positions=dict(pose["joint_positions"]),
                     velocities=dict.fromkeys(UPPER_JOINTS, 0.))
        packet = provider(state=state, context=context)
        elapsed = (time.perf_counter_ns() - tick) / 1e6
        if measured:
            timings.append(elapsed)
        error = max(abs(packet["gravity_nm"][name] - expected)
                    for name, expected in zip(UPPER_JOINTS, pose["expected_gravity_nm"]))
        row = numeric[index]
        row["comparisons"] += 1
        row["max_error_nm"] = max(row["max_error_nm"], error)
        row["passed"] = row["passed"] and math.isfinite(error) and error < 1e-7
        report["numeric_checks"] += 1
        if not row["passed"]:
            raise ValueError("gravity disagrees with fixture " + str(pose["pose_id"])
                             + ": max_error_nm=" + repr(error))

    try:
        provider = GravityProcessProvider(command, context=context,
            startup_timeout_s=10., request_timeout_s=.05, max_age_s=.1)
        report["startup_attempt_ms"] = (time.monotonic() - startup_started) * 1000.
        report["startup_ms"] = provider.snapshot()["startup_ms"]
        phase = "numeric_validation"
        for pose_index in range(len(poses)):
            evaluate(pose_index)
        phase = "warmup"
        for iteration in range(args.warmup):
            pose_index = iteration % len(poses)
            evaluate(pose_index)
            report["completed_warmup"] += 1
        phase = "measurement"
        for iteration in range(args.iterations):
            pose_index = iteration % len(poses)
            evaluate(pose_index, measured=True)
            report["completed_iterations"] += 1
        report["passed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        report["failure"] = dict(phase=phase, iteration=iteration,
            pose_id=None if pose_index is None else poses[pose_index]["pose_id"],
            type=type(exc).__name__, reason=str(exc),
            elapsed_s=time.monotonic() - started)
    finally:
        if report["startup_attempt_ms"] is None:
            report["startup_attempt_ms"] = (time.monotonic() - startup_started) * 1000.
        if provider is not None:
            report["worker"] = provider.snapshot()
            try:
                provider.close()
            except Exception as exc:
                report["cleanup_failure"] = dict(type=type(exc).__name__, reason=str(exc))
                report["passed"] = False
            report["worker_after_close"] = provider.snapshot()
        report["numeric_results"] = numeric
        report["numeric_pass"] = all(row["comparisons"] and row["passed"] for row in numeric)
        report["request_timing"] = distribution(timings)
        report["elapsed_s"] = time.monotonic() - started

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(output=str(args.output.resolve()), passed=report["passed"],
        numeric_pass=report["numeric_pass"], startup_ms=report["startup_ms"],
        completed_iterations=report["completed_iterations"],
        request_timing=report["request_timing"], failure=report["failure"],
        cleanup_failure=report["cleanup_failure"]), ensure_ascii=False))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
