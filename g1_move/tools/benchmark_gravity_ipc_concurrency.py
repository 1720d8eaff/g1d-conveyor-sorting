#!/usr/bin/env python3
"""Measure gravity IPC under isolated synthetic HTTP and recording workload.

Creates its own loopback HTTP server on an ephemeral port. It never connects to
an existing service or DDS, and sends no robot commands. Workload rates describe
software simulation, not reproduction of the deployed robot control stack.
"""
import argparse
import copy
from datetime import datetime, timezone
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import platform
import socket
import sys
import tempfile
import threading
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_gravity_ipc import (
    ROOT, GravityProcessProvider, UPPER_JOINTS, distribution, read_fixtures,
)


class SyntheticConcurrentLoad:
    """Owns all load threads, its private server and temporary recording file."""

    def __init__(self, poses, sample_hz=200., record_hz=100., http_hz=20.):
        self.poses = poses
        self.sample_hz, self.record_hz, self.http_hz = sample_hz, record_hz, http_hz
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.errors = []
        self.counters = dict(samples=0, recorded_rows=0, recorded_bytes=0,
                             http_reads=0, http_writes=0)
        self.state = self.synthetic_state(0)
        self.http_mirror = None
        self.recording = tempfile.TemporaryFile(mode="w+b")
        self.threads = []
        self.http_connection = None
        self.started = None
        self.stopped = None
        load = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            def log_message(self, *_args):
                pass

            def reply(self, value, status=200):
                body = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path != "/synthetic-state":
                    return self.reply(dict(error="isolated benchmark endpoint only"), 404)
                self.reply(load.snapshot_state())

            def do_POST(self):
                if self.path != "/synthetic-state":
                    return self.reply(dict(error="isolated benchmark endpoint only"), 404)
                value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with load.lock:
                    load.http_mirror = value
                self.reply(dict(saved=True, synthetic=True, execution_allowed=False))

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.address = self.server.server_address

    def synthetic_state(self, index):
        pose = self.poses[index % len(self.poses)]
        return dict(sample_monotonic=time.monotonic(),
                    positions=dict(pose["joint_positions"]),
                    velocities=dict.fromkeys(UPPER_JOINTS, 0.),
                    sequence=index, pose_id=pose["pose_id"],
                    source="stored fixture; synthetic state workload",
                    measured_robot_state=False, execution_allowed=False)

    def snapshot_state(self):
        with self.lock:
            return copy.deepcopy(self.state)

    def increment(self, key, amount=1):
        with self.lock:
            self.counters[key] += amount

    def periodic(self, frequency, action):
        deadline = time.monotonic()
        while not self.stop_event.is_set():
            action()
            deadline += 1. / frequency
            now = time.monotonic()
            # Skip missed releases, rather than creating a catch-up burst.
            if deadline < now:
                deadline += (int((now - deadline) * frequency) + 1) / frequency
            self.stop_event.wait(max(0., deadline - time.monotonic()))

    def sample_loop(self):
        sequence = 0

        def sample():
            nonlocal sequence
            row = self.synthetic_state(sequence)
            with self.lock:
                self.state = row
                self.counters["samples"] += 1
            sequence += 1
        self.periodic(self.sample_hz, sample)

    def record_loop(self):
        def record():
            row = json.dumps(self.snapshot_state(), separators=(",", ":")).encode() + b"\n"
            self.recording.write(row)
            self.recording.flush()
            self.increment("recorded_rows")
            self.increment("recorded_bytes", len(row))
        self.periodic(self.record_hz, record)

    def http_loop(self):
        connection = http.client.HTTPConnection(*self.address, timeout=2.)
        self.http_connection = connection
        try:
            def cycle():
                connection.request("GET", "/synthetic-state")
                response = connection.getresponse()
                state = json.loads(response.read())
                if response.status != 200 or state["measured_robot_state"] is not False:
                    raise RuntimeError("unexpected isolated HTTP read result")
                self.increment("http_reads")
                body = json.dumps(state, separators=(",", ":"))
                connection.request("POST", "/synthetic-state", body,
                                   {"Content-Type": "application/json"})
                response = connection.getresponse()
                result = json.loads(response.read())
                if response.status != 200 or result.get("execution_allowed") is not False:
                    raise RuntimeError("unexpected isolated HTTP write result")
                self.increment("http_writes")
            self.periodic(self.http_hz, cycle)
        finally:
            connection.close()

    def guarded(self, name, action):
        try:
            action()
        except Exception as exc:
            with self.lock:
                self.errors.append(dict(thread=name, type=type(exc).__name__, reason=str(exc)))
            self.stop_event.set()

    def start(self):
        self.started = time.monotonic()
        activities = [
            ("http_server", lambda: self.server.serve_forever(poll_interval=.02)),
            ("synthetic_sampler", self.sample_loop),
            ("synthetic_recorder", self.record_loop),
            ("http_client", self.http_loop),
        ]
        for name, action in activities:
            thread = threading.Thread(target=self.guarded, args=(name, action),
                                      name="gravity_benchmark_" + name, daemon=True)
            self.threads.append(thread)
            thread.start()
        deadline = time.monotonic() + 3.
        while time.monotonic() < deadline:
            self.check()
            with self.lock:
                ready = all(self.counters[name] > 0
                            for name in ("samples", "recorded_rows", "http_reads", "http_writes"))
            if ready:
                return self
            time.sleep(.005)
        raise TimeoutError("isolated workload did not become ready")

    def check(self):
        with self.lock:
            if self.errors:
                raise RuntimeError("isolated workload failed: " + repr(self.errors[0]))

    def close(self):
        self.stop_event.set()
        for thread in self.threads[1:]:
            thread.join(3.)
        if self.threads:
            self.server.shutdown()
            self.threads[0].join(3.)
        self.server.server_close()
        self.recording.close()
        self.stopped = time.monotonic()
        alive = [thread.name for thread in self.threads if thread.is_alive()]
        if alive:
            raise RuntimeError("benchmark load threads did not stop: " + repr(alive))

    def snapshot(self):
        with self.lock:
            counters, errors = dict(self.counters), list(self.errors)
        duration = None if self.started is None else (self.stopped or time.monotonic()) - self.started
        return dict(kind="isolated synthetic software load",
                    requested_rates_hz=dict(sampling=self.sample_hz, recording=self.record_hz,
                                            http_get_post_cycles=self.http_hz),
                    counters=counters, errors=errors, duration_s=duration,
                    observed_rates_hz=None if not duration else {
                        key: counters[key] / duration
                        for key in ("samples", "recorded_rows", "http_reads", "http_writes")},
                    http=dict(host=self.address[0], port=self.address[1],
                              endpoint="/synthetic-state", server_owned_by_this_tool=True),
                    recording="private temporary JSONL file; flush each row; no fsync; removed on close",
                    threads_alive=[thread.name for thread in self.threads if thread.is_alive()],
                    existing_services_contacted=False, dds_connected=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-python", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--project-root", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--request-hz", type=float, default=100.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.iterations <= 2000 or not 0 <= args.warmup <= 100:
        parser.error("iterations must be 1..2000 and warmup must be 0..100")
    if not 10. <= args.request_hz <= 200.:
        parser.error("request-hz must be 10..200")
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
                   payload_revision="offline_concurrent_ipc_benchmark_no_object")
    source_flag = "--bundle" if args.bundle else "--project-root"
    source_path = (args.bundle or args.project_root).resolve()
    command = [str(args.worker_python.absolute()), "-B",
               str(ROOT / "tools" / "gravity_worker.py"), source_flag, str(source_path)]
    if args.runtime:
        command.extend(["--runtime", str(args.runtime.resolve())])
    poses = fixture["poses"]
    report = dict(schema_version=1, artifact_type="same_host_gravity_ipc_concurrency_benchmark",
        created_utc=datetime.now(timezone.utc).isoformat(),
        scope="Stored poses and isolated synthetic HTTP, state sampler and recording load. No deployed controller or robot state.",
        parent_python=sys.version, parent_executable=sys.executable,
        worker_python=str(args.worker_python.absolute()), machine=platform.machine(),
        runtime=None if args.runtime is None else str(args.runtime.resolve()),
        platform=platform.platform(), context=context,
        model_source=dict(option=source_flag, path=str(source_path)),
        fixture_path=str(args.fixtures.resolve()), fixture_pose_count=len(poses),
        requested_iterations=args.iterations, requested_warmup=args.warmup,
        requested_request_hz=args.request_hz,
        completed_iterations=0, completed_warmup=0, numeric_checks=0,
        request_timeout_s=.05, max_state_age_s=.1, numeric_tolerance_nm=1e-7,
        numeric_pass=False, passed=False, failure=None, cleanup_failures=[],
        startup_ms=None, startup_attempt_ms=None, request_timing=None,
        worker=None, worker_after_close=None, numeric_results=[], workload=None,
        transport="one private same-host Unix socketpair; separate private loopback HTTP synthetic workload",
        state_provenance="fixture positions, zero synthetic velocity, fresh local monotonic timestamps",
        time_source=dict(request_duration="time.perf_counter_ns",
                         state_timestamp_and_deadline="same-host time.monotonic",
                         scheduling="time.monotonic; skip missed releases without catch-up bursts"),
        timing_boundary="state construction plus complete request, worker calculation, response and client validation; excludes fixture comparison, HTTP, pacing and final report writing",
        limitations=["Synthetic load is not the production webpage, recorder, DDS sender or controller.",
                     "No physical accuracy, live callback timing, production lock contention or hard realtime guarantee is established.",
                     "Recording uses buffered temporary-file writes and flush, without fsync."],
        execution_allowed=False, robot_commands_sent=0, physical_precision_verified=False,
        hard_realtime_claim=False, automatic_retry=False)
    numeric = [dict(pose_id=pose["pose_id"], provenance=pose.get("provenance"),
                    comparisons=0, max_error_nm=0., passed=True) for pose in poses]
    timings, schedule_lateness = [], []
    provider, load = None, None
    phase, iteration, pose_index = "startup", None, None
    started = startup_started = time.monotonic()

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
        row["passed"] = row["passed"] and error < 1e-7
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
        phase = "workload_startup"
        load = SyntheticConcurrentLoad(poses)
        load.start()
        phase = "measurement"
        deadline = time.monotonic()
        for iteration in range(args.iterations):
            load.check()
            remaining = deadline - time.monotonic()
            if remaining > 0.:
                time.sleep(remaining)
            schedule_lateness.append(max(0., time.monotonic() - deadline) * 1000.)
            pose_index = iteration % len(poses)
            evaluate(pose_index, measured=True)
            report["completed_iterations"] += 1
            deadline += 1. / args.request_hz
            now = time.monotonic()
            if deadline < now:
                deadline += (int((now - deadline) * args.request_hz) + 1) / args.request_hz
        load.check()
        report["passed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        report["failure"] = dict(phase=phase, iteration=iteration,
            pose_id=None if pose_index is None else poses[pose_index]["pose_id"],
            type=type(exc).__name__, reason=str(exc),
            elapsed_s=time.monotonic() - started)
    finally:
        if report["startup_attempt_ms"] is None:
            report["startup_attempt_ms"] = (time.monotonic() - startup_started) * 1000.
        for name, resource in (("workload", load), ("worker", provider)):
            if resource is not None:
                if name == "worker":
                    report["worker"] = resource.snapshot()
                try:
                    resource.close()
                except Exception as exc:
                    report["cleanup_failures"].append(dict(
                        resource=name, type=type(exc).__name__, reason=str(exc)))
                    report["passed"] = False
                report["workload" if name == "workload" else "worker_after_close"] = resource.snapshot()
        if report["workload"] and report["workload"]["errors"]:
            report["passed"] = False
        report["numeric_results"] = numeric
        report["numeric_pass"] = all(row["comparisons"] and row["passed"] for row in numeric)
        report["request_timing"] = distribution(timings)
        report["request_schedule_lateness"] = distribution(schedule_lateness)
        report["elapsed_s"] = time.monotonic() - started

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(output=str(args.output.resolve()), passed=report["passed"],
        numeric_pass=report["numeric_pass"], startup_ms=report["startup_ms"],
        completed_iterations=report["completed_iterations"],
        request_timing=report["request_timing"],
        workload=None if report["workload"] is None else {
            key: report["workload"][key] for key in ("counters", "errors", "threads_alive")},
        failure=report["failure"], cleanup_failures=report["cleanup_failures"]),
        ensure_ascii=False))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
