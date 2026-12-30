"""Local subprocess protocol checks with synthetic torques and no robot access."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from g1_move.gravity_ipc import GravityProcessProvider
from g1_move.joints import UPPER_JOINTS


CONTEXT = dict(epoch=7, model_revision="synthetic-model-v1",
               payload_revision="synthetic-empty-v1")
SOURCE = "same-host subprocess candidate prediction; not measured torque or verified calibration"
WORKER = r'''
import argparse
import copy
import json
import os
import socket
import sys
import time

sys.path.insert(0, sys.argv[1])
from g1_move.gravity_ipc import recv_frame, send_frame

parser = argparse.ArgumentParser()
parser.add_argument("source")
parser.add_argument("--fd", type=int, required=True)
parser.add_argument("--mode", required=True)
parser.add_argument("--events", required=True)
args = parser.parse_args()
sock = socket.socket(fileno=args.fd)
worker_id = "synthetic-worker-" + str(os.getpid())

def log(event, **fields):
    with open(args.events, "a") as output:
        output.write(json.dumps(dict(event=event, pid=os.getpid(), **fields)) + "\n")

def send(message):
    send_frame(sock, message, time.monotonic() + 1.)

log("started")
send(dict(type="hello", protocol=1, worker_id=worker_id,
    pid=os.getpid(), model_revision="synthetic-model-v1", model_metadata=dict(
        geometry_revision="synthetic", fixed_joint_defaults={}, payload=None,
        model_verified=False), backend="fake", python=sys.version))
init = recv_frame(sock, time.monotonic() + 5.)
context = init["context"]
send(dict(type="ready", protocol=1, worker_id=worker_id, context=context))
while True:
    request = recv_frame(sock, None)
    log("predict", request_id=request["request_id"])
    if args.mode == "slow":
        time.sleep(2.)
    state = request["state"]
    packet = dict(context=copy.deepcopy(context),
        sample_monotonic=state["sample_monotonic"],
        computed_monotonic=time.monotonic(), positions=dict(state["positions"]),
        gravity_nm={name: 2. * q for name, q in state["positions"].items()},
        gravity_frame="AGV_link", backend="fake",
        source="same-host subprocess candidate prediction; not measured torque or verified calibration")
    if args.mode == "wrong_context":
        packet["context"]["payload_revision"] = "different-load"
    elif args.mode == "wrong_pose":
        packet["positions"][next(iter(packet["positions"]))] += .01
    send(dict(type="result", protocol=1, worker_id=worker_id,
        request_id=request["request_id"], context=context, packet=packet))
'''


def state():
    now = time.monotonic()
    return dict(sample_monotonic=now, now_monotonic=now,
                positions={name: .001 * i for i, name in enumerate(UPPER_JOINTS)},
                velocities=dict.fromkeys(UPPER_JOINTS, 0.))


def process(tmp_path, mode="normal", **options):
    worker = tmp_path / "fake_gravity_worker.py"
    worker.write_text(WORKER)
    events = tmp_path / "worker_events.jsonl"
    argv = [sys.executable, "-u", str(worker),
            str(Path(__file__).resolve().parents[1] / "src"),
            "--mode", mode, "--events", str(events)]
    provider = GravityProcessProvider(argv, context=CONTEXT,
                                     startup_timeout_s=5., **options)
    return provider, events


def events_at(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def assert_reaped(pid):
    # The provider owns this exact child and must wait for it, not just signal it.
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def test_persistent_worker_binds_real_clock_pose_and_distinct_requests(tmp_path):
    provider, events = process(tmp_path)
    with provider:
        first_state = state()
        first = provider(state=first_state, context=CONTEXT)
        second_state = state()
        second = provider(state=second_state, context=CONTEXT)
        info = provider.snapshot()
        assert first["context"] == second["context"] == CONTEXT
        assert first["positions"] == first_state["positions"]
        assert second["positions"] == second_state["positions"]
        assert first["sample_monotonic"] == first_state["sample_monotonic"]
        assert second["sample_monotonic"] == second_state["sample_monotonic"]
        assert first["sample_monotonic"] <= first["computed_monotonic"] <= time.monotonic()
        assert second["sample_monotonic"] <= second["computed_monotonic"] <= time.monotonic()
        assert first["gravity_nm"] == {n: 2. * q for n, q in first_state["positions"].items()}
        assert first["backend"] == "fake" and first["source"] == SOURCE
        recorded = events_at(events)
        assert sum(e["event"] == "started" for e in recorded) == 1
        requests = [e["request_id"] for e in recorded if e["event"] == "predict"]
        assert len(requests) == len(set(requests)) == 2
        assert info["pid"] == recorded[0]["pid"]
        assert info["worker_id"] == "synthetic-worker-" + str(info["pid"])
        assert info["broken"] is False
    assert_reaped(info["pid"])


@pytest.mark.parametrize("mode", ["wrong_context", "wrong_pose"])
def test_prediction_context_or_complete_pose_tampering_is_rejected(tmp_path, mode):
    provider, events = process(tmp_path, mode)
    with provider:
        with pytest.raises(ValueError):
            provider(state=state(), context=CONTEXT)
        assert provider.snapshot()["broken"] is True
        with pytest.raises(RuntimeError):
            provider(state=state(), context=CONTEXT)
        assert sum(e["event"] == "predict" for e in events_at(events)) == 1


def test_timeout_latches_without_restart_or_consuming_a_late_result(tmp_path):
    provider, events = process(tmp_path, "slow", request_timeout_s=.02)
    with provider:
        pid = provider.snapshot()["pid"]
        with pytest.raises(TimeoutError):
            provider(state=state(), context=CONTEXT)
        assert provider.snapshot()["broken"] is True
        with pytest.raises(RuntimeError):
            provider(state=state(), context=CONTEXT)
        recorded = events_at(events)
        assert sum(e["event"] == "started" for e in recorded) == 1
        assert sum(e["event"] == "predict" for e in recorded) == 1
    assert_reaped(pid)


def test_close_interrupts_wait_and_reaps_only_its_worker(tmp_path):
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    provider = None
    thread = None
    errors = []
    try:
        provider, events = process(tmp_path, "slow", request_timeout_s=1.)
        pid = provider.snapshot()["pid"]

        def request():
            try:
                provider(state=state(), context=CONTEXT)
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=request)
        thread.start()
        deadline = time.monotonic() + .5
        while not any(e["event"] == "predict" for e in events_at(events)):
            assert time.monotonic() < deadline
            time.sleep(.002)
        assert thread.is_alive()
        provider.close()
        thread.join(.5)
        assert not thread.is_alive() and errors
        assert provider.snapshot()["closed"] is True
        assert_reaped(pid)
        assert unrelated.poll() is None
    finally:
        if provider is not None:
            provider.close()
        if thread is not None:
            thread.join(2.)
        unrelated.terminate()
        unrelated.wait(timeout=2.)
