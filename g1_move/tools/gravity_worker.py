#!/usr/bin/env python3
"""Persistent local Pinocchio worker on an inherited Unix socket, no robot I/O."""
import argparse
import json
import os
from pathlib import Path
import site
import socket
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--project-root", type=Path)
    source.add_argument("--bundle", type=Path,
                        help="Existing isolated dynamics bundle with model.json and models/")
    parser.add_argument("--runtime", type=Path,
                        help="Optional installed dynamics runtime; use its site-packages only")
    args = parser.parse_args(argv)
    if args.bundle:
        bundle = args.bundle.resolve()
        # New IPC and provider modules come from this package; model files and
        # binary dependencies come from the explicitly selected runtime bundle.
    runtime = args.runtime.resolve() if args.runtime else (bundle if args.bundle else None)
    if runtime is not None:
        site.addsitedir(str(runtime / "site-packages"))
    from g1_move.dynamics import GravityCandidate
    from g1_move.gravity_ipc import recv_frame, send_frame
    from g1_move.gravity_prediction import CompletePoseGravityProvider
    from g1_move.model import load_model
    from g1_move.support_transfer import _context

    if args.bundle:
        model = json.loads((bundle / "model.json").read_text())
        model["_project_root"] = str(bundle)
    else:
        model = load_model(args.project_root, group="upper_body")
    candidate = GravityCandidate(model)  # Loaded once, not on each request.
    worker_id = uuid4().hex
    backend = "Pinocchio " + candidate.pin.__version__
    source_label = "same-host subprocess candidate prediction; not measured torque or verified calibration"
    with socket.socket(fileno=args.fd) as connection:
        hello = dict(type="hello", protocol=1, worker_id=worker_id, pid=os.getpid(),
            model_revision=model["model_id"], backend=backend, python=sys.version,
            model_metadata={key: model.get(key) for key in
                ("geometry_revision", "fixed_joint_defaults", "payload", "model_verified")})
        send_frame(connection, hello, time.monotonic()+10.)
        init = recv_frame(connection, time.monotonic()+10.)
        if (init.get("type") != "init" or init.get("protocol") != 1
                or init.get("worker_id") != worker_id):
            raise ValueError("gravity worker initialization identity mismatch")
        context = _context(init["context"])
        if context["model_revision"] != model["model_id"]:
            raise ValueError("requested model revision does not match the loaded model")
        provider = CompletePoseGravityProvider(candidate, context=context,
            max_age_s=init["max_age_s"])
        send_frame(connection, dict(type="ready", protocol=1,
            worker_id=worker_id, context=context), time.monotonic()+10.)
        last_request = 0
        while True:
            try:
                request = recv_frame(connection, None)
            except EOFError:
                return 0
            request_id = request.get("request_id")
            try:
                if (request.get("type") != "predict" or request.get("protocol") != 1
                        or request.get("worker_id") != worker_id
                        or type(request_id) is not int or request_id <= last_request):
                    raise ValueError("gravity request identity is invalid")
                last_request = request_id
                packet = provider(state=request["state"], context=request["context"])
                packet.update(backend=backend, source=source_label)
                send_frame(connection, dict(type="result", protocol=1,
                    worker_id=worker_id, request_id=request_id, context=context,
                    packet=packet), time.monotonic()+.1)
            except Exception as exc:
                try:
                    send_frame(connection, dict(type="error", protocol=1,
                        worker_id=worker_id, request_id=request_id, context=context,
                        error=type(exc).__name__ + ": " + str(exc)[:300]),
                        time.monotonic()+.1)
                except (OSError, EOFError, TimeoutError):
                    pass
                return 2  # No stale result reuse or automatic model reload.


if __name__ == "__main__":
    raise SystemExit(main())
