#!/usr/bin/env python3
"""Read-only dependency/license probe. No model is created or checkpoint loaded."""
import argparse
from contextlib import contextmanager
import ctypes
import importlib
import json
import os
from pathlib import Path
import sys

from anygrasp_runtime import checkpoint_status

DEPENDENCIES = ("numpy", "torch", "open3d", "zmq", "MinkowskiEngine",
                "pointnet2._ext", "pointnet2.pointnet2_utils", "graspnetAPI", "gsnet")


@contextmanager
def quiet_native_output():
    """Discard Python and native SDK messages so license data cannot escape."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    try:
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            ctypes.CDLL(None).fflush(None)
        finally:
            for fd, original in zip((1, 2), saved):
                os.dup2(original, fd)
                os.close(original)


def collect_report(sdk_root, checkpoint):
    sdk_root = Path(sdk_root)
    checks = {"python": {"status": "passed", "executable": sys.executable,
                         "version": sys.version.split()[0]},
              "sdk": {"status": "passed" if sdk_root.is_dir() else "failed",
                      "path": str(sdk_root)},
              "checkpoint": checkpoint_status(Path(checkpoint)),
              "dependencies": {}}
    if sdk_root.is_dir():
        sys.path.insert(0, str(sdk_root))
    modules = {}
    with quiet_native_output():
        for name in DEPENDENCIES:
            try:
                if name == "gsnet" and not sdk_root.is_dir():
                    raise ImportError("SDK directory missing")
                modules[name] = importlib.import_module(name)
                checks["dependencies"][name] = {"status": "passed"}
            except Exception as exc:
                checks["dependencies"][name] = {"status": "failed",
                                                "error_type": type(exc).__name__}
        checks["cuda"] = {"status": "not_checked", "probe": "torch.cuda.is_available only"}
        if "torch" in modules:
            try:
                available = bool(modules["torch"].cuda.is_available())
                checks["cuda"].update(status="passed" if available else "failed", available=available)
            except Exception as exc:
                checks["cuda"].update(status="failed", error_type=type(exc).__name__)
        checks["license"] = {"status": "not_checked"}
        if "gsnet" in modules:
            try:
                valid = modules["gsnet"].check_license(str(sdk_root / "license"))
                checks["license"]["status"] = "passed" if valid is True else "failed"
            except Exception as exc:
                checks["license"].update(status="failed", error_type=type(exc).__name__)
    runtime_ready = all(checks[name]["status"] == "passed"
                        for name in ("python", "sdk", "checkpoint", "cuda", "license"))
    runtime_ready = runtime_ready and all(item["status"] == "passed"
                                          for item in checks["dependencies"].values())
    return {"schema_version": 1, "runtime_ready": runtime_ready,
            "model_checkpoint_loaded": False, "model_inference_verified": False,
            "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    report = collect_report(args.sdk_root, args.checkpoint)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["runtime_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
