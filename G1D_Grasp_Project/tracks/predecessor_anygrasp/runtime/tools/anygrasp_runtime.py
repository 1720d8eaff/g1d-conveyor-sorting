"""Standard-library launcher for the separately provisioned AnyGrasp runtime."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def load_paths():
    config = json.loads((ROOT / "config/external_paths.json").read_text())
    laptop = config["laptop"]
    paths = {}
    for key in ("anygrasp_python", "anygrasp_sdk_root", "anygrasp_checkpoint"):
        value = laptop[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"laptop.{key} must contain a path")
        path = Path(value).expanduser()
        # Do not resolve the Python symlink: that would bypass its venv.
        paths[key] = path if path.is_absolute() else ROOT / path
    return paths


def runtime_environment(paths):
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               ANYGRASP_SDK_ROOT=str(paths["anygrasp_sdk_root"]),
               ANYGRASP_CHECKPOINT=str(paths["anygrasp_checkpoint"]))
    return env


def checkpoint_status(path):
    result = {"path": str(path), "status": "failed"}
    if not path.is_file():
        result["reason"] = "missing"
    elif not os.access(path, os.R_OK):
        result["reason"] = "unreadable"
    elif path.stat().st_size == 0:
        result["reason"] = "empty"
    else:
        result.update(status="passed", bytes=path.stat().st_size,
                      validation="file presence only; model not loaded")
    return result


def unavailable_report(reason, paths=None):
    report = {"schema_version": 1, "runtime_ready": False,
              "model_checkpoint_loaded": False, "model_inference_verified": False,
              "checks": {"runtime": {"status": "failed", "reason": reason},
                         "license": {"status": "not_checked"},
                         "dependencies": {}, "cuda": {"status": "not_checked"}}}
    if paths:
        report["checks"]["checkpoint"] = checkpoint_status(paths["anygrasp_checkpoint"])
    return report


def probe(paths):
    sdk = paths["anygrasp_sdk_root"]
    cmd = [str(paths["anygrasp_python"]), "-s", str(ROOT / "tools/check_anygrasp_runtime.py"),
           "--sdk-root", str(sdk), "--checkpoint", str(paths["anygrasp_checkpoint"])]
    try:
        result = subprocess.run(cmd, cwd=sdk if sdk.is_dir() else ROOT,
                                env=runtime_environment(paths), capture_output=True,
                                text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return unavailable_report(f"runtime probe could not run: {type(exc).__name__}", paths)
    try:
        report = json.loads(result.stdout)
        if not isinstance(report, dict) or "checks" not in report:
            raise ValueError("invalid report")
    except (ValueError, TypeError):
        # Never echo SDK output: it may contain license details.
        return unavailable_report(f"runtime probe produced no valid JSON (exit {result.returncode})", paths)
    if result.returncode != 0:
        report["runtime_ready"] = False
    return report


def emit_report(report, output=None):
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if output:
        path = Path(output).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered)
    sys.stdout.write(rendered)
    return 0 if report["runtime_ready"] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Predecessor AnyGrasp runtime")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Read-only JSON readiness report; never load a model")
    check.add_argument("--output", type=Path, help="Also save the JSON report")
    server = commands.add_parser("server", help="Start the original grasp perception server")
    server.add_argument("--bind", default="tcp://0.0.0.0:5555")
    server.add_argument("--no-visualization", action="store_true")
    args = parser.parse_args(argv)
    try:
        paths = load_paths()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        message = f"Invalid config/external_paths.json: {type(exc).__name__}"
        if args.command == "check":
            return emit_report(unavailable_report(message), args.output)
        print(message, file=sys.stderr)
        return 2
    if args.command == "check":
        try:
            return emit_report(probe(paths), args.output)
        except OSError as exc:
            print(f"Cannot save readiness report: {exc}", file=sys.stderr)
            return 2
    env = runtime_environment(paths)
    python = str(paths["anygrasp_python"])
    checkpoint = checkpoint_status(paths["anygrasp_checkpoint"])
    if checkpoint["status"] != "passed":
        print(f"AnyGrasp checkpoint is {checkpoint['reason']}: {checkpoint['path']}. "
              "Provide checkpoint_detection.tar (see tracks/predecessor_anygrasp/LICENSE_SETUP.md); "
              "the server has not started.", file=sys.stderr)
        return 1
    report = probe(paths)
    if not report["runtime_ready"]:
        print("AnyGrasp runtime check failed; run 'anygrasp check' for its JSON report. "
              "The server has not started.", file=sys.stderr)
        return 1
    env["ANYGRASP_BIND"] = args.bind
    if args.no_visualization:
        env["ANYGRASP_SHOW_VISUALIZATION"] = "0"
    cmd = [python, "-s", str(ROOT / "laptop/anygrasp/server_slanted_stable.py")]
    cwd = paths["anygrasp_sdk_root"]
    try:
        os.chdir(cwd)
        os.execve(cmd[0], cmd, env)
    except OSError as exc:
        print(f"Cannot launch AnyGrasp command: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
