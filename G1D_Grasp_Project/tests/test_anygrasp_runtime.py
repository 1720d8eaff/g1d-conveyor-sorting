"""Launcher boundary tests use synthetic SDK modules; no hardware or real model."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = ("tracks/predecessor_anygrasp/anygrasp", "tools/anygrasp_runtime.py",
         "tools/check_anygrasp_runtime.py")


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    for name in FILES:
        source = ROOT / name
        assert source.is_file(), f"Runtime entry point is missing: {name}"
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    for name in ("numpy", "open3d", "zmq", "MinkowskiEngine", "graspnetAPI"):
        (sdk / f"{name}.py").write_text('__version__ = "test"\n')
    (sdk / "pointnet2").mkdir()
    (sdk / "pointnet2/__init__.py").write_text("")
    (sdk / "pointnet2/_ext.py").write_text("")
    (sdk / "pointnet2/pointnet2_utils.py").write_text("")
    (sdk / "torch.py").write_text(
        "class cuda:\n    @staticmethod\n    def is_available(): return True\n")
    (sdk / "gsnet.py").write_text(
        "import os\n"
        "def check_license(path):\n"
        "    print('synthetic-sensitive-license-data')\n"
        "    os.write(1, b'synthetic-sensitive-native-output\\n')\n"
        "    os.write(2, b'synthetic-sensitive-native-error\\n')\n"
        "    return True\n"
        "def create_detector(*args): raise AssertionError('model must not load')\n"
        "def AnyGrasp(*args): raise AssertionError('model must not load')\n")
    checkpoint = tmp_path / "checkpoint_detection.tar"
    config = root / "config/external_paths.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"laptop": {
        "anygrasp_python": sys.executable,
        "anygrasp_sdk_root": str(sdk),
        "anygrasp_checkpoint": str(checkpoint),
    }}))
    return root, sdk, checkpoint


def launch(project, *args, env=None):
    root, _, _ = project
    return subprocess.run([sys.executable, str(root / FILES[0]), *args],
                          capture_output=True, text=True, env=env, timeout=20)


def test_missing_weights_keeps_license_and_dependency_evidence(project, tmp_path):
    output = tmp_path / "reports/readiness.json"
    result = launch(project, "check", "--output", str(output))
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report == json.loads(output.read_text())
    assert report["checks"]["license"]["status"] == "passed"
    assert all(item["status"] == "passed" for item in report["checks"]["dependencies"].values())
    assert report["checks"]["cuda"]["status"] == "passed"
    assert report["checks"]["checkpoint"]["reason"] == "missing"
    assert report["runtime_ready"] is False
    assert report["model_inference_verified"] is False
    assert report["model_checkpoint_loaded"] is False
    assert "synthetic-sensitive" not in result.stdout + result.stderr


def test_dependency_failure_does_not_hide_license_or_missing_weights(project):
    _, sdk, _ = project
    (sdk / "MinkowskiEngine.py").write_text("raise ImportError('test dependency unavailable')\n")
    result = launch(project, "check")
    report = json.loads(result.stdout)
    assert result.returncode == 1
    assert report["checks"]["dependencies"]["MinkowskiEngine"]["status"] == "failed"
    assert report["checks"]["license"]["status"] == "passed"
    assert report["checks"]["checkpoint"]["reason"] == "missing"


def test_rejected_license_never_reports_runtime_ready(project):
    _, sdk, checkpoint = project
    checkpoint.write_bytes(b"synthetic checkpoint, never deserialized")
    (sdk / "gsnet.py").write_text("def check_license(path): return False\n")
    result = launch(project, "check")
    report = json.loads(result.stdout)
    assert result.returncode == 1
    assert report["checks"]["license"]["status"] == "failed"
    assert report["checks"]["checkpoint"]["status"] == "passed"
    assert report["runtime_ready"] is False


def test_server_missing_weights_stops_before_service_script_runs(project):
    root, _, _ = project
    marker = root / "service-started"
    script = root / "laptop/anygrasp/server_slanted_stable.py"
    script.parent.mkdir(parents=True)
    script.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    result = launch(project, "server", "--bind", "tcp://127.0.0.1:15555")
    assert result.returncode != 0
    assert "checkpoint_detection.tar" in result.stderr
    assert not marker.exists()


def test_replay_forwards_options_without_sdk_or_weights_and_cleans_python_env(project):
    root, sdk, _ = project
    shutil.rmtree(sdk)
    (root / "tools/replay_anygrasp_snapshot.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd(), "
        "'pythonpath': os.environ.get('PYTHONPATH'), 'pythonhome': os.environ.get('PYTHONHOME'), "
        "'usersite': os.environ.get('PYTHONNOUSERSITE'), 'omp': os.environ.get('OMP_NUM_THREADS'), "
        "'openblas': os.environ.get('OPENBLAS_NUM_THREADS')}))\n")
    env = dict(os.environ, PYTHONPATH="/unused-poison-path", OMP_NUM_THREADS="99")
    options = ["--snapshot", "/tmp/example", "--bbox", "1", "2", "3", "4", "--prepare-only"]
    result = launch(project, "replay-snapshot", *options, env=env)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["args"] == options
    assert report["cwd"] == str(Path.cwd())
    assert report["pythonpath"] is None and report["pythonhome"] is None
    assert report["usersite"] == "1"
    assert report["omp"] == report["openblas"] == "4"


def test_check_rejects_server_only_options(project):
    result = launch(project, "check", "--no-visualization")
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr


def test_server_forwards_bind_and_visualization_to_selected_runtime(project):
    root, sdk, checkpoint = project
    checkpoint.write_bytes(b"synthetic checkpoint, never deserialized")
    script = root / "laptop/anygrasp/server_slanted_stable.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        "import json, os, sys\n"
        "print(json.dumps({'bind': os.environ['ANYGRASP_BIND'], "
        "'visualization': os.environ['ANYGRASP_SHOW_VISUALIZATION'], "
        "'cwd': os.getcwd(), 'python': sys.executable}))\n")
    result = launch(project, "server", "--bind", "tcp://127.0.0.1:15555", "--no-visualization")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["bind"] == "tcp://127.0.0.1:15555"
    assert report["visualization"] == "0"
    assert report["cwd"] == str(sdk)
    assert report["python"] == sys.executable


def test_successful_preflight_still_does_not_claim_model_inference(project):
    _, _, checkpoint = project
    checkpoint.write_bytes(b"synthetic checkpoint, never deserialized")
    result = launch(project, "check")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["runtime_ready"] is True
    assert report["model_checkpoint_loaded"] is False
    assert report["model_inference_verified"] is False


def test_missing_python_produces_json_instead_of_a_traceback(project):
    root, _, _ = project
    config = root / "config/external_paths.json"
    data = json.loads(config.read_text())
    data["laptop"]["anygrasp_python"] = str(root / "nonexistent/python")
    config.write_text(json.dumps(data))
    result = launch(project, "check")
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["checks"]["runtime"]["status"] == "failed"
    assert report["checks"]["license"]["status"] == "not_checked"
    assert report["checks"]["checkpoint"]["reason"] == "missing"
    assert "Traceback" not in result.stderr
