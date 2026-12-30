import importlib.util
import json
from pathlib import Path

import pytest

from g1_move.teleop_board import load_precision_components
from g1_move.upper_commissioning import ReviewedUpperPilot

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_reviewed_profile_loads_dormant_runtime_without_starting_process(tmp_path):
    output = tmp_path / "reviewed.json"
    result = module("review_upper_pilot").review(
        ROOT / "config/commissioning/left_roll_gravity.candidate.json", output,
        "isolated delivery test; no hardware authorization")
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps(dict(worker_python="/not-started/python",
        worker_script="/not-started/worker.py", bundle="/not-started/model", runtime=None)))
    policy, strategy, runtime = load_precision_components(output, config)
    assert type(policy) is ReviewedUpperPilot and policy._repeatable
    assert strategy.gravity_provider is runtime
    assert runtime.snapshot()["pid"] is None
    assert not runtime.snapshot()["prepared"]
    assert not result["service_started"]
    assert not Path(str(output) + ".used.json").exists()
    with pytest.raises(FileExistsError):
        module("review_upper_pilot").review(output, output, "do not overwrite")
    with pytest.raises(ValueError, match="requires"):
        load_precision_components(output)
    with pytest.raises(ValueError, match="disabled"):
        load_precision_components(ROOT / "config/commissioning/left_roll_gravity.candidate.json", config)
    runtime.close()


def test_service_helper_forwards_runtime_only_with_explicit_profile(tmp_path):
    helper = module("board_teleop_service")
    runtime, profile = tmp_path / "runtime with spaces.json", tmp_path / "profile.json"
    runtime.write_text("{}")
    profile.write_text("{}")
    import shlex
    command = helper.start_command(precision_pilot_config=profile, gravity_runtime_config=runtime)
    assert shlex.split(command)[-2:] == ["--gravity-runtime-config", str(runtime)]
    with pytest.raises(ValueError):
        helper.start_command(gravity_runtime_config=runtime)
