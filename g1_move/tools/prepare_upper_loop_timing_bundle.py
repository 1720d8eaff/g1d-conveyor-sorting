#!/usr/bin/env python3
"""Package an isolated control-loop timing check; never install a robot service."""
import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from prepare_upper_board_bundle import MODULES

ROOT = Path(__file__).resolve().parents[1]


def prepare(root, destination, fixture, runtime_config):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    sources = [(root / "src/g1_move" / (name + ".py"),
                Path("src/g1_move") / (name + ".py")) for name in MODULES]
    sources.extend([
        (root / "tools/benchmark_upper_control_loop.py",
         Path("tools/benchmark_upper_control_loop.py")),
        (root / ".deps/board_backend/trajectory_backend.py",
         Path(".deps/board_backend/trajectory_backend.py")),
        (root / "config/commissioning/left_roll_gravity.candidate.json",
         Path("config/commissioning/left_roll_gravity.candidate.json")),
        (Path(fixture), Path("fixture.json")),
        (Path(runtime_config), Path("config/gravity_runtime.board.json")),
    ])
    if destination.exists():
        raise FileExistsError("诊断包已存在，请使用新的输出目录：" + str(destination))
    for source, relative in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
        if source.suffix == ".py":
            ast.parse(source.read_text(), filename=str(relative), feature_version=(3, 8))
    # Validate the saved fixture before copying; the worker receives only its pose.
    saved = json.loads(Path(fixture).read_text())
    experiment = saved.get("precision_experiment", saved)
    if not experiment.get("candidate", {}).get("gravity_prediction"):
        raise ValueError("需要包含 gravity_prediction 的完整试验终态")
    destination.mkdir(parents=True)
    for source, relative in sources:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    manifest = dict(
        artifact_kind="isolated_upper_control_timing",
        created_at=datetime.now(timezone.utc).isoformat(),
        hardware_execution=False, service_installation=False,
        fixture_source=str(Path(fixture).resolve()),
        runtime_config_source=str(Path(runtime_config).resolve()),
        python_syntax_target="3.8",
        files=[str(relative) for _, relative in sources],
        limitations=[
            "固定姿态和合成原始反馈；不代表实际机器人运动。",
            "使用计数发布器，不初始化 SDK/DDS，不测试真实网络发布开销。",
            "网页/记录负载用状态序列化和写文件模拟，不启动 HTTP 服务。",
            "不包含服务安装器、令牌或现场试验授权配置。",
        ])
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--runtime-config", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.root, args.output, args.fixture, args.runtime_config)
    print(json.dumps(dict(output=str(args.output.resolve()),
                          files=len(result["files"]),
                          hardware_execution=False), ensure_ascii=False))
