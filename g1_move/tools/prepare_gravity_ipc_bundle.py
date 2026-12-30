#!/usr/bin/env python3
"""Prepare a small local IPC diagnostic package; never connect or deploy."""
import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__", "joints", "model", "dynamics", "gravity_prediction",
           "gravity_ipc", "support_transfer", "_legacy_support_transfer")
TOOLS = ("gravity_worker.py", "benchmark_gravity_ipc.py",
         "benchmark_gravity_ipc_concurrency.py")


def prepare(root, destination, fixture_path):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Use a new bundle directory: " + str(destination))
    sys.path.insert(0, str(root / "src"))
    from g1_move.joints import UPPER_JOINTS
    from g1_move.model import load_model
    model = load_model(root, group="upper_body")
    fixture = json.loads(Path(fixture_path).read_text())
    if fixture["joint_names"] != list(UPPER_JOINTS) or not fixture["poses"]:
        raise ValueError("Fixture must cover all sixteen joints")
    sources = [Path("src/g1_move") / (name + ".py") for name in MODULES]
    sources += [Path("tools") / name for name in TOOLS]
    for relative in sources:
        ast.parse((root / relative).read_text(), filename=str(relative), feature_version=(3, 8))
    destination.mkdir(parents=True)
    for relative in sources:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
    for parent, key, relative in (
            (model, "urdf_path", "models/g1_move.urdf"),
            (model["dynamics"], "candidate_path", "models/inertial_candidate.urdf")):
        source = Path(parent[key])
        source = source if source.is_absolute() else root / source
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        parent[key] = relative
    model.pop("_project_root", None)
    (destination / "model.json").write_text(json.dumps(model, ensure_ascii=False, indent=2)+"\n")
    (destination / "fixtures.json").write_text(json.dumps(fixture, ensure_ascii=False, indent=2)+"\n")
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        scope="same-host IPC diagnostic only; no DDS, controller service or live entrypoint",
        model_revision=model["model_id"], fixture_source=str(Path(fixture_path).resolve()),
        model_verified=False, execution_allowed=False, deployed=False,
        robot_commands_sent=0, binary_runtime_included=False,
        parent_python="standard library, Python 3.8 syntax checked; real 3.8 runtime not verified",
        worker_python="use the existing compatible Python 3.11 / Pinocchio runtime",
        files=[str(p.relative_to(destination)) for p in sorted(destination.rglob("*")) if p.is_file()])
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    (destination / "README.txt").write_text(
        "仅本机 IPC 诊断包；未部署，不连接机器人，不启动控制服务。\n"
        "src/ 与 tools/ 需保持相对位置。模型加载一次，请求仅计算重力。\n"
        "标准库父进程调用 benchmark_gravity_ipc.py，--worker-python 指向已有动力学 Python。\n"
        "benchmark_gravity_ipc_concurrency.py 增加独立模拟HTTP、采样及临时文件记录负载。\n"
        "--bundle 指向本包，--fixtures 指向本包 fixtures.json。\n"
        "板端另用 --runtime 指向已有动力学环境以加载 site-packages。\n"
        "本机 x86 测试不能加载板端 aarch64 的 site-packages。\n"
        "请求超时后结束并保存失败，不自动重试；脚本结束会回收自己启动的计算进程。\n"
        "计时覆盖 IPC、模型计算、返回校验；并发诊断只模拟软件负载，不包含真机DDS或生产控制服务。\n"
        "完整控制链的接入和现场模型/负载/精度验收仍未完成。\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.root, args.output, args.fixtures)
    print(json.dumps(dict(output=str(args.output.resolve()),
        files=len(result["files"]), deployed=False, execution_allowed=False), ensure_ascii=False))


if __name__ == "__main__":
    main()
