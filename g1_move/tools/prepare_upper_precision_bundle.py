#!/usr/bin/env python3
"""Package the explicit upper pilot using the already tested board dynamics bundle."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_upper_board_bundle import prepare_bundle


def prepare(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    manifest = prepare_bundle(root, destination)
    sources = ("tools/review_upper_pilot.py", "tools/install_upper_precision_board.sh",
               "config/commissioning/left_roll_gravity.candidate.json")
    for relative in sources:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
    diagnostics = "/home/unitree/g1_move/diagnostics/gravity_ipc_load_bundle_20261020"
    runtime = "/home/unitree/g1_move/diagnostics/board-dynamics-runtime-20261019"
    config = dict(worker_python=runtime + "/python/cpython-3.11.17-linux-aarch64-gnu/bin/python3.11",
                  worker_script=diagnostics + "/tools/gravity_worker.py",
                  bundle=diagnostics, runtime=runtime)
    (destination / "config/gravity_runtime.board.json").write_text(
        json.dumps(config, indent=2) + "\n")
    manifest.update(artifact_kind="upper_precision_service_candidate",
                    created_at=datetime.now(timezone.utc).isoformat(),
                    default_policy_disabled=True, manual_profile_review_required=True,
                    reused_dynamics_bundle=diagnostics,
                    hardware_action=False, deployed=False, service_started=False)
    manifest["files"] = [dict(path=str(p.relative_to(destination)), bytes=p.stat().st_size)
                         for p in sorted(destination.rglob("*"))
                         if p.is_file() and p.name != "manifest.json"]
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (destination / "README.txt").write_text(
        "完整姿态重力策略的本地候选服务包；尚未部署或启用。\n"
        "复用已由操作者在板端跑通的 gravity_ipc_load_bundle_20261020 和动力学环境。\n"
        "候选profile默认禁用；review_upper_pilot.py仅在操作者明确审阅参数后保存12小时会话配置。\n"
        "服务启动仍DISARMED，ARM、准备计算进程、承重接入、恢复目标均为独立手动操作。\n"
        "只选择左肩输出；ki=0；完整16姿态模型和灵巧手负载仍未标定。\n"
        "安装前通过原board_teleop_service.py prepare确认控制已释放；禁止覆盖正在运行的服务。\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.root, args.output)
    print(json.dumps(dict(output=str(args.output.resolve()), files=len(result["files"]),
                          deployed=False, default_policy_disabled=True), ensure_ascii=False))
