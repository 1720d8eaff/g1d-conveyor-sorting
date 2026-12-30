"""Prepare an inspectable local board bundle. Never connects, deploys or starts it."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

MODULES = ('__init__', 'joints', 'control', 'command_writer', 'teleop_diagnostics',
           'execution', 'board_trajectory', 'teleop_board', 'precision_feedback',
           'precision_experiment', 'partial_precision', 'support_transfer',
           '_legacy_support_transfer', 'support_hold_entry', 'precision_commissioning',
           'precision_strategy', 'upper_precision', '_legacy_shoulder_precision',
           'gravity_prediction', 'gravity_ipc', 'gravity_runtime', 'upper_commissioning')


def prepare_bundle(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists(): raise FileExistsError('Refusing to overwrite existing bundle: ' + str(destination))
    # Explicit allowlist, never copy run directories, credentials, or another project.
    sources = [Path('src/g1_move') / (name + '.py') for name in MODULES]
    sources += [Path('tools/board_teleop_service.py'), Path('config/teleop.json')]
    for relative in sources:
        source = root / relative
        if root not in source.resolve().parents or not source.is_file():
            raise ValueError('Bundle source must be a regular file inside this project: ' + str(relative))
        if source.suffix == '.py':
            ast.parse(source.read_text(), filename=str(relative), feature_version=(3, 8))
    sys.path.insert(0, str(root / 'src'))
    try:
        from g1_move.model import load_model
        from g1_move.joints import GROUPS
        from g1_move.execution import safety_model_snapshot
        from g1_move.teleop_board import validate_teleop_config
        validate_teleop_config(json.loads((root / 'config/teleop.json').read_text()))
        models = {}
        for group in GROUPS:
            model = safety_model_snapshot(load_model(root, group=group))
            # Packaging cannot certify a machine, station, TCP or collision model.
            for flag in ('model_verified', 'tcp_verified', 'station_verified', 'collision_verified', 'execution_allowed'):
                model[flag] = False
            models[group] = model
    finally:
        sys.path.pop(0)
    destination.mkdir(parents=True, exist_ok=False)
    for relative in sources:
        target=destination / relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root / relative,target)
    for group,model in models.items():
        target=destination / 'config/execution_models' / (group + '.candidate.json')
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(model,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    manifest = dict(schema_version=1, created_at=datetime.now(timezone.utc).isoformat(),
                    artifact_kind='local_unverified_board_bundle', verified=False, execution_allowed=False,
                    hardware_action=False, deployed=False, service_started=False,
                    candidate_groups=list(models), models_are_empty_payload_candidates=True,
                    automatic_model_loading=False,
                    python_compatibility=dict(syntax_target='3.8', syntax_checked=True, runtime_3_8_verified=False),
                    required_external_runtime=['existing board Unitree SDK and trajectory backend; not bundled'],
                    exclusions=['tokens', 'credentials', 'run logs', 'original robot project', 'GPU planner dependencies'],
                    limitations=['不可直接运动；所有候选模型验证标记为 false。',
                                 '模型仅在显式 --execution-model 参数传入时加载；仍须通过全部执行门槛。',
                                 '本包仅验证 Python 3.8 语法；未在真实板端解释器、DDS 或机器人运行。',
                                 '实际模型/TCP/工位/碰撞与保持精度、连续接入均需独立验收。'])
    manifest['files']=[dict(path=str(p.relative_to(destination)),bytes=p.stat().st_size)
                       for p in sorted(destination.rglob('*')) if p.is_file()]
    (destination/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (destination/'README.txt').write_text(
        'LOCAL CANDIDATE BUNDLE — NOT DEPLOYED, NOT READY FOR MOTION\n'
        '此目录由白名单本地复制生成，未连接机器人、未部署、未启动服务。\n'
        '四组模型均为未验证空手候选；不可直接运动。\n'
        '服务启动默认不加载任何执行模型。仅明确给定 --execution-model 文件才建立可信注册表，\n'
        '但文件验证标记为 false 时仍拒绝执行。不要通过修改标记替代实际验收。\n'
        '无 token、原项目、SDK、环境变量文件或运行日志。参见 manifest.json。\n')
    return manifest


def main(argv=None):
    parser=argparse.ArgumentParser(description='仅生成本地候选板端包，不连接、不部署、不启动服务')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    manifest=prepare_bundle(args.root,args.output)
    print(json.dumps(dict(output=str(args.output.resolve()),verified=manifest['verified'],
                          execution_allowed=False,files=len(manifest['files'])),ensure_ascii=False))


if __name__ == '__main__': main()
