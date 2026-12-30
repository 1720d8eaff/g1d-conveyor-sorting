import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
def tool(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'tools'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_registry_loading_keeps_distinct_payload_models(tmp_path):
    from g1_move.teleop_board import load_execution_models
    from g1_move.joints import LEFT_JOINTS
    paths=[]
    for name in ['empty','cube']:
        path=tmp_path/(name+'.json');path.write_text(json.dumps(dict(joint_names=LEFT_JOINTS,model_signature=name,payload=name)))
        paths.append(path)
    models=load_execution_models(paths)
    assert set(models['left_arm'])=={'empty','cube'}


def test_board_service_command_only_forwards_explicit_models(tmp_path):
    module=tool('board_teleop_service')
    assert '--execution-model' not in module.start_command()
    path=tmp_path/'model with spaces.json';path.write_text('{}')
    command=module.start_command([path])
    assert '--execution-model' in command and "'"+str(path)+"'" in command
    with pytest.raises(ValueError): module.start_command([tmp_path/'missing.json'])


def test_board_service_requires_explicit_pilot_path(tmp_path):
    module=tool('board_teleop_service')
    assert '--precision-pilot-config' not in module.start_command()
    path=tmp_path/'reviewed pilot.json'
    path.write_text('{}')
    command=module.start_command(precision_pilot_config=path)
    import shlex
    assert shlex.split(command)[-2:] == ['--precision-pilot-config', str(path)]
    with pytest.raises(ValueError): module.start_command(precision_pilot_config=tmp_path/'missing.json')


def test_offline_bundle_has_only_allowlisted_files_and_disabled_candidates(tmp_path):
    module=tool('prepare_upper_board_bundle')
    destination=tmp_path/'bundle'
    manifest=module.prepare_bundle(ROOT,destination)
    assert manifest['verified'] is False and manifest['execution_allowed'] is False
    assert len(list((destination/'config'/'execution_models').glob('*.json')))==4
    assert not any(p.name.endswith('.token') or p.name=='.env' for p in destination.rglob('*'))
    assert not (destination/'src'/'g1_move'/'hardware_control.py').exists()
    for path in (destination/'config'/'execution_models').glob('*.json'):
        model=json.loads(path.read_text());assert model['execution_allowed'] is False
        assert model['model_verified'] is False and '_project_root' not in model
    assert manifest['python_compatibility']['syntax_target']=='3.8'
    env = dict(os.environ, PYTHONPATH=str(destination/'src'))
    subprocess.run([sys.executable, '-S', '-c',
        'from g1_move.teleop_board import create_backend_class, make_server'],
        cwd=destination, env=env, check=True, capture_output=True, text=True)
    with pytest.raises(FileExistsError): module.prepare_bundle(ROOT,destination)
