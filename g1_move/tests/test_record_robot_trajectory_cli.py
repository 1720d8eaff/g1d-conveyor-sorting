"""CLI contracts use fake feedback; no robot, token file or network is needed."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from g1_move.joints import UPPER_JOINTS


def cli_module():
    path = Path(__file__).resolve().parents[1] / 'tools/record_robot_trajectory.py'
    spec = importlib.util.spec_from_file_location('record_robot_trajectory_cli', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_live():
    return dict(mode='hardware', hardware_enabled=True, feedback_fresh=True,
                lowstate_age=.001, sample_monotonic=10., board_clock_id='fixture-boot',
                positions=dict.fromkeys(UPPER_JOINTS, .1),
                velocities=dict.fromkeys(UPPER_JOINTS, .02))


def test_manual_record_label_note_and_csv_are_offline(tmp_path, monkeypatch, capsys):
    cli = cli_module()
    reads = []
    def read_state():
        reads.append('read')
        return fake_live()
    monkeypatch.setattr(cli, '_live_inputs', lambda root: (read_state, lambda: {}, None))
    def explicitly_save():
        assert not list(tmp_path.rglob('samples.jsonl'))
        assert not list(tmp_path.rglob('metadata.json'))
        return 'save'
    monkeypatch.setattr('builtins.input', explicitly_save)
    base = ['--root', str(tmp_path)]
    assert cli.main(base + ['record', '--duration', '.15']) == 0
    report = json.loads(capsys.readouterr().out)
    episode = report['episode']
    assert report['saved'] is True and report['discarded'] is False
    assert reads and episode['label'] == 'unlabeled'
    assert episode['sample_count'] >= 1
    assert episode['status'] == 'finished'
    directory = tmp_path / 'runs/robot_trajectory_manual'
    assert report['directory'] == str(directory)

    def must_not_connect(root):
        raise AssertionError('离线命令连接了机器人')
    monkeypatch.setattr(cli, '_live_inputs', must_not_connect)
    assert cli.main(base + ['annotate', '--id', episode['id'], '--label', 'failure',
                            '--note', '手指碰到方块上表面，闭手抓空。']) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved['label'] == 'failure' and saved['note'] == '手指碰到方块上表面，闭手抓空。'
    assert saved['annotation_history'][-1]['note'] == saved['note']
    assert cli.main(base + ['list']) == 0
    assert json.loads(capsys.readouterr().out)['recent'][0]['id'] == episode['id']
    output = tmp_path / 'trial.csv'
    assert cli.main(base + ['export', '--id', episode['id'], '--output', str(output)]) == 0
    assert 'q_rad:left_shoulder_pitch_joint' in output.read_text(encoding='utf-8-sig')
    assert 'dq_rad_s:left_shoulder_pitch_joint' in output.read_text(encoding='utf-8-sig')
    capsys.readouterr()
    before = output.read_bytes()
    assert cli.main(base + ['export', '--id', episode['id'], '--output', str(output)]) == 2
    assert output.read_bytes() == before


def test_live_transport_only_reads_state_and_does_not_include_credentials(tmp_path, monkeypatch):
    cli = cli_module()
    config = tmp_path / 'config'
    config.mkdir()
    (config / 'hardware.json').write_text(json.dumps(dict(
        forwarded_url='http://127.0.0.1:8878', token_file='private.token',
        password='private-password', conveyor_grasp_robot_left_offset_m=.03,
        conveyor_grasp_robot_forward_offset_m=.015,
        lift_reference_m=.15)))
    (config / 'conveyor_taught_height.json').write_text(json.dumps(dict(
        enabled=True, height_m=.785, frame_id='AGV_link', token='private-profile-token')))
    calls = []
    class Client:
        def __init__(self, url, token_path, timeout):
            calls.append((url, token_path, timeout))
        def request(self, path, payload=None):
            calls.append((path, payload))
            return fake_live()
    monkeypatch.setitem(sys.modules, 'g1_move.hardware_control', SimpleNamespace(BoardHTTPClient=Client))
    read, metadata, pose = cli._live_inputs(tmp_path)
    read()
    assert calls[0] == ('http://127.0.0.1:8878', tmp_path / 'private.token', .4)
    assert calls[1:] == [('/state/live', None)]
    value = metadata()
    serialized = json.dumps(value)
    assert 'private' not in serialized and 'token' not in serialized
    assert value['hardware']['conveyor_grasp_robot_left_offset_m'] == .03
    assert value['hardware']['conveyor_grasp_robot_forward_offset_m'] == .015
    assert value['taught_height']['height_m'] == .785


def test_configured_directory_and_explicit_override_need_no_hardware(tmp_path, monkeypatch, capsys):
    cli = cli_module()
    (tmp_path / 'config').mkdir()
    destination = tmp_path / 'chosen-data/robot_trajectories_manual'
    config = tmp_path / 'config/trajectory_recording.json'
    config.write_text(json.dumps(dict(schema_version=1, manual_directory=str(destination))))
    def must_not_connect(root):
        raise AssertionError('读取目录时连接了机器人')
    monkeypatch.setattr(cli, '_live_inputs', must_not_connect)
    assert cli.main(['--root', str(tmp_path), 'list']) == 0
    assert json.loads(capsys.readouterr().out)['directory'] == str(destination)
    assert not (tmp_path / 'runs/robot_trajectory_manual').exists()
    # An explicit override wins even if an unrelated default configuration is invalid.
    config.write_text('invalid configuration')
    override = tmp_path / 'override'
    assert cli.main(['--root', str(tmp_path), '--directory', str(override), 'list']) == 0
    assert json.loads(capsys.readouterr().out)['directory'] == str(override)


def test_ctrl_c_finishes_only_recorder_without_assigning_outcome(tmp_path, monkeypatch, capsys):
    cli = cli_module()
    monkeypatch.setattr(cli, '_live_inputs', lambda root: (fake_live, lambda: {}, None))
    real_sleep, interrupted = cli.time.sleep, []
    def interrupt(seconds):
        if not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt
        real_sleep(seconds)
    monkeypatch.setattr(cli.time, 'sleep', interrupt)
    monkeypatch.setattr('builtins.input', lambda: 'save')
    assert cli.main(['--root', str(tmp_path), 'record']) in (0, 1)
    report = json.loads(capsys.readouterr().out)
    assert report['episode']['label'] == 'unlabeled'
    assert report['episode']['end_reason'] == 'operator_ended_recording'
    assert report['episode']['status'] == 'finished'


@pytest.mark.parametrize('response', ['no', 'eof', 'interrupt'])
def test_no_explicit_save_discards_buffer_without_data_files(tmp_path, monkeypatch, capsys, response):
    cli = cli_module()
    monkeypatch.setattr(cli, '_live_inputs', lambda root: (fake_live, lambda: {}, None))
    def decline():
        assert not list(tmp_path.rglob('samples.jsonl'))
        assert not list(tmp_path.rglob('metadata.json'))
        if response == 'eof':
            raise EOFError
        if response == 'interrupt':
            raise KeyboardInterrupt
        return response
    monkeypatch.setattr('builtins.input', decline)
    assert cli.main(['--root', str(tmp_path), 'record', '--duration', '.05']) in (0, 1)
    report = json.loads(capsys.readouterr().out)
    assert report['saved'] is False and report['discarded'] is True
    assert report['episode']['status'] == 'discarded'
    assert not list(tmp_path.rglob('samples.jsonl'))
    assert not list(tmp_path.rglob('metadata.json'))


def test_failed_save_keeps_buffer_until_user_retries_or_declines(tmp_path, monkeypatch, capsys):
    cli = cli_module()
    monkeypatch.setattr(cli, '_live_inputs', lambda root: (fake_live, lambda: {}, None))
    make = cli._make_recorder
    attempts = []
    def make_with_failed_save(args):
        recorder = make(args)
        def failed_save(*args):
            attempts.append(args)
            return dict(accepted=False, error='fixture disk full; buffer retained')
        recorder.save = failed_save
        return recorder
    monkeypatch.setattr(cli, '_make_recorder', make_with_failed_save)
    choices = iter(['save', 'no'])
    monkeypatch.setattr('builtins.input', lambda: next(choices))
    assert cli.main(['--root', str(tmp_path), 'record', '--duration', '.05']) in (0, 1)
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert len(attempts) == 1 and 'fixture disk full' in output.err
    assert report['saved'] is False and report['discarded'] is True
    assert not list(tmp_path.rglob('samples.jsonl'))


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'inf'])
def test_duration_validation_is_offline(value):
    with pytest.raises(SystemExit):
        cli_module().parser().parse_args(['record', '--duration', value])
