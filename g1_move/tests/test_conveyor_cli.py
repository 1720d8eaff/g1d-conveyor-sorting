"""The conveyor entry point always launches the local simulation runtime."""
import pytest

from g1_move.cli import main


def test_conveyor_launch_uses_mujoco_without_hardware(tmp_path, monkeypatch):
    python = tmp_path / 'mujoco-python'
    python.touch()
    monkeypatch.setenv('G1_MOVE_MUJOCO_PYTHON', str(python))
    launched = {}

    def execve(executable, argv, env):
        launched.update(executable=executable, argv=argv, env=env)
        raise SystemExit(0)

    monkeypatch.setattr('g1_move.cli.os.execve', execve)
    with pytest.raises(SystemExit) as exc:
        main(['--root', str(tmp_path), 'conveyor-sim'])
    assert exc.value.code == 0
    assert launched['argv'] == [str(python), '-m', 'g1_move.conveyor_web',
                                '--root', str(tmp_path), '--port', '8774']
    assert launched['env']['MUJOCO_GL'] == 'egl'
    assert launched['env']['PYTHONPATH'].split(':')[0] == str(tmp_path / 'src')


def test_conveyor_command_rejects_hardware_flag():
    with pytest.raises(SystemExit) as exc:
        main(['conveyor-sim', '--hardware'])
    assert exc.value.code == 2


def test_conveyor_missing_runtime_has_actionable_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('G1_MOVE_MUJOCO_PYTHON', str(tmp_path / 'missing'))
    assert main(['--root', str(tmp_path), 'conveyor-sim']) == 2
    assert 'G1_MOVE_MUJOCO_PYTHON' in capsys.readouterr().err
