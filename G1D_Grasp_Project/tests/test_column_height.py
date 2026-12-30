"""Focused tests for absolute-from-bottom positioning; never access ROS/hardware."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / 'tracks/predecessor_anygrasp/runtime/column_height/height.py'


def api():
    assert MODULE.is_file(), 'Standalone column-height controller is missing'
    spec = importlib.util.spec_from_file_location('column_height', MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_target_is_absolute_from_bottom_and_repeatable():
    h = api()
    assert h.target_metres(-.1426, 15, 15) == pytest.approx(.0074)
    assert h.target_metres(-.1426, 0, 15) == pytest.approx(-.1426)
    assert h.target_metres(-.1426, 15, 15) == h.target_metres(-.1426, 15, 15)


@pytest.mark.parametrize('cm', [-1, 15.01, float('nan'), float('inf')])
def test_invalid_height_is_rejected(cm):
    with pytest.raises(ValueError):
        api().target_metres(-.14, cm, 15)


def test_zero_requires_mechanical_bottom_and_current_robot_boot(tmp_path):
    h = api(); p = tmp_path / 'zero.json'
    p.write_text(json.dumps({'schema_version': 1, 'reference': 'mechanical_bottom',
                            'feedback_m': -.14, 'boot_id': 'boot-a'}))
    assert h.load_zero(p, 'boot-a')['feedback_m'] == -.14
    with pytest.raises(ValueError, match='重启'):
        h.load_zero(p, 'boot-b')
    data = json.loads(p.read_text()); data['reference'] = 'arbitrary_position'
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError): h.load_zero(p, 'boot-a')


def test_missing_or_nonfinite_zero_is_rejected(tmp_path):
    h = api()
    with pytest.raises(ValueError): h.load_zero(tmp_path / 'absent', 'boot-a')
    p = tmp_path / 'bad.json'
    p.write_text(json.dumps({'schema_version': 1, 'reference': 'mechanical_bottom',
                            'feedback_m': float('nan'), 'boot_id': 'boot-a'}))
    with pytest.raises(ValueError): h.load_zero(p, 'boot-a')


def test_original_controller_exit_zero_is_not_enough_for_success():
    h = api()
    assert h.controller_succeeded(0, 'Target height reached: 0.0074 m\nExit g1d_height_control.')
    assert not h.controller_succeeded(0, '[ERROR] Height data timeout.\nExit g1d_height_control.')
    assert not h.controller_succeeded(0, '[WARN] HeightAdjust stop command failed\nTarget height reached: 0.0074 m')
    assert not h.controller_succeeded(1, 'Target height reached: 0.0074 m')


def test_deadline_interrupts_controller_without_retry(tmp_path):
    h = api(); log = tmp_path / 'run.log'
    fake = [sys.executable, '-u', '-c',
            'import signal,time,sys; signal.signal(signal.SIGINT, lambda *a: sys.exit(0)); print("waiting",flush=True); time.sleep(30)']
    with pytest.raises(RuntimeError, match='超时'):
        h.run_controller(fake, log, timeout_sec=.4)
    assert 'waiting' in log.read_text()


def test_help_does_not_require_ros_or_move_hardware():
    api()
    r = subprocess.run([sys.executable, str(MODULE), '--help'], capture_output=True, text=True)
    assert r.returncode == 0
    assert 'zero-bottom' in r.stdout


def test_missing_zero_never_initializes_hardware(tmp_path, monkeypatch):
    h = api()
    (tmp_path / 'settings.json').write_text(json.dumps({'max_height_cm': 15, 'network_interface': 'eth0'}))
    monkeypatch.setattr(h, 'HERE', tmp_path)
    monkeypatch.setattr(h, 'ZERO_FILE', tmp_path / 'absent.json')
    monkeypatch.setattr(sys, 'argv', ['height.py', '15'])
    def forbidden():
        pytest.fail('Hardware initialized without a mechanical zero')
    monkeypatch.setattr(h, 'HeightReader', forbidden)
    with pytest.raises(ValueError, match='机械零位'):
        h.main()


def test_cancel_zero_preserves_record_and_never_reads_hardware(tmp_path, monkeypatch):
    h = api()
    (tmp_path / 'settings.json').write_text(json.dumps({'max_height_cm': 15, 'network_interface': 'eth0'}))
    old = tmp_path / 'zero.json'; old.write_text('original record')
    monkeypatch.setattr(h, 'HERE', tmp_path)
    monkeypatch.setattr(h, 'ZERO_FILE', old)
    monkeypatch.setattr(sys, 'argv', ['height.py', 'zero-bottom'])
    monkeypatch.setattr('builtins.input', lambda _: 'cancel')
    def forbidden():
        pytest.fail('Hardware accessed after cancellation')
    monkeypatch.setattr(h, 'HeightReader', forbidden)
    assert h.main() == 0
    assert old.read_text() == 'original record'


@pytest.mark.parametrize('result,accepted', [(0, True), (1, False)])
def test_mode_check_uses_isolated_process(monkeypatch, result, accepted):
    from types import SimpleNamespace
    h = api()
    reader = object.__new__(h.HeightReader)
    reader.node = SimpleNamespace(count_publishers=lambda topic: 0)
    calls = []
    def probe(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, result, '', 'probe failed' if result else '')
    monkeypatch.setattr(h.subprocess, 'run', probe)
    if accepted:
        reader.require_ai('eth0')
    else:
        with pytest.raises(RuntimeError):
            reader.require_ai('eth0')
    assert calls[0][0] == [sys.executable, str(MODULE.parent / 'mode_probe.py'), 'eth0']
    assert calls[0][1]['timeout'] == 10


def test_mode_probe_timeout_is_readable(monkeypatch):
    from types import SimpleNamespace
    h = api()
    reader = object.__new__(h.HeightReader)
    reader.node = SimpleNamespace(count_publishers=lambda topic: 0)
    def timeout(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 10)
    monkeypatch.setattr(h.subprocess, 'run', timeout)
    with pytest.raises(RuntimeError, match='超时'):
        reader.require_ai('eth0')
