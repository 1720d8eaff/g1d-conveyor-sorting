import json
from pathlib import Path
import subprocess

import pytest

from g1_move import vision_capture


def mock_capture(monkeypatch, *, check_error=False, missing=None, metadata=None, remote='/tmp/g1d-vision-Abc123xy'):
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        if '-O' in command:
            return subprocess.CompletedProcess(command, 255 if check_error else 0, '', 'session absent' if check_error else '')
        if command[0] == 'ssh' and command[-1].startswith('mktemp'):
            return subprocess.CompletedProcess(command, 0, remote + '\n', '')
        if command[0] == 'scp' and command[-1].startswith('/tmp/'):
            destination = Path(command[-1])
            for filename in vision_capture.REQUIRED_FILES:
                if filename != missing:
                    (destination/filename).write_bytes(json.dumps(metadata if metadata is not None else {'camera_serial':'test'}).encode()
                        if filename == 'metadata.json' else b'image')
        return subprocess.CompletedProcess(command, 0, '', '')
    monkeypatch.setattr(vision_capture.subprocess, 'run', run)
    return calls


def test_existing_session_is_required_and_never_reauthenticated(tmp_path, monkeypatch):
    calls = mock_capture(monkeypatch, check_error=True)
    with pytest.raises(RuntimeError, match='请先在终端登录'):
        vision_capture.capture_snapshot(tmp_path, tmp_path/'socket')
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[0] == 'ssh' and '-O' in command and 'check' in command
    assert 'BatchMode=yes' in command and 'ProxyCommand=false' in command
    assert 'ControlMaster=no' in command and kwargs['timeout'] <= 3
    assert not (tmp_path/'snapshots').exists()


def test_complete_copy_is_atomically_published_and_only_own_remote_dir_removed(tmp_path, monkeypatch):
    calls = mock_capture(monkeypatch)
    path = vision_capture.capture_snapshot(tmp_path, tmp_path/'socket')
    assert path.parent == tmp_path/'snapshots'
    assert {item.name for item in path.iterdir()} == set(vision_capture.REQUIRED_FILES)
    assert not list(path.parent.glob('.d435-transfer-*'))
    assert len(calls) == 6
    assert calls[2][0][0] == 'scp' and str(vision_capture.CAPTURE_SCRIPT) in calls[2][0]
    assert vision_capture.BOARD_PYTHON in calls[3][0][-1]
    assert '--continuous' not in calls[3][0][-1]
    assert calls[3][1]['timeout'] <= 30
    assert calls[-1][0][-1] == 'rm -rf -- /tmp/g1d-vision-Abc123xy'
    assert all('ProxyCommand=false' in command for command, _ in calls)
    assert all(not kwargs.get('shell', False) for _, kwargs in calls)


def test_incomplete_transfer_never_publishes_or_deletes_remote_evidence(tmp_path, monkeypatch):
    calls = mock_capture(monkeypatch, missing='depth_raw.png')
    with pytest.raises(RuntimeError, match='depth_raw.png.*板端本次目录已保留'):
        vision_capture.capture_snapshot(tmp_path, tmp_path/'socket')
    assert not list((tmp_path/'snapshots').iterdir())
    assert not any(command[-1].startswith('rm ') for command, _ in calls)


def test_non_object_metadata_is_rejected_and_remote_retained(tmp_path, monkeypatch):
    calls = mock_capture(monkeypatch, metadata=[])
    with pytest.raises(RuntimeError, match='JSON 对象.*板端本次目录已保留'):
        vision_capture.capture_snapshot(tmp_path, tmp_path/'socket')
    assert not any(command[-1].startswith('rm ') for command, _ in calls)


def test_unexpected_remote_path_is_never_copied_or_removed(tmp_path, monkeypatch):
    calls = mock_capture(monkeypatch, remote='/tmp/g1d-vision-../../other')
    with pytest.raises(RuntimeError, match='不符合约定'):
        vision_capture.capture_snapshot(tmp_path, tmp_path/'socket')
    assert len(calls) == 2


def test_camera_timeout_never_retries_or_removes_failed_remote_dir(tmp_path, monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[-1].startswith('mktemp'):
            return subprocess.CompletedProcess(command, 0, '/tmp/g1d-vision-Abc123xy\n', '')
        if command[0] == 'ssh' and vision_capture.BOARD_PYTHON in command[-1]:
            raise subprocess.TimeoutExpired(command, kwargs['timeout'])
        return subprocess.CompletedProcess(command, 0, '', '')
    monkeypatch.setattr(vision_capture.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='超时.*板端本次目录已保留'):
        vision_capture.capture_snapshot(tmp_path, tmp_path/'socket')
    assert len(calls) == 4
    assert not any(command[-1].startswith('rm ') for command in calls)
