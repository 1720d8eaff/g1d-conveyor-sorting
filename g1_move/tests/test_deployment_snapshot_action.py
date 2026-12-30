"""Web directory checks must not broaden artifact access or open devices."""
from pathlib import Path
import json

import pytest
from PIL import Image

from g1_move.deployment_actions import _snapshot_directory, execute_action, stage_operations


def snapshot(root):
    path = root/'runs'/'snapshot with spaces'
    path.mkdir(parents=True)
    (path/'metadata.json').write_text('{}')
    Image.new('RGB', (4, 3)).save(path/'color.png')
    Image.new('I;16', (4, 3)).save(path/'depth_raw.png')
    return path


def test_web_snapshot_accepts_only_expected_regular_files(tmp_path):
    path = snapshot(tmp_path)
    assert _snapshot_directory(tmp_path, str(path.relative_to(tmp_path))) == path
    (path/'metadata.json').unlink()
    outside = tmp_path/'outside.json'
    outside.write_text('{}')
    (path/'metadata.json').symlink_to(outside)
    with pytest.raises(ValueError, match='普通文件'):
        _snapshot_directory(tmp_path, str(path))


@pytest.mark.parametrize('path', ['/etc', '../outside', 'runs/../config', ''])
def test_web_snapshot_rejects_outside_and_missing_input(tmp_path, path):
    with pytest.raises(ValueError): _snapshot_directory(tmp_path, path)


def test_web_snapshot_rejects_directory_symlink(tmp_path):
    path = snapshot(tmp_path)
    (tmp_path/'runs'/'alias').symlink_to(path, target_is_directory=True)
    with pytest.raises(ValueError, match='符号链接'):
        _snapshot_directory(tmp_path, 'runs/alias')


def test_web_snapshot_error_is_saved_without_hardware_or_config_writes(tmp_path):
    class NoArtifactRead:
        def read_artifact(self, path):
            raise AssertionError('snapshot directories are not JSON report inputs')
    result = execute_action(tmp_path, NoArtifactRead(), {
        'action_id': 'inspect_snapshot', 'stage_id': 'hand_camera_calibration',
        'input_path': 'runs/missing',
    })
    assert result['status'] == 'failed'
    assert result['execution_allowed'] is False
    assert result['hardware_commands_sent'] == 0
    assert '实拍目录不存在' in result['error']
    assert not (tmp_path/'config').exists()
    assert json.loads((tmp_path/result['artifact_path']).read_text())['error'] == result['error']


def test_snapshot_operation_has_directory_input_and_no_fake_sample():
    op = next(op for op in stage_operations('scene_payload_registration') if op['id']=='inspect_snapshot')
    assert op['accepts_input'] and op['input_required']
    assert op['input_kind'] == 'snapshot_directory'
    assert op['default_input'] == ''
