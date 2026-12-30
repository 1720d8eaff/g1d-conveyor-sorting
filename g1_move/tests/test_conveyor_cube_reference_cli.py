"""Run the preparation CLI against temporary synthetic evidence only."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


CLI = Path(__file__).resolve().parents[1]/'tools/review_conveyor_cube_reference.py'
IDENTITY = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]


def run_cli(*args):
    return subprocess.run([sys.executable, str(CLI), *map(str, args)],
                          capture_output=True, text=True, timeout=10.)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def evidence():
    context = dict(frame_id='AGV_link', tcp_link='left_grasp_tcp',
        center_definition='cube_geometric_center', camera_serial='camera',
        source_session='session', board_clock_id='boot', recognition_roi={'roi': None},
        object_width_m=.05, recorded_bias_agv_xy_m=[-.0155, .04],
        camera_mount_reference='synthetic/mount.json', urdf_reference='synthetic/robot.urdf',
        taught_profile_reference='synthetic/taught.json',
        taught_profile={'height_m': .815, 'rotation': IDENTITY})
    sample = {key: context[key] for key in ('frame_id', 'tcp_link', 'center_definition',
        'camera_serial', 'source_session', 'board_clock_id', 'recognition_roi', 'object_width_m')}
    sample.update(placement_id='p1', workspace_zone='near', seq=1, sample_id='session:1',
        source_frame_age_s=.1, board_received_monotonic_s=100., tcp_feedback_monotonic_s=100.1,
        operator_static_confirmed=True, operator_enclosure_center_confirmed=True,
        object_center_agv_m=[.4, .2, .8], tcp_position_agv_m=[.42, .21, .815],
        tcp_rotation_agv=IDENTITY, evidence_paths=['synthetic/frame.png'])
    return {'context': context, 'samples': [sample]}


def test_blank_template_contains_no_observations_or_operator_confirmations(tmp_path):
    path = tmp_path/'template.json'
    result = run_cli('--template', path)
    assert result.returncode == 0, result.stderr
    value = json.loads(path.read_text())
    assert value['samples'] == []
    assert value['sample_template']['operator_static_confirmed'] is False
    assert value['sample_template']['operator_enclosure_center_confirmed'] is False
    for key in ('seq', 'sample_id', 'object_center_agv_m', 'tcp_position_agv_m',
                'source_frame_age_s', 'board_clock_id', 'source_session', 'object_width_m'):
        assert value['sample_template'][key] is None
    assert '手动暂停' in result.stdout and '未完成标定' in result.stdout
    assert value['execution_allowed'] is False


def test_project_template_copies_only_configuration_not_fake_live_identity(tmp_path):
    project = tmp_path/'project'
    write(project/'config/hardware.json', dict(conveyor_grasp_bias_frame='AGV_link',
        conveyor_grasp_base_forward_offset_m=-.0155, conveyor_grasp_base_left_offset_m=.04,
        private_token='must-not-copy', lift_reference_source={'boot_id': 'old-boot'}))
    taught = {'height_m': .815, 'rotation': IDENTITY, 'provenance': {'source': 'fixture'}}
    write(project/'config/conveyor_taught_height.json', taught)
    write(project/'config/grasp_calibration.json', {'camera_serial': 'configured-camera',
        'camera_status': 'inherited_unverified', 'T_torso_camera': None})
    path = tmp_path/'template.json'
    result = run_cli('--template', path, '--project', project)
    assert result.returncode == 0, result.stderr
    value = json.loads(path.read_text())
    assert value['context']['taught_profile'] == taught
    assert value['context']['recorded_bias_agv_xy_m'] == [-.0155, .04]
    assert value['configuration_hints']['camera_serial'] == 'configured-camera'
    assert value['context']['camera_serial'] is None
    assert value['context']['board_clock_id'] is None
    assert value['context']['recognition_roi'] is None
    assert value['samples'] == []
    assert 'must-not-copy' not in path.read_text()


def test_real_evidence_creates_disabled_draft_without_changing_input(tmp_path):
    source, target = tmp_path/'evidence.json', tmp_path/'draft.json'
    write(source, evidence())
    before = source.read_bytes()
    result = run_cli('--input', source, '--output', target)
    assert result.returncode == 0, result.stderr
    draft = json.loads(target.read_text())
    assert draft['status'] == 'draft' and draft['enabled'] is False
    assert draft['execution_allowed'] is False and draft['hardware_commands_sent'] == 0
    assert draft['estimate_tcp_minus_object_xy_m'] == pytest.approx([.02, .01])
    assert source.read_bytes() == before
    assert '独立摆放 1 次' in result.stdout and '未启用或修改抓取偏移' in result.stdout


@pytest.mark.parametrize('template_mode', [True, False])
def test_existing_output_is_never_overwritten(tmp_path, template_mode):
    source, target = tmp_path/'evidence.json', tmp_path/'existing.json'
    write(source, evidence())
    target.write_text('preserve this evidence')
    args = ('--template', target) if template_mode else ('--input', source, '--output', target)
    result = run_cli(*args)
    assert result.returncode == 2
    assert target.read_text() == 'preserve this evidence'


def test_input_cannot_be_overwritten_in_place(tmp_path):
    source = tmp_path/'evidence.json'
    write(source, evidence())
    before = source.read_bytes()
    assert run_cli('--input', source, '--output', source).returncode == 2
    assert source.read_bytes() == before


def test_unfilled_template_fails_before_creating_a_draft(tmp_path):
    source, target = tmp_path/'template.json', tmp_path/'draft.json'
    assert run_cli('--template', source).returncode == 0
    result = run_cli('--input', source, '--output', target)
    assert result.returncode == 2
    assert not target.exists()


def test_zero_speed_with_no_physical_stop_confirmation_has_no_estimate(tmp_path):
    value = evidence()
    value['context']['target_motion'] = {'mode': 'manual', 'manual_speed_cm_s': 0.}
    value['samples'][0]['operator_static_confirmed'] = False
    source, target = tmp_path/'evidence.json', tmp_path/'draft.json'
    write(source, value)
    result = run_cli('--input', source, '--output', target)
    assert result.returncode == 0, result.stderr
    draft = json.loads(target.read_text())
    assert draft['estimate_tcp_minus_object_xy_m'] is None
    assert '没有可用于估计' in result.stdout


@pytest.mark.parametrize('args', [('--input', 'unused.json'),
    ('--template', 'unused.json', '--output', 'unexpected.json'),
    ('--input', 'unused.json', '--output', 'unexpected.json', '--project', 'unused')])
def test_conflicting_or_missing_modes_fail_argument_validation(args):
    result = run_cli(*args)
    assert result.returncode == 2


def test_nonfinite_evidence_does_not_write_report(tmp_path):
    value = evidence()
    value['samples'][0]['object_center_agv_m'][0] = float('nan')
    source, target = tmp_path/'evidence.json', tmp_path/'draft.json'
    write(source, value)
    result = run_cli('--input', source, '--output', target)
    assert result.returncode == 2 and not target.exists()
