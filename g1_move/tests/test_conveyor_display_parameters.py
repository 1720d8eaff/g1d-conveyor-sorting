"""Display configured grasp corrections without writes or hardware commands."""
import json

import pytest

from g1_move.conveyor_display_parameters import read_grasp_bias_display
from g1_move.conveyor_hardware_context import HardwareContext


def _config(speed=1.4):
    return dict(conveyor_grasp_camera_right_offset_m=.02,
                conveyor_grasp_robot_left_offset_m=.048,
                conveyor_grasp_robot_forward_offset_m=-.02,
                conveyor_grasp_upward_offset_m=.02,
                conveyor_grasp_speed_scale=3.,
                conveyor_target_motion=dict(mode='manual', manual_speed_cm_s=speed,
                                             manual_direction='robot_right'))


def _profile(height=.815):
    return dict(schema_version=1, enabled=True, frame_id='AGV_link',
                tcp_link='left_grasp_tcp', height_m=height,
                rotation=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                provenance=dict(source='operator_requested_direct_terminal'))


def _files(tmp_path):
    path = tmp_path/'hardware.json'
    height = tmp_path/'conveyor_taught_height.json'
    path.write_text(json.dumps(_config()))
    height.write_text(json.dumps(_profile()))
    return path, height


def _assert_unknown(display):
    assert display['available'] is False
    assert display['reason']
    for field in ('camera_right_m', 'robot_left_m', 'robot_forward_m', 'upward_m',
                  'upward_superseded', 'fixed_tcp_z_m'):
        assert display[field] is None
    assert display['height_mode'] == 'unknown'


def test_bias_display_preserves_named_frames_and_fixed_z_override_without_writes(tmp_path):
    path, height = _files(tmp_path)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (path, height)}
    display = read_grasp_bias_display(path)
    assert display == dict(available=True, shared_across_belt_speeds=True,
        camera_right_m=.02, robot_left_m=.048, robot_forward_m=-.02, upward_m=.02,
        upward_superseded=True, fixed_tcp_z_m=.815, height_mode='fixed_tcp_z',
        source='config_not_calibration', scope='next_grasp_configuration', reason=None)
    assert not any(key in display for key in ('x_m', 'y_m', 'z_m', 'offset_agv_m'))
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before} == before
    assert set(tmp_path.iterdir()) == set(before)


def test_belt_speeds_and_arm_speed_scales_share_biases(tmp_path):
    path, _ = _files(tmp_path)
    original = read_grasp_bias_display(path)
    for belt_speed in (0., 1., 1.4, 2., 3., 4., 20.):
        for scale in (1., 2., 3., 4.):
            config = _config(belt_speed)
            config['conveyor_grasp_speed_scale'] = scale
            path.write_text(json.dumps(config))
            assert read_grasp_bias_display(path) == original


@pytest.mark.parametrize('path_kind', ['none', 'missing'])
def test_unavailable_path_never_invents_zero_biases(tmp_path, path_kind):
    _assert_unknown(read_grasp_bias_display(None if path_kind == 'none' else tmp_path/'absent.json'))


@pytest.mark.parametrize('config', ['{', '[]', '{}'])
def test_malformed_or_incomplete_hardware_configuration_is_unavailable(tmp_path, config):
    path, _ = _files(tmp_path)
    path.write_text(config)
    _assert_unknown(read_grasp_bias_display(path))


@pytest.mark.parametrize('value', [None, True, '0.01', float('nan'), float('inf'), -float('inf')])
def test_invalid_bias_does_not_become_zero_or_a_number(tmp_path, value):
    path, _ = _files(tmp_path)
    path.write_text(json.dumps({**_config(), 'conveyor_grasp_robot_left_offset_m': value}))
    _assert_unknown(read_grasp_bias_display(path))


@pytest.mark.parametrize('height_record', ['{', '[]', '{}',
    json.dumps({**_profile(), 'height_m': '0.815'}),
    json.dumps({**_profile(), 'height_m': float('nan')}),
    json.dumps({**_profile(), 'rotation': [[1., 0., 0.], [0., 2., 0.], [0., 0., 1.]]}),
    json.dumps({**_profile(), 'frame_id': 'torso_link'})])
def test_invalid_taught_height_uses_executor_validation_without_false_height(tmp_path, height_record):
    path, height = _files(tmp_path)
    height.write_text(height_record)
    _assert_unknown(read_grasp_bias_display(path))


@pytest.mark.parametrize('height_mode', ['missing', 'disabled'])
def test_optional_height_profile_matches_executor_semantics(tmp_path, height_mode):
    path, height = _files(tmp_path)
    if height_mode == 'missing':
        height.unlink()
    else:
        height.write_text(json.dumps(dict(enabled=False)))
    display = read_grasp_bias_display(path)
    assert display['available'] is True
    assert display['height_mode'] == 'network_candidate_z'
    assert display['fixed_tcp_z_m'] is None
    assert display['upward_superseded'] is False
    assert display['upward_m'] == .02


def test_context_rereads_next_configuration_and_bad_display_does_not_break_status(tmp_path):
    class Board:
        def __init__(self):
            self.calls = []

        def request(self, path, payload=None):
            self.calls.append((path, payload))
            assert path == '/state/live' and payload is None
            return dict(mode='hardware', hardware_enabled=True, feedback_fresh=True,
                        lowstate_age=.001, backend_state='DISARMED', control_released=True,
                        measured_stopped=True, positions={})

    path, height = _files(tmp_path)
    board = Board()
    context = HardwareContext(board, lambda: {}, lambda _: b'', hardware_config_path=path)
    before = context.snapshot()
    assert before['grasp_bias_display']['robot_left_m'] == .048
    path.write_text(json.dumps({**_config(), 'conveyor_grasp_robot_left_offset_m': .058}))
    height.write_text(json.dumps(_profile(.825)))
    after = context.snapshot()
    assert after['grasp_bias_display']['robot_left_m'] == .058
    assert after['grasp_bias_display']['fixed_tcp_z_m'] == .825
    assert before['grasp_bias_display']['robot_left_m'] == .048
    height.write_text('{')
    broken = context.snapshot()
    _assert_unknown(broken['grasp_bias_display'])
    assert broken['connected'] is True
    assert broken['feedback_fresh'] is True
    assert broken['backend_state'] == 'DISARMED'
    assert broken['hardware_commands_sent'] == 0
    assert board.calls == [('/state/live', None)]*3
