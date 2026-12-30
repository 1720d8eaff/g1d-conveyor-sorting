import json
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_predictive_grasp import apply_configured_grasp_bias
from g1_move.conveyor_display_parameters import normalize_grasp_bias_settings, read_grasp_bias_display
from g1_move.conveyor_hardware_context import HardwareContext


def config():
    return dict(conveyor_grasp_camera_right_offset_m=.02, conveyor_grasp_robot_left_offset_m=.068,
        conveyor_grasp_robot_forward_offset_m=-.01, conveyor_grasp_upward_offset_m=.02)


def pose(angle):
    c, s = np.cos(angle), np.sin(angle)
    result = np.eye(4)
    result[:2, :2] = [[c, -s], [s, c]]
    return result


def test_migration_preserves_exact_total_xy_and_future_waist_cannot_rotate_it():
    candidates = [dict(position_m=np.array([.4, .1, .8]))]
    mount = pose(-np.pi/2)
    old, evidence = apply_configured_grasp_bias(candidates, pose(.972), mount, config())
    x, y, _ = evidence['total_offset_agv_m']
    migrated = {**config(), 'conveyor_grasp_bias_frame':'AGV_link',
        'conveyor_grasp_base_left_offset_m':y, 'conveyor_grasp_base_forward_offset_m':x}
    for yaw in (-1., 0., .972, 1.4):
        fixed, e = apply_configured_grasp_bias(candidates, pose(yaw), mount, migrated)
        np.testing.assert_allclose(fixed[0]['position_m'], old[0]['position_m'], atol=1e-14)
        assert e['frame_id'] == 'AGV_link'
        assert e['camera_offset_agv_m'][:2] == [0., 0.]
    for key, index in [('conveyor_grasp_base_left_offset_m', 1), ('conveyor_grasp_base_forward_offset_m', 0)]:
        changed, _ = apply_configured_grasp_bias(candidates, pose(-1.), mount,
            {**migrated, key:migrated[key]+.01})
        delta = np.zeros(3); delta[index] = .01
        np.testing.assert_allclose(changed[0]['position_m']-old[0]['position_m'], delta, atol=1e-14)


@pytest.mark.parametrize('bad', [True, None, '0.1', float('nan'), float('inf'), .201, -.201])
def test_reject_invalid_bias_inputs(bad):
    with pytest.raises(ValueError):
        normalize_grasp_bias_settings(dict(frame_id='AGV_link', base_left_m=bad, base_forward_m=0.))


def test_update_persists_only_bias_no_motion_and_refuses_during_action(tmp_path):
    path = tmp_path/'hardware.json'; original = {**config(), 'untouched':{'speed':3}}
    path.write_text(json.dumps(original))
    class Board:
        def request(self, *args): raise AssertionError('No robot IO for bias editing')
    workflow = SimpleNamespace(snapshot=lambda:dict(busy=False))
    context = HardwareContext(Board(), lambda:{}, lambda _:b'', workflow=workflow, hardware_config_path=path)
    setting = dict(frame_id='AGV_link', base_left_m=.018508936054766653, base_forward_m=-.04548715328069976)
    reply = context.set_grasp_bias_settings(setting)
    assert reply['accepted'] and reply['hardware_commands_sent'] == 0
    saved = json.loads(path.read_text())
    assert all(saved[k] == v for k, v in original.items())
    display = read_grasp_bias_display(path)
    assert display['frame_id'] == 'AGV_link' and display['base_left_m'] == setting['base_left_m']
    assert display['legacy_xy_offsets_applied'] is False
    before = path.read_bytes(); workflow.snapshot = lambda:dict(busy=True)
    assert context.set_grasp_bias_settings({**setting, 'base_left_m':.1})['accepted'] is False
    assert path.read_bytes() == before


def test_explicit_unknown_bias_frame_is_rejected():
    with pytest.raises(ValueError):
        apply_configured_grasp_bias([], np.eye(4), np.eye(4), {'conveyor_grasp_bias_frame':'bad'})
