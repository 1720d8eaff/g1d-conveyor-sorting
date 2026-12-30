"""Check G1-D's physical motor slots without importing DDS or moving hardware.

The G1-D SDK example and this robot's handoff identify 12 as waist yaw,
14 as waist pitch, and 13 as unused.  Expectations deliberately do not
come from the backend's CONTROL_INDICES, which previously hid this mismatch.
"""
from types import SimpleNamespace

import pytest

from test_backend_start_transition import load_backend


@pytest.fixture
def backend():
    return load_backend()


def stationary_state():
    return ([0.0] * 35, [0.0] * 35, 5, 0, 0.001)


def test_hold_command_addresses_real_g1d_joints(backend, monkeypatch):
    # Only replace the SDK message allocation; build_hold_command is real.
    monkeypatch.setitem(
        backend.build_hold_command.__globals__,
        'unitree_hg_msg_dds__LowCmd_',
        lambda: SimpleNamespace(motor_cmd=[SimpleNamespace() for _ in range(35)]),
    )
    targets = [0.01 * (index + 1) for index in range(35)]
    command = backend.build_hold_command(targets, 5)

    expected_slots = {12, 14, *range(15, 29)}
    assert {index for index, motor in enumerate(command.motor_cmd) if motor.mode} == expected_slots
    assert command.mode_machine == 5
    assert command.mode_pr == 0
    for index in expected_slots:
        motor = command.motor_cmd[index]
        assert motor.mode == 1
        assert motor.q == pytest.approx(targets[index])
        assert motor.kp > 0
        assert motor.kd > 0
        assert motor.dq == 0
        assert motor.tau == 0
    for index in set(range(35)) - expected_slots:
        motor = command.motor_cmd[index]
        assert (motor.mode, motor.q, motor.dq, motor.tau, motor.kp, motor.kd) == (0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize('pitch_speed', [-0.21, 0.21])
def test_arm_preflight_rejects_moving_waist_pitch(backend, pitch_speed):
    state = stationary_state()
    state[1][14] = pitch_speed
    with pytest.raises(RuntimeError, match=r'14:'):
        backend.validate_state(state, require_stationary=True)


def test_arm_preflight_does_not_treat_unused_slot_as_waist_pitch(backend):
    state = stationary_state()
    state[1][13] = 0.25
    backend.validate_state(state, require_stationary=True)


@pytest.mark.parametrize('field', [0, 1], ids=['q', 'dq'])
@pytest.mark.parametrize('value', [float('nan'), float('inf')])
def test_arm_preflight_rejects_invalid_waist_pitch_state(backend, field, value):
    state = stationary_state()
    state[field][14] = value
    with pytest.raises(RuntimeError, match=r'\[14\]'):
        backend.validate_state(state, require_stationary=True)


@pytest.mark.parametrize('field', [0, 1], ids=['q', 'dq'])
def test_arm_preflight_rejects_missing_waist_pitch_state(backend, field):
    state = list(stationary_state())
    state[field] = state[field][:14]
    with pytest.raises(RuntimeError, match='槽位数量异常'):
        backend.validate_state(tuple(state), require_stationary=True)
