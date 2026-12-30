"""Offline controller/writer contract, synthetic limits and messages only.

This test harness is not a live adapter: command_update_allowed denotes valid
math output, while live_execution_allowed must always remain false.
"""

import copy
from types import SimpleNamespace

import pytest

from test_backend_start_transition import load_backend
from test_shoulder_precision import make_controller, tick
from tools.fit_shoulder_support import evaluate, fit_holds


@pytest.fixture
def controller_writer():
    mod = load_backend()
    motors = [SimpleNamespace(mode=1, q=.01 * i, dq=0., kp=40., kd=1.,
                              tau=0., reserve=[i, 9])
              for i in range(mod.EXPECTED_MOTOR_SLOTS)]
    motors[16].q = .9
    command = SimpleNamespace(motor_cmd=motors, mode_machine=5, mode_pr=0,
                              crc=123, reserve=[2, 3])
    writer = mod.ContinuousCommandWriter(
        SimpleNamespace(Write=lambda cmd: None),
        SimpleNamespace(Crc=lambda cmd: 456), command)
    return make_controller(), writer, command


def apply_offline_snapshot(writer, snapshot):
    """Exercise the primitive on a synthetic LowCmd; never start publishing."""
    assert snapshot['live_execution_allowed'] is False
    if not snapshot['command_update_allowed']:
        return False
    writer.update_shoulder_command(snapshot['q_cmd'], snapshot['tau_nm'],
                                   expected_kp=40., expected_kd=1.)
    actual = writer.get_shoulder_command()
    assert (actual['q'], actual['tau']) == (snapshot['q_cmd'], snapshot['tau_nm'])
    return True


def prepare_writer(controller, writer):
    first = controller.prepare(q=.7, dq=0., age=0., posture_id='synthetic-fixed')
    assert apply_offline_snapshot(writer, first)
    for _ in range(400):
        snapshot = tick(controller)
        assert apply_offline_snapshot(writer, snapshot)
        actual = writer.get_shoulder_command()
        assert actual['kp'] * actual['q'] + actual['tau'] == pytest.approx(36.)
        if snapshot['phase'] == 'ready':
            return snapshot
    raise AssertionError('synthetic transfer did not become ready')


def test_transfer_and_tracking_emit_complete_pairs_without_touching_other_fields(
        controller_writer):
    controller, writer, command = controller_writer
    untouched_motors = copy.deepcopy([vars(m) for m in command.motor_cmd])
    ready_snapshot = prepare_writer(controller, writer)
    assert ready_snapshot['q_cmd'] == pytest.approx(.7)
    assert ready_snapshot['tau_nm'] == pytest.approx(8.)
    assert apply_offline_snapshot(writer, controller.set_target(.8))
    for _ in range(200):
        snapshot = tick(controller)
        assert apply_offline_snapshot(writer, snapshot)
    actual = writer.get_shoulder_command()
    assert actual['q'] == pytest.approx(.8)
    assert actual['tau'] > 8.
    for index, motor in enumerate(command.motor_cmd):
        if index != 16:
            assert vars(motor) == untouched_motors[index]
    for name in ('mode', 'dq', 'kp', 'kd', 'reserve'):
        assert getattr(command.motor_cmd[16], name) == untouched_motors[16][name]
    assert (command.mode_machine, command.mode_pr, command.crc, command.reserve) == (
        5, 0, 123, [2, 3])


@pytest.mark.parametrize('bad_state', [dict(age=.101), dict(dq=.31),
                                        dict(posture_id='changed'), dict(dt=0)])
def test_fault_snapshot_keeps_last_applied_pair_and_stays_latched(
        controller_writer, bad_state):
    controller, writer, command = controller_writer
    prepare_writer(controller, writer)
    apply_offline_snapshot(writer, controller.set_target(.8))
    for _ in range(20):
        apply_offline_snapshot(writer, tick(controller))
    last = writer.get_shoulder_command()
    fault = tick(controller, **bad_state)
    assert fault['phase'] == 'recovery_required' and fault['fault']
    assert not apply_offline_snapshot(writer, fault)
    assert writer.get_shoulder_command() == last
    assert not apply_offline_snapshot(writer, tick(controller))
    assert writer.get_shoulder_command() == last


def test_cancel_during_support_transfer_preserves_last_pair(controller_writer):
    controller, writer, command = controller_writer
    initial = controller.prepare(q=.7, dq=0., age=0., posture_id='synthetic-fixed')
    apply_offline_snapshot(writer, initial)
    for _ in range(5):
        apply_offline_snapshot(writer, tick(controller))
    last = writer.get_shoulder_command()
    assert 0. < last['tau'] < 8.
    stopped = controller.cancel('cancel synthetic transfer')
    assert stopped['phase'] == 'recovery_required'
    assert not apply_offline_snapshot(writer, stopped)
    assert writer.get_shoulder_command() == last


@pytest.mark.parametrize('gain,value', [('kp', 80.), ('kd', 3.)])
def test_writer_rejects_valid_controller_pair_if_actual_gains_changed(
        controller_writer, gain, value):
    controller, writer, command = controller_writer
    prepare_writer(controller, writer)
    apply_offline_snapshot(writer, controller.set_target(.8))
    setattr(command.motor_cmd[16], gain, value)
    before = writer.get_shoulder_command()
    candidate = tick(controller)
    assert candidate['command_update_allowed']
    with pytest.raises(ValueError, match='gains'):
        apply_offline_snapshot(writer, candidate)
    assert writer.get_shoulder_command() == before


def test_synthetic_fit_flows_through_controller_and_actual_writer(controller_writer):
    _, writer, _ = controller_writer
    posture = 'synthetic-fixed'
    holds = []
    for pose, q in enumerate((.1, .4, .7, 1., 1.3)):
        for direction, sign in (('up', 1.), ('down', -1.)):
            for repeat in ('repeat-1', 'repeat-2'):
                holds.append(dict(pose_id=f'pose-{pose}', repeat_id=repeat,
                                  direction=direction, q_rad=q,
                                  support_nm=8. + .2 * sign, duration_s=3.,
                                  command_span_rad=.0001,
                                  position_span_rad=.001, max_abs_dq=.001))
    model = fit_holds(dict(schema='shoulder_support_holds/v1',
                           posture_id=posture, holds=holds))
    assert model['status'] == 'candidate_only'
    assert model['live_execution_allowed'] is False
    assert model['cross_validation']['max_abs_error_nm'] < 1.e-10

    def mean_support(q):
        # Main feedforward uses the directional mean. Residual direction load
        # is left for bounded integral correction, not a discontinuous sign flip.
        return sum(evaluate(model, q, direction=direction, posture_id=posture)
                   for direction in ('up', 'down')) / 2.

    controller = make_controller(support_curve=mean_support, posture_id=posture)
    prepare_writer(controller, writer)
    apply_offline_snapshot(writer, controller.set_target(.8))
    # These injected states exercise contracts, not a plant or real calibration.
    for _ in range(105):
        apply_offline_snapshot(writer, tick(controller, q=.8))
    before = writer.get_shoulder_command()
    assert before['q'] == pytest.approx(.8)
    assert before['tau'] == pytest.approx(8.)
    # An imposed 0.01-rad residual for 10 s integrates 0.2 N*m at ki=2.
    for _ in range(1000):
        snapshot = tick(controller, q=.79)
        assert apply_offline_snapshot(writer, snapshot)
    after = writer.get_shoulder_command()
    assert after['q'] == pytest.approx(.8)
    assert snapshot['integral_nm'] == pytest.approx(.2)
    assert after['tau'] == pytest.approx(
        evaluate(model, .79, direction='up', posture_id=posture))
    assert snapshot['live_execution_allowed'] is False
