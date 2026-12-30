"""Actual writer, synthetic messages and local threads; no SDK, ROS or DDS."""

import copy
import threading
from types import SimpleNamespace

import pytest

from test_backend_start_transition import load_backend


@pytest.fixture
def setup():
    mod = load_backend()
    motors = [SimpleNamespace(mode=1, q=index / 100., dq=.03, kp=40., kd=1.,
                              tau=.5, reserve=[index, 0])
              for index in range(mod.EXPECTED_MOTOR_SLOTS)]
    cmd = SimpleNamespace(motor_cmd=motors, mode_machine=5, mode_pr=0,
                          crc=123, reserve=[9, 8])
    writer = mod.ContinuousCommandWriter(
        SimpleNamespace(Write=lambda command: None),
        SimpleNamespace(Crc=lambda command: 321), cmd)
    return writer, cmd


def message_snapshot(cmd):
    return copy.deepcopy({**vars(cmd), 'motor_cmd': [vars(m) for m in cmd.motor_cmd]})


def test_updates_only_shoulder_position_and_feedforward(setup):
    writer, cmd = setup
    expected = message_snapshot(cmd)
    expected['motor_cmd'][16].update(q=.9, tau=7.2)
    writer.update_shoulder_command(.9, 7.2, expected_kp=40., expected_kd=1.)
    assert message_snapshot(cmd) == expected
    assert writer.get_shoulder_command() == {
        'q': .9, 'dq': .03, 'kp': 40., 'kd': 1., 'tau': 7.2, 'mode': 1}
    snapshot = writer.get_shoulder_command()
    snapshot['q'] = 100.
    assert writer.get_shoulder_command()['q'] == .9


@pytest.mark.parametrize('name', ['q', 'tau', 'expected_kp', 'expected_kd'])
@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -float('inf'),
                                     True, False, None, '40'])
def test_invalid_input_does_not_partially_mutate_message(setup, name, invalid):
    writer, cmd = setup
    before = message_snapshot(cmd)
    arguments = dict(q=.9, tau=7.2, expected_kp=40., expected_kd=1.)
    arguments[name] = invalid
    with pytest.raises(ValueError):
        writer.update_shoulder_command(**arguments)
    assert message_snapshot(cmd) == before


@pytest.mark.parametrize('field,value', [('mode', 0), ('mode', 2), ('mode', True),
                                        ('kp', 80.), ('kd', 3.),
                                        ('kp', float('inf')), ('kd', False)])
def test_changed_motor_mode_or_gains_rejects_whole_update(setup, field, value):
    writer, cmd = setup
    setattr(cmd.motor_cmd[16], field, value)
    before = message_snapshot(cmd)
    with pytest.raises(ValueError):
        writer.update_shoulder_command(.9, 7.2, expected_kp=40., expected_kd=1.)
    assert message_snapshot(cmd) == before


def test_support_transfer_preserves_total_for_same_measured_state(setup):
    writer, cmd = setup
    cmd.motor_cmd[16].q, cmd.motor_cmd[16].tau = 1.08, 0.
    before = writer.get_shoulder_command()
    writer.update_shoulder_command(.88, 8., expected_kp=40., expected_kd=1.)
    after = writer.get_shoulder_command()
    assert after['kp'] * after['q'] + after['tau'] == pytest.approx(
        before['kp'] * before['q'] + before['tau'])
    assert after['dq'] == before['dq'] and after['kd'] == before['kd']


def test_existing_target_methods_remain_available(setup):
    writer, cmd = setup
    writer.update_targets({16: .6, 22: -.2})
    assert writer.get_targets()[16] == .6
    assert writer.get_targets()[22] == -.2
    assert cmd.motor_cmd[16].tau == .5


def test_publisher_and_snapshot_cannot_observe_half_updated_command(setup):
    writer, cmd = setup
    assert callable(getattr(writer, 'update_shoulder_command', None))
    assert callable(getattr(writer, 'get_shoulder_command', None))
    q_assigned, release_q = threading.Event(), threading.Event()
    publish_attempt, snapshot_attempt = threading.Event(), threading.Event()
    published, snapshotted = threading.Event(), threading.Event()
    publications, snapshots, errors = [], [], []

    class PausingMotor(SimpleNamespace):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == 'q':
                q_assigned.set()
                if not release_q.wait(2.):
                    raise RuntimeError('test did not release q setter')

    class ObservedLock:
        def __init__(self):
            self.lock = threading.Lock()

        def __enter__(self):
            name = threading.current_thread().name
            if name == 'lowcmd_continuous_writer':
                publish_attempt.set()
            elif name == 'snapshot_reader':
                snapshot_attempt.set()
            self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    def capture(command):
        publications.append((command.motor_cmd[16].q, command.motor_cmd[16].tau))
        published.set()

    def update():
        try:
            writer.update_shoulder_command(.9, 7.2, expected_kp=40., expected_kd=1.)
        except BaseException as exc:
            errors.append(exc)

    def read():
        try:
            snapshots.append(writer.get_shoulder_command())
            snapshotted.set()
        except BaseException as exc:
            errors.append(exc)

    cmd.motor_cmd[16] = PausingMotor(**vars(cmd.motor_cmd[16]))
    writer._cmd_lock = ObservedLock()
    writer._publisher = SimpleNamespace(Write=capture)
    updater = threading.Thread(target=update, daemon=True)
    reader = threading.Thread(target=read, name='snapshot_reader', daemon=True)
    updater.start()
    try:
        assert q_assigned.wait(1.)
        writer.start()
        reader.start()
        assert publish_attempt.wait(1.) and snapshot_attempt.wait(1.)
        # Both consumers reached the lock while the q/tau assignment is paused.
        assert not publications and not snapshots
        release_q.set()
        assert published.wait(1.) and snapshotted.wait(1.)
    finally:
        release_q.set()
        updater.join(2.)
        if reader.ident is not None:
            reader.join(2.)
        writer.stop()
    assert not errors
    writer.raise_if_failed()
    assert publications and all(pair == (.9, 7.2) for pair in publications)
    assert (snapshots[0]['q'], snapshots[0]['tau']) == (.9, 7.2)
