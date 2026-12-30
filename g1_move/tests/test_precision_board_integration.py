"""Actual board adapter + candidate owner/cache/CAS; no publisher is started."""
import copy
import json
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.partial_precision import PartialPrecision
from g1_move.precision_experiment import ExperimentPolicy, FrozenTestPolicy, PrecisionExperimentOwner
from g1_move.precision_feedback import make_precision_cache_class
from g1_move.precision_strategy import UpperPrecisionStrategy
from g1_move.teleop_board import create_backend_class, make_server
from test_command_writer import make_writer
from test_precision_feedback import OriginalCacheFacade, message
from test_teleop_board import board


LEFT = 'left_shoulder_roll_joint'


def setup_experiment(b, clock):
    b.arm({'epoch': b._control.epoch, 'physical_ready': True})
    b._mode_thread.join(1)
    assert b._state == 'ARMED'
    writer, publisher, _ = make_writer()
    writer.update_targets(b._writer.get_targets())
    # The genuine atomic writer implementation is exercised without starting its
    # publisher. Only its hardware/thread health is substituted in this fixture.
    writer.is_running = lambda: True
    writer.raise_if_failed = lambda: None
    b._writer = writer
    b._high_level_released = True
    b._cache = make_precision_cache_class(OriginalCacheFacade, clock=clock)()
    b.q[16] -= .05
    spec = dict(experiment_id='isolated-board-test',
        context=dict(epoch=b._control.epoch, model_revision='synthetic', payload_revision='synthetic'),
        selected_joints=[LEFT], partial_delta_nm={LEFT: .5}, max_age_s=.1, max_dt_s=.1,
        phase_timeouts_s=dict(partial_transfer=6., ready_to_restore=6., restoring=6., restored=6.),
        max_total_duration_s=20.,
        limits={n: dict(q_lower=b._control.axes[n]['min'], q_upper=b._control.axes[n]['max'],
            ff_cap_nm=3., ff_rate_nm_s=.2, q_rate_rad_s=.01, ideal_torque_cap_nm=8.,
            hard_speed_rad_s=.2, max_tracking_error_rad=.15, command_torque_rate_nm_s=.2,
            max_actual_excursion_rad=.05) for n in UPPER_JOINTS})
    policy = FrozenTestPolicy(spec, writer_instance=writer.get_joint_command_snapshot()['writer_instance'],
                              label='in-process fake board, publisher never started')
    b._precision = PrecisionExperimentOwner(b, clock=clock, feedback=b.precision_feedback, policy=policy)
    for _ in range(165):
        push(b, clock)
        b.monitor_once()
    assert b.precision_status()['entry']['qualified']
    assert not publisher.frames
    return spec, writer, publisher


def push(b, clock, dt=.02, **changes):
    clock.advance(dt)
    raw = message(tick=round(clock()*1000))
    for i, motor in enumerate(raw.motor_state):
        motor.q, motor.dq = b.q[i], b.dq[i]
    for key, value in changes.items(): setattr(raw.motor_state[16], key, value)
    b._cache.callback(raw)


def begin(b, spec):
    return b._precision.begin(spec, {'epoch': b._control.epoch, 'board_generation': b._generation})


def test_default_cache_and_owner_cannot_enable_compensation(board):
    b, _ = board
    assert b.precision_status()['policy_kind'] == 'disabled'
    assert b.precision_feedback()['valid'] is False
    with pytest.raises(ValueError, match='disabled'):
        begin(b, {})
    assert b.calls == [] and b._writer is None


def test_live_upper_strategy_rejected_before_base_acquires_resources():
    initialized = []

    class RecordingBase:
        def __init__(self, **kwargs):
            initialized.append(True)

    class LivePolicy(ExperimentPolicy):
        execution_allowed = True

    cls = create_backend_class(SimpleNamespace(UnitreeTrajectoryBackend=RecordingBase))
    strategy = UpperPrecisionStrategy(lambda **kwargs: None)
    with pytest.raises(ValueError, match='isolated-test only'):
        cls(start_monitor=False, precision_policy=LivePolicy(), precision_strategy=strategy)
    assert initialized == []


def test_feedback_timestamp_is_read_inside_cache_lock(board):
    b, clock = board
    b._cache = make_precision_cache_class(OriginalCacheFacade, clock=clock)()
    original = b._cache.precision_snapshot
    def arriving_sample(**kwargs):
        push(b, clock, dt=.001)
        return original(**kwargs)
    b._cache.precision_snapshot = arriving_sample
    assert b.precision_feedback()['valid']


@pytest.mark.parametrize('action', ['enable', 'heartbeat', 'halt', 'jog', 'home', 'unknown'])
def test_experiment_excludes_every_nonstop_command_before_control_mutates(board, action):
    b, clock = board
    spec, writer, pub = setup_experiment(b, clock)
    begin(b, spec)
    before = writer.get_joint_command_snapshot()
    control = copy.deepcopy({k: v for k, v in b._control.__dict__.items() if k not in ('lock', 'clock')})
    with pytest.raises(ValueError, match='precision experiment'):
        b.command({'action': action})
    assert writer.get_joint_command_snapshot() == before
    assert {k: v for k, v in b._control.__dict__.items() if k not in ('lock', 'clock')} == control
    assert not pub.frames


def test_trajectory_submit_and_tick_cannot_override_experiment(board):
    b, clock = board
    spec, writer, _ = setup_experiment(b, clock)
    begin(b, spec)
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError, match='precision experiment'):
        b.trajectory_submit({'epoch': b._control.epoch})
    b._trajectory.active = {'goal_id': 'fake-overlapping-owner'}
    with pytest.raises(ValueError, match='cannot share'):
        b._trajectory.tick()
    b._trajectory.active = None
    assert writer.get_joint_command_snapshot() == before


def test_stop_returns_during_blocked_calculation_and_late_result_is_inert(board, monkeypatch):
    b, clock = board
    spec, writer, _ = setup_experiment(b, clock)
    begin(b, spec)
    push(b, clock, dt=.001)
    b.monitor_once()  # The first cycle synchronizes the unchanged hold command.
    before = writer.get_joint_command_snapshot()
    entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
    original = PartialPrecision.step
    def delayed(self, **kwargs):
        entered.set()
        assert release.wait(2)
        return original(self, **kwargs)
    monkeypatch.setattr(PartialPrecision, 'step', delayed)
    push(b, clock)
    worker = threading.Thread(target=b.monitor_once)
    stop = threading.Thread(target=lambda: (b.command({'action': 'stop'}), stopped.set()))
    try:
        worker.start()
        assert entered.wait(1)
        stop.start()
        assert stopped.wait(.5), 'stop waited for the candidate computation lock'
        assert b._state == 'RECOVERY_REQUIRED'
        assert writer.get_joint_command_snapshot() == before  # No writer-generation change.
    finally:
        release.set()
        worker.join(2)
        if stop.ident is not None: stop.join(2)
    assert not worker.is_alive() and not stop.is_alive()
    assert not b._precision.active
    assert writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize('pause_at', ['model_preparation', 'before_acceptance'])
def test_begin_handler_keeps_stop_responsive_and_never_accepts_a_canceled_run(
        board, monkeypatch, pause_at):
    b, clock = board
    spec, writer, publisher = setup_experiment(b, clock)
    owner = b._precision
    # Exact synthetic spec only. This facade exercises the real service method
    # without registering a hardware profile or starting a publisher.
    monkeypatch.setattr(owner.policy, 'execution_allowed', True)
    monkeypatch.setattr(owner.policy, 'describe',
                        lambda: {'profile_id': 'isolated-http-entry'}, raising=False)
    monkeypatch.setattr(owner.policy, 'prepare_spec',
                        lambda backend: copy.deepcopy(spec), raising=False)
    entered, release = threading.Event(), threading.Event()
    read_done, stopped = threading.Event(), threading.Event()
    responses, errors, states = [], [], []

    if pause_at == 'model_preparation':
        original = owner._strategy.create

        def delayed_create(**kwargs):
            entered.set()
            assert release.wait(2)
            return original(**kwargs)

        monkeypatch.setattr(owner._strategy, 'create', delayed_create)
    else:
        original = owner.begin

        def delayed_return(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            assert release.wait(2)
            return result

        monkeypatch.setattr(owner, 'begin', delayed_return)

    payload = dict(epoch=b._control.epoch, reviewed_profile_id='isolated-http-entry',
                   physical_ready=True)
    before = writer.get_joint_command_snapshot()

    def request_begin():
        try:
            responses.append(b.precision_begin(payload))
        except Exception as exc:
            errors.append(exc)

    def read_state():
        states.append(b.snapshot())
        read_done.set()

    worker = threading.Thread(target=request_begin)
    reader = threading.Thread(target=read_state)
    stop = threading.Thread(target=lambda: (b.command({'action': 'stop'}), stopped.set()))
    try:
        worker.start()
        assert entered.wait(1)
        reader.start()
        assert read_done.wait(.5), 'state read waited for begin model calculation'
        stop.start()
        assert stopped.wait(.5), 'stop waited for begin model calculation'
        assert b._state == 'RECOVERY_REQUIRED'
    finally:
        release.set()
        worker.join(2)
        for thread in (reader, stop):
            if thread.ident is not None:
                thread.join(2)
    assert not any(thread.is_alive() for thread in (worker, reader, stop))
    assert states and not responses and len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert not owner.active
    assert writer.get_joint_command_snapshot() == before
    assert not publisher.frames


def test_monitor_commits_partial_pair_without_old_jog_target_overwrite(board):
    b, clock = board
    spec, writer, pub = setup_experiment(b, clock)
    begin(b, spec)
    initial = writer.get_joint_command_snapshot()['commands']
    for _ in range(130):
        push(b, clock)
        b.monitor_once()
    status = b.precision_status()
    assert status['active'] and status['phase'] == 'ready_to_restore'
    commands = writer.get_joint_command_snapshot()['commands']
    assert commands[LEFT]['tau'] == .5
    assert commands[LEFT]['q'] == pytest.approx(initial[LEFT]['q'] - .5/40.)
    assert b._control.positions[LEFT] == initial[LEFT]['q']  # Never replayed.
    for n in UPPER_JOINTS:
        if n != LEFT: assert commands[n] == initial[n]
    b._precision.cancel('operator terminates this isolated run')
    push(b, clock)
    b.monitor_once()
    assert b._state == 'RECOVERY_REQUIRED'
    with pytest.raises(ValueError): b.command({'action': 'enable'})
    assert writer.get_joint_command_snapshot()['commands'] == commands
    assert not pub.frames
    b.disarm({'epoch': b._control.epoch})
    b._mode_thread.join(1)
    assert b.snapshot()['control_released']
    assert not b.precision_status()['requires_recovery']


@pytest.mark.parametrize('fault', ['motorstate', 'dq'])
def test_raw_violation_between_monitor_ticks_cannot_disappear(board, fault):
    b, clock = board
    spec, writer, _ = setup_experiment(b, clock)
    begin(b, spec)
    before = writer.get_joint_command_snapshot()
    push(b, clock, dt=.005, **{fault: 1 if fault == 'motorstate' else .031})
    push(b, clock, dt=.005)  # Latest feedback looks healthy again.
    b.monitor_once()
    assert b._state == 'RECOVERY_REQUIRED'
    assert not b._precision.active
    assert writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize('motor,field,value', [(16, 'dq', .201), (28, 'dq', -.201),
                                               (16, 'q', .20), (28, 'q', .06)])
def test_restoration_checks_every_raw_frame_even_if_latest_recovers(board, motor, field, value):
    b, clock = board
    spec, writer, pub = setup_experiment(b, clock)
    run = begin(b, spec)
    for _ in range(130):
        push(b, clock)
        b.monitor_once()
    assert b.precision_status()['phase'] == 'ready_to_restore'
    b._precision.request_restore({'run_id': run['run_id'], 'epoch': b._control.epoch,
                                  'board_generation': b._generation})
    before = writer.get_joint_command_snapshot()
    clock.advance(.002)
    raw = message(tick=round(clock()*1000))
    for i, item in enumerate(raw.motor_state): item.q, item.dq = b.q[i], b.dq[i]
    setattr(raw.motor_state[motor], field, value)
    b._cache.callback(raw)
    push(b, clock, dt=.002)
    b.monitor_once()
    assert b._state == 'RECOVERY_REQUIRED'
    assert writer.get_joint_command_snapshot() == before
    assert not pub.frames


def test_repeated_same_reason_recovery_revokes_pending_without_lease(board):
    b, clock = board
    spec, writer, _ = setup_experiment(b, clock)
    begin(b, spec)
    push(b, clock)
    ticket = b._precision.prepare_step()
    before = writer.get_joint_command_snapshot()
    b._reason = 'identical previous recovery reason'
    b._recover(b._reason)
    b._precision.commit_step(ticket)
    assert not b._precision.active
    assert writer.get_joint_command_snapshot() == before


def test_precision_http_default_rejects_begin_and_restore_without_starting_control(board):
    b, _ = board
    server = make_server(b, 'isolated-token', port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = 'http://127.0.0.1:%d' % server.server_port
    headers = {'Authorization': 'Bearer isolated-token', 'Content-Type': 'application/json'}
    try:
        for route in ('/precision/state', '/precision/feedback'):
            result = json.load(urlopen(Request(base+route, headers=headers), timeout=1))
            assert result['execution_allowed'] is False
        # Restore is a registered, guarded route; malformed requests are 400.
        # Unknown routes still return 404 and none may acquire robot control.
        for route, status in (('/precision/begin', 400), ('/precision/restore', 400),
                              ('/precision/unknown', 404)):
            with pytest.raises(HTTPError) as err:
                urlopen(Request(base+route, data=b'{}', headers=headers), timeout=1)
            assert err.value.code == status
        assert not b.calls and b._writer is None
    finally:
        server.shutdown(); server.server_close(); thread.join(1)
