"""Reviewed one-shot A with genuine cache/writer/owner and no hardware sender."""
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from g1_move.precision_commissioning import ReviewedTransferPilot, load_transfer_pilot
from g1_move.precision_experiment import PrecisionExperimentOwner
from g1_move.teleop_board import make_server
from test_precision_board_integration import setup_experiment, push
from test_teleop_board import board


LEFT = 'left_shoulder_roll_joint'
TEMPLATE = Path(__file__).resolve().parents[1] / 'config/precision/left_roll_transfer_A.candidate.json'
NOW = datetime.now(timezone.utc)


def reviewed_config():
    cfg = json.loads(TEMPLATE.read_text())
    cfg.update(activation='reviewed_manual_single_run',
               review={'reference': 'isolated test approval; no hardware',
                       'reviewed_at': (NOW-timedelta(minutes=1)).isoformat()},
               expires_at=(NOW+timedelta(hours=1)).isoformat())
    return cfg


def policy_at(tmp_path, config=None, utcnow=None):
    return ReviewedTransferPilot(reviewed_config() if config is None else config,
        use_marker=tmp_path/'used.json', utcnow=utcnow or (lambda: NOW))


def pilot_setup(board, tmp_path, *, warm=True):
    b, clock = board
    _, writer, publisher = setup_experiment(b, clock)
    # Set the fake command before registering the owner. This changes neither
    # production gains nor a publisher: the actual publisher is never started.
    with writer._cmd_lock:
        for name in UPPER_JOINTS:
            kp, kd = ReviewedTransferPilot._gains(name)
            for command in (writer._cmd, writer._send_snapshot):
                motor = command.motor_cmd[MOTOR_INDICES[name]]
                motor.kp, motor.kd = kp, kd
    policy = policy_at(tmp_path)
    b._precision = PrecisionExperimentOwner(b, clock=clock, feedback=b.precision_feedback,
                                           policy=policy)
    b.dq[MOTOR_INDICES[LEFT]] = .05
    if warm:
        for _ in range(165):
            push(b, clock)
            b.monitor_once()
        assert b.precision_status()['entry']['qualified']
        assert not b.precision_feedback()['raw_static']['qualified']
    assert not publisher.frames
    return b, clock, writer, publisher, policy


def request(b, policy, **changes):
    value = dict(epoch=b._control.epoch, reviewed_profile_id=policy.describe()['profile_id'],
                 physical_ready=True)
    value.update(changes)
    return value


def torque(command, q, dq):
    return command['kp']*(command['q']-q)+command['kd']*(command['dq']-dq)+command['tau']


def test_shipped_candidate_is_disabled_and_loading_never_claims_run(tmp_path):
    with pytest.raises(ValueError, match='candidate profile is disabled'):
        load_transfer_pilot(TEMPLATE)
    path = tmp_path/'reviewed.json'
    path.write_text(json.dumps(reviewed_config()))
    policy = load_transfer_pilot(path)
    assert not policy.describe()['consumed']
    assert not Path(str(path)+'.used.json').exists()


@pytest.mark.parametrize('key', ['delta_tau_nm', 'ff_rate_nm_s', 'raw_speed_limit_rad_s',
    'q_span_budget_rad', 'max_actual_excursion_rad', 'max_tracking_error_rad', 'max_age_s',
    'max_dt_s', 'phase_timeout_s', 'hold_timeout_s', 'max_total_duration_s'])
def test_reviewed_numeric_scope_cannot_be_relaxed(tmp_path, key):
    cfg = reviewed_config()
    cfg[key] += .001
    with pytest.raises(ValueError, match='reviewed profile'):
        policy_at(tmp_path, cfg)
    assert not (tmp_path/'used.json').exists()


@pytest.mark.parametrize('change', ['expired', 'future', 'too_long', 'naive', 'bool', 'unknown'])
def test_invalid_review_time_schema_or_numeric_type_rejected(tmp_path, change):
    cfg = reviewed_config()
    if change == 'expired': cfg['expires_at'] = (NOW-timedelta(seconds=1)).isoformat()
    elif change == 'future': cfg['review']['reviewed_at'] = (NOW+timedelta(seconds=1)).isoformat()
    elif change == 'too_long': cfg['expires_at'] = (NOW+timedelta(hours=13)).isoformat()
    elif change == 'naive': cfg['expires_at'] = '2026-10-19T12:00:00'
    elif change == 'bool': cfg['schema_version'] = True
    else: cfg['unreviewed_axis'] = 'right_shoulder_roll_joint'
    with pytest.raises(ValueError): policy_at(tmp_path, cfg)


def test_profile_is_copied_and_expiry_rechecked_at_use(board, tmp_path):
    b, _, _, _, _ = pilot_setup(board, tmp_path)
    cfg = reviewed_config(); now = [NOW]
    policy = policy_at(tmp_path, cfg, utcnow=lambda: now[0])
    cfg['delta_tau_nm'] = 9.
    assert policy.prepare_spec(b)['partial_delta_nm'] == {LEFT: .5}
    now[0] += timedelta(hours=2)
    for operation in (policy.entry_settings, lambda: policy.prepare_spec(b)):
        with pytest.raises(ValueError, match='not currently valid'): operation()
    assert not (tmp_path/'used.json').exists()


@pytest.mark.parametrize('name,field,value', [
    (LEFT, 'kp', 41.), (LEFT, 'kd', 2.), (LEFT, 'dq', .001), (LEFT, 'mode', 0),
    ('left_shoulder_pitch_joint', 'kp', 40.), ('torso_Joint', 'kd', 1.5),
    ('right_shoulder_roll_joint', 'tau', .01), (LEFT, 'tau', .01),
])
def test_initial_gains_velocity_mode_and_all_tau_must_match(board, tmp_path, name, field, value):
    b, _, writer, publisher, policy = pilot_setup(board, tmp_path, warm=False)
    with writer._cmd_lock:
        for command in (writer._cmd, writer._send_snapshot):
            setattr(command.motor_cmd[MOTOR_INDICES[name]], field, value)
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError): policy.prepare_spec(b)
    assert writer.get_joint_command_snapshot() == before
    assert not policy.describe()['consumed'] and not publisher.frames


@pytest.mark.parametrize('change', ['selected', 'delta', 'speed', 'duration'])
def test_spec_cannot_change_selected_axis_delta_or_limits(board, tmp_path, change):
    b, clock, writer, _, policy = pilot_setup(board, tmp_path, warm=False)
    spec = policy.prepare_spec(b)
    if change == 'selected': spec['selected_joints'] = ['right_shoulder_roll_joint']
    elif change == 'delta': spec['partial_delta_nm'][LEFT] = .6
    elif change == 'speed': spec['limits'][LEFT]['hard_speed_rad_s'] = .1
    else: spec['max_total_duration_s'] = 25.
    with pytest.raises(ValueError, match='differs'):
        policy.authorize(spec=spec, writer_snapshot=writer.get_joint_command_snapshot(), board=b, now=clock())


def test_bounded_raw_hold_completes_only_A_preserves_ideal_torque_and_inactive_axes(board, tmp_path):
    b, clock, writer, publisher, policy = pilot_setup(board, tmp_path)
    before = writer.get_joint_command_snapshot()['commands']
    assert all(command['tau'] == 0. for command in before.values())
    b.precision_begin(request(b, policy))
    assert policy.describe()['consumed']
    previous = before
    for _ in range(130):
        push(b, clock)
        b.monitor_once()
        current = writer.get_joint_command_snapshot()['commands']
        assert b._precision.active
        assert 0. <= current[LEFT]['tau'] <= .5
        assert abs(current[LEFT]['tau']-previous[LEFT]['tau']) <= .2*.02+1e-12
        assert abs(current[LEFT]['q']-previous[LEFT]['q']) <= .005*.02+1e-12
        for name in UPPER_JOINTS:
            motor = MOTOR_INDICES[name]
            assert torque(current[name], b.q[motor], b.dq[motor]) == pytest.approx(
                torque(before[name], b.q[motor], b.dq[motor]), abs=1e-12)
            if name != LEFT: assert current[name] == before[name]
        previous = current
    status = b.precision_status()
    assert status['phase'] == 'ready_to_restore'
    assert current[LEFT]['tau'] == .5
    assert current[LEFT]['q'] == pytest.approx(before[LEFT]['q']-.0125)
    snapshot = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError, match='does not authorize restoration'):
        b._precision.request_restore({'run_id': status['run_id'], 'epoch': b._control.epoch,
                                      'board_generation': b._generation})
    assert writer.get_joint_command_snapshot() == snapshot
    assert b._precision.active and not publisher.frames


@pytest.mark.parametrize('fault', ['speed', 'displacement'])
def test_transient_speed_or_one_degree_excursion_locks_before_any_commit(board, tmp_path, fault):
    b, clock, writer, publisher, policy = pilot_setup(board, tmp_path)
    b.precision_begin(request(b, policy))
    before = writer.get_joint_command_snapshot()
    changes = {'dq': .075001} if fault == 'speed' else {'q': b.q[16]+math.radians(1.01)}
    push(b, clock, dt=.005, **changes)
    push(b, clock, dt=.005)  # Latest looks normal; interval must retain the spike.
    b.monitor_once()
    assert b._state == 'RECOVERY_REQUIRED'
    assert not b._precision.active
    assert writer.get_joint_command_snapshot() == before
    assert policy.describe()['consumed'] and not publisher.frames


@pytest.mark.parametrize('confirmed', [False, None, 1])
def test_explicit_current_field_confirmation_required_before_consuming_permission(board, tmp_path, confirmed):
    b, _, writer, publisher, policy = pilot_setup(board, tmp_path)
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError, match='现场确认'):
        b.precision_begin(request(b, policy, physical_ready=confirmed))
    assert writer.get_joint_command_snapshot() == before
    assert not policy.describe()['consumed'] and not publisher.frames


def test_short_entry_history_does_not_consume_single_run(board, tmp_path):
    b, clock, writer, publisher, policy = pilot_setup(board, tmp_path, warm=False)
    for _ in range(100):
        push(b, clock)
        b.monitor_once()
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError, match='overlap'):
        b.precision_begin(request(b, policy))
    assert not policy.describe()['consumed'] and not b._precision.active
    assert writer.get_joint_command_snapshot() == before and not publisher.frames


@pytest.mark.parametrize('field,value', [('reviewed_profile_id', 'other-profile'), ('epoch', -1)])
def test_begin_requires_reviewed_profile_and_current_epoch(board, tmp_path, field, value):
    b, _, writer, publisher, policy = pilot_setup(board, tmp_path)
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError):
        b.precision_begin(request(b, policy, **{field: value}))
    assert not policy.describe()['consumed'] and not b._precision.active
    assert writer.get_joint_command_snapshot() == before and not publisher.frames


def test_single_run_marker_is_durable_across_policy_instances_and_reload(board, tmp_path):
    b, _, writer, publisher, first = pilot_setup(board, tmp_path)
    path = tmp_path/'reviewed.json'
    path.write_text(json.dumps(reviewed_config()))
    marker = Path(str(path)+'.used.json')
    first = ReviewedTransferPilot(reviewed_config(), use_marker=marker, utcnow=lambda: NOW)
    second = ReviewedTransferPilot(reviewed_config(), use_marker=marker, utcnow=lambda: NOW)
    spec = first.prepare_spec(b)
    before = writer.get_joint_command_snapshot()
    first.claim_run(spec=spec, board=b)
    content = json.loads(marker.read_text())
    assert content['profile_id'] == first.describe()['profile_id']
    assert content['epoch'] == b._control.epoch
    assert marker.stat().st_mode & 0o777 == 0o600
    for policy in (first, second, load_transfer_pilot(path)):
        assert policy.describe()['consumed']
        for operation in (policy.entry_settings, lambda p=policy: p.prepare_spec(b),
                          lambda p=policy: p.claim_run(spec=spec, board=b)):
            with pytest.raises(ValueError, match='already consumed'): operation()
    assert json.loads(marker.read_text()) == content
    assert writer.get_joint_command_snapshot() == before and not publisher.frames


def test_started_failed_run_cannot_restart_after_owner_and_policy_reload(board, tmp_path):
    b, clock, writer, publisher, policy = pilot_setup(board, tmp_path)
    spec = policy.prepare_spec(b)
    b.precision_begin(request(b, policy))
    b._precision.cancel('isolated interrupted pilot')
    reloaded = policy_at(tmp_path)
    b._precision = PrecisionExperimentOwner(b, clock=clock, feedback=b.precision_feedback,
                                           policy=reloaded)
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError, match='already consumed'):
        b.precision_begin(request(b, reloaded))
    with pytest.raises(ValueError):
        b._precision.begin(spec, {'epoch': b._control.epoch, 'board_generation': b._generation})
    assert not b._precision.active
    assert writer.get_joint_command_snapshot() == before and not publisher.frames


def test_default_HTTP_begin_has_no_registered_policy_and_does_not_arm(board):
    b, _ = board
    server = make_server(b, 'isolated-token', port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    headers = {'Authorization': 'Bearer isolated-token', 'Content-Type': 'application/json'}
    payload = dict(epoch=b._control.epoch, reviewed_profile_id='anything', physical_ready=True)
    try:
        with pytest.raises(HTTPError) as error:
            urlopen(Request('http://127.0.0.1:%d/precision/begin' % server.server_port,
                            data=json.dumps(payload).encode(), headers=headers), timeout=1)
        assert error.value.code == 400
        assert b._writer is None and b._state == 'DISARMED' and not b.calls
    finally:
        server.shutdown(); server.server_close(); thread.join(1)
