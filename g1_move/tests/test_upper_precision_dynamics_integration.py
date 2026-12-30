"""Current full-pose gravity into offline proposals; synthetic state timing only."""
import copy
import json
from pathlib import Path

import pytest

pytest.importorskip('pinocchio')
from g1_move.dynamics import GravityCandidate
from g1_move.joints import UPPER_JOINTS
from g1_move.model import load_model
from g1_move.upper_precision import UpperPrecision

ROOT = Path(__file__).resolve().parents[1]
LEFT = 'left_shoulder_roll_joint'


def test_current_full_pose_gravity_recovers_target_and_rejects_old_waist_prediction():
    model = load_model(ROOT, group='upper_body')
    gravity = GravityCandidate(model)
    raw = json.loads((ROOT/'config/offline_state.json').read_text())['joint_positions']
    q = {n: raw[n] for n in UPPER_JOINTS}
    context = dict(epoch=1, model_revision=model['model_id'], payload_revision='synthetic-empty-load')

    def inputs(t, positions):
        state = dict(sample_monotonic=t, now_monotonic=t+.001,
                     positions=dict(positions), velocities=dict.fromkeys(UPPER_JOINTS, 0.))
        packet = dict(context=dict(context), sample_monotonic=t, computed_monotonic=t+.0005,
                      positions=dict(positions), gravity_nm=dict(zip(UPPER_JOINTS, gravity.gravity_only(positions))),
                      gravity_frame='AGV_link', backend='Pinocchio', source='offline integration fixture')
        return state, packet

    state, packet = inputs(1., q)
    commands = {n: dict(q=q[n], tau=0., kp=40., kd=1., dq=0., mode=1) for n in UPPER_JOINTS}
    commands[LEFT]['q'] += (packet['gravity_nm'][LEFT]+.2)/40.
    original = copy.deepcopy(commands)
    limits = {}
    for n in UPPER_JOINTS:
        lower, upper = model['joint_limits'][n]
        limits[n] = dict(q_lower=lower, q_upper=upper, ff_cap_nm=6., ff_rate_nm_s=2.,
                         q_rate_rad_s=.05, ideal_torque_cap_nm=10.,
                         model_lower=max(lower, min(q[n], commands[n]['q'])-.1),
                         model_upper=min(upper, max(q[n], commands[n]['q'])+.1),
                         residual_cap_nm=.5, hard_speed_rad_s=.2, max_tracking_error_rad=.15,
                         error_tolerance_rad=.002, settle_time_s=.1,
                         command_torque_rate_nm_s=3., observed_torque_rate_nm_s=None)
    control = UpperPrecision(commands=commands, selected_joints=[LEFT], limits=limits,
                             context=context, state=state, gravity=packet)
    for _ in range(250):
        state, packet = inputs(control.last_sample+.02, q)
        out = control.step(commands=control.snapshot()['commands'], state=state,
                           context=context, gravity=packet)
        assert out['fault'] is None
        if out['phase'] == 'ready_to_track': break
    assert out['phase'] == 'ready_to_track'
    assert out['commands'][LEFT]['q'] == pytest.approx(q[LEFT])
    assert out['initial_residual_bias_nm'][LEFT] == pytest.approx(.2)
    control.start_tracking()
    changed = dict(q, Yaw_Joint=q['Yaw_Joint']+.001)
    state, new_packet = inputs(control.last_sample+.02, changed)
    assert new_packet['gravity_nm'][LEFT] != pytest.approx(packet['gravity_nm'][LEFT], abs=1e-7)
    out = control.step(commands=control.snapshot()['commands'], state=state,
                       context=context, gravity=new_packet)
    assert out['fault'] is None
    assert out['commands'][LEFT]['q'] > q[LEFT]
    assert out['phase'] == 'tracking'  # Position target advancing is not measured arrival.
    for n in UPPER_JOINTS:
        if n != LEFT: assert out['commands'][n] == original[n]
    previous = copy.deepcopy(out['commands'])
    state, _ = inputs(control.last_sample+.02, changed)
    stale = control.step(commands=previous, state=state, context=context, gravity=new_packet)
    assert stale['fault']
    assert stale['commands'] == previous
    assert stale['execution_allowed'] is False
