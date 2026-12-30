#!/usr/bin/env python3
"""Bounded offline mechanism check on an invented plant, never robot evidence.

The plant has independent rotary coordinates, chosen inertia/damping, and a
linear load law. It is not MuJoCo, identified G1-D dynamics, or a hardware replay.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from g1_move.joints import UPPER_JOINTS
from g1_move.upper_precision import UpperPrecision

SELECTED = ('left_shoulder_roll_joint', 'right_shoulder_roll_joint')
SIGNS = dict(zip(SELECTED, (1., -1.)))


def run_case(label, model_base, model_slope, actual_slope, *, track=True, residual_ki=0.):
    dt, duration, inertia, damping = .01, 12., .2, 6.
    initial = {n: .1 * SIGNS.get(n, 0.) for n in UPPER_JOINTS}
    targets = {n: .15 * SIGNS[n] for n in SELECTED}
    q, v = dict(initial), dict.fromkeys(UPPER_JOINTS, 0.)
    commands = {n: dict(q=targets.get(n, q[n]), tau=0., kp=40., kd=1., dq=0., mode=1)
                for n in UPPER_JOINTS}
    original = copy.deepcopy(commands)
    limits = {n: dict(q_lower=-2., q_upper=2., ff_cap_nm=3., ff_rate_nm_s=.5,
                     q_rate_rad_s=.02, ideal_torque_cap_nm=4., model_lower=-.5,
                     model_upper=.5, residual_cap_nm=.75, hard_speed_rad_s=.25,
                     max_tracking_error_rad=.15, error_tolerance_rad=.001,
                     settle_time_s=.5, command_torque_rate_nm_s=2.,
                     observed_torque_rate_nm_s=None) for n in UPPER_JOINTS}
    context = dict(epoch=1, model_revision='invented-independent-rotors-v1',
                   payload_revision=label)

    def inputs(t):
        state = dict(sample_monotonic=t, now_monotonic=t+.001,
                     positions=dict(q), velocities=dict(v))
        prediction = {n: (SIGNS[n]*model_base + model_slope*(q[n]-initial[n]))
                      if n in SELECTED else 0. for n in UPPER_JOINTS}
        packet = dict(context=dict(context), sample_monotonic=t,
                      computed_monotonic=t+.0005, positions=dict(q), gravity_nm=prediction,
                      gravity_frame='AGV_link', backend='synthetic linear load law',
                      source='invented example, not a calibrated G1-D model')
        return state, packet

    state, packet = inputs(100.)
    controller = UpperPrecision(commands=commands, selected_joints=list(SELECTED),
                                limits=limits, context=context, state=state, gravity=packet,
                                ki_by_joint=dict.fromkeys(SELECTED, residual_ki))
    peak_speed = peak_rate = max_transfer_change = 0.
    started_at = None
    history = []
    for i in range(1, int(duration/dt)+1):
        t = 100.+i*dt
        state, packet = inputs(t)
        before = controller.snapshot()
        # This invented plant has no contact or load transitions. Explicitly
        # permit learning here; a hardware caller must supply its own gate.
        allowed = SELECTED if residual_ki > 0. else ()
        out = controller.step(commands=commands, state=state, context=context, gravity=packet,
                              residual_update_joints=allowed)
        if out['fault']:
            raise ValueError(label + ': ' + out['fault'])
        commands = out['commands']
        if before['phase'] in ('support_transfer', 'ready_to_track'):
            max_transfer_change = max(max_transfer_change,
                                      max(abs(x) for x in out['command_induced_ideal_delta_nm'].values()))
        peak_rate = max(peak_rate, max(abs(x)/dt for x in out['command_induced_ideal_delta_nm'].values()))
        if out['phase'] == 'ready_to_track' and started_at is None and track:
            started_at = i*dt
            out = controller.start_tracking()  # Explicit request in this offline example only.
            if out['fault']:
                raise ValueError(out['fault'])
        for n in UPPER_JOINTS:
            c = commands[n]
            load = SIGNS[n]*2. + actual_slope*(q[n]-initial[n]) if n in SELECTED else 0.
            torque = c['kp']*(c['q']-q[n])-c['kd']*v[n]+c['tau']
            v[n] += dt*(torque-load-damping*v[n])/inertia
            q[n] += dt*v[n]
            if n not in SELECTED and c != original[n]:
                raise AssertionError('Inactive command changed')
        peak_speed = max(peak_speed, max(abs(x) for x in v.values()))
        if i % 10 == 0:
            history.append(dict(time_s=i*dt, phase=out['phase'],
                                positions={n:q[n] for n in SELECTED},
                                references={n:commands[n]['q'] for n in SELECTED},
                                feedforward_nm={n:commands[n]['tau'] for n in SELECTED},
                                residual_nm=out['current_residual_bias_nm'],
                                residual_gate=out['residual_update_gate']))
    return dict(case=label, model_base_nm=model_base, model_slope_nm_rad=model_slope,
                actual_slope_nm_rad=actual_slope, tracking_explicitly_requested=track,
                tracking_requested_at_s=started_at, initial_error_deg={n:math.degrees(targets[n]-initial[n]) for n in SELECTED},
                final_error_deg={n:math.degrees(targets[n]-q[n]) for n in SELECTED},
                final_phase=out['phase'], fixed_initial_bias_nm=out['initial_residual_bias_nm'],
                residual_ki_nm_rad_s=residual_ki,
                final_residual_nm=out['current_residual_bias_nm'],
                max_speed_rad_s=peak_speed, max_command_induced_torque_rate_nm_s=peak_rate,
                max_support_transfer_ideal_change_nm=max_transfer_change,
                inactive_commands_unchanged=True, history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = [run_case('transfer_only', 2., 0., 0., track=False),
             run_case('matched_constant_load', 2., 0., 0.),
             run_case('constant_model_bias', 1.5, 0., 0.),
             run_case('posture_dependent_model_error', 1.5, 4., 8.),
             run_case('posture_error_with_bounded_residual', 1.5, 4., 8., residual_ki=20.)]
    assert all(abs(e) > 2.8 for e in cases[0]['final_error_deg'].values())
    assert all(abs(e) < .01 for c in cases[1:3] for e in c['final_error_deg'].values())
    assert all(.1 < abs(e) < .5 for e in cases[3]['final_error_deg'].values())
    assert all(abs(cases[4]['final_error_deg'][n]) < .7*abs(cases[3]['final_error_deg'][n])
               for n in SELECTED)
    assert all(abs(v) <= .75 for v in cases[4]['final_residual_nm'].values())
    result = dict(scope='synthetic closed-loop mechanism checks only; not G1-D performance',
                  plant=dict(independent_rotors=True, inertia_kg_m2=.2, damping_nm_s_rad=6.,
                             integration='semi-implicit Euler', dt_s=.01, duration_s=12.),
                  cases=cases, mechanism_checks_passed=True, model_calibrated=False,
                  robot_connections_opened=0, execution_allowed=False,
                  hardware_precision_verified=False,
                  limitations=['No collision, contact, backlash, electrical limits, network or real actuator model.',
                               'Synthetic limits are not robot approvals; entry history is not certified.',
                               'Fixed initial residual bias cannot remove a changing model error.',
                               'Residual gains and all plant limits are synthetic, not deployable robot parameters.',
                               'Transfer alone preserves the original error; explicit tracking changes support.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({c['case']:c['final_error_deg'] for c in cases}, ensure_ascii=False))


if __name__ == '__main__':
    main()
