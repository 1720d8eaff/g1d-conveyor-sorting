#!/usr/bin/env python3
"""Synthetic shoulder feedback benchmark; imports no ROS, DDS, or robot backend.

All plant values and limits are simulation assumptions. This demonstrates a
control mechanism under a known smooth load; it does not identify the G1-D or
predict its precision, stability, force limits, latency, friction or backlash.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from onboard.trajectory_bridge.g1_d_trajectory_bridge.shoulder_precision import (
    PrecisionLimits, ShoulderPrecision,
)


_TARGET = math.radians(60.)
_INITIAL_Q = .4
_POSTURE = 'synthetic-fixed-other-joints'


def _limits():
    return PrecisionLimits(
        q_lower=-.2, q_upper=1.5, model_lower=0., model_upper=1.3,
        ff_cap_nm=12., ff_rate_nm_s=10., torque_cap_nm=20.,
        reference_rate_rad_s=.1, integral_cap_nm=2., integral_rate_nm_s=.5,
        integral_speed_rad_s=.03, hard_speed_rad_s=.3,
        max_age_s=.1, max_dt_s=.1, error_tolerance_rad=.005, settle_time_s=.05,
    )


def _finite_positive(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _scenario(name, *, inertia, damping, dt, duration, limits):
    kp, kd = 40., 1.
    ki = 2. if name == 'feedforward_integral' else 0.
    q, dq = _INITIAL_Q, 0.
    q_cmd, tau, integral = q + 10.*math.sin(q)/kp, 0., 0.
    controller = None
    if name != 'pure_pd':
        controller = ShoulderPrecision(
            kp=kp, kd=kd, ki=ki, limits=limits,
            support_curve=lambda angle: 8.4*math.sin(angle), posture_id=_POSTURE,
            initial_q_cmd=q_cmd, initial_tau=tau,
        )
        controller.prepare(q=q, dq=dq, age=0., posture_id=_POSTURE)

    row = dict(
        name=name, nominal_target_deg=60., real_robot_precision_verified=False,
        description={
            'pure_pd': 'PD only; zero feedforward and zero integral.',
            'feedforward': 'Model feedforward plus fixed support-transfer bias; no further integration.',
            'feedforward_integral': 'Model feedforward plus bounded residual integral, initialized by support transfer.',
        }[name],
        gains=dict(kp=kp, kd=kd, ki=ki), fault=None,
        max_abs_ideal_torque_nm=0., max_abs_feedforward_nm=0.,
        max_abs_integral_nm=0., max_abs_speed_rad_s=0.,
        max_feedforward_rate_nm_s=0., max_motion_reference_rate_rad_s=0.,
        samples=[],
    )
    # Compute a common prelude from the required support and both slew limits.
    # Motion time starts afterwards so all controllers get an aligned target.
    transfer_rate = min(limits.ff_rate_nm_s, kp*limits.reference_rate_rad_s)
    preparation_s = abs(10.*math.sin(_INITIAL_Q))/transfer_rate + limits.settle_time_s + .5
    preparation_steps = math.ceil(preparation_s/dt)
    motion_steps = math.ceil(duration/dt)
    actual_duration = motion_steps*dt
    final_errors = []
    sample_stride = max(1, round(.2/dt))
    for index in range(preparation_steps + motion_steps):
        moving = index >= preparation_steps
        motion_index = index - preparation_steps
        if index == preparation_steps and controller is not None:
            if controller.phase not in ('ready', 'holding', 'tracking'):
                row['fault'] = controller.fault or 'support transfer did not finish'
                break
            controller.set_target(_TARGET)
        old_q_cmd, old_tau = q_cmd, tau
        if controller is not None:
            command = controller.step(q=q, dq=dq, age=0., dt=dt, posture_id=_POSTURE)
            if not command['command_update_allowed']:
                row['fault'] = command['fault'] or 'candidate forbids update'
                break
            q_cmd, tau, integral = command['q_cmd'], command['tau_nm'], command['integral_nm']
        elif moving:
            q_cmd += max(-limits.reference_rate_rad_s*dt,
                         min(limits.reference_rate_rad_s*dt, _TARGET-q_cmd))
        ideal_torque = kp*(q_cmd-q) - kd*dq + tau
        # Semi-implicit Euler, small explicit dt. The independent damping is a
        # synthetic plant term; kd above is the controller's damping term.
        acceleration = (ideal_torque - 10.*math.sin(q) - damping*dq)/inertia
        dq += acceleration*dt
        q += dq*dt
        if not all(math.isfinite(v) for v in (q, dq, ideal_torque)):
            row['fault'] = 'nonfinite synthetic plant state'
            break
        row['max_abs_ideal_torque_nm'] = max(row['max_abs_ideal_torque_nm'], abs(ideal_torque))
        row['max_abs_feedforward_nm'] = max(row['max_abs_feedforward_nm'], abs(tau))
        row['max_abs_integral_nm'] = max(row['max_abs_integral_nm'], abs(integral))
        row['max_abs_speed_rad_s'] = max(row['max_abs_speed_rad_s'], abs(dq))
        row['max_feedforward_rate_nm_s'] = max(row['max_feedforward_rate_nm_s'], abs(tau-old_tau)/dt)
        if moving:
            row['max_motion_reference_rate_rad_s'] = max(
                row['max_motion_reference_rate_rad_s'], abs(q_cmd-old_q_cmd)/dt)
            time_s = (motion_index+1)*dt
            error_deg = math.degrees(_TARGET-q)
            if time_s > actual_duration-5.:
                final_errors.append(error_deg)
            if motion_index % sample_stride == 0 or motion_index == motion_steps-1:
                row['samples'].append(dict(
                    t_s=time_s, nominal_target_deg=60., measured_q_deg=math.degrees(q),
                    q_cmd_deg=math.degrees(q_cmd), error_deg=error_deg,
                    dq_rad_s=dq, feedforward_nm=tau, integral_nm=integral,
                    ideal_torque_nm=ideal_torque,
                    phase=(controller.phase if controller is not None else 'pure_pd'),
                ))
    row.update(
        final_q_cmd_deg=math.degrees(q_cmd), final_measured_q_deg=math.degrees(q),
        final_integral_nm=integral,
        last_5s_mean_abs_error_deg=(sum(abs(e) for e in final_errors)/len(final_errors)
                                     if final_errors else None),
        last_5s_mean_signed_error_deg=(sum(final_errors)/len(final_errors) if final_errors else None),
        last_5s_max_abs_error_deg=(max(abs(e) for e in final_errors) if final_errors else None),
        completed_motion_s=(actual_duration if row['fault'] is None else max(0., motion_index*dt)),
        initial_static_bias_nm=(1.6*math.sin(_INITIAL_Q) if controller is not None else 0.),
        initial_integral_nm=(1.6*math.sin(_INITIAL_Q) if controller is not None else 0.),
        preparation_s=preparation_steps*dt,
        error_window_samples=len(final_errors),
    )
    return row


def run_benchmark(*, dt_s=.002, motion_duration_s=100.):
    """Return two synthetic plant comparisons; never produces executable commands."""
    if not _finite_positive(dt_s) or dt_s > .005:
        raise ValueError('synthetic integration interval must be in (0, 0.005] s')
    if not _finite_positive(motion_duration_s) or motion_duration_s < 10.:
        raise ValueError('motion duration must be finite and at least 10 seconds')
    limits = _limits()
    report = dict(
        schema='shoulder_precision_synthetic_benchmark/v1',
        synthetic_only=True, live_execution_allowed=False,
        nominal_target_deg=60., dt_s=dt_s, requested_motion_duration_s=motion_duration_s,
        synthetic_limits=asdict(limits),
        model=dict(true_gravity='10 * sin(q) Nm', support_prediction='8.4 * sin(q) Nm',
                   initial_q_rad=_INITIAL_Q, initial_dq_rad_s=0.,
                   integration='semi-implicit Euler', sensor_age_s=0.,
                   note='Feedforward with ki=0 retains only the initial support-transfer bias.'),
        limitations=[
            'All inertia, damping, gains and limits in this file are synthetic assumptions, not validated G1-D settings.',
            'No DDS, ROS, hardware, fitted robot model or robot measurements are used.',
            'No backlash, dry friction, compliance, coupling, sensor noise, transport delay or actuator saturation is modeled.',
            'Ideal PD plus feedforward torque is computed; physical actuator torque and stopping behavior are not verified.',
            'Results show a mechanism under these assumptions, not real-robot precision or stability.',
        ],
        conditions=[],
    )
    for name, inertia, damping in (
            ('synthetic_light', .15, .2), ('synthetic_heavy', .45, .8)):
        condition = dict(name=name, synthetic_plant=True,
                         inertia_kg_m2=inertia, damping_nm_s_rad=damping, controllers={})
        for controller_name in ('pure_pd', 'feedforward', 'feedforward_integral'):
            condition['controllers'][controller_name] = _scenario(
                controller_name, inertia=inertia, damping=damping, dt=dt_s,
                duration=motion_duration_s, limits=limits)
        report['conditions'].append(condition)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'output already exists: {args.output}')
    report = run_benchmark()
    # Exclusive creation also covers a race after the initial convenience check.
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'SYNTHETIC_ONLY_REPORT={args.output}')
    if any(row['fault'] for condition in report['conditions']
           for row in condition['controllers'].values()):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
