"""Offline command-path timing for moving intercepts; never issues commands.

Simulate the existing follower and board limiter, not physical motor tracking.
The board comparison tests bind this arithmetic to StreamSetpointSession.
Measured-Z early handoff, CAD/HTTP latency, and load-dependent PD lag remain
separate from the nominal duration returned here.
"""
import math

import numpy as np

from .conveyor_path_progress import bounded_path_waypoint
from .conveyor_tracking_profile import tracking_motion_scale, tracking_profile
from .joints import LEFT_JOINTS, WAIST_JOINTS


def moving_handoff_estimate(plan, *, speed_profile, joint_speed_caps=None,
                            control_period_s=.05, integration_dt_s=.002,
                            max_duration_s=60., joint_lower=None, joint_upper=None):
    """Moving-only ETA evidence with the existing 3x setup's empirical factor.

    Two stationary-object runs measured lock-to-feedback handoff, not closure.
    Their correction is a starting estimate for this setup, not a validation
    of moving grasp timing or a physical upper bound. The 3.5x and 4x profiles
    carry this factor forward as explicitly unmeasured extrapolations. Other
    profiles receive only the nominal writer estimate. No files are accessed.
    """
    result = estimate_coarse_handoff(plan, speed_profile=speed_profile,
        joint_speed_caps=joint_speed_caps, control_period_s=control_period_s,
        integration_dt_s=integration_dt_s, max_duration_s=max_duration_s,
        joint_lower=joint_lower, joint_upper=joint_upper)
    return _moving_calibration(result, speed_profile)


def _moving_calibration(result, speed_profile):
    calibration = dict(kind='nominal_only', factor=1., observations=[],
                       moving_execution_validated=False, physical_upper_bound=False)
    if speed_profile in ('grasp_3x', 'grasp_3_5x', 'grasp_4x'):
        base = 'runs/hardware_baseline_20261026/'
        observations = [
            dict(source=base+'web_grasp_20261102_122559_42cd5c86/observation_0001/motion/dynamic_events.jsonl',
                 lock_line=71, handoff_line=73, nominal_handoff_s=2.20,
                 actual_handoff_s=4.623253292, measured_ratio=4.623253292/2.20),
            dict(source=base+'web_grasp_20261102_122745_c10d5cee/observation_0001/motion/dynamic_events.jsonl',
                 lock_line=72, handoff_line=74, nominal_handoff_s=1.90,
                 actual_handoff_s=4.047377293, measured_ratio=4.047377293/1.90),
        ]
        calibration.update(kind='two_static_runs_same_3x_setup', factor=2.15,
            observations=observations,
            scope='same_preaction_and_board_control_chain; static traces, not moving validation')
        if speed_profile != 'grasp_3x':
            scale_label = f'{tracking_motion_scale(speed_profile):g}x'
            calibration.update(kind='extrapolated_from_3x_static_runs',
                source_speed_profile='grasp_3x', target_speed_profile=speed_profile,
                target_profile_measured=False,
                scope=f'3x static factor applied to nominal {scale_label} timing; '
                      f'no {scale_label} physical measurements')
    duration = result['nominal_handoff_s']
    return dict(result, estimated_handoff_s=None if duration is None else duration*calibration['factor'],
                calibration=calibration)


def estimate_coarse_handoff(plan, *, speed_profile, joint_speed_caps=None,
                           control_period_s=.05, integration_dt_s=.002,
                           max_duration_s=60., joint_lower=None, joint_upper=None):
    """Estimate nominal joint-path completion, retaining the final-segment time.

    ``joint_speed_caps`` are the local model's limits in plan joint order; the
    board velocity and acceleration limits come from the selected stream
    profile. Optional model joint bounds reproduce the board's near-limit
    braking as well. The result is timing evidence, not physical reachability.
    """
    if plan.get('status') != 'planned':
        raise ValueError('Timing requires a complete checked left-arm approach path')
    return _estimate_coarse_path(plan.get('joint_names', LEFT_JOINTS),
        plan.get('approach_joint_path'), speed_profile=speed_profile,
        joint_speed_caps=joint_speed_caps, control_period_s=control_period_s,
        integration_dt_s=integration_dt_s, max_duration_s=max_duration_s,
        joint_lower=joint_lower, joint_upper=joint_upper)


def _estimate_coarse_path(names, rows, *, speed_profile, joint_speed_caps=None,
                          control_period_s=.05, integration_dt_s=.002,
                          max_duration_s=60., joint_lower=None, joint_upper=None):
    """Numerical timing only; callers must separately establish path validity."""
    profile = tracking_profile(speed_profile)
    scale = tracking_motion_scale(speed_profile)
    rows = np.asarray(rows, dtype=float)
    if (list(names) not in (LEFT_JOINTS, LEFT_JOINTS+['torso_Joint'])
            or rows.ndim != 2 or len(rows) < 2 or rows.shape[1] != len(names)
            or not np.isfinite(rows).all()):
        raise ValueError('Timing requires a complete checked left-arm approach path')
    for value, maximum in ((control_period_s, .2), (integration_dt_s, .01), (max_duration_s, 60.)):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= maximum:
            raise ValueError('Invalid path timing interval or duration')
    if integration_dt_s > control_period_s:
        raise ValueError('Board integration interval exceeds control period')
    default_caps = np.array([profile['waist_speed_rad_s' if n in WAIST_JOINTS else 'arm_speed_rad_s']
                             for n in names])
    caps = default_caps if joint_speed_caps is None else np.asarray(joint_speed_caps, dtype=float)
    if (caps.shape != default_caps.shape or not np.isfinite(caps).all()
            or np.any(caps <= 0.) or np.any(caps > default_caps+1e-12)):
        raise ValueError('Local path speeds exceed the selected profile')
    board_caps = np.array([profile['stream_waist_speed_rad_s' if n in WAIST_JOINTS
                                   else 'stream_arm_speed_rad_s'] for n in names])
    # These are the established board defaults and the explicit faster profile
    # accelerations. Old profiles retain the same 1.4/.3 acceleration values.
    acceleration = np.array([(.3 if n in WAIST_JOINTS else 1.4)*scale for n in names])
    if (joint_lower is None) != (joint_upper is None):
        raise ValueError('Both joint timing bounds are required together')
    lower = np.full(len(names), -np.inf) if joint_lower is None else np.asarray(joint_lower, dtype=float)
    upper = np.full(len(names), np.inf) if joint_upper is None else np.asarray(joint_upper, dtype=float)
    if (lower.shape != caps.shape or upper.shape != caps.shape or np.any(lower >= upper)
            or np.isnan(lower).any() or np.isnan(upper).any()
            or np.any(rows < lower) or np.any(rows > upper)):
        raise ValueError('Approach violates joint timing bounds')
    base = dict(speed_profile=speed_profile, control_period_s=control_period_s,
                integration_dt_s=integration_dt_s, lookahead_rad=.02*scale,
                joint_speed_caps=caps.tolist(), board_speed_caps=board_caps.tolist(),
                board_acceleration_limits=acceleration.tolist(),
                speed_only_lower_bound_s=float(np.max(abs(np.diff(rows, axis=0))/caps, axis=1).sum()),
                physical_arrival_verified=False, measured_z_handoff_modeled=False,
                latency_and_pd_lag_modeled=False)
    command, velocity = rows[0].copy(), np.zeros(len(names))
    index, elapsed, final_segment_at = 1, 0., None
    while elapsed <= max_duration_s+1e-10:
        if np.max(abs(command-rows[index])) <= .001:
            index += 1
            if index == len(rows):
                return dict(base, status='estimated', nominal_handoff_s=elapsed,
                            final_segment_start_s=final_segment_at)
        if index == len(rows)-1 and final_segment_at is None:
            final_segment_at = elapsed
        waypoint = bounded_path_waypoint(rows[index-1], rows[index], command, .02*scale)
        delta = waypoint-command
        delta *= min(1., 1./max(1e-12, float(np.max(abs(delta)/(caps*control_period_s)))))
        target = command+delta
        remaining = min(control_period_s, max_duration_s-elapsed)
        if remaining <= 1e-10:
            break
        while remaining > 1e-10:
            dt = min(integration_dt_s, remaining)
            error = target-command
            desired = np.sign(error)*np.minimum(board_caps, np.sqrt(2.*acceleration*abs(error)))
            distance = np.where(desired >= 0., upper-command, command-lower)
            stop_speed = np.maximum(0., np.sqrt((acceleration*dt)**2
                +2.*acceleration*np.maximum(0., distance))-acceleration*dt)
            desired = np.sign(desired)*np.minimum(abs(desired), stop_speed)
            velocity += np.clip(desired-velocity, -acceleration*dt, acceleration*dt)
            command += velocity*dt
            if np.any(command < lower-1e-10) or np.any(command > upper+1e-10):
                raise ValueError('Timing integration crosses joint limits')
            command = np.clip(command, lower, upper)
            elapsed += dt
            remaining -= dt
    return dict(base, status='duration_exceeded', nominal_handoff_s=None,
                final_segment_start_s=final_segment_at)
