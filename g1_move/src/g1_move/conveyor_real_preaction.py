"""Pure arm-then-waist preparation; no ROS, hardware, object truth or I/O.

Raw ROS-like times are consumed by the unchanged 5.4x relay, which appends a
3 s hold to EACH goal. If necessary, only the arm/waist phase boundary may split
the plan. Both goals retain the same writer and the exact nominal command seam;
the caller must wait for goal success and recheck STOP/control before proceeding.
This module verifies timing only, not the newly introduced waist path geometry.
"""
from copy import deepcopy
import math
from numbers import Real

from .conveyor_real_timing import (
    FINAL_SETTLE_S, MAX_DURATION_S, TIME_SCALE, _raw_time, _relay_time,
    retime_left_arm_trajectory,
)
from .joints import LEFT_JOINTS


PREPARATION_JOINTS = LEFT_JOINTS + ['torso_Joint', 'Yaw_Joint']
WAIST_SPEED_RAD_S = .075
WAIST_INCREMENT_RAD = .02
_NS = 1_000_000_000


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(name + ' must be a finite number')
    return float(value)


def _vector(value, name):
    try:
        values = list(value)
    except TypeError as exc:
        raise ValueError(name + ' must contain three finite numbers') from exc
    if len(values) != 3:
        raise ValueError(name + ' must contain three finite numbers')
    return [_number(v, name) for v in values]


def fixed_belt_look_targets(geometry, *, observation_side, spawn_mode, public_spawn_config=None):
    """Shared simulation/hardware requested yaw from known fixed belt geometry.

    Random-left uses ONLY SpawnSampler.public_config's fixed entry inset. No
    sampled object, lane offset, detection, or environment RNG is consumed.
    Simulation retains its own joint clipping/collision checks after this call.
    """
    if observation_side not in ('left', 'right', 'scan'):
        raise ValueError('observation_side must be left, right or scan')
    if spawn_mode not in ('random_left', 'fixed_legacy'):
        raise ValueError('unknown spawn mode')
    if not isinstance(geometry, dict):
        raise ValueError('fixed belt geometry is required')
    center = _vector(geometry.get('belt_center_m'), 'belt center')
    origin = _vector(geometry.get('initial_torso_position_m'), 'initial torso origin')
    axis = _vector(geometry.get('belt_long_axis_world'), 'belt longitudinal axis')
    size = _vector(geometry.get('belt_dimensions_m'), 'belt dimensions')
    if min(size) <= 0 or size[1] <= .05:
        raise ValueError('belt dimensions must be positive and contain the fixed endpoint inset')
    if abs(sum(x*x for x in axis)-1.) > 1e-6 or abs(axis[2]) > 1e-6:
        raise ValueError('belt longitudinal axis must be a horizontal unit vector')
    sides = ('left', 'right') if observation_side == 'scan' else (observation_side,)
    result = []
    for side in sides:
        inset = .025
        if side == 'left' and spawn_mode == 'random_left':
            if not isinstance(public_spawn_config, dict):
                raise ValueError('random-left observation requires public fixed entry configuration')
            inset = _number(public_spawn_config.get('fixed_distance_from_left_end_m'), 'public left entry inset')
            if not 0 <= inset <= size[1]/2.:
                raise ValueError('public left entry inset is outside the fixed belt')
        longitudinal = (-1. if side == 'left' else 1.) * (size[1]/2. - inset)
        endpoint = [c + a*longitudinal for c, a in zip(center, axis)]
        offset = [e-o for e, o in zip(endpoint, origin)]
        if not all(math.isfinite(v) for v in offset) or offset[:2] == [0., 0.]:
            raise ValueError('fixed endpoint has no finite horizontal bearing')
        result.append(dict(side=side, endpoint_world_m=endpoint,
                           requested_yaw_rad=math.atan2(offset[1], offset[0])))
    return result


def _duration(trajectory):
    return float(_relay_time(_raw_time(trajectory['points'][-1])) + int(FINAL_SETTLE_S*_NS)) * 1e-9


def _append_turn(trajectory, target):
    output = deepcopy(trajectory)
    initial = output['points'][-1]['positions']
    origin, delta = initial[7], target-initial[7]
    if delta == 0.:
        return output, 0., 0.
    # An extra sample for exact .02 multiples prevents float roundoff exceeding
    # the requested increment, without changing any commanded position path.
    count = max(1, math.ceil(math.nextafter(abs(delta), math.inf)/WAIST_INCREMENT_RAD))
    max_step = max_speed = 0.
    for index in range(1, count+1):
        positions = list(initial)
        positions[7] = target if index == count else origin+delta*index/count
        previous = output['points'][-1]
        step = abs(positions[7]-previous['positions'][7])
        previous_raw = _raw_time(previous)
        previous_relay = _relay_time(previous_raw)
        required_ns = math.ceil(step/WAIST_SPEED_RAD_S*_NS)
        candidate = max(previous_raw+1, math.ceil((previous_relay+required_ns)/TIME_SCALE))
        while True:
            relay = _relay_time(candidate)
            dt = relay*1e-9-previous_relay*1e-9
            if relay-previous_relay >= required_ns and dt > 0 and step/dt <= WAIST_SPEED_RAD_S:
                break
            candidate += 1
        sec, nanosec = divmod(candidate, _NS)
        output['points'].append(dict(positions=positions, velocities=[], accelerations=[], effort=[],
                                     time_from_start=dict(sec=sec, nanosec=nanosec)))
        max_step, max_speed = max(max_step, step), max(max_speed, step/dt)
    return output, max_step, max_speed


def build_real_preaction(retimed_trajectory, *, measured_waist, geometry,
                         observation_side='left', spawn_mode='random_left', public_spawn_config=None,
                         max_duration_s=MAX_DURATION_S):
    """Extend timing['trajectory']; return one goal or two exact-boundary goals.

    geometry uses belt_center_m, belt_dimensions_m (un-padded),
    belt_long_axis_world and initial_torso_position_m in the same fixed frame.
    measured_waist contains torso_Joint (yaw) and Yaw_Joint (pitch). Arm points
    and times are immutable; pitch is held throughout. phase_durations_s excludes
    relay holds, while goal_durations_s and total_actual_duration_s include them.
    """
    if observation_side not in ('left', 'right'):
        raise ValueError('a single fixed observation side is required for preparation')
    if not isinstance(measured_waist, dict):
        raise ValueError('measured waist positions are required')
    yaw = _number(measured_waist.get('torso_Joint'), 'measured waist yaw')
    pitch = _number(measured_waist.get('Yaw_Joint'), 'measured waist pitch')
    target = fixed_belt_look_targets(geometry, observation_side=observation_side, spawn_mode=spawn_mode,
                                    public_spawn_config=public_spawn_config)[0]
    checked = retime_left_arm_trajectory(retimed_trajectory, max_duration_s=max_duration_s)
    base = dict(trajectory=None, trajectories=[], timing_valid=False, fits_backend_duration=False,
                execution_allowed=False, waist_path_geometry_verified=False,
                split_reason=None, rejection_reason=None, observation_target=target,
                waist_start=dict(torso_Joint=yaw, Yaw_Joint=pitch),
                waist_target_rad=target['requested_yaw_rad'], waist_pitch_rad=pitch,
                max_waist_speed_rad_s=None, max_waist_step_rad=None,
                phase_durations_s={}, goal_durations_s=[], actual_duration_s=None, total_actual_duration_s=None,
                relay_time_scale=TIME_SCALE, final_settle_per_goal_s=FINAL_SETTLE_S,
                max_goal_duration_s=max_duration_s, waist_speed_limit_rad_s=WAIST_SPEED_RAD_S,
                control_handover_between_goals=False, seam_source='previous_nominal_command_endpoint',
                requires_each_goal_success_and_stop_recheck=True, smoothness_verified=False)
    if checked['trajectory'] is None:
        return dict(base, status='duration_exceeded', rejection_reason=f'arm_phase_exceeds_{max_duration_s:g}s',
                    rejected_phase_duration_s=checked['actual_duration_s'])
    if any(a['time_from_start'] != b['time_from_start']
           for a, b in zip(retimed_trajectory['points'], checked['trajectory']['points'])):
        raise ValueError('arm input must already be retimed; no arm times are modified here')
    arm = deepcopy(checked['trajectory'])
    arm['joint_names'] = list(PREPARATION_JOINTS)
    for point in arm['points']:
        point['positions'].extend([yaw, pitch])
        point['velocities'] = point['accelerations'] = point['effort'] = []
    arm_duration = _duration(arm)
    waist_lower_bound = abs(target['requested_yaw_rad']-yaw)/WAIST_SPEED_RAD_S + FINAL_SETTLE_S
    if not math.isfinite(waist_lower_bound) or waist_lower_bound > max_duration_s:
        return dict(base, status='duration_exceeded', rejection_reason=f'waist_phase_exceeds_{max_duration_s:g}s',
                    rejected_phase_duration_s=waist_lower_bound)
    merged, step, speed = _append_turn(arm, target['requested_yaw_rad'])
    merged_duration = _duration(merged)
    if merged_duration <= max_duration_s:
        trajectories, durations = [merged], [merged_duration]
        waist_motion = merged_duration-arm_duration
    else:
        waist = deepcopy(arm)
        waist['points'] = [deepcopy(arm['points'][-1])]
        waist['points'][0]['time_from_start'] = dict(sec=0, nanosec=0)
        waist, step, speed = _append_turn(waist, target['requested_yaw_rad'])
        waist_duration = _duration(waist)
        if waist_duration > max_duration_s:
            return dict(base, status='duration_exceeded', rejection_reason=f'waist_phase_exceeds_{max_duration_s:g}s',
                        rejected_phase_duration_s=waist_duration)
        trajectories, durations = [arm, waist], [arm_duration, waist_duration]
        waist_motion = waist_duration-FINAL_SETTLE_S
        base['split_reason'] = f'combined_duration_exceeds_{max_duration_s:g}s_at_arm_waist_boundary'
    return dict(base, status='prepared', trajectories=trajectories,
                trajectory=trajectories[0] if len(trajectories) == 1 else None,
                timing_valid=True, fits_backend_duration=True,
                actual_duration_s=sum(durations), total_actual_duration_s=sum(durations),
                goal_durations_s=durations, merged_actual_duration_s=merged_duration,
                phase_durations_s=dict(arm=arm_duration-FINAL_SETTLE_S, waist=waist_motion),
                max_waist_step_rad=step, max_waist_speed_rad_s=speed,
                max_arm_speed_rad_s=checked['max_segment_speed_rad_s'])
