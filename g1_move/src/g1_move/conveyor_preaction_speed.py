"""Pure speed scaling for the prepared first-step arm/waist trajectories.

Positions, goal boundaries and the relay's three-second holds are preserved.
Only motion timestamps are compressed. This does not authorize execution or
alter the timing of grasping, and makes no acceleration-continuity claim.
"""
from copy import deepcopy
import math

from .conveyor_real_preaction import PREPARATION_JOINTS, WAIST_SPEED_RAD_S
from .conveyor_real_timing import (
    BACKEND_INCREMENT_RAD, FINAL_SETTLE_S, PREPARATION_MAX_DURATION_S,
    SESSION_SPEED_RAD_S, TIME_SCALE, _raw_time, _relay_time, _segment_metrics,
)


_NS = 1_000_000_000
_ROUNDING_ATTEMPTS = 128
_WRIST_ROLL = PREPARATION_JOINTS.index('left_wrist_roll_joint')
_WRIST_ROLL_SPEED_RAD_S = .24


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(label+' must be a finite number')
    return float(value)


def _metrics(before, after, start_ns, end_ns):
    """Measure both groups on exactly the subdivisions the nine-axis relay uses."""
    step, _, count = _segment_metrics(before, after, start_ns, end_ns)
    arm_speed = waist_speed = wrist_speed = 0.
    previous, previous_ns = before, start_ns
    for index in range(1, count+1):
        ratio = index/float(count)
        current = after if index == count else [a+(b-a)*ratio for a, b in zip(before, after)]
        current_ns = start_ns+((end_ns-start_ns)*index)//count
        dt = float(current_ns)*1e-9-float(previous_ns)*1e-9
        if dt <= 0:
            raise ValueError('relay subdivisions collapse at backend precision')
        arm_speed = max(arm_speed, max(abs(b-a)/dt for a, b in zip(previous[:7], current[:7])))
        waist_speed = max(waist_speed, max(abs(b-a)/dt for a, b in zip(previous[7:], current[7:])))
        wrist_speed = max(wrist_speed, abs(current[_WRIST_ROLL]-previous[_WRIST_ROLL])/dt)
        previous, previous_ns = current, current_ns
    return step, arm_speed, waist_speed, wrist_speed


def _validate_goal(trajectory):
    if not isinstance(trajectory, dict) or trajectory.get('joint_names') != PREPARATION_JOINTS:
        raise ValueError('exact ordered left-arm and waist nine-joint trajectory is required')
    points = trajectory.get('points')
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError('prepared trajectory requires at least two points')
    raw_times = []
    for point in points:
        if not isinstance(point, dict):
            raise ValueError('trajectory point must be an object')
        for field in ('positions', 'velocities', 'accelerations', 'effort'):
            values = point.get(field, None if field == 'positions' else [])
            if (not isinstance(values, list)
                    or (len(values) != 9 and (field == 'positions' or values))
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                raise ValueError(field+' must contain nine finite values, or be empty when optional')
        raw_times.append(_raw_time(point))
    if raw_times[0] != 0:
        raise ValueError('prepared goal must start at zero time')
    if any(b <= a for a, b in zip(raw_times, raw_times[1:])):
        raise ValueError('prepared raw timestamps must strictly increase')
    relay_times = [_relay_time(t) for t in raw_times]
    for before, after, start, end in zip(points, points[1:], relay_times, relay_times[1:]):
        delta_arm = max(abs(b-a) for a, b in zip(before['positions'][:7], after['positions'][:7]))
        delta_waist = max(abs(b-a) for a, b in zip(before['positions'][7:], after['positions'][7:]))
        dt = float(end)*1e-9-float(start)*1e-9
        if (dt <= 0 or not math.isfinite(delta_arm+delta_waist)
                or delta_arm/dt > SESSION_SPEED_RAD_S or delta_waist/dt > WAIST_SPEED_RAD_S):
            raise ValueError('baseline must already satisfy the original preaction speed limits')
        step, arm_speed, waist_speed, _ = _metrics(before['positions'], after['positions'], start, end)
        if step > BACKEND_INCREMENT_RAD or arm_speed > SESSION_SPEED_RAD_S or waist_speed > WAIST_SPEED_RAD_S:
            raise ValueError('baseline violates preaction limits after actual relay subdivision')
    return raw_times, relay_times


def scale_preaction_timing(timing, speed_scale=1.0):
    """Return a separately owned prepared timing with 1..2x movement speed.

    The arm and waist use the requested scale; fast wrist-roll segments receive
    just enough time to satisfy their separate bidirectional command limit.
    Each emitted interval is rounded upward against the unchanged relay's two
    integer conversions. Its actual subdivisions are checked against the scaled
    arm/waist limits, including backend float-second arithmetic. No global
    retimer is called afterward, and no position or fixed settle is changed.
    """
    scale = _number(speed_scale, 'preaction speed scale')
    if not 1. <= scale <= 2.:
        raise ValueError('preaction speed scale must be within 1..2')
    if not isinstance(timing, dict) or timing.get('timing_valid') is not True:
        raise ValueError('valid baseline prepared timing is required')
    if timing.get('preaction_speed_scale', 1.) != 1.:
        raise ValueError('preaction speed scaling must be applied once to baseline timing')
    trajectories = timing.get('trajectories')
    if not isinstance(trajectories, list) or not trajectories:
        raise ValueError('prepared timing must contain trajectories')
    if (_number(timing.get('relay_time_scale', TIME_SCALE), 'relay time scale') != TIME_SCALE
            or _number(timing.get('final_settle_per_goal_s', FINAL_SETTLE_S), 'relay settle') != FINAL_SETTLE_S):
        raise ValueError('prepared timing must use the unchanged relay scale and settle')
    max_duration = _number(timing.get('max_goal_duration_s', PREPARATION_MAX_DURATION_S), 'goal duration limit')
    if not 0 < max_duration <= PREPARATION_MAX_DURATION_S:
        raise ValueError('prepared goal duration limit must be within 0..120 seconds')
    phases = timing.get('phase_durations_s', {})
    if not isinstance(phases, dict) or any(_number(value, 'phase duration') < 0 for value in phases.values()):
        raise ValueError('phase durations must be nonnegative finite numbers')

    checked = [_validate_goal(trajectory) for trajectory in trajectories]
    for before, after in zip(trajectories, trajectories[1:]):
        if before['points'][-1]['positions'] != after['points'][0]['positions']:
            raise ValueError('split prepared goals must preserve their exact nominal command seam')
    baseline_goal_durations = [relay[-1]*1e-9+FINAL_SETTLE_S for _, relay in checked]
    if any(duration > max_duration for duration in baseline_goal_durations):
        raise ValueError('baseline prepared goal exceeds its selected duration budget')

    result = deepcopy(timing)
    arm_limit, waist_limit = SESSION_SPEED_RAD_S*scale, WAIST_SPEED_RAD_S*scale
    wrist_limit = min(arm_limit, _WRIST_ROLL_SPEED_RAD_S)
    max_arm_speed = max_waist_speed = max_wrist_speed = max_step = max_waist_step = 0.
    wrist_limited_segments = 0
    wrist_added_ns = 0.
    durations = []
    for trajectory, (old_raw, old_relay) in zip(result['trajectories'], checked):
        points = trajectory['points']
        new_raw, new_relay = [0], [0]
        for index, (before, after) in enumerate(zip(points, points[1:]), 1):
            before_positions, after_positions = before['positions'], after['positions']
            wrist_limited = False
            if scale == 1.:
                candidate = old_raw[index]
            else:
                arm_delta = max(abs(b-a) for a, b in zip(before_positions[:7], after_positions[:7]))
                waist_delta = max(abs(b-a) for a, b in zip(before_positions[7:], after_positions[7:]))
                required_ns = max(math.ceil((old_relay[index]-old_relay[index-1])/scale),
                                  math.ceil(arm_delta/arm_limit*_NS), math.ceil(waist_delta/waist_limit*_NS), 1)
                wrist_delta = abs(after_positions[_WRIST_ROLL]-before_positions[_WRIST_ROLL])
                wrist_required_ns = math.ceil(wrist_delta/wrist_limit*_NS)
                wrist_limited = wrist_required_ns > required_ns
                required_ns = max(required_ns, wrist_required_ns)
                candidate = max(new_raw[-1]+1, math.ceil((new_relay[-1]+required_ns)/TIME_SCALE))
                for _ in range(_ROUNDING_ATTEMPTS):
                    relay = _relay_time(candidate)
                    if relay-new_relay[-1] >= required_ns:
                        try:
                            step, arm_speed, waist_speed, wrist_speed = _metrics(
                                before_positions, after_positions, new_relay[-1], relay)
                        except ValueError:
                            pass
                        else:
                            if (step <= BACKEND_INCREMENT_RAD and arm_speed <= arm_limit
                                    and waist_speed <= waist_limit and wrist_speed <= wrist_limit):
                                break
                    candidate += 1
                else:
                    raise ValueError('cannot represent scaled preaction timing within relay precision')
            relay = _relay_time(candidate)
            if wrist_limited:
                wrist_limited_segments += 1
                wrist_added_ns += relay-new_relay[-1]-(old_relay[index]-old_relay[index-1])/scale
            step, arm_speed, waist_speed, wrist_speed = _metrics(
                before_positions, after_positions, new_relay[-1], relay)
            max_wrist_speed = max(max_wrist_speed, wrist_speed)
            max_step, max_arm_speed = max(max_step, step), max(max_arm_speed, arm_speed)
            max_waist_speed = max(max_waist_speed, waist_speed)
            max_waist_step = max(max_waist_step, max(abs(b-a) for a, b in zip(before_positions[7:], after_positions[7:])))
            new_raw.append(candidate)
            new_relay.append(relay)
        if scale != 1.:
            for point, stamp in zip(points, new_raw):
                sec, nanosec = divmod(stamp, _NS)
                point['time_from_start'] = dict(sec=sec, nanosec=nanosec)
                point['velocities'] = []
                point['accelerations'] = []
        durations.append(new_relay[-1]*1e-9+FINAL_SETTLE_S)

    baseline_total, total = sum(baseline_goal_durations), sum(durations)
    holds = len(durations)*FINAL_SETTLE_S
    baseline_movement, movement = baseline_total-holds, total-holds
    phase_durations = {key: value/scale for key, value in phases.items()}
    if wrist_limited_segments and 'arm' in phase_durations:
        phase_durations['arm'] += wrist_added_ns/_NS
    result.update(trajectory=result['trajectories'][0] if len(durations) == 1 else None,
                  goal_durations_s=durations, actual_duration_s=total, total_actual_duration_s=total,
                  merged_actual_duration_s=total-(len(durations)-1)*FINAL_SETTLE_S,
                  phase_durations_s=phase_durations,
                  max_arm_speed_rad_s=max_arm_speed, max_waist_speed_rad_s=max_waist_speed,
                  max_wrist_roll_speed_rad_s=max_wrist_speed, wrist_roll_speed_limit_rad_s=wrist_limit,
                  wrist_roll_limited_segments=wrist_limited_segments, wrist_roll_added_s=wrist_added_ns/_NS,
                  max_step_rad=max_step, max_waist_step_rad=max_waist_step,
                  arm_speed_limit_rad_s=arm_limit, waist_speed_limit_rad_s=waist_limit,
                  preaction_speed_scale=scale, baseline_actual_duration_s=baseline_total,
                  baseline_movement_duration_s=baseline_movement, movement_duration_s=movement,
                  effective_movement_speedup=(baseline_movement/movement if movement else 1.),
                  relay_time_scale=TIME_SCALE, final_settle_per_goal_s=FINAL_SETTLE_S,
                  fits_backend_duration=all(v <= max_duration for v in durations),
                  timing_valid=True, execution_allowed=False, smoothness_verified=False)
    return result
