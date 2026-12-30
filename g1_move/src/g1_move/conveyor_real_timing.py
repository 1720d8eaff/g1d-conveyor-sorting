"""Offline time-only retiming for the predecessor's left-arm action relay.

The existing relay multiplies raw ROS timestamps by 5.4, subdivides position
steps above 0.08 rad linearly, and appends a 3 s duplicate endpoint. Its backend
uses piecewise-linear positions, ignores point derivatives after checking their
shape, and bounds duration at 60 s, steps at 0.12 rad and speed at 0.35 rad/s.
This module additionally respects the current session's 0.15 rad/s arm limit.

No acceleration bound or acceleration-continuous interpolator exists on that
route. Original derivatives are retained as provenance, not reused as claimed
derivatives of the retimed path. Timing validity never authorizes execution or
checks measured entry, collision geometry, controller state, or physical motion.
"""
from copy import deepcopy
import math

from .joints import LEFT_JOINTS


TIME_SCALE = 5.4
FINAL_SETTLE_S = 3.
MAX_DURATION_S = 60.
PREPARATION_MAX_DURATION_S = 120.
SESSION_SPEED_RAD_S = .15
RESAMPLE_INCREMENT_RAD = .08
BACKEND_INCREMENT_RAD = .12
_NS = 1_000_000_000


def _raw_time(point):
    stamp = point.get('time_from_start')
    if (not isinstance(stamp, dict) or type(stamp.get('sec')) is not int
            or type(stamp.get('nanosec')) is not int
            or not 0 <= stamp['sec'] <= 2_147_483_647
            or not 0 <= stamp['nanosec'] < _NS):
        raise ValueError('time_from_start must be a nonnegative integer ROS duration')
    return stamp['sec'] * _NS + stamp['nanosec']


def _relay_time(raw_ns):
    # Match the relay's two int conversions, including float multiplication.
    sec, nanosec = divmod(raw_ns, _NS)
    if sec > 2_147_483_647:
        raise ValueError('retimed duration exceeds the ROS duration range')
    return int(int(sec * 1e9 + nanosec) * TIME_SCALE)


def _segment_metrics(before, after, before_ns, after_ns):
    """Match relay subdivision and backend float-second linear interpolation."""
    delta = max(abs(b - a) for a, b in zip(before, after))
    count = max(1, math.ceil(delta / RESAMPLE_INCREMENT_RAD))
    segment_ns = after_ns - before_ns
    if segment_ns < count:
        raise ValueError('insufficient nanosecond resolution for relay subdivision')
    max_step = max_speed = 0.
    previous, previous_ns = before, before_ns
    for index in range(1, count + 1):
        ratio = index / float(count)
        current = after if index == count else [a + (b - a) * ratio for a, b in zip(before, after)]
        current_ns = before_ns + (segment_ns * index) // count
        # Backend converts each absolute timestamp to float seconds first.
        dt = float(current_ns) * 1e-9 - float(previous_ns) * 1e-9
        if dt <= 0:
            raise ValueError('relay timestamps collapse at backend precision')
        step = max(abs(b - a) for a, b in zip(previous, current))
        max_step, max_speed = max(max_step, step), max(max_speed, step / dt)
        previous, previous_ns = current, current_ns
    return max_step, max_speed, count


def retime_left_arm_trajectory(trajectory, *, max_duration_s=MAX_DURATION_S):
    """Return a new raw ROS-like trajectory for the unchanged 5.4x relay.

    Invalid inputs raise ValueError. A duration failure returns diagnostic
    timing with trajectory=None; no shortened alternative or split goal is
    produced. The first point must be time zero: this pure function has no
    measured pose from which to establish a nonzero-time entry segment.
    """
    if (type(max_duration_s) not in (int, float) or not math.isfinite(max_duration_s)
            or not 0 < max_duration_s <= PREPARATION_MAX_DURATION_S):
        raise ValueError('trajectory duration budget must be within 0..120 seconds')
    if not isinstance(trajectory, dict) or trajectory.get('joint_names') != LEFT_JOINTS:
        raise ValueError('exact ordered left-arm seven-joint trajectory is required')
    points = trajectory.get('points')
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError('trajectory needs at least two points')
    times = []
    for point in points:
        if not isinstance(point, dict):
            raise ValueError('trajectory point must be an object')
        for field in ('positions', 'velocities', 'accelerations', 'effort'):
            values = point.get(field, [] if field != 'positions' else None)
            if (not isinstance(values, list)
                    or (len(values) != 7 and (field == 'positions' or values))
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
                raise ValueError(f'{field} must contain seven finite numbers, or be empty when optional')
        stamp = _raw_time(point)
        if times and stamp <= times[-1]:
            raise ValueError('raw timestamps must strictly increase')
        times.append(stamp)
    if times[0] != 0:
        raise ValueError('first point must have zero time; measured entry is outside this function')

    original_relay = [_relay_time(stamp) for stamp in times]
    raw_times, relay_times = [0], [0]
    raw_max_step = max_step = max_speed = 0.
    relay_point_count = 2  # The unchanged first point and the relay's final hold.
    for index, (before, after) in enumerate(zip(points, points[1:]), 1):
        delta = max(abs(b - a) for a, b in zip(before['positions'], after['positions']))
        minimum_ns = delta / SESSION_SPEED_RAD_S * _NS
        if not math.isfinite(minimum_ns):
            raise ValueError('nonfinite derived segment duration')
        required_ns = max(original_relay[index] - original_relay[index - 1], math.ceil(minimum_ns))
        candidate = max(raw_times[-1] + times[index] - times[index - 1],
                        math.ceil((relay_times[-1] + required_ns) / TIME_SCALE))
        while _relay_time(candidate) - relay_times[-1] < required_ns:
            candidate += 1
        # Only candidates within the selected budget need subdivision verification.
        # An already-overlong path cannot be repaired by adding more time.
        if _relay_time(candidate) + int(FINAL_SETTLE_S * _NS) <= int(max_duration_s * _NS):
            while True:
                step, speed, count = _segment_metrics(
                    before['positions'], after['positions'], relay_times[-1], _relay_time(candidate))
                if speed <= SESSION_SPEED_RAD_S:
                    break
                candidate += 1  # Never round a required interval downward.
            max_step, max_speed = max(max_step, step), max(max_speed, speed)
            relay_point_count += count
        raw_times.append(candidate)
        relay_times.append(_relay_time(candidate))
        raw_max_step = max(raw_max_step, delta)

    final_ns = relay_times[-1] + int(FINAL_SETTLE_S * _NS)
    actual_duration = float(final_ns) * 1e-9
    fits = actual_duration <= max_duration_s
    timing_valid = fits and max_speed <= SESSION_SPEED_RAD_S and max_step <= BACKEND_INCREMENT_RAD
    output = deepcopy(trajectory) if timing_valid else None
    if output is not None:
        for point, stamp in zip(output['points'], raw_times):
            sec, nanosec = divmod(stamp, _NS)
            point['time_from_start'] = dict(sec=sec, nanosec=nanosec)
            point['velocities'] = []
            point['accelerations'] = []
    return dict(
        status='retimed' if timing_valid else 'duration_exceeded' if not fits else 'timing_rejected',
        trajectory=output, actual_duration_s=actual_duration,
        original_actual_duration_s=float(original_relay[-1] + int(FINAL_SETTLE_S * _NS)) * 1e-9,
        max_segment_speed_rad_s=max_speed if fits else None,
        max_step_rad=max_step if fits else None, raw_max_step_rad=raw_max_step,
        relay_point_count=relay_point_count if fits else None,
        fits_backend_duration=fits, timing_valid=timing_valid, execution_allowed=False,
        relay_time_scale=TIME_SCALE, final_settle_s=FINAL_SETTLE_S,
        session_speed_limit_rad_s=SESSION_SPEED_RAD_S, max_duration_s=max_duration_s,
        backend_interpolation='piecewise_linear_positions',
        backend_acceleration_limit_rad_s2=None, smoothness_verified=False,
        source_derivatives=[{field: deepcopy(point.get(field, []))
                             for field in ('velocities', 'accelerations')} for point in points],
        derivative_note='Original raw planner derivatives retained only as provenance; retimed output clears them. No acceleration continuity claim.',
    )
