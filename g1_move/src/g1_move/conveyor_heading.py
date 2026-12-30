"""Horizontal target bearing mapped through an actual URDF revolute joint."""
import math

import numpy as np


def _cross2(a, b):
    return float(a[0]*b[1]-a[1]*b[0])


def _angle(value):
    return math.atan2(math.sin(value), math.cos(value))


def waist_heading_target(T_base_joint_zero, axis_joint, target_agv_m, velocity_agv_m_s,
                         current_joint_rad, lower, upper):
    """Face horizontal target bearing using torso +X, not AGV angle as q.

    The supplied transform ends at the joint origin before its own rotation;
    it includes every upstream fixed rotation and the held pitch. Target
    bearing rate is (x*vy-y*vx)/r² about that origin. Its joint-space rate is
    divided by the projected-forward heading derivative, including axis sign.
    """
    transform = np.asarray(T_base_joint_zero, dtype=float)
    axis = np.asarray(axis_joint, dtype=float)
    target, velocity = np.asarray(target_agv_m, dtype=float), np.asarray(velocity_agv_m_s, dtype=float)
    scalars = (current_joint_rad, lower, upper)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0., 0., 0., 1.], atol=1e-9)
            or not np.allclose(transform[:3, :3].T@transform[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-7)
            or axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9
            or target.shape != (3,) or velocity.shape != (3,)
            or not np.isfinite(target).all() or not np.isfinite(velocity).all()
            or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number))
                   or not math.isfinite(v) for v in scalars)
            or lower >= upper or not lower-1e-7 <= current_joint_rad <= upper+1e-7):
        raise ValueError('Invalid URDF waist heading input')
    axis = axis/np.linalg.norm(axis)
    relative = target-transform[:3, 3]
    radius2 = float(relative[:2]@relative[:2])
    if radius2 < 1e-8:
        raise ValueError('Horizontal target bearing is undefined at the waist origin')
    bearing = math.atan2(relative[1], relative[0])
    bearing_rate = _cross2(relative, velocity)/radius2
    forward = np.array([1., 0., 0.])
    parallel = axis*float(axis@forward)
    rotation = transform[:3, :3]
    u, w, k = rotation@(forward-parallel), rotation@np.cross(axis, forward), rotation@parallel

    def pose(q):
        return u*math.cos(q)+w*math.sin(q)+k

    def roots(a, b, c):
        magnitude = math.hypot(a, b)
        if magnitude < 1e-12 or abs(c) > magnitude+1e-10:
            return []
        phase = math.atan2(b, a)
        offset = math.acos(float(np.clip(-c/magnitude, -1., 1.)))
        values = []
        for root in (phase-offset, phase+offset):
            first = math.ceil((lower-root)/(2*math.pi)-1e-10)
            last = math.floor((upper-root)/(2*math.pi)+1e-10)
            values.extend(float(np.clip(root+2*math.pi*n, lower, upper)) for n in range(first, last+1))
        return values

    # Exact bearing roots plus limit endpoints and heading extrema cover the
    # bounded joint interval, including tilted or sign-reversed joint axes.
    candidates = [float(lower), float(upper), float(np.clip(current_joint_rad, lower, upper))]
    candidates += roots(_cross2(relative, u), _cross2(relative, w), _cross2(relative, k))
    candidates += roots(_cross2(k, w), -_cross2(k, u), _cross2(u, w))
    valid = []
    for q in candidates:
        direction = pose(q)
        if float(direction[:2]@direction[:2]) <= 1e-10:
            continue
        actual = math.atan2(direction[1], direction[0])
        error = _angle(bearing-actual)
        valid.append((round(abs(error), 10), abs(q-current_joint_rad), q, error, actual, direction))
    if not valid:
        raise ValueError('Torso forward axis has no horizontal projection')
    _, _, goal, error, actual_heading, direction = min(valid, key=lambda row: row[:2])
    derivative = -u*math.sin(goal)+w*math.cos(goal)
    heading_jacobian = _cross2(direction, derivative)/float(direction[:2]@direction[:2])
    controllable = abs(heading_jacobian) > 1e-8
    limited = abs(error) > 1e-6
    return dict(source='urdf_joint_heading', frame_id='AGV_link', joint_name='torso_Joint',
        joint_origin_agv_m=transform[:3, 3].tolist(), axis_agv=(rotation@axis).tolist(),
        target_joint_rad=float(goal), target_bearing_rad=bearing,
        target_bearing_velocity_rad_s=bearing_rate,
        joint_feedforward_rad_s=bearing_rate/heading_jacobian if controllable and not limited else 0.,
        heading_jacobian=float(heading_jacobian), heading_controllable=controllable,
        achievable_heading_rad=actual_heading, residual_heading_error_rad=error,
        heading_limited=limited, target_distance_horizontal_m=math.sqrt(radius2))
