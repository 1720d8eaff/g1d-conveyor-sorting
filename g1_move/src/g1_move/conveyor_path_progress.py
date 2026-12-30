"""Coordinate joint-path requests against the existing writer's progress.

This bounds the requested lookahead; it does not guarantee physical PD tracking
or replace the caller's measured-state and collision checks.
"""
import math
from numbers import Real

import numpy as np


def bounded_path_waypoint(origin, waypoint, command, max_lookahead_rad=.02):
    """Return one common path progress, limited by the slowest moving joint.

    Zero-travel joints retain their waypoint values and do not constrain the
    progress. The result stays on the original segment with its endpoint intact.
    """
    if (isinstance(max_lookahead_rad, (bool, np.bool_))
            or not isinstance(max_lookahead_rad, Real)
            or not math.isfinite(max_lookahead_rad) or max_lookahead_rad <= 0.):
        raise ValueError('Path lookahead must be a positive finite angle')
    try:
        origin, waypoint, command = [np.asarray(value, dtype=float)
                                     for value in (origin, waypoint, command)]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Path positions must be finite vectors') from exc
    if (origin.ndim != 1 or origin.size == 0
            or waypoint.shape != origin.shape or command.shape != origin.shape
            or not all(np.isfinite(value).all() for value in (origin, waypoint, command))):
        raise ValueError('Path positions must be equal-sized nonempty finite vectors')
    with np.errstate(over='ignore', invalid='ignore'):
        direction, advanced = waypoint-origin, command-origin
    if not np.isfinite(direction).all() or not np.isfinite(advanced).all():
        raise ValueError('Path displacement must remain finite')
    moving = direction != 0.
    if not np.any(moving):
        return waypoint.copy()
    # Compare signed progress, so reversed joints follow the same path fraction.
    with np.errstate(over='ignore'):
        progress = np.min((advanced[moving]*np.sign(direction[moving])+max_lookahead_rad)
                          /np.abs(direction[moving]))
    return origin+float(np.clip(progress, 0., 1.))*direction
