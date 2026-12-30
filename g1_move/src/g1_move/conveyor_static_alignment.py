"""Pure stopped-target alignment at the existing overhead TCP height.

This policy never requests grasp descent, hand closure, lift or transport.
The caller retains the taught rotation and the existing joint speed limits.
"""
from numbers import Real
import math

import numpy as np


POSITION_TOLERANCE_M = .005
STABLE_DURATION_S = .3
MAX_SAMPLE_GAP_S = .3


def validate_static_alignment_request(*, enabled, operator_static_confirmed, motion,
                                      execution_mode='predictive_topdown', taught_height=True):
    """Validate explicit static-only intent before any device initialization.

    Normal False/False requests keep the old motion validation path. A static
    confirmation with its mode disabled is rejected rather than becoming an
    ordinary grasp, which would permit automatic closure.
    """
    if type(enabled) is not bool or type(operator_static_confirmed) is not bool:
        raise ValueError('Static alignment flags must be explicit booleans')
    if not enabled:
        if operator_static_confirmed:
            raise ValueError('Static-only confirmation cannot fall back to ordinary grasp execution')
        return False
    if operator_static_confirmed is not True:
        raise ValueError('Static alignment requires explicit operator confirmation that the belt is stopped')
    if execution_mode != 'predictive_topdown' or taught_height is not True:
        raise ValueError('Static alignment requires predictive_topdown and an enabled taught pose')
    if not isinstance(motion, dict) or motion.get('mode') != 'manual':
        raise ValueError('Static alignment requires manual zero belt speed')
    speed = motion.get('manual_speed_cm_s')
    if (isinstance(speed, bool) or not isinstance(speed, Real)
            or not math.isfinite(speed) or speed != 0.):
        raise ValueError('Static alignment requires finite manual zero belt speed')
    return True


def _scalar(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or (value <= 0. if positive else value < 0.)):
        raise ValueError(name+' must be finite and '+('positive' if positive else 'nonnegative'))
    return float(value)


def _vector(value, name):
    result = np.asarray(value)
    if result.shape != (3,) or result.dtype.kind not in 'iuf' or not np.isfinite(result).all():
        raise ValueError(name+' must be a finite numeric three-vector')
    return result.astype(float, copy=True)


class StaticAlignmentHold:
    """Raise at current XY, align at a fixed high plane, then await the caller.

    ``target`` uses the existing ``ready/tcp_m/velocity_m_s`` contract. The
    grasp TCP Z is only an anchor: all valid commands stay at Z + overhead.
    Missing visual readiness holds the measured pose and clears readiness.
    No action in this class authorizes hand commands or ends a robot stream.
    """
    def __init__(self, config):
        self.config = config
        if config.vertical_approach is not True:
            raise ValueError('Static alignment requires the taught vertical approach')
        self.overhead_height_m = _scalar(config.overhead_alignment_height_m,
                                        'overhead height', positive=True)
        if self.overhead_height_m < _scalar(config.pregrasp_height_m, 'pregrasp height'):
            raise ValueError('Overhead height must not be below pregrasp height')
        self.orientation_tolerance_rad = _scalar(config.orientation_tolerance_rad,
                                                'orientation tolerance', positive=True)
        self.speed_tolerance_m_s = _scalar(config.relative_speed_tolerance_m_s,
                                          'relative speed tolerance', positive=True)
        self.stage = 'static_alignment_waiting'
        self.stable_elapsed_s = 0.
        self._previous_qualified = False
        self._phase = None
        self._raise_xy = None
        self._target = None

    def _reset_stability(self):
        self.stable_elapsed_s = 0.
        self._previous_qualified = False

    def update(self, dt, tcp_position, tcp_velocity, target, orientation_error_rad):
        dt = _scalar(dt, 'control interval', positive=True)
        if dt > .5:
            raise ValueError('Control interval exceeds the existing 0.5 second guard')
        position = _vector(tcp_position, 'measured TCP position')
        velocity = _vector(tcp_velocity, 'measured TCP velocity')
        orientation_error = _scalar(orientation_error_rad, 'orientation error')
        if not isinstance(target, dict):
            raise ValueError('Static target must be an object')
        if target.get('ready') is not True:
            self._reset_stability()
            self._raise_xy = self._target = None
            self._phase = 'waiting_for_target'
            self.stage = 'static_alignment_waiting'
            return self._result(position, ready=False, reason='target_not_ready')
        goal = _vector(target.get('tcp_m'), 'target TCP position')
        target_velocity = _vector(target.get('velocity_m_s'), 'target velocity')
        if np.linalg.norm(target_velocity) > 1e-9:
            self._reset_stability()
            raise ValueError('Static alignment rejects a moving target')
        if self._target is None or not np.allclose(goal, self._target, atol=1e-9, rtol=0.):
            self._reset_stability()
            self._raise_xy = None
        self._target = goal.copy()
        desired = goal + [0., 0., self.overhead_height_m]
        xy_error = float(np.linalg.norm((position-goal)[:2]))
        z_error = float(position[2]-desired[2])
        speed = float(np.linalg.norm(velocity))
        too_low = z_error < -POSITION_TOLERANCE_M-1e-12
        if too_low:
            if self._phase != 'raising' or self._raise_xy is None:
                self._raise_xy = position[:2].copy()
            desired[:2] = self._raise_xy
            phase = 'raising'
        else:
            self._raise_xy = None
            phase = 'aligning_xy'
        qualified = (not too_low and xy_error <= POSITION_TOLERANCE_M+1e-12
                     and abs(z_error) <= POSITION_TOLERANCE_M+1e-12
                     and orientation_error <= self.orientation_tolerance_rad
                     and speed <= self.speed_tolerance_m_s)
        if qualified:
            if self._previous_qualified and dt <= MAX_SAMPLE_GAP_S+1e-12:
                self.stable_elapsed_s += dt
            else:
                self.stable_elapsed_s = 0.
            self._previous_qualified = True
            ready = self.stable_elapsed_s >= STABLE_DURATION_S-1e-12
            phase = 'holding' if ready else 'settling'
            self.stage = 'static_alignment_ready' if ready else 'static_alignment_settling'
        else:
            self._reset_stability()
            ready = False
            self.stage = 'static_aligning'
        self._phase = phase
        reason = ('stable_high_alignment' if ready else 'waiting_for_stable_high_alignment')
        return self._result(desired, ready=ready, reason=reason,
            xy_error_m=xy_error, height_error_m=z_error,
            rotation_error_rad=orientation_error, measured_speed_m_s=speed,
            overhead_target_z_m=float(goal[2]+self.overhead_height_m))

    def _result(self, position, *, ready, reason, **evidence):
        return dict(stage=self.stage, position_m=np.asarray(position).copy(),
            velocity_m_s=np.zeros(3), close_now=False, ready=ready, hold_ready=ready,
            approach_phase=self._phase, overhead_alignment_phase=self._phase,
            stable_elapsed_s=self.stable_elapsed_s, required_stable_s=STABLE_DURATION_S,
            reason=reason, physical_grasp_verified=False, **evidence)
