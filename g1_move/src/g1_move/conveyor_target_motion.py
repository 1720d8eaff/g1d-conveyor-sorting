"""Explicit target speed selection; observations remain measured and immutable."""
from copy import deepcopy
import math

import numpy as np

from .vision_constant_velocity import StableMotionHistory


_MANUAL_DIRECTIONS = {
    'robot_left': (0., 1., 0.), 'robot_right': (0., -1., 0.),
    'robot_forward': (1., 0., 0.), 'robot_backward': (-1., 0., 0.),
}


def manual_direction_vector(direction):
    """User-selected unit vector in fixed AGV_link, independent of waist yaw."""
    if direction is None:
        return None
    if not isinstance(direction, str) or direction not in _MANUAL_DIRECTIONS:
        raise ValueError('移动方向请选择机器人基座的左、右、前或后')
    return np.array(_MANUAL_DIRECTIONS[direction], dtype=float)


def normalize_motion_settings(value=None):
    if value is None:
        return dict(mode='vision', manual_speed_cm_s=4.)
    if (not isinstance(value, dict) or not {'mode', 'manual_speed_cm_s'} <= set(value)
            or set(value)-{'mode', 'manual_speed_cm_s', 'manual_direction'}):
        raise ValueError('速度设置需要 mode 和 manual_speed_cm_s')
    speed = value['manual_speed_cm_s']
    if (value['mode'] not in ('manual', 'vision') or type(speed) not in (int, float)
            or not math.isfinite(speed) or not 0 <= speed <= 20):
        raise ValueError('预测速度应为 0～20 cm/s；来源请选择手动或视觉')
    result = dict(mode=value['mode'], manual_speed_cm_s=float(speed))
    if 'manual_direction' in value:
        direction = value['manual_direction']
        manual_direction_vector(direction)
        if value['mode'] == 'manual' and speed > 0 and direction is None:
            raise ValueError('方块速度大于 0 时，请选择机器人基座移动方向')
        result['manual_direction'] = direction
    return result


class ConveyorMotionHistory(StableMotionHistory):
    """Explicit base velocity, legacy observed direction, or visual fitting.

    Manual selection never replaces measured samples or their timestamps.
    Explicit direction uses three confirmed positions; older settings retain
    visual direction fitting. Visual disagreement remains visible uncertainty.
    """
    def __init__(self, *, motion_settings=None, **kwargs):
        self.motion_settings = normalize_motion_settings(motion_settings)
        super().__init__(**kwargs)

    def visual_fit(self):
        return super()._fit()

    @property
    def _explicit_manual(self):
        return self.motion_settings['mode'] == 'manual' and 'manual_direction' in self.motion_settings

    def observe(self, timestamp_s, position):
        timestamp_s, position = self._timestamp(timestamp_s), self._position(position)
        if self._explicit_manual and self._samples:
            dt = timestamp_s-self._samples[-1][0]
            if dt > 0 and np.linalg.norm((position-self._samples[-1][1])[:2]) > .04+.2*dt:
                self.clear()
        return super().observe(timestamp_s, position)

    def accepts(self, timestamp_s, position):
        """Gate measured samples against measured motion, never the manual knob."""
        timestamp_s, position = self._timestamp(timestamp_s), self._position(position)
        if self._samples and timestamp_s <= self._samples[-1][0]:
            return False
        if self._explicit_manual:
            return True
        fit, _ = self.visual_fit()
        if fit is None or not self._samples:
            return True
        horizon = timestamp_s-self._samples[-1][0]
        if horizon > self.config.max_prediction_horizon_s+1e-9:
            return True
        estimate, covariance = StableMotionHistory._estimate(self, fit, horizon)
        innovation = covariance+fit['noise']
        radius = math.sqrt(max(0., float(np.linalg.eigvalsh(innovation)[-1]))*self.config.position_chi2_99)
        bound = min(self.config.observation_gate_ceiling_m,
                    max(self.config.observation_gate_floor_m, radius))
        return bool(np.linalg.norm(position-estimate) <= bound)

    def _fit(self):
        original, reason = self.visual_fit()
        if self._explicit_manual:
            # Explicit speed/direction needs position confirmation only. Keep
            # the visual fit independent as a diagnostic, not an authority.
            if len(self._samples) < 3:
                return None, 'three_valid_locations_required'
            span = self._samples[-1][0]-self._samples[0][0]
            if span < .35-1e-9:
                return None, 'insufficient_observation_span'
            direction = manual_direction_vector(self.motion_settings['manual_direction'])
            velocity = (np.zeros(3) if direction is None else
                        direction*self.motion_settings['manual_speed_cm_s']/100.)
            fit = dict(coefficients=np.vstack((self._samples[-1][1], velocity)),
                noise=np.eye(3)*self.config.measurement_std_m**2,
                information_inverse=np.diag([1., 0.]), velocity_source='manual',
                fit_rms_m=None, half_velocity_difference_m_s=None,
                reliable_observations=len(self._samples), observation_span_s=span)
            if original is not None:
                fit.update(visual_velocity_m_s=original['coefficients'][1].copy(),
                    manual_velocity_difference_m_s=velocity-original['coefficients'][1],
                    fit_rms_m=original['fit_rms_m'],
                    half_velocity_difference_m_s=original['half_velocity_difference_m_s'])
            return fit, None
        if original is None:
            return None, reason
        fit = deepcopy(original)
        visual = fit['coefficients'][1].copy()
        fit.update(visual_velocity_m_s=visual, velocity_source=self.motion_settings['mode'])
        if self.motion_settings['mode'] == 'manual':
            speed = self.motion_settings['manual_speed_cm_s']/100.
            magnitude = float(np.linalg.norm(visual))
            if speed > 0 and magnitude <= .003:
                return None, 'waiting_for_visual_motion_direction'
            chosen = visual*(speed/magnitude) if speed > 0 else np.zeros(3)
            fit['coefficients'][1] = chosen
            fit['manual_velocity_difference_m_s'] = chosen-visual
        return fit, None

    def _estimate(self, fit, horizon):
        estimate, covariance = super()._estimate(fit, horizon)
        difference = fit.get('manual_velocity_difference_m_s')
        if difference is not None:
            covariance = covariance+np.outer(difference, difference)*horizon**2
        return estimate, covariance
