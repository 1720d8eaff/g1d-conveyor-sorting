"""Bounded constant-velocity predictions from reliable, fixed-frame observations.

This numerical model has no camera or robot IO. Its uncertainty is an explicit
model assumption, not measured accuracy. Missing observations never become
measurements and querying the model cannot improve its confidence. Positions
retain the caller's camera frame; a moving camera needs pose compensation
before this model can describe conveyor motion in a fixed reference frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class StableMotionConfig:
    window_s: float = 3.0
    min_observations: int = 8
    min_span_s: float = 1.2
    max_prediction_horizon_s: float = 2.0
    max_prediction_radius_m: float = 0.025
    measurement_std_m: float = 0.003
    max_fit_rms_m: float = 0.006
    max_half_velocity_difference_m_s: float = 0.015
    max_speed_m_s: float = 0.30
    acceleration_std_m_s2: float = 0.002
    observation_gate_floor_m: float = 0.012
    observation_gate_ceiling_m: float = 0.030
    max_outlier_fraction: float = 0.20
    position_chi2_99: float = 11.344866730144373


class StableMotionHistory:
    """Fit a stable velocity, then coast for at most two seconds by default.

    ``observe`` returns False for an innovation outlier against a mature fit;
    rejected observations do not modify history or its reference timestamp.
    ``accepts`` and ``predict`` are read-only. Timestamp units are seconds in
    one source clock, and accepted observations must be strictly increasing.
    """

    def __init__(self, config: StableMotionConfig | None = None, **overrides):
        if config is not None and overrides:
            raise ValueError("Use either config or keyword overrides, not both.")
        self.config = config or StableMotionConfig(**overrides)
        for name in self.config.__dataclass_fields__:
            value = getattr(self.config, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number.")
        if not isinstance(self.config.min_observations, int) or self.config.min_observations < 8:
            raise ValueError("min_observations must be an integer of at least eight.")
        if self.config.min_span_s > self.config.window_s:
            raise ValueError("min_span_s cannot exceed window_s.")
        if self.config.max_outlier_fraction >= 0.5:
            raise ValueError("max_outlier_fraction must be less than one half.")
        if self.config.observation_gate_floor_m > self.config.observation_gate_ceiling_m:
            raise ValueError("Observation gate floor cannot exceed its ceiling.")
        self.clear()

    def clear(self):
        self._samples = deque()

    @staticmethod
    def _timestamp(value):
        if isinstance(value, bool):
            raise ValueError("Timestamp must be finite source-clock seconds.")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Timestamp must be finite source-clock seconds.") from exc
        if not math.isfinite(value):
            raise ValueError("Timestamp must be finite source-clock seconds.")
        return value

    @staticmethod
    def _position(value):
        try:
            value = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Position must contain three finite coordinates.") from exc
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("Position must contain three finite coordinates.")
        return value

    @property
    def last_observed_timestamp_s(self):
        return self._samples[-1][0] if self._samples else None

    @property
    def observation_count(self):
        return len(self._samples)

    def observe(self, timestamp_s, position):
        timestamp_s, position = self._timestamp(timestamp_s), self._position(position)
        if self._samples and timestamp_s <= self._samples[-1][0]:
            raise ValueError("Accepted observations need strictly increasing source timestamps.")
        if not self.accepts(timestamp_s, position):
            return False
        # An observation beyond the bounded coast starts a fresh learning period.
        if self._samples and timestamp_s-self._samples[-1][0] > self.config.max_prediction_horizon_s:
            self.clear()
        self._samples.append((timestamp_s, position.copy()))
        while self._samples and timestamp_s-self._samples[0][0] > self.config.window_s+1e-9:
            self._samples.popleft()
        return True

    def _fit(self):
        cfg = self.config
        count = len(self._samples)
        if count < cfg.min_observations:
            return None, 'insufficient_reliable_observations'
        times = np.array([item[0] for item in self._samples])
        if times[-1]-times[0] < cfg.min_span_s-1e-9:
            return None, 'insufficient_observation_span'
        positions = np.array([item[1] for item in self._samples])
        times = times-times[-1]
        design = np.column_stack((np.ones(count), times))
        keep = np.ones(count, dtype=bool)
        # Iterated trimmed regression rejects isolated reflections during initial
        # learning. A mature fit additionally gates new observations before entry.
        for _ in range(4):
            if keep.sum() < cfg.min_observations:
                return None, 'insufficient_reliable_observations'
            coefficients = np.linalg.lstsq(design[keep], positions[keep], rcond=None)[0]
            residual_norm = np.linalg.norm(positions-design @ coefficients, axis=1)
            median = float(np.median(residual_norm[keep]))
            mad = float(np.median(np.abs(residual_norm[keep]-median)))
            cutoff = max(2*cfg.max_fit_rms_m, median+3.5*1.4826*mad)
            revised = residual_norm <= cutoff
            if np.array_equal(revised, keep):
                break
            keep = revised
        if 1-float(keep.mean()) > cfg.max_outlier_fraction+1e-9:
            return None, 'too_many_inconsistent_observations'
        if keep.sum() < cfg.min_observations:
            return None, 'insufficient_reliable_observations'
        if not keep[-1]:
            # Do not let an excluded latest point reset the age of the fit.
            return None, 'latest_observation_not_reliable'
        selected_times, selected_design, selected_positions = times[keep], design[keep], positions[keep]
        if selected_times[-1]-selected_times[0] < cfg.min_span_s-1e-9:
            return None, 'insufficient_observation_span'
        coefficients = np.linalg.lstsq(selected_design, selected_positions, rcond=None)[0]
        residual = selected_positions-selected_design @ coefficients
        rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        if rms > cfg.max_fit_rms_m:
            return None, 'non_constant_motion_residual'
        half = len(selected_times)//2
        early_velocity = np.linalg.lstsq(selected_design[:half], selected_positions[:half], rcond=None)[0][1]
        late_velocity = np.linalg.lstsq(selected_design[half:], selected_positions[half:], rcond=None)[0][1]
        velocity_difference = float(np.linalg.norm(late_velocity-early_velocity))
        if velocity_difference > cfg.max_half_velocity_difference_m_s:
            return None, 'non_constant_velocity'
        if np.linalg.norm(coefficients[1]) > cfg.max_speed_m_s:
            return None, 'estimated_speed_exceeded'
        # The floor describes assumed observation noise; a perfect synthetic
        # line must not imply zero velocity or prediction uncertainty.
        noise = residual.T @ residual/max(1, len(residual)-2)+np.eye(3)*cfg.measurement_std_m**2
        information_inverse = np.linalg.inv(selected_design.T @ selected_design)
        return dict(coefficients=coefficients, noise=noise, information_inverse=information_inverse,
                    fit_rms_m=rms, half_velocity_difference_m_s=velocity_difference,
                    reliable_observations=int(keep.sum()), observation_span_s=float(selected_times[-1]-selected_times[0])), None

    def ready(self):
        """Whether history supports stable velocity; not execution permission."""
        return self._fit()[0] is not None

    def accepts(self, timestamp_s, position):
        timestamp_s, position = self._timestamp(timestamp_s), self._position(position)
        if self._samples and timestamp_s <= self._samples[-1][0]:
            return False
        fit, _ = self._fit()
        if fit is None or not self._samples:
            return True
        horizon = timestamp_s-self._samples[-1][0]
        if horizon > self.config.max_prediction_horizon_s+1e-9:
            return True  # identity/lifetime policy belongs to the owning tracker
        estimate, covariance = self._estimate(fit, horizon)
        innovation = covariance+fit['noise']
        radius = math.sqrt(max(0., float(np.linalg.eigvalsh(innovation)[-1]))*self.config.position_chi2_99)
        bound = min(self.config.observation_gate_ceiling_m, max(self.config.observation_gate_floor_m, radius))
        return bool(np.linalg.norm(position-estimate) <= bound)

    def _estimate(self, fit, horizon):
        design = np.array([1., horizon])
        estimate = design @ fit['coefficients']
        covariance = float(design @ fit['information_inverse'] @ design)*fit['noise']
        # A nonzero assumed acceleration floor bounds model mismatch during
        # blindness. It is not estimated from or calibrated to the conveyor.
        drift_std = .5*self.config.acceleration_std_m_s2*horizon**2
        covariance = covariance+np.eye(3)*drift_std**2
        return estimate, covariance

    def predict(self, target_timestamp_s):
        result = dict(state='unavailable', reason=None, position_camera_m=None, velocity_camera_m_s=None,
                      position_covariance_m2=None, velocity_covariance_m2_s2=None,
                      model_position_radius_99_m=None, horizon_s=None, target_timestamp_s=None,
                      last_observed_timestamp_s=self.last_observed_timestamp_s,
                      measurement_source='prediction', prediction_only=True, reference_frame='camera',
                      motion_model='stable_window_constant_velocity',
                      uncertainty_scope='model_assumed_not_calibrated',
                      world_velocity_available=False, execution_allowed=False)
        try:
            timestamp = self._timestamp(target_timestamp_s)
        except ValueError:
            return {**result, 'reason': 'invalid_target_timestamp'}
        result['target_timestamp_s'] = timestamp
        if not self._samples:
            return {**result, 'reason': 'no_reliable_observations'}
        horizon = timestamp-self._samples[-1][0]
        result['horizon_s'] = horizon
        if horizon < -1e-9:
            return {**result, 'reason': 'target_precedes_last_observation'}
        if horizon > self.config.max_prediction_horizon_s+1e-9:
            return {**result, 'reason': 'prediction_horizon_exceeded'}
        fit, reason = self._fit()
        if fit is None:
            return {**result, 'reason': reason}
        horizon = max(0., horizon)
        estimate, covariance = self._estimate(fit, horizon)
        radius = math.sqrt(max(0., float(np.linalg.eigvalsh(covariance)[-1]))*self.config.position_chi2_99)
        result.update(model_position_radius_99_m=radius, fit_rms_m=fit['fit_rms_m'],
                      half_velocity_difference_m_s=fit['half_velocity_difference_m_s'],
                      reliable_observations=fit['reliable_observations'], observation_span_s=fit['observation_span_s'])
        if radius > self.config.max_prediction_radius_m:
            return {**result, 'reason': 'prediction_uncertainty_exceeded'}
        return {**result, 'state': 'available', 'reason': 'bounded_constant_velocity_prediction_not_measurement',
                'position_camera_m': estimate.tolist(), 'velocity_camera_m_s': fit['coefficients'][1].tolist(),
                'position_covariance_m2': covariance.tolist(),
                'velocity_covariance_m2_s2': (fit['information_inverse'][1, 1]*fit['noise']).tolist()}
