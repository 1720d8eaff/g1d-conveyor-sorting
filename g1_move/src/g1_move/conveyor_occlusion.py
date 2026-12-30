"""Bounded, measurement-only continuation through expected hand occlusion.

The radius is an engineering error budget, not a calibrated probability. Neither
the object simulator state nor the configured conveyor speed is an input.
"""
import copy
import math

import numpy as np

from .conveyor_protection import (
    CAMERA_MAX_AGE_S, OCCLUSION_MAX_ERROR_M, OCCLUSION_MAX_HORIZON_S,
    OCCLUSION_ACCELERATION_M_S2, prediction_error_budget,
)


class OcclusionPredictor:
    MAX_ERROR_M = OCCLUSION_MAX_ERROR_M
    MAX_APPROACH_ERROR_M = .04
    MAX_SPEED_M_S = .6
    ACCELERATION_BUDGET_M_S2 = OCCLUSION_ACCELERATION_M_S2

    def __init__(self, max_horizon_s=OCCLUSION_MAX_HORIZON_S):
        self.max_horizon_s = float(max_horizon_s)
        if not math.isfinite(self.max_horizon_s) or not .1 <= self.max_horizon_s <= 60.:
            raise ValueError('occlusion_prediction_max_s must be between 0.1 and 60 seconds')
        self.reset()

    def reset(self):
        self.anchor = None
        self.coasting = False
        self.source = 'none'
        self._reacquired = []
        self.state = dict(active=False, reobserving=False, reason='not_requested',
                          elapsed_s=None, max_horizon_s=self.max_horizon_s,
                          uncertainty_m=None, max_uncertainty_m=self.MAX_ERROR_M,
                          position_m=None, velocity_m_s=None, evidence={})

    def reference(self):
        if self.anchor is None:
            return None
        return {**copy.deepcopy(self.anchor), 'max_horizon_s': self.max_horizon_s}

    def snapshot(self):
        return copy.deepcopy(self.state)

    def _stop(self, reason):
        self.coasting = False
        self.source = 'none'
        self.state.update(active=False, reobserving=False, reason=reason)
        return None

    def _accept(self, observation):
        self.anchor = copy.deepcopy(observation)
        self.coasting = False
        self._reacquired.clear()
        self.source = 'visual'
        self.state.update(active=False, reobserving=False, reason='visual_tracking',
                          elapsed_s=None, uncertainty_m=None, position_m=None, velocity_m_s=None)
        return {**observation, 'control_valid': True, 'measurement_source': 'visual'}

    def select(self, observation, *, now_s, approved, stage, captured,
               tcp_position_m, approach_height_m, orientation_error_deg,
               evidence, frame_capture_time_s, camera_max_age_s=CAMERA_MAX_AGE_S,
               approach_offset_world=None):
        """Return a control estimate separately from the actual camera reading.

        Fresh confirmed images normally control motion. After a missed image,
        only an already approved, near-aligned approach may use prediction.
        Reacquisition needs two distinct consistent image captures; their first
        measurement can guide the already-approved approach but does not renew
        the original prediction budget or claim three-frame visual confirmation.
        """
        self.source = 'none'
        self.state['active'] = False
        self.state['reobserving'] = False
        self.state['evidence'] = copy.deepcopy(evidence or {})
        confirmed = bool(observation and observation.get('track_confirmed'))
        if confirmed and not self.coasting:
            return self._accept(observation)
        if not approved:
            return None
        if self.anchor is None:
            return self._stop('missing_velocity_history')
        age = float(now_s)-float(self.anchor['capture_time_s'])
        velocity = np.asarray(self.anchor['velocity_m_s'], dtype=float)
        position = np.asarray(self.anchor['position_m'], dtype=float)+velocity*age
        if not 0 <= age <= self.max_horizon_s+1e-9:
            self.state.update(elapsed_s=age, uncertainty_m=None)
            return self._stop('prediction_timeout')
        try:
            radius = prediction_error_budget(age, self.anchor.get('position_residual_m', .006),
                                             self.anchor.get('velocity_uncertainty_m_s', .02))
        except ValueError:
            self.state.update(elapsed_s=age, uncertainty_m=None)
            return self._stop('prediction_uncertain')
        velocity_error = max(.02, float(self.anchor.get('velocity_uncertainty_m_s', .02)))
        self.state.update(elapsed_s=age, uncertainty_m=radius,
                          position_m=position.tolist(), velocity_m_s=velocity.tolist())
        if not math.isfinite(radius) or radius > self.MAX_ERROR_M:
            return self._stop('prediction_uncertain')
        if captured:
            return self._stop('post_contact_prediction_forbidden')
        if (self.anchor.get('velocity_sample_count', self.anchor.get('consecutive_detections', 0)) < 3
                or not np.all(np.isfinite(velocity)) or np.linalg.norm(velocity) > self.MAX_SPEED_M_S):
            return self._stop('missing_velocity_history')
        offset = np.asarray([0., 0., approach_height_m] if approach_offset_world is None
                            else approach_offset_world, dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            return self._stop('invalid_approach_offset')
        error = np.linalg.norm(np.asarray(tcp_position_m)-(position+offset))
        if (stage not in ('tracking', 'closing') or error > self.MAX_APPROACH_ERROR_M
                or not math.isfinite(orientation_error_deg) or orientation_error_deg > 20.):
            return self._stop('not_final_approach')
        if (frame_capture_time_s is None or not math.isfinite(frame_capture_time_s)
                or not 0 <= now_s-frame_capture_time_s <= camera_max_age_s+1e-9):
            return self._stop('stale_camera_frame')
        if (not self.coasting and observation
                and observation['capture_time_s'] == self.anchor['capture_time_s']
                and not self.anchor.get('track_confirmed')):
            self.source = 'reacquired_visual'
            self.state.update(reobserving=True, reason='reacquired_visual_track')
            return {**copy.deepcopy(self.anchor), 'age_s': age,
                    'control_valid': True, 'measurement_source': self.source}

        # The raw detector deliberately reconfirms after a miss. Associate new
        # image measurements with the existing track instead of resetting time
        # from a predicted point or accepting an arbitrary new colored object.
        if self.coasting and observation:
            dt = float(observation['capture_time_s'])-self.anchor['capture_time_s']
            expected = np.asarray(self.anchor['position_m'])+velocity*dt
            innovation = np.linalg.norm(np.asarray(observation['position_m'])-expected)
            if innovation > min(.025, radius+.006):
                return self._stop('reacquisition_mismatch')
            if observation.get('confidence', 0.) >= .7 and observation.get('pixel_count', 0) >= 60:
                stamp = observation['capture_time_s']
                if stamp > self.anchor['capture_time_s'] and (not self._reacquired or stamp > self._reacquired[-1]['capture_time_s']):
                    self._reacquired.append(copy.deepcopy(observation))
                if len(self._reacquired) >= 2:
                    first, last = self._reacquired[-2:]
                    dt = last['capture_time_s']-first['capture_time_s']
                    measured_velocity = (np.asarray(last['position_m'])-first['position_m'])/dt
                    if np.linalg.norm(measured_velocity-velocity) > .10:
                        return self._stop('reacquisition_mismatch')
                    # Keep the multi-frame prior velocity until the camera has
                    # rebuilt its own fit, avoiding a two-frame noise impulse.
                    accepted = self._accept({**observation, 'velocity_m_s': velocity.tolist(),
                                             'track_associated': True,
                                             'velocity_uncertainty_m_s': max(velocity_error,
                                                 float(observation.get('velocity_uncertainty_m_s', .02)),
                                                 float(np.linalg.norm(measured_velocity-velocity))),
                                             'velocity_sample_count': self.anchor.get('velocity_sample_count', 3)})
                    self.source = 'reacquired_visual'
                    accepted.update(measurement_source=self.source)
                    self.state.update(reason='reacquired_visual_track', reobserving=True)
                    return accepted
                self.source = 'reacquired_visual'
                self.state.update(active=False, reobserving=True, reason='reacquired_visual_track')
                return {**observation, 'velocity_m_s': velocity.tolist(), 'control_valid': True,
                        'measurement_source': self.source}

        evidence = evidence or {}
        stamp = evidence.get('capture_time_s')
        if stamp is None or not math.isfinite(stamp) or abs(stamp-frame_capture_time_s) > 1e-8:
            return self._stop('stale_camera_frame')
        if not evidence.get('target_in_frame'):
            return self._stop('target_out_of_view')
        if not evidence.get('expected'):
            return self._stop('unexpected_visual_loss')
        hypothesis = np.asarray(evidence.get('target_position_m', []), dtype=float)
        at_capture = np.asarray(self.anchor['position_m'])+velocity*(stamp-self.anchor['capture_time_s'])
        if (hypothesis.shape != (3,) or not np.all(np.isfinite(hypothesis))
                or np.linalg.norm(hypothesis-at_capture) > .015):
            return self._stop('occlusion_reference_mismatch')
        self.coasting = True
        self.source = 'prediction'
        self.state.update(active=True, reason='expected_self_occlusion_prediction')
        # Keep the original capture timestamp and age; repeated ticks cannot
        # freshen a prediction. _tracking_observation extrapolates exactly once.
        return {**copy.deepcopy(self.anchor), 'age_s': age, 'track_confirmed': False,
                'control_valid': True, 'measurement_source': 'prediction'}
