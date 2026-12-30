"""Bounded, evidence-gated visual correction for a locked conveyor target.

This module only computes a target estimate.  It neither reads a camera nor
issues robot commands.  A checked approach remains the caller's responsibility.
The correction changes motion only along the already locked belt direction;
it never substitutes a newly detected grasp pose or a different target.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .conveyor_cube_localization import (
    NETWORK_MODE, CUBE_MODE, LocalizationUnavailable, camera_center,
    localization_mode as resolve_localization_mode,
)


def localization_center_definition(mode):
    """Name the position being compared; a model origin is not a fingertip."""
    return ('cube_geometric_center' if mode == CUBE_MODE
            else 'visible_point_cloud_centroid')


def _finite_scalar(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return float(value)


def _finite_vector(value, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a finite three-vector')
    return array


def frame_time_from_metadata(metadata):
    """Map a RealSense global-time exposure to board monotonic time if valid.

    The board receipt remains an explicitly labelled proxy when the exposure
    clock cannot be related to the board clock.  This avoids silently treating
    a host receive or unknown camera clock as the image acquisition instant.
    """
    received = _finite_scalar(metadata.get('board_received_monotonic_s'),
                              'board_received_monotonic_s')
    unix = metadata.get('board_received_unix_s')
    for stamp_key, domain_key in (('depth_timestamp_ms', 'depth_timestamp_domain'),
                                  ('capture_timestamp_ms', 'capture_clock_domain')):
        stamp = metadata.get(stamp_key)
        domain = str(metadata.get(domain_key, ''))
        if (type(stamp) not in (int, float) or not math.isfinite(stamp)
                or type(unix) not in (int, float) or not math.isfinite(unix)
                or 'global_time' not in domain):
            continue
        delay = float(unix)-float(stamp)/1000.
        if 0. <= delay <= .25:
            return dict(sample_board_s=received-delay,
                        time_semantics='global_exposure_mapped_to_board',
                        capture_to_board_receipt_s=delay)
    return dict(sample_board_s=received,
                time_semantics='board_receipt_proxy',
                capture_to_board_receipt_s=None)


@dataclass(frozen=True)
class OnlineVisualLimits:
    max_frame_age_s: float = .7
    min_observations: int = 6
    min_span_s: float = 2.
    window_s: float = 4.
    max_association_distance_m: float = .03
    max_cross_offset_m: float = .012
    max_cross_rms_m: float = .004
    max_cross_speed_m_s: float = .002
    max_height_change_m: float = .015
    max_fit_rms_m: float = .003
    max_half_speed_difference_m_s: float = .0025
    max_phase_correction_m: float = .015
    max_speed_correction_m_s: float = .003
    max_phase_slew_m_s: float = .008
    max_speed_slew_m_s2: float = .006
    occlusion_extrapolation_s: float = .8
    stale_after_s: float = 2.


class LockedVisualCorrection:
    """Fit same-target positions, then gently correct locked phase and speed.

    ``locked_center_agv_m`` is the block center at ``locked_source_board_s``.
    All time arguments share the board monotonic clock.  ``observe`` accepts
    acquisition time, preferably from :func:`frame_time_from_metadata`.
    ``estimate`` returns the original locked trajectory until six consistent
    post-lock observations span at least two seconds.
    """

    def __init__(self, *, session, camera_serial, locked_center_agv_m,
                 locked_velocity_agv_m_s, locked_source_board_s,
                 locked_seq=-1, target_identity=None, limits=None,
                 localization_mode=NETWORK_MODE):
        if not session or not camera_serial:
            raise ValueError('Camera session and serial are required')
        self.session, self.camera_serial = session, camera_serial
        self.localization_mode = resolve_localization_mode(
            {'conveyor_localization_mode': localization_mode})
        self.center_definition = localization_center_definition(self.localization_mode)
        self.center = _finite_vector(locked_center_agv_m, 'locked_center_agv_m')
        self.velocity = _finite_vector(locked_velocity_agv_m_s, 'locked_velocity_agv_m_s')
        self.source_s = _finite_scalar(locked_source_board_s, 'locked_source_board_s')
        if type(locked_seq) is not int:
            raise ValueError('locked_seq must be an integer')
        self.last_seq = locked_seq
        self.last_sample_s = self.source_s
        self.target_identity = target_identity
        self.limits = limits or OnlineVisualLimits()
        speed = float(np.linalg.norm(self.velocity[:2]))
        if speed <= 1e-6:
            raise ValueError('A locked nonzero belt direction is required')
        self.direction = self.velocity[:2]/speed
        self.cross_direction = np.array([-self.direction[1], self.direction[0]])
        self.locked_speed_m_s = speed
        self.samples = deque()
        self.fit = None
        self.applied_phase_m = 0.
        self.applied_speed_delta_m_s = 0.
        self.last_estimate_s = self.source_s

    def _baseline(self, at_s):
        return self.center+self.velocity*(at_s-self.source_s)

    @staticmethod
    def _slope(times, values):
        t = np.asarray(times, dtype=float)
        y = np.asarray(values, dtype=float)
        centered = t-float(np.mean(t))
        denominator = float(np.dot(centered, centered))
        return float(np.dot(centered, y-float(np.mean(y)))/denominator) if denominator > 1e-12 else 0.

    def _fit_samples(self):
        limits = self.limits
        rows = list(self.samples)
        if len(rows) < limits.min_observations:
            return dict(ready=False, reason='insufficient_frames',
                        observation_count=len(rows))
        times = np.array([row[0] for row in rows], dtype=float)
        span = float(times[-1]-times[0])
        if span < limits.min_span_s:
            return dict(ready=False, reason='insufficient_time_span',
                        observation_count=len(rows), observation_span_s=span)
        points = np.array([row[1] for row in rows], dtype=float)
        along = points[:, :2]@self.direction
        cross = points[:, :2]@self.cross_direction
        t0 = float(np.mean(times))
        slope = self._slope(times, along)
        intercept = float(np.mean(along))
        residual = along-(intercept+slope*(times-t0))
        fit_rms = float(np.sqrt(np.mean(residual**2)))
        half = len(rows)//2
        half_difference = abs(self._slope(times[:half], along[:half])
                              -self._slope(times[half:], along[half:]))
        cross_rms = float(np.sqrt(np.mean((cross-np.mean(cross))**2)))
        cross_speed = abs(self._slope(times, cross))
        base_cross = float(np.dot(self._baseline(times[-1])[:2], self.cross_direction))
        cross_offset = float(np.mean(cross)-base_cross)
        height_range = float(np.ptp(points[:, 2]))
        diagnostics = dict(observation_count=len(rows), observation_span_s=span,
                           fit_rms_m=fit_rms,
                           half_speed_difference_m_s=half_difference,
                           cross_rms_m=cross_rms, cross_speed_m_s=cross_speed,
                           cross_offset_m=cross_offset,
                           height_range_m=height_range,
                           observed_speed_m_s=slope)
        if (fit_rms > limits.max_fit_rms_m
                or half_difference > limits.max_half_speed_difference_m_s
                or cross_rms > limits.max_cross_rms_m
                or cross_speed > limits.max_cross_speed_m_s
                or abs(cross_offset) > limits.max_cross_offset_m
                or height_range > limits.max_height_change_m
                or slope <= 0.):
            return dict(ready=False, reason='unstable_visual_motion', **diagnostics)
        fitted_along = intercept+slope*(times[-1]-t0)
        base_along = float(np.dot(self._baseline(times[-1])[:2], self.direction))
        phase = fitted_along-base_along
        speed_delta = slope-self.locked_speed_m_s
        diagnostics.update(raw_phase_offset_m=phase, raw_speed_delta_m_s=speed_delta)
        if (abs(phase) > limits.max_phase_correction_m
                or abs(speed_delta) > limits.max_speed_correction_m_s):
            return dict(ready=False, reason='correction_exceeds_checked_window',
                        replan_required=True, **diagnostics)
        return dict(ready=True, reason='stable_same_target_motion',
                    phase_offset_m=phase, speed_delta_m_s=speed_delta,
                    source_board_s=float(times[-1]), **diagnostics)

    def observe(self, *, session, camera_serial, seq, sample_board_s,
                now_board_s, center_agv_m, target_identity=None):
        """Accept one fresh, newer image; an outlier never changes the fit."""
        if session != self.session or camera_serial != self.camera_serial:
            return dict(accepted=False, reason='camera_identity_changed')
        if self.target_identity is not None and target_identity != self.target_identity:
            return dict(accepted=False, reason='target_identity_changed')
        if type(seq) is not int or seq <= self.last_seq:
            return dict(accepted=False, reason='nonadvancing_frame_sequence')
        sample = _finite_scalar(sample_board_s, 'sample_board_s')
        now = _finite_scalar(now_board_s, 'now_board_s')
        if sample <= self.last_sample_s:
            return dict(accepted=False, reason='nonadvancing_capture_time')
        age = now-sample
        if age < 0. or age > self.limits.max_frame_age_s:
            return dict(accepted=False, reason='frame_not_fresh', frame_age_s=age)
        point = _finite_vector(center_agv_m, 'center_agv_m')
        baseline = self._baseline(sample)
        # A new block or a gross depth outlier must not move the locked grasp.
        if np.linalg.norm((point-baseline)[:2]) > self.limits.max_association_distance_m:
            return dict(accepted=False, reason='outside_locked_target_corridor')
        if abs(point[2]-baseline[2]) > self.limits.max_height_change_m:
            return dict(accepted=False, reason='height_inconsistent')
        if self.samples:
            previous_s, previous_point = self.samples[-1]
            speed_limit = max(.03, 2.*self.locked_speed_m_s)
            innovation = np.linalg.norm((point-previous_point)[:2]
                                        -self.velocity[:2]*(sample-previous_s))
            if innovation > .012+speed_limit*(sample-previous_s)*.2:
                return dict(accepted=False, reason='position_jump')
        self.last_seq, self.last_sample_s = seq, sample
        self.samples.append((sample, point))
        while self.samples and sample-self.samples[0][0] > self.limits.window_s:
            self.samples.popleft()
        candidate = self._fit_samples()
        if candidate['ready']:
            self.fit = candidate
        return dict(accepted=True, frame_age_s=age, **candidate)

    def estimate(self, now_board_s):
        """Return a slew-limited along-belt update and its evidence state."""
        now = _finite_scalar(now_board_s, 'now_board_s')
        if now < self.last_estimate_s:
            raise ValueError('Estimate time reversed')
        dt = min(.25, now-self.last_estimate_s)
        self.last_estimate_s = now
        status = 'unqualified'
        age = None
        if self.fit is not None:
            age = now-self.fit['source_board_s']
            if age < 0.:
                raise ValueError('Estimate precedes accepted visual fit')
            if age <= self.limits.occlusion_extrapolation_s:
                status = 'tracking' if age <= self.limits.max_frame_age_s else 'short_occlusion'
                desired_phase = self.fit['phase_offset_m']+self.fit['speed_delta_m_s']*age
                desired_phase = float(np.clip(desired_phase,
                    -self.limits.max_phase_correction_m,
                    self.limits.max_phase_correction_m))
                desired_speed_delta = self.fit['speed_delta_m_s']
                phase_step = self.limits.max_phase_slew_m_s*dt
                self.applied_phase_m += float(np.clip(
                    desired_phase-self.applied_phase_m, -phase_step, phase_step))
            else:
                # Freeze *correction*, not the original conveyor trajectory.
                # The last known block location is not mistaken for a static cube.
                status = ('frozen_correction' if age <= self.limits.stale_after_s
                          else 'stale_correction')
                desired_speed_delta = 0.
            speed_step = self.limits.max_speed_slew_m_s2*dt
            self.applied_speed_delta_m_s += float(np.clip(
                desired_speed_delta-self.applied_speed_delta_m_s,
                -speed_step, speed_step))
        base = self._baseline(now)
        center = base.copy()
        center[:2] += self.direction*self.applied_phase_m
        velocity = self.velocity.copy()
        velocity[:2] += self.direction*self.applied_speed_delta_m_s
        return dict(status=status, ready=status in ('tracking', 'short_occlusion'),
                    localization_mode=self.localization_mode,
                    center_definition=self.center_definition,
                    center_agv_m=center.tolist(), velocity_agv_m_s=velocity.tolist(),
                    phase_offset_m=self.applied_phase_m,
                    speed_delta_m_s=self.applied_speed_delta_m_s,
                    visual_age_s=age, source_seq=self.last_seq,
                    fit=self.fit.copy() if self.fit is not None else None)


def observe_latest_locked_frame(packet, *, live, model, mount, correction):
    """Consume one live RGB-D result using its frame-time measured waist pose.

    Rejected perception is diagnostic data, not a robot-control exception.  The
    board *receipt* timestamp is deliberately used for both camera FK and the
    motion fit because the existing lightweight vision packet cannot establish
    an exposure-to-board clock mapping.  The returned residual is against the
    original locked trajectory, before any filtered correction is applied.
    """
    result = dict(accepted=False, reason='invalid_vision_packet',
                  time_semantics='board_receipt_not_exposure',
                  localization_mode=correction.localization_mode,
                  center_definition=correction.center_definition)
    if not isinstance(packet, dict) or not isinstance(live, dict):
        return result
    shadow = packet.get('precision_shadow')
    if (isinstance(shadow, dict) and 'localization_mode' in shadow
            and shadow['localization_mode'] != correction.localization_mode):
        return dict(result, reason='localization_mode_mismatch')
    metadata = packet.get('metadata')
    measurement = packet.get('measurement')
    if not isinstance(metadata, dict) or not isinstance(measurement, dict):
        return result
    seq = metadata.get('seq')
    if type(seq) is int:
        result['seq'] = seq
    if metadata.get('source_session') != correction.session or metadata.get('camera_serial') != correction.camera_serial:
        return dict(result, reason='camera_identity_changed')
    if type(seq) is not int or seq < 0:
        return dict(result, reason='invalid_frame_sequence')
    if packet.get('error'):
        return dict(result, reason='vision_worker_error', detail=str(packet['error']))
    if measurement.get('status') != 'ready':
        return dict(result, reason='measurement_not_ready',
                    measurement_reason=measurement.get('reason'))
    if (measurement.get('source_session') != correction.session
            or measurement.get('camera_serial') != correction.camera_serial
            or measurement.get('seq') != seq
            or measurement.get('sample_id') != f'{correction.session}:{seq}'):
        return dict(result, reason='measurement_frame_identity_mismatch')
    if (type(measurement.get('supported_object_count')) is not int
            or measurement['supported_object_count'] != 1):
        return dict(result, reason='not_one_supported_object',
                    supported_object_count=measurement.get('supported_object_count'))
    try:
        stamp = _finite_scalar(metadata.get('board_received_monotonic_s'),
                               'board_received_monotonic_s')
        now = _finite_scalar(live.get('sample_monotonic'), 'sample_monotonic')
    except (ValueError, TypeError):
        return dict(result, reason='invalid_board_timestamp')
    age = now-stamp
    result.update(source_board_s=stamp, observation_age_s=age)
    if age < 0. or age > correction.limits.max_frame_age_s:
        return dict(result, reason='frame_not_fresh')
    if seq <= correction.last_seq or stamp <= correction.last_sample_s:
        return dict(result, reason='nonadvancing_frame')
    try:
        from .conveyor_camera_pose import camera_pose_for_frame
        camera, _, pose_evidence = camera_pose_for_frame(model, live, stamp, mount)
        selection = (dict(measurement=dict(target_camera_m=_finite_vector(
            measurement.get('target_camera_m'), 'target_camera_m')))
            if correction.localization_mode == NETWORK_MODE else measurement)
        camera_point = camera_center(selection, correction.localization_mode,
            identity={key: metadata.get(key) for key in ('source_session', 'camera_serial', 'seq')})
        center = camera[:3, :3]@camera_point+camera[:3, 3]
        baseline = correction._baseline(stamp)
        raw = center-baseline
        raw_along = float(np.dot(raw[:2], correction.direction))
        raw_cross = float(np.dot(raw[:2], correction.cross_direction))
        accepted = correction.observe(session=correction.session,
            camera_serial=correction.camera_serial, seq=seq,
            sample_board_s=stamp, now_board_s=now, center_agv_m=center)
    except LocalizationUnavailable as exc:
        # A cube fit cannot fall back to the visible centroid. Leave the last
        # valid fit untouched; the existing occlusion policy still owns expiry.
        return dict(result, reason=('localization_unavailable'
                    if correction.localization_mode == CUBE_MODE
                    else 'frame_pose_or_measurement_unavailable'),
                    localization_reason=exc.reason_code,
                    detail=type(exc).__name__+': '+str(exc))
    except Exception as exc:
        # A missing frame-time waist sample or malformed camera measurement
        # must not interrupt the independently checked control loop.
        return dict(result, reason='frame_pose_or_measurement_unavailable',
                    detail=type(exc).__name__+': '+str(exc))
    return dict(result, **accepted,
                center_agv_m=center.tolist(),
                raw_residual_agv_m=raw.tolist(),
                raw_along_residual_m=raw_along,
                raw_cross_residual_m=raw_cross,
                raw_xy_residual_m=float(np.linalg.norm(raw[:2])),
                camera_pose_evidence=pose_evidence,
                time_semantics='board_receipt_not_exposure')
