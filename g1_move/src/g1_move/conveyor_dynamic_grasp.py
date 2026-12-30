"""Shared moving-target policy; no device imports or command side effects.

The reference grasp comes from the licensed network. Subsequent RGB-D target
measurements translate that same grasp; they do not manufacture new grasps.
"""
from dataclasses import dataclass
from collections import deque
from copy import deepcopy
import math
import numpy as np

from .conveyor_target_motion import ConveyorMotionHistory
from .conveyor_camera_pose import rigid_transform


@dataclass(frozen=True)
class DynamicGraspConfig:
    period_s: float = .05
    pregrasp_height_m: float = .04
    descent_speed_m_s: float = .025
    position_tolerance_m: float = .010
    orientation_tolerance_rad: float = math.radians(10)
    relative_speed_tolerance_m_s: float = .020
    alignment_s: float = .15
    closure_timeout_s: float = 3.
    occlusion_timeout_s: float = 20.
    max_prediction_radius_m: float = .010
    lift_m: float = .05
    lift_duration_s: float = 2.5
    hold_s: float = 1.
    close_height_m: float = 0.
    close_position_tolerance_m: float | None = None
    close_vertical_tolerance_m: float | None = None
    horizontal_alignment_only: bool = False
    hold_position_during_close: bool = False
    hold_planned_height_during_close: bool = False
    vertical_approach: bool = False
    overhead_alignment_height_m: float | None = None
    descent_reference_lead_m: float | None = None
    max_close_height_above_target_m: float | None = None
    moving_follow_s: float = 0.
    moving_follow_relative_speed_ratio: float = .35
    moving_descent_catchup_gain_s_inv: float = 0.
    moving_descent_catchup_max_m_s: float = 0.
    moving_close_along_tolerance_m: float | None = None
    moving_close_relative_speed_ratio: float | None = None
    moving_close_alignment_s: float | None = None
    moving_capture_lead_s: float = 0.
    moving_capture_lead_max_m: float = 0.
    moving_capture_ramp_s: float = .5
    moving_descent_xy_tolerance_m: float | None = None
    moving_descent_cross_tolerance_m: float | None = None
    moving_capture_timeout_s: float | None = None


def vector(value, size=3):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError('Expected a finite vector')
    return result


class MovingGraspTarget:
    def __init__(self, session, camera_serial, T_base_camera, reference_center,
                 reference_tcp, *, config=None, moving_camera=False, motion_settings=None):
        self.config = config or DynamicGraspConfig()
        self.session, self.camera_serial = session, camera_serial
        self.transform = rigid_transform(T_base_camera)
        self.moving_camera = bool(moving_camera)
        self.offset = vector(reference_tcp) - self.to_base(reference_center)
        # Eight independent RGB-D observations must fit even when processing
        # runs near 3 Hz; freshness and fit uncertainty remain checked below.
        self.history = ConveyorMotionHistory(motion_settings=motion_settings, window_s=3., min_span_s=.35,
            max_prediction_horizon_s=self.config.occlusion_timeout_s,
            max_prediction_radius_m=self.config.max_prediction_radius_m)
        self.seq = -1
        self.last_source_stamp = None
        # Geometrically observed positions remain useful during lifting even
        # when they no longer fit conveyor constant-velocity motion.
        self.last_observation = None
        self.last_motion_observation = None

    def to_base(self, camera_point, transform=None):
        transform = self.transform if transform is None else rigid_transform(transform)
        return transform[:3, :3] @ vector(camera_point) + transform[:3, 3]

    def observe(self, measurement, metadata, *, T_base_camera=None, T_base_torso=None,
                pose_evidence=None):
        if (metadata.get('source_session') != self.session
                or metadata.get('camera_serial') != self.camera_serial):
            raise ValueError('Camera identity changed during this grasp')
        seq = metadata.get('seq')
        stamp = metadata.get('board_received_monotonic_s')
        if type(seq) is not int or type(stamp) not in (int, float) or not math.isfinite(stamp):
            raise ValueError('Missing board receipt identity/time')
        if seq <= self.seq:
            return False
        self.seq = seq
        if self.last_source_stamp is not None and stamp <= self.last_source_stamp:
            return False
        self.last_source_stamp = stamp
        if measurement.get('status') != 'ready':
            return False
        if (measurement.get('source_session', self.session) != self.session
                or measurement.get('seq', seq) != seq
                or measurement.get('camera_serial', self.camera_serial) != self.camera_serial):
            raise ValueError('Measurement does not belong to its RGB-D frame')
        if self.moving_camera and T_base_camera is None:
            raise ValueError('Moving camera requires the measured pose for this frame')
        point = self.to_base(measurement['target_camera_m'], T_base_camera)
        accepted = self.history.observe(stamp, point)
        self.last_observation = dict(position_m=point.tolist(), timestamp_s=stamp,
            sample_id=f'{self.session}:{seq}', seq=seq, measurement_source='real_observation',
            target_camera_m=vector(measurement['target_camera_m']).tolist(),
            pixel_bounds=deepcopy(measurement.get('pixel_bounds')),
            accepted_by_motion_model=accepted, time_semantics='board_receipt_not_exposure')
        if T_base_torso is not None:
            self.last_observation['T_base_torso'] = rigid_transform(T_base_torso).tolist()
        if pose_evidence is not None:
            self.last_observation['camera_pose_evidence'] = deepcopy(pose_evidence)
        if accepted:
            self.last_motion_observation = deepcopy(self.last_observation)
        return accepted

    def predict(self, board_now, *, prediction_lead_s=0., allow_occlusion=False):
        if (type(prediction_lead_s) not in (int, float)
                or not math.isfinite(prediction_lead_s) or prediction_lead_s < 0.):
            raise ValueError('prediction_lead_s must be finite and nonnegative')
        prediction_lead_s = float(prediction_lead_s)
        try:
            now = self.history._timestamp(board_now)
        except ValueError:
            now = None
        estimate = self.history.predict(None if now is None else now+prediction_lead_s)
        observation = deepcopy(self.last_observation)
        settings = self.history.motion_settings
        if settings['mode'] == 'manual' and settings['manual_speed_cm_s'] == 0.:
            # A manually stationary target needs a real position, not a fitted
            # conveyor velocity. Keep the dynamic fit separate for diagnostics.
            stamp = observation['timestamp_s'] if observation is not None else None
            age = None if now is None or stamp is None else now-stamp
            diagnostics = dict(age_s=age, prediction_lead_s=prediction_lead_s,
                               estimate=estimate, latest_observation=observation)
            if now is None:
                return dict(ready=False, reason='invalid_target_timestamp', **diagnostics)
            if observation is None:
                return dict(ready=False, reason='no_real_observation', **diagnostics)
            if age < 0.:
                return dict(ready=False, reason='current_time_precedes_last_observation', **diagnostics)
            if age > self.config.occlusion_timeout_s:
                return dict(ready=False, reason='prediction_horizon_exceeded', **diagnostics)
            fresh = age <= .5
            if not fresh and not allow_occlusion:
                return dict(ready=False, reason='fresh_target_required_before_final_approach', **diagnostics)
            center = vector(observation['position_m'])
            return dict(ready=True, center_m=center, tcp_m=center+self.offset,
                velocity_m_s=np.zeros(3), predicted=not fresh, radius_m=None,
                position_source='static_real_observation' if fresh else 'static_cached_observation',
                fresh_observation=fresh, static_assumption=True, frame_id='AGV_link',
                time_semantics='board_receipt_not_exposure', **diagnostics)
        last_stamp = self.history.last_observed_timestamp_s
        # Command arrival is in the future; sensor freshness is measured now,
        # against the last observation accepted by the motion estimator.
        age = None if now is None or last_stamp is None else now-last_stamp
        diagnostics = dict(age_s=age, prediction_lead_s=prediction_lead_s,
                           estimate=estimate, latest_observation=observation)
        if estimate['state'] != 'available':
            return dict(ready=False, reason=estimate['reason'], **diagnostics)
        if age < -1e-9:
            return dict(ready=False, reason='current_time_precedes_last_observation', **diagnostics)
        if age > .5 and not allow_occlusion:
            return dict(ready=False, reason='fresh_target_required_before_final_approach', **diagnostics)
        center = vector(estimate['position_camera_m'])
        # StableMotionHistory retains historical field names; its input here is
        # explicitly AGV_link, as labelled in the top-level coordinates below.
        return dict(ready=True, center_m=center, tcp_m=center+self.offset,
            velocity_m_s=vector(estimate['velocity_camera_m_s']),
            predicted=age > .15, radius_m=estimate['model_position_radius_99_m'],
            frame_id='AGV_link', time_semantics='board_receipt_not_exposure',
            **diagnostics)


def closure_angle_evidence(hand, open_angles, close_angles):
    """Actual closure progress, deliberately not a contact/force claim."""
    if not hand.get('ready'):
        return dict(ready=False, reason='fresh_hand_feedback_required', contact_verified=False)
    values = (hand.get('angle') or {}).get('values')
    ids = (hand.get('angle') or {}).get('finger_ids')
    if ids != [1, 2, 3, 4, 5, 6] or values is None:
        return dict(ready=False, reason='hand_channel_mapping_invalid', contact_verified=False)
    values = vector(values, 6)
    open_angles, close_angles = vector(open_angles, 6), vector(close_angles, 6)
    if any(not math.isfinite(open_angles[i]-close_angles[i]) or open_angles[i] <= close_angles[i]
           for i in (2, 3)):
        raise ValueError('Invalid H1 closing direction/endpoints')
    progress = [(open_angles[i]-values[i])/(open_angles[i]-close_angles[i]) for i in (2, 3)]
    return dict(ready=min(progress) >= .80, progress=progress,
                reason='measured_angle_progress', contact_verified=False,
                force_evidence=hand.get('force'), force_unit='raw_register_unverified')


class ClosureProgress:
    """Measured movement/settling permits a lift attempt, not a grasp verdict."""
    def __init__(self, initial_hand, command_seq, open_angles, close_angles):
        if not initial_hand.get('ready') or initial_hand['angle'].get('finger_ids') != [1, 2, 3, 4, 5, 6]:
            raise ValueError('Fresh mapped angles required before CLOSE')
        self.initial = vector(initial_hand['angle']['values'], 6)
        self.initial_stamp = initial_hand['angle'].get('received_board_monotonic_s')
        if type(self.initial_stamp) not in (int, float) or not math.isfinite(self.initial_stamp):
            raise ValueError('Missing initial measured-angle timestamp')
        self.command_seq = command_seq
        self.open_angles, self.close_angles = vector(open_angles, 6), vector(close_angles, 6)
        self.last_stamp = self.initial_stamp
        self.samples = deque()

    def update(self, hand):
        result = closure_angle_evidence(hand, self.open_angles, self.close_angles)
        if 'progress' not in result:
            self.samples.clear()
            return {**result, 'ready': False}
        ack = hand.get('command_acks', {}).get(self.command_seq, {})
        sent_at = ack.get('board_monotonic_s')
        if (ack.get('command') != 'close' or ack.get('status') not in ('published', 'controller_ack')
                or type(sent_at) not in (int, float) or not math.isfinite(sent_at)):
            self.samples.clear()
            return {**result, 'ready': False, 'reason': 'close_not_sent'}
        angles = vector(hand['angle']['values'], 6)
        stamp = hand['angle'].get('received_board_monotonic_s')
        if type(stamp) not in (int, float) or not math.isfinite(stamp):
            return {**result, 'ready': False}
        if stamp <= max(self.last_stamp, sent_at):
            return {**result, 'ready': False, 'reason': 'waiting_new_angle_feedback'}
        moved = bool(np.min(self.initial[[2, 3]]-angles[[2, 3]]) >= 3.)
        if stamp-self.last_stamp > .15 or not moved:
            self.samples.clear()
        self.last_stamp = stamp
        self.samples.append((stamp, angles[[2, 3]].copy()))
        while len(self.samples) > 1 and self.samples[1][0] <= stamp-.25:
            self.samples.popleft()
        settled = (len(self.samples) >= 3 and stamp-self.samples[0][0] >= .25-1e-9
                   and np.max(np.ptp(np.array([sample[1] for sample in self.samples]), axis=0)) <= 3.)
        ready = bool(moved and (result['ready'] or settled))
        return {**result, 'ready': ready, 'settled_angle_window': bool(settled),
                'reason': ('measured_closure_ready_for_lift_attempt' if ready else 'measured_closure_in_progress'),
                'contact_verified': False}


class DynamicGraspPolicy:
    """Concurrent approach/closure/lift scheduling driven by real observations."""
    def __init__(self, config=None):
        self.config = config or DynamicGraspConfig()
        for value in (self.config.descent_reference_lead_m,
                      self.config.max_close_height_above_target_m):
            if value is not None and (type(value) not in (int, float)
                                      or not math.isfinite(value) or value <= 0.):
                raise ValueError('Descent progress distances must be positive and finite')
        if (type(self.config.moving_follow_s) not in (int, float)
                or not math.isfinite(self.config.moving_follow_s) or not 0. <= self.config.moving_follow_s <= 5.):
            raise ValueError('Moving follow duration must be finite and between zero and five seconds')
        ratio = self.config.moving_follow_relative_speed_ratio
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or not 0. < ratio < 1.:
            raise ValueError('Moving follow speed ratio must be between zero and one')
        if self.config.moving_follow_s > 0.:
            overhead = self.config.overhead_alignment_height_m
            if (not self.config.vertical_approach or type(overhead) not in (int, float)
                    or not math.isfinite(overhead) or overhead < self.config.pregrasp_height_m):
                raise ValueError('Moving follow requires a valid overhead vertical approach')
        for name in ('moving_descent_catchup_gain_s_inv', 'moving_descent_catchup_max_m_s'):
            value = getattr(self.config, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0.:
                raise ValueError(name+' must be finite and nonnegative')
        if bool(self.config.moving_descent_catchup_gain_s_inv) != bool(self.config.moving_descent_catchup_max_m_s):
            raise ValueError('Moving descent catch-up requires both a gain and a speed limit')
        for name in ('moving_close_along_tolerance_m', 'moving_close_alignment_s'):
            value = getattr(self.config, name)
            if value is not None and (type(value) not in (int, float)
                                      or not math.isfinite(value) or value <= 0.):
                raise ValueError(name+' must be positive and finite')
        ratio = self.config.moving_close_relative_speed_ratio
        if ratio is not None and (type(ratio) not in (int, float)
                                  or not math.isfinite(ratio) or not 0. < ratio < 1.):
            raise ValueError('Moving close speed ratio must be between zero and one')
        for name in ('moving_capture_lead_s', 'moving_capture_lead_max_m'):
            value = getattr(self.config, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0.:
                raise ValueError(name+' must be finite and nonnegative')
        if bool(self.config.moving_capture_lead_s) != bool(self.config.moving_capture_lead_max_m):
            raise ValueError('Moving capture lead requires both time and distance cap')
        for name in ('moving_capture_ramp_s', 'moving_descent_xy_tolerance_m',
                     'moving_descent_cross_tolerance_m', 'moving_capture_timeout_s'):
            value = getattr(self.config, name)
            if value is not None and (type(value) not in (int, float)
                                      or not math.isfinite(value) or value <= 0.):
                raise ValueError(name+' must be positive and finite')
        self.stage = 'approaching'
        self.height = self.config.pregrasp_height_m
        self.aligned_s = 0.
        self.stage_time = None
        self.capture_tcp = self.capture_center = self.capture_velocity = None
        self.lift_reference_tcp = None
        self.close_requested = False
        self.close_tcp = self.close_velocity = None
        self.last_tcp = None
        self.last_tick = None
        self.verified_s = 0.
        self._verification_start_stamp = None
        self._last_verification_stamp = None
        self._feedback_approach_active = False
        self._overhead_pending = False
        self._overhead_phase = None
        self._overhead_xy_offset = None
        self._moving_close_samples = deque()
        self._moving_close_relative_speed_m_s = None
        self._moving_close_aligned_since = None
        self._moving_close_last_aligned_at = None
        self._moving_descent_catchup_m_s = 0.
        self._moving_capture_started_at = None
        self._restart_moving_follow()

    def _reset_moving_follow(self):
        self._moving_follow_samples = deque()
        self._moving_follow_elapsed_s = 0.
        self._moving_follow_relative_speed_m_s = None
        self._moving_follow_speed_matched = None
        self._moving_follow_started_at = None
        self._moving_follow_complete = False

    def _restart_moving_follow(self):
        self._reset_moving_follow()
        self._moving_close_samples.clear()
        self._moving_close_relative_speed_m_s = None
        self._moving_close_aligned_since = None
        self._moving_close_last_aligned_at = None
        self._moving_descent_catchup_m_s = 0.
        self._moving_capture_started_at = None
        if self.config.moving_follow_s > 0.:
            self._overhead_pending = True
            self.height = max(self.height, self.config.overhead_alignment_height_m)
            self._feedback_approach_active = self.height > self.config.pregrasp_height_m

    def _moving_follow_report(self, active=False):
        return dict(moving_follow_active=bool(active),
                    moving_follow_elapsed_s=float(self._moving_follow_elapsed_s),
                    moving_follow_required_s=float(self.config.moving_follow_s),
                    moving_follow_relative_speed_m_s=self._moving_follow_relative_speed_m_s,
                    moving_follow_speed_matched=self._moving_follow_speed_matched,
                    moving_follow_complete=bool(self._moving_follow_complete))

    def _observe_moving_follow(self, now, position, target_position, target_velocity):
        """Time one high follow segment; measured speed is diagnostic only.

        The first aligned high pose starts the timer. Tracking fluctuations
        do not restart it or make the hand pursue forever. Completion means
        this phase elapsed, not that measured co-motion or contact is proven;
        the existing XY/orientation/height gates still govern descent.
        """
        if self._moving_follow_started_at is None:
            self._moving_follow_started_at = now
        elapsed = now-self._moving_follow_started_at
        self._moving_follow_complete = elapsed >= self.config.moving_follow_s-1e-9
        self._moving_follow_elapsed_s = (self.config.moving_follow_s if self._moving_follow_complete
                                       else elapsed)
        samples = self._moving_follow_samples
        samples.append((now, position[:2].copy(), target_position[:2].copy()))
        window_s = min(.2, self.config.moving_follow_s)
        while len(samples) > 2 and samples[1][0] <= now-window_s+1e-12:
            samples.popleft()
        span = now-samples[0][0]
        if len(samples) < 2 or span < window_s-1e-12:
            return self._moving_follow_complete
        hand_velocity = (position[:2]-samples[0][1])/span
        observed_target_velocity = (target_position[:2]-samples[0][2])/span
        expected_velocity = target_velocity[:2]
        expected_speed = float(np.linalg.norm(expected_velocity))
        relative_speed = float(np.linalg.norm(hand_velocity-observed_target_velocity))
        tolerance = expected_speed*self.config.moving_follow_relative_speed_ratio
        follows = (expected_speed > 1e-9
                   and float(np.dot(hand_velocity, expected_velocity)) > 0.
                   and relative_speed <= tolerance+1e-12
                   and np.linalg.norm(observed_target_velocity-expected_velocity) <= tolerance+1e-12)
        self._moving_follow_relative_speed_m_s = relative_speed
        self._moving_follow_speed_matched = bool(follows)
        return self._moving_follow_complete

    def _observe_close_motion(self, now, position, target_position):
        """Estimate co-motion across measured samples, not one noisy tick."""
        samples = self._moving_close_samples
        samples.append((now, position[:2].copy(), target_position[:2].copy()))
        while len(samples) > 2 and samples[1][0] <= now-.25:
            samples.popleft()
        span = now-samples[0][0]
        if len(samples) < 2 or span < .15-1e-9:
            self._moving_close_relative_speed_m_s = None
        else:
            hand = (position[:2]-samples[0][1])/span
            moving_target = (target_position[:2]-samples[0][2])/span
            self._moving_close_relative_speed_m_s = float(np.linalg.norm(hand-moving_target))
        return self._moving_close_relative_speed_m_s

    def _advance_descent(self, measured_height, floor, dt):
        """Keep a downward reference within reach of the measured hand.

        Hold, never reverse the reference upward, if feedback lags or rebounds.
        This preserves a downward position error without letting elapsed time
        alone finish the descent while the physical hand remains overhead.
        """
        cfg = self.config
        next_height = max(floor, self.height-cfg.descent_speed_m_s*dt)
        if cfg.descent_reference_lead_m is not None:
            lead_height = min(self.height, max(floor, measured_height-cfg.descent_reference_lead_m))
            next_height = max(next_height, lead_height)
        return floor if next_height <= floor+1e-12 else next_height

    def pause_approach(self, now, tcp_position):
        """Keep the measured control baseline during an intentional hold.

        Waiting for vision or following the joint path must not accumulate
        descent/alignment time or look like a stalled servo when it resumes.
        """
        if self.stage != 'approaching':
            raise ValueError('Only approach can pause for a new target')
        position = vector(tcp_position)
        if not math.isfinite(now) or (self.last_tick is not None and now < self.last_tick):
            raise ValueError('Control pause time reversed')
        self.last_tcp, self.last_tick = position.copy(), now
        self.aligned_s = 0.
        self._restart_moving_follow()

    def begin_feedback_approach(self, now, tcp_position, target_position):
        """Join the Cartesian reference at the measured handoff height.

        Raised coarse paths can finish above the ordinary pregrasp. Traverse
        that remaining height with a finite reference ramp before enabling the
        existing final descent. Optional progress feedback prevents a long
        reference ramp from finishing before the real hand has descended.
        """
        if self.stage != 'approaching':
            raise ValueError('Only approach can begin feedback handoff')
        position, target = vector(tcp_position), vector(target_position)
        cfg = self.config
        if (not math.isfinite(cfg.pregrasp_height_m)
                or not math.isfinite(cfg.descent_speed_m_s) or cfg.descent_speed_m_s <= 0.):
            raise ValueError('Invalid feedback approach reference speed or height')
        overhead = cfg.overhead_alignment_height_m if cfg.vertical_approach else None
        if overhead is not None and (type(overhead) not in (int, float)
                or not math.isfinite(overhead) or overhead < cfg.pregrasp_height_m):
            raise ValueError('Invalid overhead alignment height')
        self.pause_approach(now, position)
        self.height = max(cfg.pregrasp_height_m, float(position[2]-target[2]), overhead or 0.)
        self._overhead_pending = overhead is not None
        self._overhead_phase = None
        self._overhead_xy_offset = (position-target)[:2].copy()
        # Equal decimal heights can differ by a few floating-point ulps. Do
        # not add a full control cycle when already at/below the pregrasp.
        if self.height <= cfg.pregrasp_height_m+1e-12:
            self.height = cfg.pregrasp_height_m
        self._feedback_approach_active = self.height > cfg.pregrasp_height_m
        distance = self.height-cfg.pregrasp_height_m
        return dict(initial_height_over_grasp_m=self.height,
                    pregrasp_height_m=cfg.pregrasp_height_m,
                    transition_distance_m=distance,
                    reference_duration_s=distance/cfg.descent_speed_m_s,
                    initial_reference_position_m=(target+[0., 0., self.height]).tolist())

    def step(self, now, tcp_position, rotation_error, target, *, closure_ready=False,
             observed_center=None, observed_age_s=None):
        cfg = self.config
        position = vector(tcp_position)
        dt = cfg.period_s if self.last_tick is None else now-self.last_tick
        if not math.isfinite(dt) or not 0 < dt <= .5:
            raise ValueError('Control tick stalled or reversed')
        actual_velocity = np.zeros(3) if self.last_tcp is None else (position-self.last_tcp)/dt
        self.last_tcp, self.last_tick = position.copy(), now
        if self.stage_time is None:
            self.stage_time = now
        close_now = False
        if self.stage == 'closing' and now-self.stage_time > cfg.closure_timeout_s:
            raise RuntimeError('闭手反馈未完成，保持当前位置并结束本次尝试')
        if self.stage in ('lifting', 'holding', 'completed'):
            elapsed = now-self.stage_time
            # Keep moving along the belt while clearing it, then continuously
            # decelerate. The object is never welded to a simulated hand.
            follow_time = min(elapsed, .3) + (.4*(1-math.exp(-max(0., elapsed-.3)/.4)))
            feedforward = self.capture_velocity*(1. if elapsed <= .3 else math.exp(-(elapsed-.3)/.4))
            lift_fraction = min(1., elapsed/cfg.lift_duration_s)
            smooth = lift_fraction**2*(3-2*lift_fraction)
            lift_origin = self.capture_tcp if self.lift_reference_tcp is None else self.lift_reference_tcp
            desired = lift_origin+self.capture_velocity*follow_time+np.array([0., 0., cfg.lift_m*smooth])
            feedforward = feedforward + [0., 0., cfg.lift_m*6*lift_fraction*(1-lift_fraction)/cfg.lift_duration_s]
            if (observed_center is not None and type(observed_age_s) in (int, float)
                    and math.isfinite(observed_age_s) and 0 <= observed_age_s <= .3):
                center = vector(observed_center)
                observation_stamp = now-observed_age_s
                moved_with_hand = np.linalg.norm((center-self.capture_center)-(position-self.capture_tcp)) <= .015
                lifted = center[2]-self.capture_center[2] >= cfg.lift_m-.008
                if not moved_with_hand or not lifted:
                    self.verified_s = 0.
                    self._verification_start_stamp = None
                    self._last_verification_stamp = None
                elif self._last_verification_stamp is None or observation_stamp > self._last_verification_stamp+1e-6:
                    if (self._last_verification_stamp is None
                            or observation_stamp-self._last_verification_stamp > .3):
                        self._verification_start_stamp = observation_stamp
                    self._last_verification_stamp = observation_stamp
                    self.verified_s = observation_stamp-self._verification_start_stamp
            else:
                self.verified_s = 0.
                self._verification_start_stamp = None
                self._last_verification_stamp = None
            if elapsed >= cfg.lift_duration_s and np.linalg.norm(position-desired) <= cfg.position_tolerance_m:
                self.stage = 'holding'
                if elapsed >= cfg.lift_duration_s+cfg.hold_s:
                    self.stage = 'completed'
            return dict(stage=self.stage, position_m=desired, velocity_m_s=feedforward,
                        close_now=False, physical_grasp_verified=self.verified_s >= .5-1e-9,
                        visual_follow_evidence_s=self.verified_s,
                        motion_completed=self.stage == 'completed',
                        **self._moving_follow_report())
        if not target.get('ready'):
            if self.stage == 'approaching':
                self._restart_moving_follow()
            else:
                self._moving_close_samples.clear()
                self._moving_close_relative_speed_m_s = None
                self._moving_close_aligned_since = None
                self._moving_close_last_aligned_at = None
                self._moving_descent_catchup_m_s = 0.
            return dict(stage=self.stage, waiting=True, reason=target.get('reason'), close_now=False,
                        **self._moving_follow_report())
        # In top-down mode finish lateral correction before lowering the
        # reference. Use target-relative velocity so a moving belt can still
        # be followed while approaching vertically relative to its object.
        target_position = vector(target['tcp_m'])
        target_velocity = vector(target['velocity_m_s'])
        moving_speed = float(np.linalg.norm(target_velocity[:2]))
        moving_direction = (target_velocity[:2]/moving_speed if moving_speed > 1e-9
                            else np.zeros(2))
        along_error = (float(np.dot(position[:2]-target_position[:2], moving_direction))
                       if moving_speed > 1e-9 else 0.)
        if moving_speed > 1e-9:
            self._observe_close_motion(now, position, target_position)
        else:
            self._moving_close_samples.clear()
            self._moving_close_relative_speed_m_s = None
        xy_aligned = (np.linalg.norm((position-target_position)[:2]) <= cfg.position_tolerance_m
                      and np.linalg.norm((actual_velocity-target_velocity)[:2]) <= cfg.relative_speed_tolerance_m_s
                      and rotation_error <= cfg.orientation_tolerance_rad)
        overhead_active = self.stage == 'approaching' and self._overhead_pending
        overhead_phase = None
        if overhead_active:
            follow_required = cfg.moving_follow_s > 0. and np.linalg.norm(target_velocity[:2]) > 1e-9
            if follow_required and self._moving_follow_started_at is not None:
                self._observe_moving_follow(now, position, target_position, target_velocity)
            # A nominal raised waypoint does not prove measured clearance.
            # Recover height at the CURRENT belt-relative XY before correcting
            # laterally; on a later height loss do not return to the old XY.
            too_low = position[2] < (target_position[2]+cfg.overhead_alignment_height_m
                                    -cfg.position_tolerance_m)
            if too_low:
                if self._overhead_phase != 'raising':
                    self._overhead_xy_offset = (position-target_position)[:2].copy()
                overhead_phase = 'raising'
            else:
                overhead_phase = 'aligning_xy'
                # Start a bounded dwell on the first aligned pose. Speed
                # matching is displayed, not an extra gate for this phase.
                # Actual descent later uses a bounded position/pose corridor.
                follow_pose_aligned = (np.linalg.norm((position-target_position)[:2]) <= cfg.position_tolerance_m
                                       and rotation_error <= cfg.orientation_tolerance_rad)
                if (follow_pose_aligned if follow_required else xy_aligned):
                    if follow_required:
                        overhead_phase = 'following_target'
                        if self._moving_follow_started_at is None:
                            self._observe_moving_follow(now, position, target_position, target_velocity)
                        if self._moving_follow_complete:
                            self._overhead_pending = False
                    else:
                        self._overhead_pending = False
            self._overhead_phase = overhead_phase
        # Complete the one-second high follow above the block, then move the
        # enclosure point a small distance ahead of the predicted block.
        # Ramp the offset so the Cartesian target does not jump sideways.
        capture_active = (moving_speed > 1e-9 and not overhead_active
                          and cfg.moving_capture_lead_s > 0.)
        capture_lead_m = capture_lead_rate_m_s = 0.
        if capture_active:
            if self._moving_capture_started_at is None:
                self._moving_capture_started_at = now
            capture_elapsed = now-self._moving_capture_started_at
            if (cfg.moving_capture_timeout_s is not None
                    and capture_elapsed > cfg.moving_capture_timeout_s
                    and self.stage in ('approaching', 'descending')):
                raise RuntimeError(
                    f'随带下降/抓取窗口超时 ({capture_elapsed:.1f}s)：'
                    f'沿带误差 {along_error*1000:.1f} mm，'
                    f'横向误差 {np.linalg.norm((position-target_position)[:2]-along_error*moving_direction)*1000:.1f} mm，'
                    f'高度差 {(position[2]-target_position[2])*1000:.1f} mm')
            capture_lead_goal = min(moving_speed*cfg.moving_capture_lead_s,
                                    cfg.moving_capture_lead_max_m)
            ramp_fraction = min(1., capture_elapsed/cfg.moving_capture_ramp_s)
            capture_lead_m = capture_lead_goal*ramp_fraction**2*(3.-2.*ramp_fraction)
            if ramp_fraction < 1.:
                capture_lead_rate_m_s = (capture_lead_goal*6.*ramp_fraction*(1.-ramp_fraction)
                                         / cfg.moving_capture_ramp_s)
        capture_target = target_position.copy()
        capture_target[:2] += moving_direction*capture_lead_m
        capture_difference = (position-capture_target)[:2]
        capture_along_error = float(np.dot(capture_difference, moving_direction))
        capture_cross_error = float(np.linalg.norm(
            capture_difference-capture_along_error*moving_direction))
        capture_xy_error = float(np.linalg.norm(capture_difference))
        measured_clearance = position[2]-target_position[2]
        descent_xy_limit = (cfg.moving_descent_xy_tolerance_m if measured_clearance > .03
                            else min(cfg.moving_descent_xy_tolerance_m or float('inf'), .015))
        descent_pose_aligned = (capture_active
            and cfg.moving_descent_xy_tolerance_m is not None
            and capture_xy_error <= descent_xy_limit
            and (cfg.moving_descent_cross_tolerance_m is None
                 or capture_cross_error <= cfg.moving_descent_cross_tolerance_m)
            and rotation_error <= cfg.orientation_tolerance_rad)
        feedback_transition = (self.stage == 'approaching' and self._feedback_approach_active
                               and not overhead_active)
        reference_vertical_speed = 0.
        if feedback_transition:
            previous_height = self.height
            if not cfg.vertical_approach or xy_aligned or descent_pose_aligned:
                self.height = self._advance_descent(position[2]-target_position[2],
                                                    cfg.pregrasp_height_m, dt)
            if self.height <= cfg.pregrasp_height_m+1e-12:
                self.height = cfg.pregrasp_height_m
                self._feedback_approach_active = False
            # Once the position reference reaches this floor, do not keep
            # extrapolating the just-completed downward ramp past it.
            if not cfg.vertical_approach or self.height > cfg.pregrasp_height_m:
                reference_vertical_speed = (self.height-previous_height)/dt
        desired = capture_target + [0., 0., self.height]
        if overhead_phase == 'raising':
            desired[:2] += self._overhead_xy_offset
        feedforward = target_velocity.copy()
        feedforward[:2] += moving_direction*capture_lead_rate_m_s
        feedforward[2] += reference_vertical_speed
        error = float(np.linalg.norm(position-desired))
        close_vertical_error = float(position[2]-target['tcp_m'][2]-cfg.close_height_m)
        relative_speed = float(np.linalg.norm(actual_velocity-feedforward))
        # Taught alignment uses base XY. A separate one-sided progress check
        # prevents overhead closure without requiring exact measured final Z.
        alignment_error = float(np.linalg.norm((position-desired)[:2])) if cfg.horizontal_alignment_only else error
        alignment_speed = float(np.linalg.norm((actual_velocity-feedforward)[:2])) if cfg.horizontal_alignment_only else relative_speed
        aligned = (alignment_error <= cfg.position_tolerance_m and rotation_error <= cfg.orientation_tolerance_rad
                   and alignment_speed <= cfg.relative_speed_tolerance_m_s)
        # Keep the cycle that first commands the pregrasp reference separate
        # from final descent.
        if (self.stage == 'approaching' and (aligned or descent_pose_aligned)
                and not feedback_transition and not overhead_active):
            self.stage, self.stage_time = 'descending', now
        close_block_reason = None
        if self.stage == 'descending':
            final_height_already_commanded = self.height == cfg.close_height_m
            previous_height = self.height
            descend_aligned = ((xy_aligned or descent_pose_aligned) if cfg.vertical_approach else
                alignment_error <= .025 and rotation_error <= cfg.orientation_tolerance_rad)
            if descend_aligned:
                self.height = self._advance_descent(position[2]-target_position[2],
                                                    cfg.close_height_m, dt)
            if cfg.vertical_approach:
                reference_vertical_speed = ((self.height-previous_height)/dt
                    if self.height > cfg.close_height_m else 0.)
                feedforward[2] = target_velocity[2]+reference_vertical_speed
            if cfg.horizontal_alignment_only:
                desired[2] = target['tcp_m'][2]+self.height
                error = float(np.linalg.norm(position-desired))
            close_tolerance = (cfg.position_tolerance_m if cfg.close_position_tolerance_m is None
                               else cfg.close_position_tolerance_m)
            close_aligned = (alignment_error <= close_tolerance and rotation_error <= cfg.orientation_tolerance_rad
                             and (capture_active or alignment_speed <= cfg.relative_speed_tolerance_m_s)
                             and (cfg.close_vertical_tolerance_m is None
                                  or abs(close_vertical_error) <= cfg.close_vertical_tolerance_m+1e-9)
                             and (cfg.max_close_height_above_target_m is None
                                  or close_vertical_error <= cfg.max_close_height_above_target_m+1e-9))
            if moving_speed > 1e-9:
                if (cfg.moving_close_along_tolerance_m is not None
                        and abs(capture_along_error) > cfg.moving_close_along_tolerance_m):
                    close_aligned = False
                if (capture_active and cfg.moving_descent_cross_tolerance_m is not None
                        and capture_cross_error > cfg.moving_descent_cross_tolerance_m):
                    close_aligned = False
                if (cfg.moving_close_relative_speed_ratio is not None
                        and (self._moving_close_relative_speed_m_s is None
                             or self._moving_close_relative_speed_m_s >
                                moving_speed*cfg.moving_close_relative_speed_ratio)):
                    close_aligned = False
            # Submit the final Z command before counting alignment time. Even a
            # slow tick must not skip it by immediately replacing it with CLOSE.
            if cfg.horizontal_alignment_only and not final_height_already_commanded:
                close_aligned = False
            close_dwell = (cfg.moving_close_alignment_s if moving_speed > 1e-9
                           and cfg.moving_close_alignment_s is not None else cfg.alignment_s)
            if moving_speed > 1e-9 and cfg.moving_close_alignment_s is not None:
                if close_aligned and self.height == cfg.close_height_m:
                    if (self._moving_close_aligned_since is None
                            or now-self._moving_close_last_aligned_at > .30):
                        self._moving_close_aligned_since = now
                    self._moving_close_last_aligned_at = now
                    self.aligned_s = now-self._moving_close_aligned_since
                else:
                    self._moving_close_aligned_since = None
                    self._moving_close_last_aligned_at = None
                    self.aligned_s = 0.
            else:
                self.aligned_s = self.aligned_s+dt if close_aligned and self.height == cfg.close_height_m else 0.
            if self.aligned_s >= close_dwell-1e-9:
                self.stage, self.stage_time = 'closing', now
                self.close_requested = close_now = True
                self.close_tcp = position.copy()
                self.close_velocity = (target_velocity if cfg.vertical_approach else feedforward).copy()
                if (cfg.vertical_approach and cfg.hold_position_during_close
                        and np.linalg.norm(self.close_velocity[:2]) > 1e-9):
                    self.close_tcp[:2] = desired[:2]
                if cfg.hold_planned_height_during_close:
                    # The selected terminal Z is already the descent endpoint.
                    # Replacing it with delayed feedback here creates an upward
                    # target jump before CLOSE is sent by the runner.
                    self.close_tcp[2] = desired[2]
            else:
                if not final_height_already_commanded or self.height != cfg.close_height_m:
                    close_block_reason = 'final_height_reference_pending'
                elif (cfg.max_close_height_above_target_m is not None
                      and close_vertical_error > cfg.max_close_height_above_target_m):
                    close_block_reason = 'measured_height_too_high'
                elif rotation_error > cfg.orientation_tolerance_rad:
                    close_block_reason = 'orientation_error'
                elif (capture_active and cfg.moving_descent_cross_tolerance_m is not None
                      and capture_cross_error > cfg.moving_descent_cross_tolerance_m):
                    close_block_reason = 'cross_belt_error'
                elif (moving_speed > 1e-9 and cfg.moving_close_along_tolerance_m is not None
                      and abs(capture_along_error) > cfg.moving_close_along_tolerance_m):
                    close_block_reason = 'along_belt_error'
                elif alignment_error > close_tolerance:
                    close_block_reason = 'xy_error'
                elif not close_aligned:
                    close_block_reason = 'close_alignment_error'
                else:
                    close_block_reason = 'short_alignment_dwell'
        if self.stage == 'closing':
            if cfg.hold_position_during_close:
                # Retain the enclosure XY and locked conveyor translation.
                # Taught direct-terminal mode keeps the same planned Z; legacy
                # mode retains the complete measured enclosure pose.
                desired = self.close_tcp+self.close_velocity*(now-self.stage_time)
                feedforward = self.close_velocity.copy()
            if closure_ready and now-self.stage_time >= .25:
                self.capture_tcp, self.capture_center = position.copy(), vector(target['center_m'])
                self.capture_velocity = feedforward.copy()
                if (cfg.vertical_approach and cfg.hold_position_during_close
                        and np.linalg.norm(feedforward[:2]) > 1e-9):
                    # Preserve the moving enclosure command at handoff; using
                    # delayed measured XY here would command a backward swipe.
                    # Measured Z still defines the 5 cm lift and capture_tcp
                    # remains actual feedback for physical evidence checks.
                    self.lift_reference_tcp = position.copy()
                    self.lift_reference_tcp[:2] = desired[:2]
                self.stage, self.stage_time = 'lifting', now
        if ((feedback_transition or self.stage == 'descending') and moving_speed > 1e-9
                and cfg.moving_descent_catchup_gain_s_inv > 0.):
            # The terminal position remains the locked grasp pose. Increase
            # only the along-belt feedforward while measured TCP falls behind;
            # smoothing and a speed cap avoid the old abrupt wrist corrections.
            requested = min(cfg.moving_descent_catchup_max_m_s, .5*moving_speed,
                            cfg.moving_descent_catchup_gain_s_inv*max(0., -along_error))
            alpha = 1.-math.exp(-dt/.2)
            self._moving_descent_catchup_m_s += alpha*(requested-self._moving_descent_catchup_m_s)
            feedforward[:2] += moving_direction*self._moving_descent_catchup_m_s
        elif self.stage == 'closing' and moving_speed > 1e-9:
            # Do not make an abrupt velocity step at CLOSE. The planned
            # enclosure pose still follows the unmodified conveyor velocity.
            self._moving_descent_catchup_m_s *= math.exp(-dt/.25)
            feedforward[:2] += moving_direction*self._moving_descent_catchup_m_s
        else:
            self._moving_descent_catchup_m_s = 0.
        return dict(stage=self.stage, position_m=desired, velocity_m_s=feedforward,
                    close_now=close_now, position_error_m=error, relative_speed_m_s=relative_speed,
                    alignment_position_error_m=alignment_error,
                    alignment_relative_speed_m_s=alignment_speed,
                    alignment_dimensions='xy' if cfg.horizontal_alignment_only else 'xyz',
                    close_vertical_error_m=close_vertical_error,
                    descent_reference_lag_m=float(position[2]-desired[2]),
                    overhead_alignment_phase=overhead_phase,
                    vertical_descent_paused=bool(cfg.vertical_approach and not (xy_aligned or descent_pose_aligned)
                                                and self.stage in ('approaching', 'descending')),
                    moving_along_error_m=along_error if moving_speed > 1e-9 else None,
                    moving_capture_lead_m=capture_lead_m if capture_active else None,
                    moving_capture_along_error_m=capture_along_error if capture_active else None,
                    moving_capture_cross_error_m=capture_cross_error if capture_active else None,
                    close_block_reason=close_block_reason,
                    moving_close_relative_speed_m_s=self._moving_close_relative_speed_m_s,
                    moving_close_alignment_elapsed_s=self.aligned_s if moving_speed > 1e-9 else None,
                    moving_descent_catchup_m_s=self._moving_descent_catchup_m_s,
                    physical_grasp_verified=False,
                    **self._moving_follow_report(overhead_phase == 'following_target'
                                                 and not self._moving_follow_complete))
