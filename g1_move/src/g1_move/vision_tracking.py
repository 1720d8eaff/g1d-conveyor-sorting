"""Norfair 2.3 association for camera-frame geometry observations, without control IO.

The filter estimate is display/association data, never a replacement measurement.
Identity ambiguity ends the affected tracks; a later observation starts a new ID.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
import math

import numpy as np


GEOMETRY_METHOD = "observed_cluster_centroid"


def raw_geometry_position(location):
    """Return a valid current geometry observation, never a prediction/last value."""
    if not isinstance(location, dict) or location.get("position_method") != GEOMETRY_METHOD:
        return None
    if location.get("measurement_source", "geometry") != "geometry":
        return None
    if location.get("state", location.get("tracking_state", "observed")) != "observed":
        return None
    try:
        value = np.asarray(location.get("center_camera_m"), dtype=float)
    except (TypeError, ValueError):
        return None
    if value.shape != (3,) or not np.isfinite(value).all() or value[2] <= 0:
        return None
    return value


@dataclass(frozen=True)
class TrackingConfig:
    distance_threshold_m: float = 0.05
    ambiguity_margin_m: float = 0.015
    max_missing_s: float = 1.0
    measurement_std_m: float = 0.004
    acceleration_noise_density_m_s32: float = 0.05
    initial_velocity_std_m_s: float = 0.30
    hit_counter_max: int = 30
    max_speed_m_s: float = 0.60
    innovation_chi2_threshold: float = 11.344866730144373  # chi2.ppf(.99, df=3)
    confirmation_observations: int = 3
    max_prediction_horizon_s: float = 0.35
    max_prediction_radius_m: float = 0.08
    reflection_coast_enabled: bool = False


def _motion_model(dt, noise_density):
    """Continuous white acceleration: density units m / s**(3/2).

    Q(t1+t2) = F(t2) Q(t1) F(t2).T + Q(t2), so splitting a period
    without measurements cannot manufacture confidence.
    """
    eye = np.eye(3)
    transition = np.eye(6)
    transition[:3, 3:] = dt*eye
    covariance = noise_density**2*np.block([
        [dt**3/3*eye, dt**2/2*eye], [dt**2/2*eye, dt*eye]])
    return transition, covariance


class _TimeStepFilterFactory:
    """FilterPy's public F/Q interface, using seconds rather than Norfair period."""

    def __init__(self, config):
        self.config = config
        self.dt = 0.0

    def configure(self, kalman):
        kalman.F, kalman.Q = _motion_model(self.dt, self.config.acceleration_noise_density_m_s32)

    def create_filter(self, initial_detection):
        from filterpy.kalman import KalmanFilter

        kalman = KalmanFilter(dim_x=6, dim_z=3)
        kalman.H = np.hstack((np.eye(3), np.zeros((3, 3))))
        kalman.R = np.eye(3) * self.config.measurement_std_m ** 2
        kalman.P = np.diag([self.config.measurement_std_m ** 2] * 3
                           + [self.config.initial_velocity_std_m_s ** 2] * 3)
        kalman.x[:3, 0] = np.asarray(initial_detection).reshape(3)
        self.configure(kalman)
        return kalman


class VisionTracker:
    """Associate observations in one fixed camera frame and one monotonic clock.

    Requires the real ``norfair==2.3.0`` / FilterPy packages. Importing this module
    or using evaluation does not load these optional packages. Call ``reset``
    when the stream, ROI, camera configuration, or calibration changes.
    """

    def __init__(self, config: TrackingConfig | None = None, **config_overrides):
        if config is not None and config_overrides:
            raise ValueError("请使用 config 或单独参数，不能同时设置。")
        self.config = config or TrackingConfig(**config_overrides)
        if not isinstance(self.config.reflection_coast_enabled, bool):
            raise ValueError('reflection_coast_enabled 必须是布尔值。')
        for name in ("distance_threshold_m", "ambiguity_margin_m", "max_missing_s",
                     "measurement_std_m", "acceleration_noise_density_m_s32", "initial_velocity_std_m_s",
                     "max_speed_m_s", "innovation_chi2_threshold", "max_prediction_horizon_s",
                     "max_prediction_radius_m"):
            value = getattr(self.config, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"跟踪参数 {name} 必须是有限正数。")
        if self.config.ambiguity_margin_m >= self.config.distance_threshold_m:
            raise ValueError("身份歧义距离必须小于关联距离门限。")
        if not isinstance(self.config.hit_counter_max, int) or self.config.hit_counter_max < 2:
            raise ValueError("hit_counter_max 必须是不小于 2 的整数。")
        if (isinstance(self.config.confirmation_observations, bool) or
                not isinstance(self.config.confirmation_observations, int) or self.config.confirmation_observations < 3):
            raise ValueError("运动估计至少需要 3 次独立观测。")
        try:
            installed = version("norfair")
            if installed != "2.3.0":
                raise RuntimeError(f"此适配已固定 Norfair 2.3.0，当前为 {installed}。")
            from norfair import Detection, Tracker
            from filterpy.kalman import KalmanFilter  # noqa: F401
        except (ImportError, PackageNotFoundError) as exc:
            raise RuntimeError("实时关联需要 norfair==2.3.0 及其 FilterPy 依赖；当前环境未就绪。") from exc
        self._Detection, self._Tracker = Detection, Tracker
        self._generation = 0
        self.reset()

    def reset(self):
        self._generation += 1
        self._factory = _TimeStepFilterFactory(self.config)
        self._tracker = self._Tracker(
            distance_function=self._association_distance, distance_threshold=1.,
            initialization_delay=0, hit_counter_max=self.config.hit_counter_max,
            filter_factory=self._factory, past_detections_length=0,
        )
        self._last_timestamp = None
        self._seen_ids = set()
        self._last = {}
        self._consecutive = {}
        self._coast_histories = {}

    def metadata(self):
        return {"backend": "norfair", "backend_version": "2.3.0",
                "coordinate_frame": "camera", "position_method": GEOMETRY_METHOD,
                "thresholds": asdict(self.config), "generation": self._generation,
                "identity_ground_truth_available": False, "execution_allowed": False,
                "filter_time_unit": "seconds", "norfair_period": 1,
                "process_noise_model": "continuous_white_acceleration_spectral_density",
                "ambiguity_policy": "retire_affected_ids_and_restart_after_resolution",
                "association": "pre_update_3d_innovation_and_bounded_motion_gate",
                "lifetime_basis": "source_capture_seconds_not_frame_count",
                "camera_motion_assumption": "relative_camera_motion_only; world velocity requires synchronized verified camera poses",
                "world_velocity_available": False,
                "reflection_coast": {"enabled": self.config.reflection_coast_enabled,
                    "maximum_horizon_s": 2.0, "maximum_model_radius_m": .025,
                    "basis": "stable_observed_motion_in_fixed_camera_frame",
                    "requires_stationary_camera_or_external_motion_compensation": True},
                "uncertainty_scope": "model_assumed_not_calibrated",
                "prediction_policy": "explicit_prediction_copy_never_current_measurement"}

    def _candidate_distance(self, position, obj, *, predicted):
        """Gate BEFORE updating the filter, with both innovation and speed bounds.

        Norfair calls this after its predict(); ambiguity checks call it before
        predict(), so the transition must be applied exactly once in each path.
        """
        kalman = obj.filter
        if predicted:
            mean, covariance = kalman.x, kalman.P
        else:
            mean = kalman.F @ kalman.x
            covariance = kalman.F @ kalman.P @ kalman.F.T + kalman.Q
        delta = np.asarray(position) - mean[:3, 0]
        previous = self._last.get(self._id(obj))
        if previous is None:
            return float('inf')
        elapsed = max(0., self._association_timestamp - previous['timestamp_s'])
        history = self._coast_histories.get(self._id(obj))
        if history is not None and not history.accepts(self._association_timestamp, position):
            return float('inf')
        maximum_travel = self.config.distance_threshold_m + self.config.max_speed_m_s*elapsed
        if np.linalg.norm(np.asarray(position)-previous['position']) > maximum_travel:
            return float('inf')
        innovation = covariance[:3, :3] + kalman.R
        try:
            nis = float(delta @ np.linalg.solve(innovation, delta))
        except np.linalg.LinAlgError:
            return float('inf')
        if not math.isfinite(nis) or nis < -1e-9:
            return float('inf')
        return math.sqrt(max(0., nis)/self.config.innovation_chi2_threshold)

    def _association_distance(self, detection, obj):
        if self._id(obj) not in detection.data['candidate_track_ids']:
            return float('inf')
        return self._candidate_distance(detection.points[0], obj, predicted=True)

    def _kinematics(self, obj, timestamp_s, *, observed):
        count = self._consecutive.get(self._id(obj), 0)
        speed = float(np.linalg.norm(obj.filter.x[3:, 0]))
        confirmed = observed and count >= self.config.confirmation_observations and speed <= self.config.max_speed_m_s
        return dict(state='estimated' if confirmed else 'tentative' if observed else 'unavailable',
                    confirmed=confirmed, consecutive_observations=count, timestamp_s=timestamp_s,
                    velocity_camera_m_s=obj.filter.x[3:, 0].tolist() if observed else None,
                    position_covariance_m2=obj.filter.P[:3, :3].tolist() if observed else None,
                    velocity_covariance_m2_s2=obj.filter.P[3:, 3:].tolist() if observed else None,
                    reference_frame='camera', world_velocity_available=False,
                    uncertainty_scope='model_assumed_not_calibrated', execution_allowed=False)

    def predict(self, track_id, target_timestamp_s):
        """A non-mutating estimate in the SAME source clock and camera frame.

        Unknown source-to-host clock offsets must not be supplied as a horizon.
        Missing measurements can have a short, explicitly labelled prediction;
        they still have no current XYZ and prediction never grants execution.
        """
        result = dict(state='unavailable', position_camera_m=None, velocity_camera_m_s=None,
                      position_covariance_m2=None, target_timestamp_s=target_timestamp_s,
                      horizon_s=None, measurement_source='prediction', reference_frame='camera',
                      uncertainty_scope='model_assumed_not_calibrated', execution_allowed=False)
        try:
            if isinstance(target_timestamp_s, bool) or not math.isfinite(float(target_timestamp_s)):
                raise ValueError
            target_timestamp_s = float(target_timestamp_s)
        except (ValueError, TypeError):
            return {**result, 'target_timestamp_s': None, 'reason': 'invalid_target_timestamp'}
        result['target_timestamp_s'] = target_timestamp_s
        obj = next((o for o in self._tracker.tracked_objects if self._id(o) == track_id), None)
        previous = self._last.get(track_id)
        if obj is None or previous is None:
            return {**result, 'reason': 'track_unavailable'}
        horizon = target_timestamp_s-previous['timestamp_s']
        result.update(horizon_s=horizon, last_observed_timestamp_s=previous['timestamp_s'])
        if self._last_timestamp is None or target_timestamp_s < self._last_timestamp-1e-9:
            return {**result, 'reason': 'target_precedes_filter_time'}
        if self.config.reflection_coast_enabled:
            history = self._coast_histories.get(track_id)
            # Once the stable model is ready, use it throughout a blind interval;
            # switching at the ordinary horizon would jump both position and
            # uncertainty despite receiving no new measurement.
            if (history is not None and previous.get('motion_confirmed')
                    and (history.ready() or horizon > self.config.max_prediction_horizon_s+1e-9)):
                prediction = history.predict(target_timestamp_s)
                return {**result, **prediction, 'reference_frame': 'camera',
                        'world_velocity_available': False, 'execution_allowed': False}
        if horizon < 0 or horizon > self.config.max_prediction_horizon_s+1e-9:
            return {**result, 'reason': 'prediction_horizon_exceeded'}
        if not previous.get('motion_confirmed'):
            return {**result, 'reason': 'motion_not_confirmed'}
        dt = max(0., target_timestamp_s-self._last_timestamp)
        transition, process_covariance = _motion_model(dt, self.config.acceleration_noise_density_m_s32)
        covariance = transition @ obj.filter.P @ transition.T + process_covariance
        estimate = transition @ obj.filter.x
        radius = math.sqrt(max(0., float(np.linalg.eigvalsh(covariance[:3, :3])[-1]))*self.config.innovation_chi2_threshold)
        result['model_position_radius_99_m'] = radius
        if radius > self.config.max_prediction_radius_m:
            return {**result, 'reason': 'prediction_uncertainty_exceeded'}
        if np.linalg.norm(estimate[3:, 0]) > self.config.max_speed_m_s:
            return {**result, 'reason': 'estimated_speed_exceeded'}
        return {**result, 'state': 'available', 'reason': 'bounded_model_prediction_not_measurement',
                'position_camera_m': estimate[:3, 0].tolist(),
                'velocity_camera_m_s': estimate[3:, 0].tolist(),
                'position_covariance_m2': covariance[:3, :3].tolist()}

    def _id(self, obj):
        return f"track_{self._generation:03d}_{obj.id:04d}"

    @staticmethod
    def _set_state(row, state):
        row["state"] = row["tracking_state"] = state
        if state != 'observed':
            annotation = row.get('geometry_annotation')
            if isinstance(annotation, dict) and isinstance(annotation.get('model_center'), dict):
                row['geometry_annotation'] = {**annotation, 'model_center': {
                    **annotation['model_center'], 'state': 'unavailable',
                    'center_camera_m': None, 'center_torso_m': None,
                    'reason': '当前目标身份或观测不确定，模型约束中心不可用',
                    'failure_code': 'tracking_not_observed'}}
        return row

    def _unobserved(self, obj, sample_id, timestamp_s, state="missing", reason="not_observed"):
        previous = self._last[self._id(obj)]
        return self._set_state({
            "id": None, "track_id": self._id(obj), "sample_id": sample_id,
            "center_camera_m": None, "center_torso_m": None, "filtered_camera_m": None,
            "pixel_center": None, "pixel_bounds": None,
            "last_observed_m": previous["position"],
            "last_observed_timestamp_s": previous["timestamp_s"],
            "last_observed_sample_id": previous["sample_id"],
            "observation_age_s": timestamp_s - previous["timestamp_s"],
            "measurement_source": None, "position_method": GEOMETRY_METHOD,
            "tracking_reason": reason, "execution_allowed": False,
            "kinematics": self._kinematics(obj, timestamp_s, observed=False),
        }, state)

    def _ambiguities(self, positions, objects):
        """Conservative spatial ambiguity, not a claim to detect all ID switches."""
        bad_detections, bad_tracks = set(), set()
        gated = np.zeros((len(positions), len(objects)), dtype=bool)
        if len(positions) > 1:
            pairwise = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
            np.fill_diagonal(pairwise, np.inf)
            bad_detections.update(np.flatnonzero((pairwise < self.config.ambiguity_margin_m).any(axis=1)))
        if not objects or not len(positions):
            return bad_detections, bad_tracks, gated, set()
        predicted = []
        for obj in objects:
            history = self._coast_histories.get(self._id(obj))
            coast = history.predict(self._association_timestamp) if history is not None else {}
            predicted.append(coast['position_camera_m'] if coast.get('state') == 'available'
                             else (obj.filter.F @ obj.filter.x)[:3, 0])
        predicted = np.asarray(predicted)
        distance = np.linalg.norm(positions[:, None] - predicted[None, :], axis=2)
        gated = np.array([[self._candidate_distance(p, obj, predicted=False) < 1.
                           for obj in objects] for p in positions])
        # A one-frame outlier can create a tentative track with broad velocity
        # uncertainty. Do not let that track retire a clearly closer established
        # identity when the next valid observation arrives. Close alternatives
        # and competing confirmed identities remain ambiguous.
        confirmed = np.array([self._last[self._id(o)].get('identity_established', False)
                              for o in objects])
        original_candidates = gated.any(axis=0)
        for di in range(len(positions)):
            established = gated[di] & confirmed
            if established.any():
                best = distance[di, established].min()
                weaker = (~confirmed) & (distance[di] > best+self.config.ambiguity_margin_m)
                gated[di, weaker] = False
        # A tentative hypothesis with no remaining supporting candidate is
        # superseded, not an independent object to keep as a broad ghost track.
        superseded = set(np.flatnonzero(original_candidates & ~gated.any(axis=0) & ~confirmed))
        # A connected candidate group with unequal counts can be a merge, split,
        # occlusion, or entry. Its identity cannot be assumed from geometry alone.
        visited = set()
        for seed in range(len(positions)):
            if seed in visited or not gated[seed].any():
                continue
            ds, ts, pending = set(), set(), deque([seed])
            while pending:
                di = pending.popleft()
                if di in ds:
                    continue
                ds.add(di)
                for ti in np.flatnonzero(gated[di]):
                    if ti not in ts:
                        ts.add(int(ti))
                        pending.extend(int(x) for x in np.flatnonzero(gated[:, ti]))
            visited.update(ds)
            ambiguous = len(ds) != len(ts) or bool(ds & bad_detections)
            for di in ds:
                candidates = np.sort(distance[di, list(ts)])
                if len(candidates) > 1 and candidates[1] - candidates[0] <= self.config.ambiguity_margin_m:
                    ambiguous = True
            for ti in ts:
                candidates = np.sort(distance[list(ds), ti])
                if len(candidates) > 1 and candidates[1] - candidates[0] <= self.config.ambiguity_margin_m:
                    ambiguous = True
            if ambiguous:
                bad_detections.update(ds)
                bad_tracks.update(ts)
        return bad_detections, bad_tracks, gated, superseded

    def update(self, localizations, timestamp_s, sample_id):
        if isinstance(sample_id, bool) or not isinstance(sample_id, (str, int)) or sample_id == "":
            raise ValueError("采集 sample_id 必须是非空字符串或整数。")
        identity = (type(sample_id), sample_id)
        if identity in self._seen_ids:
            raise ValueError("重复采集 sample_id，未再次更新关联或统计。")
        if isinstance(timestamp_s, bool):
            raise ValueError("采集时间必须为同一时钟域的有限递增秒数。")
        timestamp_s = float(timestamp_s)
        if not math.isfinite(timestamp_s) or (self._last_timestamp is not None and timestamp_s <= self._last_timestamp):
            raise ValueError("采集时间未递增或无效；时钟域/流会话变化时请 reset。")
        if not isinstance(localizations, (list, tuple)):
            raise ValueError("localizations 必须是当前采集帧的观测列表。")
        self._factory.dt = 0.0 if self._last_timestamp is None else timestamp_s - self._last_timestamp
        self._association_timestamp = timestamp_s
        previous_objects = list(self._tracker.tracked_objects)
        expired = []
        for obj in previous_objects:
            identifier = self._id(obj)
            if timestamp_s-self._last[identifier]['timestamp_s'] <= self.config.max_missing_s:
                continue
            history = self._coast_histories.get(identifier)
            coast = history.predict(timestamp_s) if history is not None else {}
            if coast.get('state') != 'available':
                expired.append(obj)
        objects = [o for o in previous_objects if o not in expired]
        for obj in objects:
            self._factory.configure(obj.filter)
            # Norfair's frame counter must not shorten the seconds-based TTL at
            # high input rates. All objects reaching here passed the time gate.
            obj.hit_counter = max(2, obj.hit_counter)
        records, positions, output = [], [], []
        for location in localizations:
            if not isinstance(location, dict):
                raise ValueError("每个定位观测必须是对象。")
            row = dict(location)
            position = raw_geometry_position(location)
            row.update(sample_id=sample_id, track_id=None, filtered_camera_m=None, execution_allowed=False)
            if position is None:
                # Do not leave an old/predicted value in the current-measurement field.
                row.update(center_camera_m=None, center_torso_m=None, measurement_source=None,
                           tracking_reason="invalid_or_non_geometry_observation",
                           kinematics={'state': 'unavailable', 'confirmed': False, 'execution_allowed': False})
                output.append(self._set_state(row, "uncertain"))
            else:
                records.append(row)
                positions.append(position)
        positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        bad_detections, bad_tracks, gated, superseded = self._ambiguities(positions, objects)
        affected_ids = [self._id(objects[i]) for i in sorted(bad_tracks)]
        for index in sorted(bad_detections):
            row = records[index]
            row.update(measurement_source="geometry", candidate_track_ids=affected_ids,
                       tracking_reason="ambiguous_association_or_possible_merge_split",
                       kinematics={'state': 'unavailable', 'confirmed': False, 'execution_allowed': False})
            output.append(self._set_state(row, "uncertain"))
        for index in sorted(bad_tracks):
            output.append(self._unobserved(objects[index], sample_id, timestamp_s, "uncertain",
                                          "identity_ambiguous_track_retired"))
        for obj in expired:
            output.append(self._unobserved(obj, sample_id, timestamp_s, reason="track_expired"))
        for index in sorted(superseded):
            output.append(self._unobserved(objects[index], sample_id, timestamp_s, "uncertain",
                                          "unconfirmed_competitor_retired"))
        self._tracker.tracked_objects = [obj for i, obj in enumerate(objects) if i not in bad_tracks | superseded]
        detections = [self._Detection(points=position[None, :], data={"row": records[i], "sample_id": sample_id,
                      "candidate_track_ids": {self._id(objects[j]) for j in np.flatnonzero(gated[i])}})
                      for i, position in enumerate(positions) if i not in bad_detections]
        self._tracker.update(detections, period=1)
        for obj in self._tracker.tracked_objects:
            track_id = self._id(obj)
            if obj.last_detection.data["sample_id"] == sample_id:
                row = dict(obj.last_detection.data["row"])
                position = obj.last_detection.points[0].tolist()
                if self.config.reflection_coast_enabled:
                    from .vision_constant_velocity import StableMotionHistory
                    history = self._coast_histories.setdefault(track_id, StableMotionHistory())
                    # Reacquisition first validates against the old model above,
                    # then requires a fresh visible interval before long coasting.
                    if track_id in self._last and self._consecutive.get(track_id, 0) == 0:
                        history.clear()
                    history.observe(timestamp_s, position)
                row.update(track_id=track_id, center_camera_m=position,
                           filtered_camera_m=obj.estimate[0].tolist(), measurement_source="geometry",
                           last_observed_m=position, last_observed_timestamp_s=timestamp_s,
                           last_observed_sample_id=sample_id, observation_age_s=0.0,
                           tracking_reason="current_geometry_observation")
                self._consecutive[track_id] = self._consecutive.get(track_id, 0)+1
                row['kinematics'] = self._kinematics(obj, timestamp_s, observed=True)
                self._last[track_id] = {"position": position, "timestamp_s": timestamp_s, "sample_id": sample_id,
                                        "motion_confirmed": row['kinematics']['confirmed'],
                                        # Identity evidence survives a short gap; readiness
                                        # to publish velocity still requires reconfirmation.
                                        "identity_established": row['kinematics']['confirmed'] or
                                            self._last.get(track_id, {}).get('identity_established', False)}
                output.append(self._set_state(row, "observed"))
            else:
                self._consecutive[track_id] = 0
                output.append(self._unobserved(obj, sample_id, timestamp_s))
        retained = {self._id(obj) for obj in self._tracker.tracked_objects}
        self._last = {key: value for key, value in self._last.items() if key in retained}
        self._consecutive = {key: value for key, value in self._consecutive.items() if key in retained}
        self._coast_histories = {key: value for key, value in self._coast_histories.items() if key in retained}
        self._seen_ids.add(identity)
        self._last_timestamp = timestamp_s
        return output
