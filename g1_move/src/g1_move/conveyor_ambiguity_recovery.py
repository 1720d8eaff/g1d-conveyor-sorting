"""Pure association checks for bounded pre-start ambiguity recovery.

An anchor is immutable evidence of the last unique target, not an executable
trajectory. Passing one observation does not confirm an object or authorize
motion: callers still need distinct fresh frames, hand/board checks, a new
speed selection and a complete new plan. No transport or sleep lives here.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math

import numpy as np

from .conveyor_dynamic_vision import MAX_AGE_S as VISION_MAX_AGE_S


MAX_ANCHOR_AGE_S = 12.
MAX_ASSOCIATION_PLANAR_M = .025
MAX_ASSOCIATION_HEIGHT_M = .012
MAX_RETRIES = 10
RETRY_DELAY_S = .5


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('invalid '+name)
    return float(value)


def _identity(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError('invalid '+name)
    return value


def _seq(value, name):
    if type(value) is not int or value < 0:
        raise ValueError('invalid '+name)
    return value


def _vector(value, name):
    try:
        values = np.asarray(value, dtype=object)
        if values.shape != (3,):
            raise ValueError
        return tuple(_number(v, name) for v in values.tolist())
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('invalid '+name) from exc


def _roi(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('invalid recognition ROI') from exc


@dataclass(frozen=True)
class AmbiguityRecoveryAnchor:
    source_session: str
    camera_serial: str
    board_clock_id: str
    source_seq: int
    ambiguous_seq: int
    source_timestamp_s: float
    center_agv_m: tuple
    identity_velocity_agv_m_s: tuple
    recognition_roi_json: str
    object_width_m: float

    @classmethod
    def from_track(cls, track, board_clock_id, ambiguous_seq, recognition_roi, object_width_m):
        if track.ready is not True or not track.samples or track.speed_selection_invalidated:
            raise ValueError('ambiguity anchor requires a ready unique track')
        seq, timestamp, center = track.samples[-1]
        seq = _seq(seq, 'anchor sequence')
        ambiguous_seq = _seq(ambiguous_seq, 'ambiguous sequence')
        if ambiguous_seq <= seq:
            raise ValueError('ambiguous sequence must follow unique anchor')
        timestamp = _number(timestamp, 'anchor timestamp')
        if timestamp < 0.:
            raise ValueError('invalid anchor timestamp')
        width = _number(object_width_m, 'object width')
        if not .04 <= width <= .06:
            raise ValueError('object width outside existing cube trial')
        velocity = _vector(track.velocity_m_s, 'identity velocity')
        if abs(velocity[2]) > 1e-12 or math.hypot(*velocity[:2]) > .20+1e-12:
            raise ValueError('identity velocity outside existing horizontal conveyor range')
        return cls(_identity(track.session, 'camera session'),
                   _identity(track.camera_serial, 'camera serial'),
                   _identity(board_clock_id, 'board clock'), seq, ambiguous_seq,
                   timestamp, _vector(center, 'anchor center'), velocity,
                   _roi(recognition_roi), width)

    def validate_observation(self, metadata, center, now_board_s, board_clock_id,
                             recognition_roi, object_width_m):
        """Check one candidate against the original anchor; never advance it.

        Sequence/time checks here compare with the ambiguity/anchor. The caller
        must also reject duplicates or reversals among subsequent observations.
        The old velocity is used for association only, never returned as a new
        motion velocity or a valid speed selection.
        """
        if not isinstance(metadata, dict):
            raise ValueError('invalid observation metadata')
        if metadata.get('source_session') != self.source_session:
            raise ValueError('camera session changed during ambiguity recovery')
        if metadata.get('camera_serial') != self.camera_serial:
            raise ValueError('camera serial changed during ambiguity recovery')
        if board_clock_id != self.board_clock_id:
            raise ValueError('board clock changed during ambiguity recovery')
        if _roi(recognition_roi) != self.recognition_roi_json:
            raise ValueError('recognition ROI changed during ambiguity recovery')
        width = _number(object_width_m, 'object width')
        # This is the configured measured cube edge, not noisy fitted geometry.
        if abs(width-self.object_width_m) > 1e-12:
            raise ValueError('configured object width changed during ambiguity recovery')
        seq = _seq(metadata.get('seq'), 'observation sequence')
        if seq <= self.ambiguous_seq:
            raise ValueError('observation sequence did not advance beyond ambiguity')
        if ('sample_id' in metadata
                and metadata['sample_id'] != f'{self.source_session}:{seq}'):
            raise ValueError('observation sample identity mismatch')
        timestamp = _number(metadata.get('board_received_monotonic_s'), 'observation timestamp')
        now = _number(now_board_s, 'board time')
        if timestamp <= self.source_timestamp_s:
            raise ValueError('observation timestamp did not advance beyond anchor')
        age = now-timestamp
        if age < 0. or age > VISION_MAX_AGE_S+1e-12:
            raise ValueError('recovery observation stale or from future')
        anchor_age = now-self.source_timestamp_s
        if not 0. <= anchor_age <= MAX_ANCHOR_AGE_S+1e-12:
            raise ValueError('original ambiguity anchor expired')
        position = np.asarray(_vector(center, 'observation center'))
        velocity = np.asarray(self.identity_velocity_agv_m_s)
        predicted = np.asarray(self.center_agv_m)+velocity*(timestamp-self.source_timestamp_s)
        residual = position-predicted
        speed = float(np.linalg.norm(velocity[:2]))
        if speed > 1e-12:
            direction = velocity[:2]/speed
            along = float(residual[:2]@direction)
            cross = float(np.linalg.norm(residual[:2]-along*direction))
        else:
            # A stationary anchor has no along direction: use a fixed disk.
            along, cross = 0., float(np.linalg.norm(residual[:2]))
        if abs(along) > MAX_ASSOCIATION_PLANAR_M+1e-12 or cross > MAX_ASSOCIATION_PLANAR_M+1e-12:
            raise ValueError('target moved outside original ambiguity association corridor')
        if abs(float(residual[2])) > MAX_ASSOCIATION_HEIGHT_M+1e-12:
            raise ValueError('target height changed outside original ambiguity association corridor')
        return dict(association_consistent=True, execution_allowed=False,
                    physical_identity_verified=False, old_velocity_used_for_association_only=True,
                    seq=seq, observation_age_s=age, anchor_age_s=anchor_age,
                    predicted_anchor_center_agv_m=predicted.tolist(),
                    residual_agv_m=residual.tolist(), along_residual_m=along,
                    cross_residual_m=cross, height_residual_m=float(residual[2]))

    def snapshot(self):
        return dict(source_session=self.source_session, camera_serial=self.camera_serial,
                    board_clock_id=self.board_clock_id, source_seq=self.source_seq,
                    ambiguous_seq=self.ambiguous_seq, source_timestamp_s=self.source_timestamp_s,
                    center_agv_m=list(self.center_agv_m),
                    identity_velocity_agv_m_s=list(self.identity_velocity_agv_m_s),
                    recognition_roi=json.loads(self.recognition_roi_json),
                    object_width_m=self.object_width_m, max_anchor_age_s=MAX_ANCHOR_AGE_S,
                    max_along_residual_m=MAX_ASSOCIATION_PLANAR_M,
                    max_cross_residual_m=MAX_ASSOCIATION_PLANAR_M,
                    max_height_residual_m=MAX_ASSOCIATION_HEIGHT_M,
                    identity_reference_only=True, execution_allowed=False)


class PrestartTargetAmbiguity(RuntimeError):
    def __init__(self, anchor, reason='multiple_supported_objects'):
        if not isinstance(anchor, AmbiguityRecoveryAnchor):
            raise ValueError('a verified ambiguity anchor is required')
        self.anchor, self.reason = anchor, reason
        super().__init__('启动前同一目标出现短暂多目标歧义，需要重新观测')


@dataclass
class RetryBudget:
    """One shared counter across candidate, planning and ambiguity retries."""
    used: int = 0
    limit: int = MAX_RETRIES
    delay_s: float = RETRY_DELAY_S

    def __post_init__(self):
        if (type(self.limit) is not int or not 0 <= self.limit <= MAX_RETRIES
                or type(self.used) is not int or not 0 <= self.used <= self.limit):
            raise ValueError('invalid shared retry budget')
        delay = _number(self.delay_s, 'retry delay')
        if delay != RETRY_DELAY_S:
            raise ValueError('retry delay must remain 0.5 seconds')

    @property
    def remaining(self):
        return self.limit-self.used

    def claim(self):
        if self.used >= self.limit:
            raise RuntimeError('shared planning/ambiguity retry budget exhausted')
        self.used += 1
        return self.used
