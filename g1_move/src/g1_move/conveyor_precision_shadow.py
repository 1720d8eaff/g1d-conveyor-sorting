"""Optional post-lock vision sampling, isolated from the arm control loop.

The existing LatestVision worker owns all camera/network access. This sampler
only reads its small JSON cache. ``publish_live`` publishes an already-read,
immutable board response by reference; it performs no copying, locking, FK,
transport, or file IO. Pairing/copying happens in the background. All buffered
positions remain camera-frame observations for analysis after motion ends.
"""
from __future__ import annotations

from collections import Counter, deque
import json
import math
import threading
import time

from .conveyor_camera_pose import FramePoseUnavailable, waist_at_frame
from .conveyor_cube_localization import (
    NETWORK_MODE, CUBE_MODE, LocalizationUnavailable, camera_center,
    localization_mode as resolve_localization_mode,
)
from .conveyor_online_visual import localization_center_definition


_METADATA_FIELDS = (
    'host_clock_id', 'host_received_monotonic_s', 'board_received_monotonic_s',
    'board_received_unix_s', 'camera_serial', 'source_session', 'seq',
    'depth_timestamp_ms', 'depth_timestamp_domain', 'board_clock_id',
)
_MEASUREMENT_FIELDS = (
    'status', 'reason', 'object_color', 'target_camera_m', 'source_session', 'seq', 'sample_id',
    'camera_serial', 'target_definition', 'width_m', 'width_source',
    'pixel_bounds', 'belt_normal_camera', 'support_plane_offset_m',
    'observed_top_center_camera_m', 'region_observation', 'reason_code',
    'failure_stage', 'color_component_count', 'supported_color_fragment_count',
    'supported_object_count', 'association_diagnostics', 'fragment_grouping',
    'recognition_roi',
)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class PrecisionShadowSampler:
    """Bounded diagnostic recorder; never produces a robot command or gate.

    Frame identity is camera-session identity, not persistent object identity.
    Uniqueness of the currently supported object does not prove it is the same
    physical cube. The receipt timestamps are explicitly not exposure times.

    Caller contract: responses passed to ``publish_live`` must not be mutated
    afterward. A normal decoded board response meets this contract. Only the
    worker creates/copies buffered records. No robot model is shared with it.
    """

    def __init__(self, vision, session, camera_serial, board_clock_id, locked_seq,
                 max_frames=128, *, poll_interval_s=.05, max_frame_age_s=.7,
                 clock=time.monotonic, localization_mode=NETWORK_MODE):
        self._vision = vision
        self._session = session
        self._camera_serial = camera_serial
        self._board_clock_id = board_clock_id
        self._locked_seq = locked_seq
        self._clock = clock
        self._latest_live = None
        self._stop = threading.Event()
        self._thread = None
        self._frames = deque(maxlen=128)
        self._reasons = Counter()
        self._recent_rejections = deque(maxlen=32)
        self._last_processed_key = None
        self._waiting_key = None
        self._last_seq = locked_seq
        self._last_frame_s = None
        self._last_error = None
        self._poll_count = self._captured = self._rejected = self._overwritten = 0
        self._duplicate_polls = self._future_wait_polls = self._missing_live_polls = 0
        self._pose_wait_polls = self._feedback_wait_polls = 0
        self._poll_interval_s = .05
        self._max_frame_age_s = .7
        self._configuration_error = None
        self._localization_mode = NETWORK_MODE
        self._center_definition = localization_center_definition(NETWORK_MODE)
        self._snapshot = dict(frames=(), stats={})
        try:
            self._localization_mode = resolve_localization_mode(
                {'conveyor_localization_mode': localization_mode})
            self._center_definition = localization_center_definition(self._localization_mode)
            if (not all(isinstance(v, str) and v for v in
                        (session, camera_serial, board_clock_id))
                    or type(locked_seq) is not int or locked_seq < -1
                    or type(max_frames) is not int or not 1 <= max_frames <= 512
                    or not _finite(poll_interval_s) or not .005 <= poll_interval_s <= 1.
                    or not _finite(max_frame_age_s) or not 0. < max_frame_age_s <= 3.):
                raise ValueError('invalid precision shadow configuration')
            self._frames = deque(maxlen=max_frames)
            self._poll_interval_s = float(poll_interval_s)
            self._max_frame_age_s = float(max_frame_age_s)
        except Exception as exc:
            self._configuration_error = str(exc)
            self._reasons['configuration_error'] += 1
        self._publish_snapshot()

    def publish_live(self, live):
        """Publish the existing response reference without waiting or copying."""
        self._latest_live = live

    def start(self):
        """Start only a cache reader; optional startup errors are diagnostic."""
        if self._thread is not None or self._stop.is_set() or self._configuration_error:
            return self
        try:
            self._thread = threading.Thread(target=self._run,
                name='conveyor-precision-shadow', daemon=True)
            self._thread.start()
        except Exception as exc:
            self._last_error = f'{type(exc).__name__}: {exc}'
            self._reasons['worker_start_error'] += 1
            self._publish_snapshot()
        return self

    def _publish_snapshot(self):
        # One writer publishes a detached container atomically. Recorded rows
        # are never mutated, so finish never needs a worker-owned lock.
        self._snapshot = dict(frames=tuple(self._frames), stats=dict(
            schema_version=1, diagnostic_only=True, applied_to_motion=False,
            physical_grasp_verified=False, persistent_object_identity_verified=False,
            association_basis='one_supported_object_in_locked_camera_session',
            time_semantics='board_receipt_not_exposure',
            localization_mode=self._localization_mode,
            center_definition=self._center_definition,
            source_session=self._session, camera_serial=self._camera_serial,
            board_clock_id=self._board_clock_id, locked_seq=self._locked_seq,
            max_frames=self._frames.maxlen, captured_frame_count=self._captured,
            buffered_frame_count=len(self._frames), overwritten_frame_count=self._overwritten,
            rejected_frame_count=self._rejected, poll_count=self._poll_count,
            duplicate_poll_count=self._duplicate_polls,
            future_frame_wait_poll_count=self._future_wait_polls,
            missing_live_poll_count=self._missing_live_polls,
            frame_pose_wait_poll_count=self._pose_wait_polls,
            fresh_feedback_wait_poll_count=self._feedback_wait_polls,
            reasons=dict(self._reasons), recent_rejections=tuple(self._recent_rejections),
            last_accepted_seq=self._last_seq, last_error=self._last_error,
            configuration_error=self._configuration_error))

    @staticmethod
    def _key(packet):
        if not isinstance(packet, dict):
            return ('invalid_packet', type(packet).__name__)
        metadata = packet.get('metadata')
        measurement = packet.get('measurement')
        metadata = metadata if isinstance(metadata, dict) else {}
        measurement = measurement if isinstance(measurement, dict) else {}
        # repr keeps malformed unhashable identity fields diagnostic-only.
        return tuple(repr(value) for value in (
            metadata.get('source_session'), metadata.get('camera_serial'),
            metadata.get('seq'), packet.get('error'), measurement.get('status')))

    def _reject(self, reason, packet=None, *, detail=None):
        self._rejected += 1
        self._reasons[reason] += 1
        metadata = packet.get('metadata') if isinstance(packet, dict) else None
        metadata = metadata if isinstance(metadata, dict) else {}
        record = dict(reason=reason,
                      seq=metadata.get('seq') if type(metadata.get('seq')) is int else None,
                      source_board_s=(metadata.get('board_received_monotonic_s')
                                      if _finite(metadata.get('board_received_monotonic_s')) else None))
        if detail is not None:
            record['detail'] = str(detail)[:300]
        self._recent_rejections.append(record)

    def _pair(self, packet, live):
        """Validate and copy one pair in the sampler thread, never in publish."""
        if not isinstance(packet, dict):
            return 'invalid_vision_packet', None
        metadata, measurement = packet.get('metadata'), packet.get('measurement')
        if not isinstance(metadata, dict) or not isinstance(measurement, dict):
            return 'invalid_vision_packet', None
        if packet.get('error'):
            return 'vision_worker_error', None
        if (metadata.get('source_session') != self._session
                or metadata.get('camera_serial') != self._camera_serial):
            return 'camera_identity_changed', None
        seq = metadata.get('seq')
        if type(seq) is not int or seq < 0:
            return 'invalid_frame_sequence', None
        if seq <= self._last_seq:
            return 'nonadvancing_frame_sequence', None
        if measurement.get('status') != 'ready':
            return 'measurement_not_ready', None
        if (measurement.get('source_session') != self._session
                or measurement.get('camera_serial') != self._camera_serial
                or measurement.get('seq') != seq
                or measurement.get('sample_id') != f'{self._session}:{seq}'):
            return 'measurement_frame_identity_mismatch', None
        if (type(measurement.get('supported_object_count')) is not int
                or measurement['supported_object_count'] != 1):
            return 'not_one_supported_object', None
        if self._localization_mode == NETWORK_MODE:
            # Retain the baseline packet validation and rejection reason.
            point = measurement.get('target_camera_m')
            if not isinstance(point, (tuple, list)) or len(point) != 3 or not all(map(_finite, point)):
                return 'invalid_camera_point', None
        try:
            selection = (dict(measurement=dict(target_camera_m=point))
                         if self._localization_mode == NETWORK_MODE else measurement)
            selected_center = camera_center(selection, self._localization_mode,
                identity={key: metadata.get(key) for key in ('source_session', 'camera_serial', 'seq')})
        except LocalizationUnavailable as exc:
            self._last_error = f'{type(exc).__name__}: {exc}'
            return ('localization:'+exc.reason_code if self._localization_mode == CUBE_MODE
                    else 'invalid_camera_point'), None
        if not isinstance(live, dict):
            return 'waiting_for_live_state', None
        if live.get('board_clock_id') != self._board_clock_id:
            return 'board_clock_changed', None
        packet_clock = metadata.get('board_clock_id')
        if packet_clock is not None and packet_clock != self._board_clock_id:
            return 'frame_board_clock_mismatch', None
        stamp, now = metadata.get('board_received_monotonic_s'), live.get('sample_monotonic')
        if not _finite(stamp) or not _finite(now):
            return 'invalid_board_timestamp', None
        if self._last_frame_s is not None and stamp <= self._last_frame_s:
            return 'nonadvancing_frame_time', None
        if stamp > now:
            return 'waiting_for_future_frame_state', None
        if now-stamp > self._max_frame_age_s:
            return 'frame_not_fresh', None
        # Feedback/pose availability can recover on the next existing board
        # response. Always expire the frame before considering such a wait.
        if live.get('feedback_fresh') is not True:
            return 'waiting_for_fresh_feedback', None
        try:
            _, evidence = waist_at_frame(live, stamp)
        except FramePoseUnavailable as exc:
            self._last_error = f'{type(exc).__name__}: {exc}'
            return 'waiting_for_frame_pose', None
        except Exception as exc:
            self._last_error = f'{type(exc).__name__}: {exc}'
            return 'frame_pose_invalid', None
        history = live['waist_feedback_history']
        before = [row for row in history if row['received_monotonic_s'] <= stamp]
        after = [row for row in history if row['received_monotonic_s'] > stamp]
        paired_history = ([before[-1]] if before else []) + ([after[0]] if after else [])
        compact_live = dict(
            board_clock_id=live['board_clock_id'], sample_monotonic=now,
            feedback_fresh=True, positions=live.get('positions'),
            waist_feedback_history_available=True, waist_feedback_history=paired_history,
            waist_feedback_history_time_semantics='board_lowstate_receipt_monotonic',
            precision_shadow_pose_evidence=evidence)
        small_packet = dict(
            metadata={key: metadata[key] for key in _METADATA_FIELDS if key in metadata},
            measurement={key: measurement[key] for key in _MEASUREMENT_FIELDS if key in measurement},
            ready=True, error=None, physical_grasp_verified=False,
            precision_shadow=dict(time_semantics='board_receipt_not_exposure',
                persistent_object_identity_verified=False, applied_to_motion=False,
                localization_mode=self._localization_mode,
                center_definition=self._center_definition,
                selected_center_camera_m=selected_center.tolist(),
                geometry_reference_separate_from_visible_centroid=True,
                sampled_host_monotonic_s=self._clock()))
        for name in ('source_age_s', 'observed_local_monotonic_s',
                     'received_local_monotonic_s', 'processing_ms'):
            if _finite(packet.get(name)):
                small_packet[name] = packet[name]
        # JSON copying excludes arrays, object hooks and hidden/display payloads;
        # it occurs only in this background thread, never in the control loop.
        encoded = json.dumps([small_packet, compact_live], allow_nan=False,
                             ensure_ascii=False, separators=(',', ':'))
        if len(encoded.encode('utf-8')) > 131072:
            return 'oversized_shadow_pair', None
        detached_packet, detached_live = json.loads(encoded)
        return None, (detached_packet, detached_live)

    def _sample_once(self):
        self._poll_count += 1
        try:
            packet = self._vision.read_latest()
            if self._stop.is_set():
                return
            key = self._key(packet)
            if key == self._last_processed_key:
                self._duplicate_polls += 1
                return
            reason, pair = self._pair(packet, self._latest_live)
            if reason in ('waiting_for_live_state', 'waiting_for_future_frame_state',
                          'waiting_for_frame_pose', 'waiting_for_fresh_feedback'):
                if reason == 'waiting_for_live_state':
                    self._missing_live_polls += 1
                elif reason == 'waiting_for_future_frame_state':
                    self._future_wait_polls += 1
                elif reason == 'waiting_for_frame_pose':
                    self._pose_wait_polls += 1
                else:
                    self._feedback_wait_polls += 1
                if self._waiting_key != (key, reason):
                    self._reasons[reason] += 1
                    self._waiting_key = (key, reason)
                return
            self._waiting_key = None
            self._last_processed_key = key
            if reason:
                self._reject(reason, packet, detail=(packet.get('error')
                    if isinstance(packet, dict) else None))
                return
            if self._stop.is_set():
                return
            if len(self._frames) == self._frames.maxlen:
                self._overwritten += 1
            self._frames.append(pair)
            self._captured += 1
            self._last_seq = pair[0]['metadata']['seq']
            self._last_frame_s = pair[0]['metadata']['board_received_monotonic_s']
        except Exception as exc:
            # Transport/perception/optional diagnostics cannot fail the writer.
            # BaseException deliberately propagates (including Ctrl-C/SystemExit).
            self._last_error = f'{type(exc).__name__}: {exc}'
            self._reject('sampler_error', detail=self._last_error)
        finally:
            self._publish_snapshot()

    def _run(self):
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self._poll_interval_s)

    def finish(self, timeout_s=.2):
        """Bounded stop; a stuck reader cannot block or fail control cleanup."""
        self._stop.set()
        timeout = min(1., max(0., float(timeout_s))) if _finite(timeout_s) else .2
        thread = self._thread
        join_error = None
        if thread is not None:
            try:
                thread.join(timeout)
            except Exception as exc:
                join_error = f'{type(exc).__name__}: {exc}'
        # No sampler lock is acquired. The published snapshot owns immutable
        # row references; a later-returning worker cannot alter this result.
        snapshot = self._snapshot
        stats = {**snapshot['stats'], 'reasons': dict(snapshot['stats']['reasons']),
                 'recent_rejections': [dict(row) for row in snapshot['stats']['recent_rejections']],
                 'worker_still_running': bool(thread is not None and thread.is_alive()),
                 'finish_join_timeout_s': timeout, 'finish_join_error': join_error}
        return dict(frames=list(snapshot['frames']), stats=stats)
