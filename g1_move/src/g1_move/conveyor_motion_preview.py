"""Background, read-only motion preview from the existing RGB-D service.

Only LatestVision and GET /state/live perform IO. Camera poses use the original
URDF's AGV-to-torso chain and receipt-matched waist feedback; no collision model,
robot command, camera ownership, or grasp inference is created here.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

from .conveyor_camera_pose import rigid_transform, waist_at_frame
from .conveyor_dynamic_vision import LatestVision, boot_clock_id, source_age
from .conveyor_prediction_display import DISPLAY_HORIZONS_S, build_motion_preview
from .conveyor_target_motion import ConveyorMotionHistory, normalize_motion_settings
from .model import _joint_transform
from .perception_io import read_calibration


def _finite(value, reason):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(reason)
    return float(value)


class TorsoFK:
    """Small XML-only FK, with the same original URDF as dynamic execution."""
    def __init__(self, root, *, urdf_path=None):
        path = (Path(urdf_path) if urdf_path else Path(root).resolve().parent/
            'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/ros_packages/'
            'g1_d_description/g1_d_ros.urdf')
        parents = {j.find('child').get('link'): j for j in ET.parse(path).findall('joint')}
        chain, seen, child = [], set(), 'torso_link'
        while child != 'AGV_link':
            if child in seen or child not in parents:
                raise ValueError('missing_original_AGV_to_torso_chain')
            seen.add(child)
            joint = parents[child]
            chain.append(joint)
            child = joint.find('parent').get('link')
        self.chain = tuple(reversed(chain))

    def __call__(self, waist, lift_reference_m):
        height = _finite(lift_reference_m, 'invalid_column_reference')
        if not 0 <= height <= .5:
            raise ValueError('invalid_column_reference')
        values = {**waist, 'LZ_mt_Joint': height/2., 'LZ_it_Joint': height/2.}
        transform = np.eye(4)
        for joint in self.chain:
            value = 0.
            if joint.get('type') != 'fixed':
                name = joint.get('name')
                value = _finite(values.get(name), 'missing_measured_torso_joint:'+name)
                limit = joint.find('limit')
                if limit is not None and not (float(limit.get('lower'))-1e-7 <= value
                                              <= float(limit.get('upper'))+1e-7):
                    raise ValueError('torso_joint_outside_original_urdf:'+name)
            transform = transform @ _joint_transform(joint, value)
        return rigid_transform(transform)


def _empty(settings, reason, metadata=None):
    metadata = metadata or {}
    session, seq = metadata.get('source_session'), metadata.get('seq')
    sample = f'{session}:{seq}' if session is not None and seq is not None else None
    result = dict(source_session=session, sample_id=sample, source_seq=seq,
        frame_id='torso_link', receive_age_s=None, current=False,
        visual_speed_cm_s=None, prediction_speed_cm_s=None, velocity_source=settings['mode'],
        manual_speed_cm_s=settings['manual_speed_cm_s'], direction_status='waiting',
        direction_vector=None, reason=reason, display_only=True, execution_allowed=False,
        time_semantics='board_receipt_not_exposure',
        display_predictions=dict(frame_id='torso_link', source_seq=seq, source_sample_id=sample,
            display_only=True, execution_allowed=False, reason=reason,
            points=[dict(horizon_s=h, position_m=None, uncertainty_m=None,
                         status='unavailable', reason=reason) for h in DISPLAY_HORIZONS_S]))
    if 'manual_direction' in settings:
        result.update(manual_direction=settings['manual_direction'], direction_reference_frame='AGV_link')
    return result


def _expire(result, reason):
    result.update(current=False, reason=reason, visual_speed_cm_s=None,
                  prediction_speed_cm_s=None, direction_status='waiting', direction_vector=None)
    forecasts = result['display_predictions']
    forecasts['reason'] = reason
    for point in forecasts['points']:
        point.update(position_m=None, uncertainty_m=None, status='unavailable', reason=reason)
    return result


class MotionPreview:
    """Cache-only snapshots; cancellation never waits for an in-flight GET.

    A generation token prevents an old worker publishing after pause/resume.
    The worker lock serializes shutdown/startup, so rapidly toggling the page
    does not create competing observers. All slow operations happen off-thread.
    """
    def __init__(self, root, board, *, clock=time.monotonic, clock_id=None,
                 vision_factory=None, history_factory=None, preview_builder=None,
                 torso_fk=None, reference_reader=None, calibration_reader=None,
                 poll_interval_s=.05):
        self.root, self.board, self.clock = Path(root), board, clock
        self.clock_id = clock_id
        self._vision_factory = vision_factory or LatestVision
        self._history_factory = history_factory or ConveyorMotionHistory
        self._preview_builder = preview_builder or build_motion_preview
        self._torso_fk = torso_fk
        self._reference_reader = reference_reader
        self._calibration_reader = calibration_reader or (
            lambda: read_calibration(self.root/'config/grasp_calibration.json'))
        self._poll_interval_s = max(.001, float(poll_interval_s))
        self._lock, self._worker_lock = threading.Lock(), threading.Lock()
        self._session, self._cache, self._cache_at = None, None, None
        self._closed = False

    def snapshot(self, settings, enabled=False):
        settings = normalize_motion_settings(settings)
        with self._lock:
            if self._closed or not enabled:
                if self._session is not None:
                    self._session.cancel.set()
                self._session, self._cache, self._cache_at = None, None, None
                return _empty(settings, 'preview_closed' if self._closed else 'preview_disabled')
            if self._session is None or self._session.settings != settings:
                if self._session is not None:
                    self._session.cancel.set()
                session = SimpleNamespace(settings=settings, cancel=threading.Event())
                self._session, self._cache, self._cache_at = session, None, None
                threading.Thread(target=self._run, args=(session,),
                                 name='conveyor-motion-preview', daemon=True).start()
            if self._cache is None:
                return _empty(settings, 'waiting_for_vision_worker')
            result = deepcopy(self._cache)
            elapsed = self.clock()-self._cache_at
            age = result.get('receive_age_s')
            if type(age) in (int, float):
                result['receive_age_s'] = age+max(0., elapsed)
                if result['receive_age_s'] > 1.:
                    _expire(result, 'stale_observation')
            if elapsed < -1e-6:
                _expire(result, 'local_clock_reversed')
            return result

    def close(self):
        with self._lock:
            self._closed = True
            if self._session is not None:
                self._session.cancel.set()
            self._session, self._cache, self._cache_at = None, None, None

    def _publish(self, session, result, now):
        with self._lock:
            if self._session is session and not session.cancel.is_set() and not self._closed:
                self._cache, self._cache_at = result, now

    def _run(self, session):
        with self._worker_lock:
            if session.cancel.is_set():
                return
            vision = None
            try:
                clock_id = self.clock_id or boot_clock_id()
                torso_fk = self._torso_fk or TorsoFK(self.root)
                reference_reader = self._reference_reader
                if reference_reader is None:
                    from .conveyor_joint_state import ConfiguredJointStateReader
                    reference_reader = ConfiguredJointStateReader(None,
                        self.root/'config/hardware.json')._reference
                history = self._history_factory(motion_settings=session.settings, window_s=3.,
                    min_span_s=.35, max_prediction_horizon_s=20., max_prediction_radius_m=.010)
                vision = self._vision_factory(clock=self.clock, clock_id=clock_id)
                vision.start()
                identity, last_key, last_seq, last_stamp = None, None, -1, None
                while not session.cancel.is_set():
                    packet, metadata = None, {}
                    try:
                        packet = vision.read_latest()
                        if packet is None:
                            session.cancel.wait(self._poll_interval_s)
                            continue
                        metadata = packet.get('metadata') or {}
                        measurement = packet.get('measurement') or {}
                        if measurement.get('status') == 'error':
                            raise ValueError(measurement.get('reason') or 'vision_worker_error')
                        key = (metadata.get('source_session'), metadata.get('camera_serial'), metadata.get('seq'))
                        if key == last_key:
                            session.cancel.wait(self._poll_interval_s)
                            continue
                        last_key = key
                        source_age(metadata, self.clock(), clock_id)
                        calibration = self._calibration_reader()
                        reference = reference_reader()
                        height, source = reference
                        if metadata['camera_serial'] != calibration.get('camera_serial'):
                            history.clear()
                            raise ValueError('camera_serial_mismatch')
                        mount = rigid_transform(calibration['T_torso_camera'])
                        started = self.clock()
                        live = self.board.request('/state/live')
                        received = self.clock()
                        if session.cancel.is_set():
                            break
                        rtt = _finite(received-started, 'invalid_state_round_trip')
                        age = _finite(live.get('lowstate_age'), 'invalid_lowstate_age')
                        if (live.get('mode') != 'hardware' or live.get('hardware_enabled') is not True
                                or live.get('feedback_fresh') is not True or rtt < 0 or age < 0
                                or age+rtt > .10):
                            raise ValueError('fresh_board_feedback_required')
                        boot = live.get('board_clock_id')
                        new_identity = (metadata['source_session'], metadata['camera_serial'], boot,
                            float(height), tuple(mount.ravel()),
                            (measurement.get('recognition_roi') or {}).get('revision', 0))
                        if new_identity != identity:
                            history.clear()
                            identity, last_seq, last_stamp = new_identity, -1, None
                        if (not boot or source.get('boot_id') != boot
                                or source.get('kind') != 'column_motion_result_snapshot'
                                or source.get('current_boot_verified') is not True
                                or source.get('zero_confirmed_this_boot') is not True
                                or source.get('continuous_feedback') is not False):
                            history.clear()
                            raise ValueError('column_reference_boot_mismatch')
                        if reference_reader() != reference:
                            history.clear()
                            raise ValueError('column_reference_changed_during_frame')
                        stamp = metadata['board_received_monotonic_s']
                        board_now = _finite(live.get('sample_monotonic'), 'missing_board_sample_time')
                        board_age = board_now-stamp+rtt
                        if board_age < -.02:
                            history.clear()
                            raise ValueError('frame_board_clock_mismatch')
                        age = max(received-metadata['host_received_monotonic_s'], board_age)
                        if age < 0 or age > 1.:
                            raise ValueError('stale_observation')
                        seq = metadata['seq']
                        if seq <= last_seq or (last_stamp is not None and stamp <= last_stamp):
                            raise ValueError('out_of_order_observation')
                        last_seq = seq
                        if measurement.get('status') != 'ready':
                            if 'manual_direction' in session.settings:
                                history.clear()
                            raise ValueError('target_not_ready')
                        sample_id = f'{metadata["source_session"]}:{seq}'
                        if (any(measurement.get(field, metadata[field]) != metadata[field]
                                for field in ('source_session', 'camera_serial', 'seq'))
                                or measurement.get('sample_id', sample_id) != sample_id):
                            raise ValueError('measurement_frame_identity_mismatch')
                        waist, pose_evidence = waist_at_frame(live, stamp)
                        torso = rigid_transform(torso_fk(waist, height))
                        camera = torso @ mount
                        point = np.asarray(measurement['target_camera_m'], dtype=float)
                        if point.shape != (3,) or not np.isfinite(point).all():
                            raise ValueError('invalid_observed_target')
                        if last_stamp is not None and stamp-last_stamp > 1.:
                            history.clear()
                        last_stamp = stamp
                        if not history.observe(stamp, camera[:3, :3]@point+camera[:3, 3]):
                            raise ValueError('motion_observation_rejected')
                        now = self.clock()
                        age += max(0., now-received)
                        result = self._preview_builder(history, now_s=stamp+age,
                            T_fixed_display=torso, source_seq=seq,
                            source_sample_id=sample_id,
                            source_session=metadata['source_session'])
                        result.update(recognition_roi_revision=(measurement.get('recognition_roi') or {}).get('revision', 0),
                            camera_pose_evidence=pose_evidence,
                            camera_status=calibration.get('camera_status'),
                            column_reference_source=deepcopy(source), board_clock_id=boot)
                        self._publish(session, result, now)
                    except Exception as exc:
                        result = _empty(session.settings, str(exc), metadata)
                        now = self.clock()
                        host_stamp = metadata.get('host_received_monotonic_s')
                        if (metadata.get('host_clock_id') == clock_id
                                and type(host_stamp) in (int, float) and math.isfinite(host_stamp)):
                            result['receive_age_s'] = max(0., now-host_stamp)
                        self._publish(session, result, now)
                    session.cancel.wait(self._poll_interval_s)
            except Exception as exc:
                self._publish(session, _empty(session.settings, str(exc)), self.clock())
            finally:
                if vision is not None:
                    vision.close()
