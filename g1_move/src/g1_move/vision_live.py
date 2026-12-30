"""Camera-only streaming orchestration. No planning or robot control imports."""
from __future__ import annotations

from collections import OrderedDict, deque
from copy import deepcopy
import csv
from datetime import datetime, timezone
from io import BytesIO
import json
import math
import os
from pathlib import Path
import queue
import threading
import tempfile
import time
from uuid import uuid4

import numpy as np
from PIL import Image

from .core import load_json, utc_now
from .perception_io import observation_from_rgbd, read_calibration, transform_points
from .vision_stream_transport import DEFAULT_MAX_RGBD_SKEW_MS, FrameProtocolError, FrameTimingGuard

SAFETY = {'execution_allowed': False, 'hardware_commands_sent': 0, 'camera_only': True}


def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as output:
        json.dump(value, output, ensure_ascii=False, allow_nan=False)
        output.write('\n')


def frame_freshness(state, received, now, *, failed=False):
    """Current local usability, without claiming a synchronized source clock."""
    age = (float(now-received) if received is not None and
           math.isfinite(received) and math.isfinite(now) else None)
    valid_age = age is not None and 0 <= age <= 1.
    if state != 'running':
        status, reason = 'unavailable', 'stream_'+state
    elif failed:
        status, reason = 'unavailable', 'frame_processing_failed'
    elif age is None or age < 0:
        status, reason = 'unavailable', 'invalid_local_receive_clock'
    elif not valid_age:
        status, reason = 'stale', 'local_receive_age_exceeded'
    else:
        status, reason = 'fresh', 'fresh_since_local_complete_frame_receipt'
    return dict(state=status, receive_age_s=age, max_age_s=1.,
                current_observation_valid=status == 'fresh', total_age_known=False,
                source_age_s=None, reason=reason)


def current_result_view(result, freshness):
    """Withdraw stale current values in a copy; keep source recordings unchanged."""
    result = deepcopy(result)
    result['freshness'] = freshness
    result['received_age_s'] = freshness['receive_age_s']
    if freshness['current_observation_valid']:
        return result
    for row in result.get('localizations', []):
        if row.get('last_observed_m') is None and row.get('center_camera_m') is not None:
            row['last_observed_m'] = deepcopy(row['center_camera_m'])
            row['last_observed_sample_id'] = row.get('sample_id', result.get('sample_id'))
            row['last_observed_timestamp_s'] = result.get('timing', {}).get('capture_timestamp_s')
        row.update(center_camera_m=None, center_torso_m=None, filtered_camera_m=None,
                   state=freshness['state'], tracking_state=freshness['state'],
                   measurement_source=None, tracking_reason=freshness['reason'], execution_allowed=False)
        annotation = row.get('geometry_annotation')
        if isinstance(annotation, dict) and isinstance(annotation.get('model_center'), dict):
            annotation['model_center'].update(state='unavailable', center_camera_m=None,
                center_torso_m=None, observed_top_center_camera_m=None, failure_code='frame_not_fresh', reason=freshness['reason'])
        # Replace estimate payloads rather than retaining a newly introduced
        # numeric field that could accidentally escape the freshness boundary.
        for key in ('kinematics', 'prediction', 'capture_prediction'):
            if isinstance(row.get(key), dict):
                previous = row[key]
                row[key] = dict(state='unavailable', valid=False, reason=freshness['reason'],
                    timestamp_s=None, last_timestamp_s=previous.get('timestamp_s'),
                    velocity_camera_m_s=None, covariance=None, position_camera_m=None, confirmed=False,
                    position_covariance_m2=None, velocity_covariance_m2_s2=None,
                    measurement_source='prediction' if key != 'kinematics' else None,
                    prediction_only=key != 'kinematics', execution_allowed=False)
    return result


def process_frame(frame, calibration, config, roi, *, geometry_settings=None):
    """Same Open3D geometry as the snapshot route, without file round trips."""
    from .perception_scene import build_scene
    metadata = frame['metadata']
    rgb = np.ascontiguousarray(frame['color_bgr'][:, :, ::-1])
    observation = observation_from_rgbd(rgb, frame['depth_raw'], metadata, roi=roi)
    points = observation['points_camera']
    transform = np.asarray(calibration['T_torso_camera'])
    torso = transform_points(points, transform)
    report = build_scene(torso, config=config)
    inverse = np.linalg.inv(transform)
    selected = np.linspace(0, len(torso)-1, min(3000, len(torso)), dtype=int)
    geometry = {'frame': 'torso_link', 'points': np.round(torso[selected], 5).tolist(),
                'colors': np.round(observation['colors'][selected], 3).tolist(),
                'clusters': [], 'boxes': report['scene']['boxes'], **SAFETY}
    locations = []
    intrinsics = metadata['color_intrinsics']
    fx, fy, cx, cy = [float(intrinsics[k]) for k in ('fx', 'fy', 'ppx', 'ppy')]
    height, width = frame['depth_raw'].shape
    objects = report['objects']
    annotations, geometry_error = {}, None
    if geometry_settings and any(geometry_settings.get(key, False)
                                 for key in ('matching_enabled', 'boundary_enabled', 'detail_enabled')):
        # Optional analysis consumes the original unpadded clusters; it never changes localization.
        from .vision_geometry import annotate_objects
        support = report['support_plane']
        if 'support_plane_selection_ambiguous' in report['blockers']:
            support = None
        try:
            if geometry_settings.get('detail_enabled', False):
                from .vision_detail import analyze_detail
                reference = ({'scene_support': support,
                              'scene_support_context': {'candidate_count': report['diagnostics'].get('eligible_support_planes')}}
                             if geometry_settings.get('support_mode') == 'scene_reference' else {})
                annotations = analyze_detail(torso, objects, inverse, intrinsics,
                                             (height, width), roi, geometry_settings, **reference)
            else:
                annotations = annotate_objects(objects, support, inverse, intrinsics,
                                               (height, width), geometry_settings, roi=roi,
                                               support_context={'candidate_count': report['diagnostics'].get('eligible_support_planes')})
        except Exception as exc:
            geometry_error = '几何分析失败，定位结果保留：'+str(exc)
    for index, obj in enumerate(objects):
        cluster = np.asarray(obj['points_torso'])
        camera = transform_points(cluster, inverse)
        if not len(camera) or np.any(camera[:, 2] <= 0):
            continue
        center = camera.mean(axis=0)
        projected = camera[:, :2] / camera[:, 2, None] * [fx, fy] + [cx, cy]
        lower = np.maximum(0, np.floor(projected.min(axis=0))).astype(int)
        upper = np.minimum([width, height], np.ceil(projected.max(axis=0))+1).astype(int)
        location = {'id': obj['id'], 'point_count': len(camera),
                    'center_camera_m': np.round(center, 6).tolist(),
                    'center_torso_m': np.round(cluster.mean(axis=0), 6).tolist(),
                    'size_m': obj['size'],
                    'pixel_center': np.round(center[:2]/center[2]*[fx, fy]+[cx, cy], 2).tolist(),
                    'pixel_bounds': [*lower.tolist(), *upper.tolist()],
                    'position_method': 'observed_cluster_centroid', 'position_verified': False,
                    'object_class': 'unclassified_observed_cluster'}
        if obj['id'] in annotations:
            location['geometry_annotation'] = annotations[obj['id']]
        locations.append(location)
        budget = 1500 // max(1, len(objects))
        subset = np.linspace(0, len(cluster)-1, min(budget, len(cluster)), dtype=int)
        geometry['clusters'].append({'id': obj['id'], 'points': np.round(cluster[subset], 5).tolist(),
                                     'box': obj['box'], 'point_count': len(cluster)})
    return {'localizations': locations, 'geometry': geometry,
            **({'geometry_feature_error': geometry_error} if geometry_error else {}),
            'valid_point_count': len(points), 'visual_blockers': report['blockers'],
            'diagnostics': {**report['diagnostics'], 'constraints': {key: config.get(key) for key in (
                'min_normal_alignment', 'support_height_range_m', 'min_support_extent_m',
                'min_support_area_m2', 'object_height_range_m', 'plane_distance_m',
                'cluster_eps_m', 'min_object_points')}},
            'support_plane_candidate_count': report['diagnostics'].get('eligible_support_planes'),
            'extrinsics_verified': calibration.get('camera_status') == 'verified',
            'coordinate_warning': '主要位置为相机坐标；三维点云显示使用尚未核验的机身外参。',
            'width': width, 'height': height, 'roi': list(roi), **SAFETY}


class FrameRecording:
    """Bounded, loss-explicit recorder of processed RGB-D frames and raw estimates."""
    def __init__(self, parent, duration_s, *, context=None):
        if type(duration_s) is not int or not 3 <= duration_s <= 60:
            raise ValueError('录制时长应为 3–60 秒整数')
        self.id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid4().hex[:8]
        self.path = Path(parent)/self.id
        self.path.mkdir(exist_ok=False)
        (self.path/'frames').mkdir()
        self.started = time.monotonic()
        self.duration_s = duration_s
        self.source_session = (context or {}).get('source_session')
        self._capture_origin_s = None
        self._capture_clock_key = None
        self.geometry_settings = deepcopy((context or {}).get('geometry_settings'))
        self.geometry_revision = (context or {}).get('geometry_revision')
        self.samples = []
        self.queue = queue.Queue(maxsize=12)
        self.lock = threading.RLock()
        self.accepting = True
        self.finished = False
        self.error = None
        self.write_dropped_count = 0
        self.summary = None
        self.ended_at = None
        self.ended_monotonic = None
        self.stop_event = threading.Event()
        _write_json(self.path/'session.json', {
            'id': self.id, 'duration_s': duration_s, 'started_at': utc_now(),
            'sampling': 'processed_frames_with_original_rgbd', 'absolute_accuracy_verified': False,
            'position_method': 'observed_cluster_centroid', 'processing_context': context or {}, **SAFETY})
        self.thread = threading.Thread(target=self._write, name='vision-recording', daemon=True)
        self.thread.start()

    def add(self, frame, result):
        with self.lock:
            if not self.accepting or time.monotonic()-self.started >= self.duration_s:
                return
            metadata = frame['metadata']
            timestamp = metadata.get('depth_timestamp_ms')
            domain = metadata.get('depth_timestamp_domain')
            capture_s = (timestamp/1000. if type(timestamp) in (int, float) and
                         math.isfinite(timestamp) and timestamp >= 0 and isinstance(domain, str) and domain else None)
            clock_key = (metadata.get('source_session'), domain)
            if capture_s is not None and self._capture_origin_s is None:
                self._capture_origin_s, self._capture_clock_key = capture_s, clock_key
            source_elapsed = (capture_s-self._capture_origin_s if capture_s is not None and
                              clock_key == self._capture_clock_key and capture_s >= self._capture_origin_s else None)
            sample = {'sample_id': result['sample_id'], 'elapsed_s': time.monotonic()-self.started,
                      'elapsed_time_basis': 'laptop_record_enqueue_monotonic',
                      'capture_timestamp_s': capture_s, 'capture_elapsed_s': source_elapsed,
                      'capture_clock_domain': domain, 'capture_time_basis': 'device_depth_timestamp_not_verified_exposure',
                      'source_timing_valid': source_elapsed is not None,
                      'timing': deepcopy(result.get('timing')), 'freshness': deepcopy(result.get('freshness')),
                      'localizations': result['localizations'], 'processing_ms': result['processing_ms'],
                      'error': result.get('error'), 'frame_metadata': frame['metadata']}
            if 'geometry_feature_error' in result:
                sample['geometry_feature_error'] = result['geometry_feature_error']
            try:
                self.queue.put_nowait((frame, sample))
            except queue.Full:
                self.write_dropped_count += 1
                self.error = '录制写盘跟不上处理速度，本次录制提前停止；丢失帧已计数。'
                self.accepting = False
                self.stop_event.set()

    def _write(self):
        from .vision_evaluation import summarize_samples
        try:
            with (self.path/'observations.jsonl').open('x', encoding='utf-8') as raw, \
                    (self.path/'tracks.csv').open('x', encoding='utf-8', newline='') as table:
                writer = csv.writer(table)
                writer.writerow(['sample_id', 'elapsed_s', 'track_id', 'state', 'x_m', 'y_m', 'z_m',
                                 'capture_elapsed_s', 'capture_clock_domain', 'receive_monotonic_s',
                                 'publish_monotonic_s', 'elapsed_time_basis'])
                while True:
                    if time.monotonic()-self.started >= self.duration_s:
                        self.stop_event.set()
                    if self.stop_event.is_set():
                        with self.lock:
                            self.accepting = False
                        if self.queue.empty():
                            break
                    try:
                        frame, sample = self.queue.get(timeout=.15)
                    except queue.Empty:
                        continue
                    folder = self.path/'frames'/f'{len(self.samples):06d}'
                    folder.mkdir()
                    Image.fromarray(frame['color_bgr'][:, :, ::-1]).save(folder/'color.png', compress_level=1)
                    Image.fromarray(frame['depth_raw']).save(folder/'depth_raw.png', compress_level=1)
                    _write_json(folder/'metadata.json', frame['metadata'])
                    sample['frame_path'] = str(folder.relative_to(self.path))
                    raw.write(json.dumps(sample, ensure_ascii=False, allow_nan=False)+'\n')
                    raw.flush()
                    empty_state = 'processing_failed' if sample.get('error') else 'no_observation'
                    for location in sample['localizations'] or [{'state': empty_state}]:
                        xyz = location.get('center_camera_m') or ['', '', '']
                        writer.writerow([sample['sample_id'], sample['elapsed_s'], location.get('track_id'),
                                         location.get('state'), *xyz, sample['capture_elapsed_s'],
                                         sample['capture_clock_domain'], (sample.get('timing') or {}).get('receive_monotonic_s'),
                                         (sample.get('timing') or {}).get('publish_monotonic_s'), sample['elapsed_time_basis']])
                    table.flush()
                    with self.lock:
                        self.samples.append(sample)
                    self.queue.task_done()
        except Exception as exc:
            self.error = '录制文件保存失败：'+str(exc)
        finally:
            with self.lock:
                self.accepting = False
                self.ended_at = utc_now()
                self.ended_monotonic = time.monotonic()
                self.summary = summarize_samples(self.samples)
                try:
                    _write_json(self.path/'summary.json', {**self.status(), 'finished': True})
                except (OSError, ValueError) as exc:
                    self.error = self.error or ('录制摘要保存失败：'+str(exc))
                self.finished = True

    def stop(self):
        with self.lock:
            self.accepting = False
        self.stop_event.set()
        self.thread.join(timeout=5)

    def status(self):
        from .vision_evaluation import summarize_samples
        with self.lock:
            summary = self.summary or summarize_samples(list(self.samples))
            geometry_errors = [s['geometry_feature_error'] for s in self.samples if s.get('geometry_feature_error')]
            return {'id': self.id, 'source_session': self.source_session,
                    'geometry_settings': deepcopy(self.geometry_settings),
                    'geometry_revision': self.geometry_revision,
                    'geometry_summary': {'failed_samples': len(geometry_errors),
                                         'failure_reasons': list(dict.fromkeys(geometry_errors))[:10]},
                    'active': self.accepting and not self.finished,
                    'finished': self.finished, 'duration_s': self.duration_s,
                    'elapsed_s': round(min((self.ended_monotonic or time.monotonic())-self.started,
                                           self.duration_s), 2),
                    'sample_count': len(self.samples), 'summary': summary, 'error': self.error,
                    'write_dropped_count': self.write_dropped_count, 'ended_at': self.ended_at,
                    'path': str(self.path), 'report_url': f'/api/live/recording?id={self.id}&format=json',
                    'csv_url': f'/api/live/recording?id={self.id}&format=csv', **SAFETY}


class LiveVision:
    def __init__(self, root, session_root, *, ssh_socket=None, host='unitree@192.168.123.164',
                 stream_factory=None, processor=process_frame, target_hz=5,
                 max_rgbd_skew_ms=DEFAULT_MAX_RGBD_SKEW_MS):
        from .vision_web import _regular, WORKSPACE_ROI, WORKSPACE_CAMERA
        self.root = Path(root).resolve()
        self.session_root = _regular(session_root, self.root/'runs', directory=True)
        self.records_root = self.session_root/'live_recordings'
        self.records_root.mkdir(exist_ok=True)
        _regular(self.records_root, self.session_root, directory=True)
        self.ssh_socket, self.host = ssh_socket, host
        self.stream_factory, self.processor = stream_factory, processor
        self.conveyor_observation_enabled = False
        from .vision_geometry import default_config, validate_config
        self.geometry_path = self.root/'config/vision_geometry.json'
        self.geometry_settings = validate_config(load_json(_regular(self.geometry_path, self.root/'config'))
                                                 if self.geometry_path.exists() else default_config())
        # Different service lifetimes must not accidentally accept an old browser's draft revision.
        self.geometry_revision = time.time_ns() // 1_000
        self.depth_width = 640
        self.capture_revision = time.time_ns() // 1_000
        self.roi, self.workspace_camera = list(WORKSPACE_ROI), WORKSPACE_CAMERA
        view_config = self.root/'config/vision_live.json'
        if view_config.exists():
            view = load_json(view_config)
            if (view.get('camera_serial'), view.get('width'), view.get('height')) != self.workspace_camera:
                raise ValueError('实时工作区域与已确认的相机或图像尺寸不一致')
            roi = view.get('workspace_roi')
            if (not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi)
                    or not 0 <= roi[0] < roi[2] <= self.workspace_camera[1]
                    or not 0 <= roi[1] < roi[3] <= self.workspace_camera[2]):
                raise ValueError('实时工作区域必须是图像内的四个整数边界')
            self.roi = roi
        self.target_hz = target_hz
        self._timing_guard = FrameTimingGuard(max_rgbd_skew_ms)
        self.max_rgbd_skew_ms = self._timing_guard.max_rgbd_skew_ms
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.worker = None
        self.stream = None
        self.state = 'stopped'
        self.error = None
        self.last_result = None
        self.latest = None
        self.images = OrderedDict()
        self.recording = None
        self.recordings = []
        self.received = 0
        self.processed = 0
        self.skipped = 0
        self.arrivals, self.completions = deque(maxlen=150), deque(maxlen=100)
        self._generation = 0
        self._source_session = None
        self._last_seq = -1
        self._last_taken = None
        self._last_received = None
        self._last_result_received = None
        self._latest_key = None
        self._processing_context = {}

    def start(self, *, conveyor_observation=False):
        if type(conveyor_observation) is not bool:
            raise ValueError('conveyor_observation must be boolean')
        with self.lock:
            if conveyor_observation:
                self.conveyor_observation_enabled = True
            if self.state in ('starting', 'running'):
                return self.status()
        self.stop()
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                raise RuntimeError('上一轮视觉进程尚未退出，请稍后再启动')
            self.state, self.error = 'starting', None
            self._generation += 1
            generation = self._generation
            self.stop_event = threading.Event()
            self.latest = self.last_result = None
            self.images.clear()
            self.arrivals.clear(); self.completions.clear()
            self.received = self.processed = self.skipped = 0
            self._source_session = None; self._last_seq = -1
            self._timing_guard = FrameTimingGuard(self.max_rgbd_skew_ms)
            self._latest_key = self._last_taken = self._last_received = self._last_result_received = None
            self.worker = threading.Thread(target=self._run, args=(generation,), name='vision-live', daemon=True)
            self.worker.start()
        return self.status()

    def _on_frame(self, frame, generation):
        metadata = frame['metadata']
        height, width = frame['depth_raw'].shape
        if (metadata.get('camera_serial'), width, height) != self.workspace_camera:
            self._on_error('相机或图像尺寸与当前视觉配置不一致', generation)
            return
        session, seq = metadata['source_session'], metadata['seq']
        with self.lock:
            if generation != self._generation or self.stop_event.is_set():
                return
            if metadata.get('native_depth_width', 640) != self.depth_width:
                self._on_error('相机实际原生深度分辨率与请求设置不一致，请重新启动观察', generation)
                return
            if self._source_session is not None and session != self._source_session:
                self._on_error('采集会话意外改变，请重新启动定位以重建身份', generation)
                return
            if seq <= self._last_seq:
                return
            try:
                self._timing_guard.check(metadata)
            except FrameProtocolError as exc:
                self._on_error(str(exc), generation)
                return
            if self._latest_key is not None and self._latest_key != self._last_taken:
                self.skipped += 1
            self._source_session, self._last_seq = session, seq
            now = time.monotonic()
            self.latest = frame
            self._latest_key = f'{session}:{seq}'
            self._last_received = now
            self.arrivals.append(now)
            self.received += 1

    def _on_error(self, message, generation):
        with self.lock:
            if generation != self._generation or self.stop_event.is_set():
                return
            self.error, self.state = str(message), 'error'
            self.stop_event.set()

    def _run(self, generation):
        try:
            from .vision_tracking import VisionTracker
            calibration = read_calibration(self.root/'config/grasp_calibration.json')
            if calibration.get('camera_serial') != self.workspace_camera[0]:
                raise ValueError('相机标定文件的序列号与当前相机不一致')
            config = load_json(self.root/'config/perception_scene.json')
            tracker = VisionTracker(reflection_coast_enabled=True)
            self._processing_context = {'workspace_roi': self.roi, 'calibration': calibration,
                                        'perception_config': config, 'tracking': tracker.metadata(),
                                        'capture_settings': self.capture_settings(),
                                        'capture_revision': self.capture_revision,
                                        'timing_policy': {'max_rgbd_skew_ms': self.max_rgbd_skew_ms,
                                            'same_timestamp_domain_required': True,
                                            'basis': '30 FPS synchronization tolerance; not exposure synchrony',
                                            'source_host_clock_mapping_verified': False},
                                        'geometry_settings': deepcopy(self.geometry_settings),
                                        'geometry_revision': self.geometry_revision}
            optional = ({'geometry_settings': deepcopy(self.geometry_settings)}
                        if any(self.geometry_settings.get(key, False)
                               for key in ('matching_enabled', 'boundary_enabled', 'detail_enabled'))
                        else {})
            if self.stream_factory is None:
                from .vision_stream_transport import CameraStream
                if not self.ssh_socket:
                    raise RuntimeError('未配置相机 SSH 会话，请使用相机网页启动脚本')
                stream = CameraStream(self.root, self.ssh_socket, host=self.host, depth_width=self.depth_width,
                                      max_rgbd_skew_ms=self.max_rgbd_skew_ms, continuous=True)
            else:
                stream = self.stream_factory()
            with self.lock:
                self.stream = stream
            stream.start(lambda frame: self._on_frame(frame, generation),
                         lambda error: self._on_error(error, generation))
            began = time.monotonic()
            failures = 0
            while not self.stop_event.is_set():
                cycle = time.monotonic()
                with self.lock:
                    frame, key, received = self.latest, self._latest_key, self._last_received
                    if frame is None or key == self._last_taken:
                        frame = None
                    else:
                        self._last_taken = key
                if frame is None:
                    if cycle-(received or began) > 10:
                        raise RuntimeError('超过 10 秒没有收到新的完整 RGB-D，实时定位已停止')
                    self.stop_event.wait(.02)
                    continue
                metadata = frame['metadata']
                try:
                    result = self.processor(frame, calibration, config, self.roi, **optional)
                    locations = tracker.update(result['localizations'],
                                               float(metadata['depth_timestamp_ms'])/1000, key)
                    for item in locations:
                        # A new RGB-D frame supplies a known source-clock time,
                        # even if reflection leaves no object depth in that frame.
                        item['capture_prediction'] = {
                            **tracker.predict(item.get('track_id'), float(metadata['depth_timestamp_ms'])/1000),
                            'time_basis': 'current_frame_capture_time',
                            'prediction_only': True,
                            'camera_motion_compensated': False,
                            'execution_allowed': False,
                        }
                        # Source-time velocity remains meaningful. A prediction
                        # to host-now requires a verified source/host clock map.
                        item['prediction'] = dict(state='unavailable', position_camera_m=None,
                            velocity_camera_m_s=None, position_covariance_m2=None, target_timestamp_s=None,
                            reason='source_to_host_clock_unverified', measurement_source='prediction',
                            prediction_only=True, execution_allowed=False)
                    result['localizations'] = locations
                    # Bind displayed cloud colors/boxes to this frame's tracking metadata.
                    by_id = {item['id']: item for item in locations if item.get('id')}
                    for cluster in result['geometry']['clusters']:
                        cluster['track_id'] = by_id.get(cluster['id'], {}).get('track_id')
                    failures = 0
                except Exception as exc:
                    failures += 1
                    result = {'localizations': [], 'geometry': None, 'error': str(exc),
                              'visual_blockers': ['frame_processing_failed'], 'width': 640, 'height': 480,
                              'roi': list(self.roi), **SAFETY}
                # Enable on the existing owner: no second stream, snapshot
                # capture, or processor replacement. Belt analysis also remains
                # available when an unrelated object-localization frame fails.
                if self.conveyor_observation_enabled and 'green_belt' not in result:
                    from .conveyor_real_camera import observe_green_belt
                    result['green_belt'] = observe_green_belt(frame)
                buffer = BytesIO()
                Image.fromarray(frame['color_bgr'][:, :, ::-1]).save(buffer, format='JPEG', quality=85)
                published = time.monotonic()
                result.update(sample_id=key, source_session=metadata['source_session'],
                              geometry_revision=self.geometry_revision,
                              capture_revision=self.capture_revision,
                              created_at=utc_now(), processing_ms=round((published-cycle)*1000, 2),
                              receive_to_publish_ms=round((published-received)*1000, 2),
                              received_age_s=published-received,
                              freshness=frame_freshness('running', received, published, failed=bool(result.get('error'))),
                              timing={'capture_timestamp_s': float(metadata['depth_timestamp_ms'])/1000.,
                                      'capture_clock_domain': metadata['depth_timestamp_domain'],
                                      'capture_time_basis': 'device_depth_timestamp_not_verified_exposure',
                                      'receive_monotonic_s': received, 'processing_started_monotonic_s': cycle,
                                      'publish_monotonic_s': published, 'local_clock_domain': 'laptop_monotonic',
                                      'source_age_s': None, 'total_age_known': False},
                              image_url='/api/live/image?id='+key,
                              frame_metadata=metadata)
                with self.lock:
                    if self.stop_event.is_set() or generation != self._generation:
                        break
                    self.images[key] = buffer.getvalue()
                    while len(self.images) > 16:
                        self.images.popitem(last=False)
                    self.last_result = result
                    self._last_result_received = received
                    self.completions.append(published)
                    self.processed += 1
                    self.state = 'running'
                    recording = self.recording
                if recording:
                    recording.add(frame, result)
                if failures >= 5:
                    raise RuntimeError('连续 5 帧定位处理失败：'+result['error'])
                self.stop_event.wait(max(0, 1/self.target_hz-(time.monotonic()-cycle)))
        except Exception as exc:
            self._on_error(str(exc), generation)
        finally:
            stream = self.stream
            if stream is not None:
                try:
                    stream.stop()
                except Exception as exc:
                    with self.lock:
                        self.error = self.error or ('相机流停止失败：'+str(exc))
                        self.state = 'error'
            if self.recording:
                self.recording.stop()
            with self.lock:
                if generation == self._generation and self.state != 'error':
                    self.state = 'stopped'

    def stop(self):
        self.stop_event.set()
        stream = self.stream
        if stream is not None:
            stream.stop()
        worker = self.worker
        if worker and worker is not threading.current_thread():
            worker.join(timeout=12)
        if self.recording:
            self.recording.stop()
        with self.lock:
            if self.state != 'error':
                self.state = 'stopped'
        return self.status()

    @staticmethod
    def _fps(values, now, window_s=2.):
        recent = [value for value in values if now-window_s <= value <= now]
        # Include current silence in the denominator; old event rates cannot
        # remain frozen at 5/15 Hz after the camera or processing stalls.
        return round((len(recent)-1)/(now-recent[0]), 2) if len(recent)>1 and now>recent[0] else 0.

    def capture_settings(self):
        return {'depth_width': self.depth_width, 'depth_height': 480, 'depth_fps': 30,
                'color_width': 640, 'color_height': 480, 'aligned_to': 'color'}

    def _preview_status(self, now):
        """Called under lock; raw receipt does not refresh an analyzed result."""
        available = self.latest is not None and self._latest_key is not None
        freshness = frame_freshness(self.state, self._last_received if available else None, now)
        return {**freshness, 'status': freshness['state'],
                'sample_id': self._latest_key if available else None,
                'source_session': self._source_session if available else None,
                **SAFETY}

    def status(self):
        with self.lock:
            now = time.monotonic()
            result = (current_result_view(self.last_result, frame_freshness(self.state,
                      self._last_result_received, now, failed=bool(self.last_result.get('error'))))
                      if self.last_result else None)
            record = self.recording.status() if self.recording else None
            return {'state': self.state, 'error': self.error, 'last_result': result,
                    'conveyor_observation_enabled': self.conveyor_observation_enabled,
                    'preview': self._preview_status(now),
                    'capture_settings': self.capture_settings(), 'capture_revision': self.capture_revision,
                    'geometry_settings': deepcopy(self.geometry_settings),
                    'geometry_revision': self.geometry_revision,
                    'workspace_roi': self.roi, 'recording': record,
                    'recordings': [r.status() for r in self.recordings[-6:] if r.finished],
                    'metrics': {'received_frames': self.received, 'processed_frames': self.processed,
                                'skipped_frames': self.skipped, 'capture_fps': self._fps(self.arrivals, now),
                                'processing_fps': self._fps(self.completions, now),
                                'last_frame_age_s': None if self._last_received is None else round(now-self._last_received, 3),
                                'target_processing_hz': self.target_hz, 'fps_window_s': 2.,
                                'transport_rate_semantics': 'received_complete_frames_not_sensor_rate'}, **SAFETY}

    def preview_image(self):
        """Encode the latest received color frame, independently of processing."""
        with self.lock:
            if not self._preview_status(time.monotonic())['current_observation_valid']:
                raise ValueError('原始画面不可用或已过期，请等待新鲜相机帧')
            color = self.latest['color_bgr'].copy()
            received = self._last_received
            generation, source_session = self._generation, self._source_session
        output = BytesIO()
        Image.fromarray(color[:, :, ::-1]).save(output, format='JPEG', quality=85)
        with self.lock:
            # Encoding must not hide a stop, restart or the copied frame's age.
            if (generation != self._generation or source_session != self._source_session
                    or not frame_freshness(self.state, received, time.monotonic())['current_observation_valid']):
                raise ValueError('原始画面不可用或已过期，请等待新鲜相机帧')
        return output.getvalue()

    def rgbd_frame(self):
        """Export one original stream frame in memory, without opening a camera.

        Receipt time is explicitly not exposure time. Consumers must account for
        the board/source clock separately when predicting moving targets.
        """
        with self.lock:
            now = time.monotonic()
            if not self._preview_status(now)['current_observation_valid']:
                raise ValueError('等待新鲜完整 RGB-D 帧')
            frame, received = self.latest, self._last_received
            generation, session = self._generation, self._source_session
            color, depth = frame['color_bgr'].copy(), frame['depth_raw'].copy()
            metadata = deepcopy(frame['metadata'])
        metadata['host_received_monotonic_s'] = received
        metadata['host_clock_id'] = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        output = BytesIO()
        # Local consumers need the original arrays without a per-request
        # DEFLATE round trip; the camera transport has already delivered them.
        np.savez(output, color_bgr=color, depth_raw=depth,
                 metadata=json.dumps(metadata, allow_nan=False))
        with self.lock:
            if (generation != self._generation or session != self._source_session
                    or not frame_freshness(self.state, received, time.monotonic())['current_observation_valid']):
                raise ValueError('导出期间相机帧已失效')
        return output.getvalue()

    def image(self, sample_id):
        with self.lock:
            if sample_id not in self.images:
                raise ValueError('这帧已过期，请等待新的定位画面')
            return self.images[sample_id]

    def record(self, duration_s=30):
        with self.lock:
            if self.state != 'running' or not self.last_result or time.monotonic()-self._last_result_received > 1:
                raise ValueError('请先启动实时定位，并等待新鲜定位画面')
            if self.recording and not self.recording.finished:
                raise ValueError('上一段录制尚未结束')
            self.recording = FrameRecording(self.records_root, duration_s,
                context={**self._processing_context, 'source_session': self._source_session})
            self.recordings.append(self.recording)
            return self.recording.status()

    def stop_recording(self):
        if not self.recording:
            raise ValueError('尚未开始录制')
        self.recording.stop()
        return self.recording.status()

    def set_roi(self, roi, *, source_session=None):
        width, height = self.workspace_camera[1:]
        if (not isinstance(roi, list) or len(roi) != 4 or any(type(value) is not int for value in roi)
                or not 0 <= roi[0] < roi[2] <= width
                or not 0 <= roi[1] < roi[3] <= height):
            raise ValueError('工作区域应为当前图像内的四个整数：左、上、右、下')
        with self.lock:
            if source_session is not None and source_session != self._source_session:
                raise ValueError('画面采集会话已改变，请在当前画面重新框选')
            running = self.state in ('starting', 'running')
        self.stop()
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                raise RuntimeError('上一轮相机尚未停止，未改变工作区域')
            self.roi = list(roi)
            self.last_result = self.latest = None
            self.images.clear()
            self._latest_key = self._last_taken = self._last_received = self._last_result_received = None
        # A fresh source session prevents cross-region IDs/statistics being mixed.
        return self.start() if running else self.status()

    def set_capture(self, settings, *, expected_revision):
        """Change native depth only; end the old observation and recording session."""
        if (not isinstance(settings, dict) or set(settings) != {'depth_width'} or
                type(settings['depth_width']) is not int or settings['depth_width'] not in (640, 848)):
            raise ValueError('原生深度宽度只支持整数 640 或 848')
        with self.lock:
            if type(expected_revision) is not int or expected_revision != self.capture_revision:
                raise ValueError('采集设置已改变，请重新载入当前配置')
            if settings['depth_width'] == self.depth_width:
                return self.status()
            running = self.state in ('starting', 'running')
        self.stop()
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                raise RuntimeError('上一轮相机尚未停止，未改变深度分辨率')
            self.depth_width = settings['depth_width']
            self.capture_revision += 1
            self.last_result = self.latest = None
            self.images.clear()
            self._latest_key = self._last_taken = self._last_received = self._last_result_received = None
        return self.start() if running else self.status()

    def set_geometry(self, settings, *, expected_revision):
        """Persist validated optional settings, then restart with an unmixed observation session."""
        from .vision_geometry import validate_config
        from .vision_web import _regular
        settings = validate_config(settings)
        with self.lock:
            if type(expected_revision) is not int or expected_revision != self.geometry_revision:
                raise ValueError('几何设置已改变，请重新载入当前配置后再保存')
            if settings == self.geometry_settings:
                return self.status()
            running = self.state in ('starting', 'running')
        _regular(self.geometry_path.parent, self.root, directory=True)
        if self.geometry_path.exists() or self.geometry_path.is_symlink():
            _regular(self.geometry_path, self.root/'config')
        temporary = None
        try:
            # Stage before stopping: a validation/write failure must not interrupt a good session.
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.geometry_path.parent,
                                             prefix='.vision_geometry-', suffix='.tmp', delete=False) as output:
                temporary = Path(output.name)
                json.dump(settings, output, ensure_ascii=False, allow_nan=False, indent=2)
                output.write('\n')
                output.flush()
                os.fsync(output.fileno())
            self.stop()
            with self.lock:
                if self.worker is not None and self.worker.is_alive():
                    raise RuntimeError('上一轮相机尚未停止，未改变几何设置')
                try:
                    os.replace(temporary, self.geometry_path)
                except OSError:
                    if running:
                        self.start()
                    raise
                self.geometry_settings = settings
                self.geometry_revision += 1
                self.last_result = self.latest = None
                self.images.clear()
                self._latest_key = self._last_taken = self._last_received = self._last_result_received = None
            return self.start() if running else self.status()
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def recording_file(self, identifier, kind):
        from .vision_web import _regular
        record = next((r for r in self.recordings if r.id == identifier and r.finished), None)
        if record is None or kind not in ('json', 'csv'):
            raise ValueError('录制记录不存在或尚未保存完成')
        return _regular(record.path/('summary.json' if kind == 'json' else 'tracks.csv'), self.session_root)

    def save_snapshot(self, *, require_running=False):
        """Save the current stream frame; never start a second camera.

        Running-only callers get no snapshot if stop/restart races file I/O.
        Such files may remain as diagnostics, but no usable path is returned.
        """
        with self.lock:
            if require_running and (self.state != 'running' or self.stop_event.is_set()):
                raise ValueError('实时相机未在运行，不能保存本次执行快照')
            if self.latest is None or time.monotonic()-self._last_received > 1:
                raise ValueError('尚无新鲜完整帧，请等待相机画面')
            frame = self.latest
            generation, session, received = self._generation, self._source_session, self._last_received
            if require_running and frame['metadata'].get('source_session') != session:
                raise ValueError('实时相机采集会话已变化，请重新观察')
        path = self.session_root/'snapshots'/('live_'+uuid4().hex)
        path.mkdir(exist_ok=False)
        Image.fromarray(frame['color_bgr'][:, :, ::-1]).save(path/'color.png')
        Image.fromarray(frame['depth_raw']).save(path/'depth_raw.png')
        depth = frame['depth_raw'].astype(float)*frame['metadata']['depth_scale_m_per_unit']
        Image.fromarray(np.uint8(np.clip((depth-.2)/1., 0, 1)*255)).save(path/'depth_preview.png')
        _write_json(path/'metadata.json', frame['metadata'])
        if require_running:
            with self.lock:
                if (self.state != 'running' or self.stop_event.is_set()
                        or self._generation != generation or self._source_session != session):
                    raise ValueError('保存快照期间实时相机已停止或采集会话变化，请重新观察')
                if time.monotonic()-received > 1.:
                    raise ValueError('保存期间本帧已过期，请重新获取实时快照')
        return path
