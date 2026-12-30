"""Loopback camera-recording viewer and isolated CPU scene preparation.

This module has no robot transport, controller, camera SDK or model inference.
The optional capture callback is supplied by the camera-only launcher.
"""
from __future__ import annotations

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import stat
import subprocess
import threading
from urllib.parse import parse_qs, quote, urlsplit
from uuid import uuid4

import numpy as np

from .core import load_json, utc_now
from .perception_io import load_observation, transform_points, validate_transform


SAFETY = {'execution_allowed': False, 'hardware_commands_sent': 0, 'camera_only': True}
STATIC = Path(__file__).with_name('static')
READINESS_BLOCKERS = {
    'offline_recording', 'synchronized_robot_state_missing',
    'hand_collision_geometry_unverified', 'camera_calibration_unverified',
    'camera_serial_unverified', 'tcp_missing', 'tcp_unverified',
    'grasp_tcp_missing', 'hand_profile_unverified',
}
MAX_FILE = 100 * 1024 * 1024
# Manually checked image workspace for this camera and resolution only.
# This is a pixel analysis boundary, not a calibration or robot workspace claim.
WORKSPACE_CAMERA = ('000000000001', 640, 480)
WORKSPACE_ROI = (40, 255, 620, 475)
WORKSPACE_LABEL = '绿色传送带附近'


class VisionError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _error(exc, code=None):
    code = code or getattr(exc, 'code', 'invalid_request')
    actions = {
        'capture_unavailable': '使用带相机采集回调的启动入口，或把本次完整快照放入会话 snapshots 目录。',
        'processing_timeout': '查看该次 process.log；检查 ROI、点数及 CPU 环境后，手动发起一次新处理。',
        'serial_mismatch': '仅比较 camera_serial 相同的快照；检查相机身份与标定配置。',
        'extrinsics_mismatch': '两份结果必须使用完全一致的相机到躯干外参，重新处理同一配置后再比较。',
        'processing_failed': '查看本次 process.log 和错误；修正输入或隔离环境后再处理。',
        'workspace_unverified': '先人工确认该相机与图像尺寸下的绿色传送带像素范围，再处理；不会自动猜测范围。',
        'invalid_roi': '在已确认的绿色传送带工作区域内框选；ROI 必须为有交集的整数像素矩形。',
    }
    return {'error': str(exc), 'code': code, 'diagnosis': {
        'title': '视觉步骤未完成', 'observed': [str(exc)],
        'possible_causes': ['原因以本次输入、保存的报告和进程日志为准；未据此判定机器人状态。'],
        'next_actions': [actions.get(code, '核对本次会话内完整快照、像素 ROI 与已保存的结果 ID。')]}, **SAFETY}


def _regular(path, base, *, directory=False, max_bytes=MAX_FILE):
    """Check each path component before resolution; reject every symlink."""
    path, base = Path(path).absolute(), Path(base).absolute()
    try:
        relative = path.relative_to(base)
    except ValueError as exc:
        raise VisionError('path_outside_session', 'path must stay inside this session') from exc
    if '..' in relative.parts:
        raise VisionError('path_outside_session', 'parent traversal is not accepted')
    current = base
    for component in (None, *relative.parts):
        if component is not None:
            current = current / component
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise VisionError('symlink_rejected', 'symlink paths are not accepted')
    info = path.stat()
    if directory:
        if not stat.S_ISDIR(info.st_mode):
            raise VisionError('invalid_directory', 'expected an ordinary directory')
    elif not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
        raise VisionError('invalid_file', 'expected a bounded ordinary file')
    return path


def _json(path, base):
    value = load_json(_regular(path, base, max_bytes=8 * 1024 * 1024))
    if not isinstance(value, dict):
        raise VisionError('invalid_metadata', 'JSON must be an object')
    return value


def _write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def _stamp(path):
    return tuple((name, (path / name).stat().st_size, (path / name).stat().st_mtime_ns)
                 for name in ('metadata.json', 'color.png', 'depth_raw.png'))


class VisionSession:
    def __init__(self, root, session_root, *, capture_callback=None, timeout_s=60):
        self.root = Path(root).resolve()
        self.session_root = _regular(session_root, self.root / 'runs', directory=True)
        self.capture_callback = capture_callback
        if not 0 < timeout_s <= 60:
            raise ValueError('timeout must be within 60 seconds')
        self.timeout_s = timeout_s
        self.snapshots_root = self.session_root / 'snapshots'
        self.results_root = self.session_root / 'results'
        for path in (self.snapshots_root, self.results_root):
            path.mkdir(exist_ok=True)
            _regular(path, self.session_root, directory=True)
        self._results = []
        self._snapshots = {}
        self._data_lock = threading.RLock()
        for path in sorted(self.results_root.iterdir(), key=lambda p: p.name)[-100:]:
            try:
                item = _json(path / 'result.json', self.session_root)
                if item.get('id') == path.name:
                    self._results.append(item)
            except (ValueError, OSError, TypeError):
                continue
        self._results.sort(key=lambda item: item.get('created_at', ''))

    def _snapshot(self, path):
        path = _regular(path, self.snapshots_root, directory=True)
        if path.parent != self.snapshots_root:
            raise VisionError('invalid_snapshot', 'snapshot must be a direct snapshots directory child')
        metadata = _json(path / 'metadata.json', self.session_root)
        _regular(path / 'color.png', self.session_root)
        _regular(path / 'depth_raw.png', self.session_root)
        from PIL import Image
        with Image.open(path / 'color.png') as image:
            if image.format != 'PNG':
                raise ValueError('color image must be PNG')
            width, height = image.size
        if metadata.get('color_shape') != [height, width, 3] or metadata.get('depth_shape') != [height, width]:
            raise VisionError('invalid_metadata', 'snapshot dimensions do not match metadata')
        with Image.open(path / 'depth_raw.png') as depth:
            if depth.format != 'PNG' or depth.size != (width, height):
                raise VisionError('invalid_metadata', 'depth image dimensions do not match color')
        if width * height > 16_000_000:
            raise ValueError('snapshot pixel budget exceeded')
        timestamp = metadata.get('captured_unix_s')
        captured_at = None
        if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool) and math.isfinite(timestamp):
            try:
                captured_at = datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
            except (ValueError, OSError, OverflowError):
                pass
        workspace_verified = (metadata.get('camera_serial'), width, height) == WORKSPACE_CAMERA
        return {'id': path.name, 'label': path.name, 'captured_at': captured_at,
                'serial': metadata.get('camera_serial'), 'width': width, 'height': height,
                'workspace_roi': list(WORKSPACE_ROI) if workspace_verified else None,
                'workspace_label': WORKSPACE_LABEL if workspace_verified else None,
                'image_url': '/api/image?id=' + quote(path.name, safe=''),
                'capture_time_source': 'recorded_metadata', **SAFETY}

    def status(self):
        snapshots, errors = [], []
        # Only this explicit input folder is scanned; prepared files cannot become inputs.
        for path in sorted(self.snapshots_root.iterdir(), key=lambda p: p.name)[-200:]:
            try:
                snapshots.append(self._snapshot(path))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                errors.append({'id': path.name, 'error': str(exc)})
        snapshots.sort(key=lambda x: (x['captured_at'] or '', x['id']))
        with self._data_lock:
            self._snapshots = {item['id']: item for item in snapshots}
            results = list(self._results[-12:])
        return {'snapshots': snapshots, 'results': results, 'scan_errors': errors,
                'default_snapshot_id': snapshots[-1]['id'] if snapshots else None,
                'latest_result_id': results[-1]['id'] if results else None, **SAFETY}

    def _source(self, identifier):
        self.status()
        if not isinstance(identifier, str) or identifier not in self._snapshots:
            raise VisionError('unknown_snapshot', 'unknown snapshot ID in this session')
        path = self.snapshots_root / identifier
        self._snapshot(path)
        return path

    def image_path(self, identifier):
        return _regular(self._source(identifier) / 'color.png', self.session_root)

    def capture(self):
        if not callable(self.capture_callback):
            raise VisionError('capture_unavailable', 'camera capture callback is not configured')
        path = self.capture_callback(self.session_root)
        snapshot = self._snapshot(path)
        self.status()
        return snapshot

    def _artifact(self, value, prepared):
        if not isinstance(value, str):
            raise ValueError('prepared artifact path is missing')
        return _regular(value, prepared)

    def _geometry(self, prepared, manifest, report):
        transform = report['calibration']['T_torso_camera']
        scene = load_observation(self._artifact(manifest['scene_cloud'], prepared))
        def sampled(observation, budget):
            points = observation['points_camera']; count = min(len(points), budget)
            indices = np.linspace(0, len(points) - 1, count, dtype=int)
            return (np.round(transform_points(points[indices], transform), 6).tolist(),
                    np.round(observation['colors'][indices], 4).tolist())
        points, colors = sampled(scene, 12000)
        objects = report.get('objects', [])
        if len(objects) > 100:
            raise ValueError('prepared object budget exceeded')
        clusters, localizations = [], []
        metadata = report.get('observation', {})
        intrinsics = metadata.get('color_intrinsics', {})
        shape = metadata.get('color_shape', [])
        for index, obj in enumerate(objects):
            cloud = load_observation(self._artifact(obj['cloud_file'], prepared))
            budget = 4000 // len(objects) + (index < 4000 % len(objects))
            cluster_points, cluster_colors = sampled(cloud, budget)
            clusters.append({'id': obj['id'], 'points': cluster_points, 'colors': cluster_colors,
                             'box': obj.get('box'), 'point_count': len(cloud['points_camera'])})
            raw = cloud['points_camera']
            center = raw.mean(axis=0)
            location = {'id': obj['id'], 'point_count': len(raw),
                        'center_camera_m': np.round(center, 6).tolist(),
                        'center_torso_m': np.round(transform_points([center], transform)[0], 6).tolist(),
                        'pixel_center': None, 'pixel_bounds': None,
                        'position_method': 'observed_cluster_centroid', 'position_verified': False,
                        'object_class': 'unclassified_observed_cluster'}
            if len(shape) == 3 and all(key in intrinsics for key in ('fx', 'fy', 'ppx', 'ppy')):
                fx, fy, cx, cy = [float(intrinsics[k]) for k in ('fx', 'fy', 'ppx', 'ppy')]
                projected = raw[:, :2] / raw[:, 2, None] * [fx, fy] + [cx, cy]
                location['pixel_center'] = np.round(center[:2] / center[2] * [fx, fy] + [cx, cy], 2).tolist()
                minimum = np.maximum(0, np.floor(projected.min(axis=0)).astype(int))
                maximum = np.minimum([shape[1], shape[0]], np.ceil(projected.max(axis=0)).astype(int) + 1)
                location['pixel_bounds'] = [int(minimum[0]), int(minimum[1]), int(maximum[0]), int(maximum[1])]
            localizations.append(location)
        geometry = {'frame': 'torso_link', 'points': points, 'colors': colors, 'clusters': clusters,
                'boxes': report.get('scene', {}).get('boxes', []),
                'display_point_count': len(points), 'input_point_count': len(scene['points_camera']),
                'display_is_subsampled': len(points) < len(scene['points_camera']), **SAFETY}
        return geometry, localizations

    def process(self, snapshot_id, roi=None):
        source = self._source(snapshot_id)
        snapshot = self._snapshots[snapshot_id]
        workspace = snapshot['workspace_roi']
        if workspace is None:
            raise VisionError('workspace_unverified',
                              '相机或图像尺寸的工作区域尚未核对，请先人工确认绿色传送带范围。')
        requested_roi = None
        if roi is not None:
            if not isinstance(roi, list) or len(roi) != 4 or any(type(x) is not int for x in roi):
                raise VisionError('invalid_roi', 'ROI requires four pixel integers')
            left, top, right, bottom = roi
            if left >= right or top >= bottom:
                raise VisionError('invalid_roi', 'ROI must have positive width and height')
            requested_roi = list(roi)
            roi = [max(left, workspace[0]), max(top, workspace[1]),
                   min(right, workspace[2]), min(bottom, workspace[3])]
            if roi[0] >= roi[2] or roi[1] >= roi[3]:
                raise VisionError('invalid_roi', 'ROI does not intersect the confirmed workspace: ' + WORKSPACE_LABEL)
        else:
            roi = list(workspace)
        identifier = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8]
        job = self.results_root / identifier
        _regular(self.results_root, self.session_root, directory=True)
        job.mkdir(exist_ok=False)
        prepared = job / 'prepared'
        result = {'id': identifier, 'source_id': snapshot_id, 'roi': roi,
                  'requested_roi': requested_roi, 'created_at': utc_now(),
                  'status': 'failed', 'geometry': None, **SAFETY}
        (job / 'process.log').touch(exist_ok=False)
        try:
            python = self.root / '.venv-perception' / 'bin' / 'python'
            if not python.is_file() or not os.access(python, os.X_OK):
                raise VisionError('processing_failed', 'isolated Open3D Python is missing or not executable')
            command = [str(python), '-m', 'g1_move.grasp_cli', '--root', str(self.root), 'prepare',
                       '--input', str(source), '--output', str(prepared),
                       '--calibration', str(self.root / 'config/grasp_calibration.json'),
                       '--scene-config', str(self.root / 'config/perception_scene.json')]
            if roi is not None:
                command += ['--roi', *map(str, roi)]
            env = os.environ.copy(); env.pop('PYTHONHOME', None)
            env.update(PYTHONPATH=str(self.root / 'src'), PYTHONNOUSERSITE='1',
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
            before = _stamp(source)
            with (job / 'process.log').open('a', encoding='utf-8') as log:
                completed = subprocess.run(command, cwd=self.root, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, timeout=self.timeout_s, check=False)
            if completed.returncode:
                with (job / 'process.log').open('rb') as stream:
                    stream.seek(max(0, (job / 'process.log').stat().st_size - 5000))
                    tail = stream.read(5000).decode(errors='replace')
                raise VisionError('processing_failed', f'prepare exited {completed.returncode}: {tail}')
            self._snapshot(source)
            if before != _stamp(source):
                raise VisionError('source_changed', 'snapshot changed while preparation was running')
            manifest = _json(prepared / 'manifest.json', job)
            report = _json(prepared / 'scene_report.json', job)
            if manifest.get('source') != str(source) or report.get('source') != str(source):
                raise VisionError('source_mismatch', 'prepared output does not belong to the requested snapshot')
            geometry, localizations = self._geometry(prepared, manifest, report)
            blockers = report.get('blockers', [])
            report['visual_blockers'] = [x for x in blockers if x not in READINESS_BLOCKERS]
            report['readiness_blockers'] = [x for x in blockers if x in READINESS_BLOCKERS]
            calibration = report.get('calibration', {})
            if calibration.get('T_grasp_tcp') is None:
                report['readiness_blockers'].append('tcp_missing')
            report['extrinsics_verified'] = calibration.get('camera_status') == 'verified'
            report['coordinate_warning'] = (None if report['extrinsics_verified'] else
                '躯干坐标使用未验证外参；只供视觉检查，不能作为机器人到位或可执行证明。')
            report['valid_point_count'] = geometry['input_point_count']
            report['support_plane_candidate_count'] = report.get('diagnostics', {}).get('eligible_support_planes')
            report['object_cluster_count'] = len(report.get('objects', []))
            report.update(SAFETY)
            result.update(status='completed', report=report, geometry=geometry, localizations=localizations)
        except (ValueError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            code = 'processing_timeout' if isinstance(exc, subprocess.TimeoutExpired) else getattr(exc, 'code', 'processing_failed')
            result['report'] = {**_error(exc, code), 'error_code': code,
                                'log_path': str(job / 'process.log')}
            with (job / 'process.log').open('a', encoding='utf-8') as log:
                log.write('\n' + code + ': ' + str(exc) + '\n')
        _write_new(job / 'result.json', result)
        with self._data_lock:
            self._results.append(result)
        return result

    def _saved_report(self, identifier):
        with self._data_lock:
            item = next((x for x in self._results if x['id'] == identifier), None)
        if item is None or item.get('status') != 'completed':
            raise VisionError('unknown_result', 'comparison requires a completed result from this session')
        report = _json(self.results_root / identifier / 'prepared' / 'scene_report.json', self.session_root)
        calibration, observation = report.get('calibration', {}), report.get('observation', {})
        serial = observation.get('camera_serial')
        if not serial or calibration.get('camera_serial') != serial:
            raise VisionError('serial_mismatch', 'serial is missing or differs from saved calibration')
        transform = validate_transform(calibration['T_torso_camera'])
        for evidence in (observation, report.get('scene', {})):
            if 'T_torso_camera_used' in evidence and not np.allclose(
                    validate_transform(evidence['T_torso_camera_used']), transform, rtol=0, atol=1e-10):
                raise VisionError('extrinsics_mismatch', 'saved extrinsic bindings disagree')
        if report.get('scene', {}).get('frame') != 'torso_link':
            raise VisionError('extrinsics_mismatch', 'comparison requires torso_link geometry')
        return report, serial, transform

    def compare(self, previous_id, current_id):
        previous, serial_a, transform_a = self._saved_report(previous_id)
        current, serial_b, transform_b = self._saved_report(current_id)
        if serial_a != serial_b:
            raise VisionError('serial_mismatch', 'camera serial mismatch between results')
        if not np.allclose(transform_a, transform_b, rtol=0, atol=1e-10):
            raise VisionError('extrinsics_mismatch', 'camera extrinsic mismatch between results')
        from .perception_scene import compare_scenes
        comparison = compare_scenes(previous, current)
        comparison.update(previous_id=previous_id, current_id=current_id, created_at=utc_now(),
                          extrinsics_verified=all(x['calibration'].get('camera_status') == 'verified'
                                                  for x in (previous, current)), **SAFETY)
        directory = self.session_root / 'comparisons'; directory.mkdir(exist_ok=True)
        _regular(directory, self.session_root, directory=True)
        _write_new(directory / (uuid4().hex + '.json'), comparison)
        return comparison


def create_server(root, session_root, host='127.0.0.1', port=8773, *, capture_callback=None, live_runtime=None):
    if host not in {'127.0.0.1', 'localhost'}:
        raise ValueError('vision server only binds loopback')
    runtime = VisionSession(root, session_root, capture_callback=capture_callback)
    token = secrets.token_urlsafe(32)
    mutation_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, data, content_type='application/json; charset=utf-8'):
            body = (json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
                    if isinstance(data, dict) else data)
            self.send_response(status)
            for name, value in {'Content-Type': content_type, 'Content-Length': str(len(body)),
                                'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
                                'X-Frame-Options': 'DENY', 'Referrer-Policy': 'no-referrer',
                                'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def guard(self, mutation=False):
            host_header = self.headers.get('Host', '')
            if (host_header not in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
                    or self.headers.get('Sec-Fetch-Site') == 'cross-site'
                    or self.headers.get('Origin') not in (None, 'http://' + host_header)):
                raise VisionError('request_origin_rejected', 'request origin or Host is not local')
            if mutation:
                supplied = self.headers.get('X-CSRF-Token', '')
                if not hmac.compare_digest(supplied, token):
                    raise VisionError('csrf_rejected', 'invalid CSRF token')
                if self.headers.get('Content-Type', '').split(';')[0].strip() != 'application/json':
                    raise VisionError('content_type_rejected', 'application/json is required')

        def do_GET(self):
            try:
                self.guard()
            except ValueError as exc:
                return self.send(403, _error(exc))
            path = urlsplit(self.path)
            try:
                if path.path == '/api/status':
                    return self.send(200, {**runtime.status(), 'csrf_token': token})
                if path.path == '/api/live/status':
                    status = live_runtime.status() if live_runtime else {
                        'state': 'stopped', 'error': '此启动入口尚未配置实时相机',
                        'last_result': None, 'recordings': [], 'recording': None, 'metrics': {}, **SAFETY}
                    return self.send(200, {**status, 'csrf_token': token})
                if path.path == '/api/live/preview.jpg':
                    if live_runtime is None:
                        raise ValueError('实时相机尚未配置')
                    if path.query:
                        raise ValueError('raw preview does not accept query parameters')
                    return self.send(200, live_runtime.preview_image(), 'image/jpeg')
                if path.path == '/api/live/rgbd.npz':
                    if live_runtime is None or path.query:
                        raise ValueError('实时 RGB-D 不可用或参数无效')
                    return self.send(200, live_runtime.rgbd_frame(), 'application/octet-stream')
                if path.path in ('/api/live/image', '/api/live/recording'):
                    if live_runtime is None:
                        raise ValueError('实时相机尚未配置')
                    query = parse_qs(path.query)
                    expected = {'id'} if path.path.endswith('/image') else {'id', 'format'}
                    if set(query) != expected or any(len(values) != 1 for values in query.values()):
                        raise ValueError('invalid live artifact query')
                    if path.path.endswith('/image'):
                        return self.send(200, live_runtime.image(query['id'][0]), 'image/jpeg')
                    kind = query['format'][0]
                    file = live_runtime.recording_file(query['id'][0], kind)
                    return self.send(200, file.read_bytes(), 'application/json; charset=utf-8' if kind == 'json'
                                     else 'text/csv; charset=utf-8')
                if path.path == '/api/image':
                    query = parse_qs(path.query)
                    if set(query) != {'id'} or len(query['id']) != 1:
                        raise ValueError('exactly one snapshot ID is required')
                    return self.send(200, runtime.image_path(query['id'][0]).read_bytes(), 'image/png')
                static = {'/': ('vision.html', 'text/html; charset=utf-8'),
                          '/vision': ('vision.html', 'text/html; charset=utf-8'),
                          '/vision.js': ('vision.js', 'text/javascript; charset=utf-8'),
                          '/vision.css': ('vision.css', 'text/css; charset=utf-8'),
                          '/live': ('vision_live.html', 'text/html; charset=utf-8'),
                          '/vision_live.js': ('vision_live.js', 'text/javascript; charset=utf-8'),
                          '/vision_live.css': ('vision_live.css', 'text/css; charset=utf-8')}
                if path.path in static:
                    filename, content_type = static[path.path]
                    return self.send(200, (STATIC / filename).read_bytes(), content_type)
                self.send(404, _error(ValueError('unknown endpoint'), 'not_found'))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.send(400, _error(exc))

        def do_POST(self):
            try:
                self.guard(mutation=True)
            except ValueError as exc:
                return self.send(403, _error(exc))
            path = urlsplit(self.path)
            if path.path not in {'/api/process', '/api/compare', '/api/capture', '/api/live/start',
                                 '/api/live/stop', '/api/live/record', '/api/live/record/stop',
                                 '/api/live/roi', '/api/live/geometry', '/api/live/capture-settings',
                                 '/api/live/snapshot'} or path.query:
                return self.send(404, _error(ValueError('unknown endpoint'), 'not_found'))
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 8192 or self.headers.get('Transfer-Encoding'):
                    raise ValueError('a bounded JSON body is required')
                payload = json.loads(self.rfile.read(size), parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
                if not isinstance(payload, dict):
                    raise ValueError('request must be a JSON object')
                allowed = {'/api/process': {'snapshot_id', 'roi'},
                           '/api/compare': {'previous_id', 'current_id'}, '/api/capture': set(),
                           '/api/live/start': {'conveyor_observation'}, '/api/live/stop': set(),
                           '/api/live/snapshot': set(),
                           '/api/live/record': {'duration_s'}, '/api/live/record/stop': set(),
                           '/api/live/roi': {'roi', 'source_session'},
                           '/api/live/capture-settings': {'settings', 'expected_revision'},
                           '/api/live/geometry': {'settings', 'expected_revision'}}[path.path]
                if set(payload) - allowed:
                    raise ValueError('unknown request fields')
            except (ValueError, OSError) as exc:
                return self.send(400, _error(exc))
            if not mutation_lock.acquire(blocking=False):
                return self.send(409, _error(ValueError('another camera or processing operation is running'), 'busy'))
            try:
                if path.path.startswith('/api/live/'):
                    if live_runtime is None:
                        raise ValueError('实时相机尚未配置')
                    if path.path == '/api/live/start':
                        if 'conveyor_observation' in payload:
                            answer = live_runtime.start(conveyor_observation=payload['conveyor_observation'])
                        else:
                            answer = live_runtime.start()
                    elif path.path == '/api/live/stop':
                        answer = live_runtime.stop()
                    elif path.path == '/api/live/snapshot':
                        # A hardware observation must never open an independent
                        # camera after a concurrent live-stream stop.
                        answer = {'snapshot': runtime._snapshot(live_runtime.save_snapshot(require_running=True))}
                    elif path.path == '/api/live/record':
                        answer = {'recording': live_runtime.record(payload.get('duration_s', 30))}
                    elif path.path == '/api/live/roi':
                        answer = live_runtime.set_roi(payload.get('roi'), source_session=payload.get('source_session'))
                    elif path.path == '/api/live/geometry':
                        answer = live_runtime.set_geometry(payload.get('settings'), expected_revision=payload.get('expected_revision'))
                    elif path.path == '/api/live/capture-settings':
                        answer = live_runtime.set_capture(payload.get('settings'), expected_revision=payload.get('expected_revision'))
                    else:
                        answer = {'recording': live_runtime.stop_recording()}
                elif path.path == '/api/process':
                    answer = {'result': runtime.process(payload.get('snapshot_id'), payload.get('roi'))}
                elif path.path == '/api/compare':
                    answer = {'comparison': runtime.compare(payload.get('previous_id'), payload.get('current_id'))}
                else:
                    if live_runtime is not None and live_runtime.state in ('starting', 'running'):
                        answer = {'snapshot': runtime._snapshot(live_runtime.save_snapshot())}
                    else:
                        answer = {'snapshot': runtime.capture()}
                self.send(200, {**answer, **SAFETY})
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.send(400, _error(exc))
            except Exception as exc:
                self.send(503, _error(exc, 'operation_failed'))
            finally:
                mutation_lock.release()

        def do_OPTIONS(self):
            self.send(403, _error(ValueError('cross-origin requests are disabled'), 'request_origin_rejected'))

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def get_request(self):
            sock, address = super().get_request()
            sock.settimeout(15)
            return sock, address

    server = Server((host, port), Handler)
    server.runtime = runtime
    server.live_runtime = live_runtime
    server.mutation_lock = mutation_lock
    return server


def serve(root, session_root, host='127.0.0.1', port=8773, *, capture_callback=None, live_runtime=None):
    server = create_server(root, session_root, host, port, capture_callback=capture_callback, live_runtime=live_runtime)
    try:
        server.serve_forever()
    finally:
        if live_runtime is not None:
            live_runtime.stop()
        server.server_close()
