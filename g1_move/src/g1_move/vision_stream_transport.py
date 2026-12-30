"""Camera-only RGB-D transport through an existing SSH control connection.

This module never authenticates, opens a robot transport, or imports a camera SDK.
Callbacks run on the reader thread and should hand frames to a latest-only slot.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import shlex
import struct
import subprocess
import threading
import time
from uuid import UUID, uuid4

import numpy as np
from PIL import Image

from .vision_capture import BOARD_PYTHON, REMOTE_ROOT_PATTERN, _HOST_PATTERN, _run


MAGIC = b'G1RGBD01'
HEADER = struct.Struct('!8sIII')
MAX_PACKET_BYTES = 8 * 1024 * 1024
MAX_METADATA_BYTES = 65536
CAMERA_SERIAL = '000000000001'
WIDTH, HEIGHT = 640, 480
DEFAULT_MAX_RGBD_SKEW_MS = 50.0  # Sync tolerance at 30 FPS; not an exposure-time guarantee.


class FrameProtocolError(RuntimeError):
    pass


def _read_exact(stream, count, *, allow_eof=False):
    pieces, remaining = [], count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            if allow_eof and remaining == count:
                return None
            raise FrameProtocolError('RGB-D frame was truncated; no partial frame was published')
        pieces.append(chunk); remaining -= len(chunk)
    return b''.join(pieces)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_skew_limit(value):
    if not _finite(value) or not 0 < value <= 100.:
        raise ValueError('max_rgbd_skew_ms must be within (0, 100] milliseconds')
    return float(value)


def _rgbd_timing(metadata, max_rgbd_skew_ms):
    domains = [metadata.get(key) for key in ('depth_timestamp_domain', 'color_timestamp_domain')]
    if any(not isinstance(value, str) or not 0 < len(value) <= 100 for value in domains):
        raise FrameProtocolError('missing or invalid RGB-D timestamp domain; restart capture')
    if domains[0] != domains[1]:
        raise FrameProtocolError('RGB-D timestamp domains differ; timestamps cannot be compared')
    stamps = [metadata.get(key) for key in ('depth_timestamp_ms', 'color_timestamp_ms')]
    if any(not _finite(value) or value < 0 for value in stamps):
        raise FrameProtocolError('invalid RGB-D timestamp in milliseconds')
    if abs(stamps[0]-stamps[1]) > max_rgbd_skew_ms + 1e-9:
        raise FrameProtocolError(f'RGB-D timestamp skew exceeds {max_rgbd_skew_ms:g} ms')
    return domains[0], float(stamps[0]), float(stamps[1])


class FrameTimingGuard:
    """One source session and unchanged device clock; never map remote clocks."""
    def __init__(self, max_rgbd_skew_ms=DEFAULT_MAX_RGBD_SKEW_MS):
        self.max_rgbd_skew_ms = _validate_skew_limit(max_rgbd_skew_ms)
        self.previous = None

    def check(self, metadata):
        current = (metadata.get('source_session'), *_rgbd_timing(metadata, self.max_rgbd_skew_ms))
        if self.previous is not None:
            if current[:2] != self.previous[:2]:
                raise FrameProtocolError('source session or timestamp domain changed; restart capture and tracking')
            if any(a <= b for a, b in zip(current[2:], self.previous[2:])):
                raise FrameProtocolError('duplicate or decreasing RGB-D device timestamp; restart capture')
        self.previous = current


def _validate_metadata(metadata, expected_session, max_rgbd_skew_ms):
    if not isinstance(metadata, dict):
        raise FrameProtocolError('frame metadata must be an object')
    session = metadata.get('source_session')
    try:
        if not isinstance(session, str) or str(UUID(session)) != session:
            raise ValueError('noncanonical session UUID')
    except (ValueError, AttributeError) as exc:
        raise FrameProtocolError('invalid source_session') from exc
    if expected_session is not None and session != expected_session:
        raise FrameProtocolError('unexpected source_session')
    for key in ('seq', 'depth_frame_number', 'color_frame_number'):
        value = metadata.get(key)
        if type(value) is not int or value < (1 if key == 'seq' else 0):
            raise FrameProtocolError('invalid ' + key)
    if metadata.get('camera_serial') != CAMERA_SERIAL:
        raise FrameProtocolError('camera serial differs from the configured D435I')
    if metadata.get('color_shape') != [HEIGHT, WIDTH, 3] or metadata.get('depth_shape') != [HEIGHT, WIDTH]:
        raise FrameProtocolError('unexpected RGB-D dimensions')
    native_keys = ('native_depth_width', 'native_depth_height', 'native_depth_fps')
    if any(key in metadata for key in native_keys):
        values = [metadata.get(key) for key in native_keys]
        if (any(type(value) is not int for value in values) or
                values[0] not in (640, 848) or values[1:] != [480, 30]):
            raise FrameProtocolError('invalid native depth profile')
    for key in ('depth_timestamp_ms', 'color_timestamp_ms', 'board_received_monotonic_s', 'board_received_unix_s'):
        if not _finite(metadata.get(key)) or metadata[key] < 0:
            raise FrameProtocolError('invalid ' + key)
    if (metadata.get('captured_unix_s') != metadata['board_received_unix_s'] or
            metadata.get('timestamp_semantics') != 'board_receipt_not_exposure'):
        raise FrameProtocolError('frame receipt time must not be presented as exposure time')
    _rgbd_timing(metadata, max_rgbd_skew_ms)
    encode_keys = ('board_receive_to_encode_start_ms', 'board_receive_to_encode_complete_ms')
    if any(key in metadata for key in encode_keys):
        values = [metadata.get(key) for key in encode_keys]
        if any(not _finite(value) or value < 0 for value in values) or values[1] < values[0]:
            raise FrameProtocolError('invalid board-local encoding timing')
    scale = metadata.get('depth_scale_m_per_unit')
    if not _finite(scale) or not 0 < scale <= .01:
        raise FrameProtocolError('invalid depth scale')
    intrinsics = metadata.get('color_intrinsics')
    if not isinstance(intrinsics, dict) or any(not _finite(intrinsics.get(key)) for key in ('fx', 'fy', 'ppx', 'ppy')):
        raise FrameProtocolError('invalid color intrinsics')
    if intrinsics['fx'] <= 0 or intrinsics['fy'] <= 0:
        raise FrameProtocolError('invalid focal length')
    coefficients = intrinsics.get('coeffs')
    if not isinstance(coefficients, list) or len(coefficients) != 5 or any(not _finite(x) for x in coefficients):
        raise FrameProtocolError('invalid distortion coefficients')


def _decode_png(data, *, depth):
    # Validate IHDR before decoding, so tiny compressed inputs cannot allocate huge images.
    if (len(data) < 33 or data[:8] != b'\x89PNG\r\n\x1a\n' or
            data[8:16] != b'\x00\x00\x00\rIHDR'):
        raise FrameProtocolError('invalid PNG header')
    width, height = struct.unpack('!II', data[16:24])
    if (width, height) != (WIDTH, HEIGHT) or (data[24], data[25]) != ((16, 0) if depth else (8, 2)):
        raise FrameProtocolError('PNG dimensions or channel bit depth differ from the stream contract')
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            array = np.asarray(image)
        if depth:
            if array.shape != (HEIGHT, WIDTH) or array.min() < 0 or array.max() > 65535:
                raise ValueError('invalid 16-bit depth pixels')
            return array.astype(np.uint16, copy=True)
        if array.dtype != np.uint8 or array.shape != (HEIGHT, WIDTH, 3):
            raise ValueError('invalid RGB pixels')
        return array[:, :, ::-1].copy()  # PNG RGB -> callback BGR, matching the capture helper.
    except (ValueError, OSError, SyntaxError) as exc:
        raise FrameProtocolError('unable to decode complete PNG: ' + str(exc)) from exc


def read_frame(stream, *, expected_session=None, max_rgbd_skew_ms=DEFAULT_MAX_RGBD_SKEW_MS):
    """Read one complete bounded packet, or return None at a clean end of stream."""
    header = _read_exact(stream, HEADER.size, allow_eof=True)
    if header is None:
        return None
    magic, json_size, color_size, depth_size = HEADER.unpack(header)
    if magic != MAGIC:
        raise FrameProtocolError('RGB-D magic/version mismatch')
    if (not 0 < json_size <= MAX_METADATA_BYTES or min(color_size, depth_size) <= 0 or
            HEADER.size + json_size + color_size + depth_size > MAX_PACKET_BYTES):
        raise FrameProtocolError('RGB-D packet exceeds the size limit or has empty fields')
    try:
        metadata = json.loads(_read_exact(stream, json_size),
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    except (ValueError, UnicodeError) as exc:
        raise FrameProtocolError('invalid frame metadata JSON') from exc
    _validate_metadata(metadata, expected_session, _validate_skew_limit(max_rgbd_skew_ms))
    color = _decode_png(_read_exact(stream, color_size), depth=False)
    depth = _decode_png(_read_exact(stream, depth_size), depth=True)
    return {'metadata': metadata, 'color_bgr': color, 'depth_raw': depth}


class CameraStream:
    def __init__(self, root, ssh_socket, host='unitree@192.168.123.164', *, send_fps=15., max_seconds=1800., depth_width=640,
                 max_rgbd_skew_ms=DEFAULT_MAX_RGBD_SKEW_MS, continuous=False):
        if not isinstance(host, str) or host.startswith('-') or not _HOST_PATTERN.fullmatch(host):
            raise ValueError('相机主机必须是明确的 user@host。')
        if not _finite(send_fps) or not 0 < send_fps <= 30:
            raise ValueError('send_fps must be within (0, 30]')
        if not _finite(max_seconds) or not 0 < max_seconds <= 1800:
            raise ValueError('max_seconds must be within (0, 1800]')
        if type(continuous) is not bool:
            raise ValueError('continuous must be an explicit boolean')
        self.continuous = continuous
        if type(depth_width) is not int or depth_width not in (640, 848):
            raise ValueError('depth_width must be an integer 640 or 848')
        self.depth_width = depth_width
        self.max_rgbd_skew_ms = _validate_skew_limit(max_rgbd_skew_ms)
        self.root = Path(root).expanduser().resolve()
        self.ssh_socket = Path(ssh_socket).expanduser().resolve()
        self.host, self.send_fps, self.max_seconds = host, send_fps, max_seconds
        options = ['-o', 'ControlMaster=no', '-o', 'BatchMode=yes', '-o', 'ProxyCommand=false',
                   '-o', 'ConnectTimeout=3', '-o', 'ConnectionAttempts=1', '-o', 'NumberOfPasswordPrompts=0',
                   '-o', 'ServerAliveInterval=3', '-o', 'ServerAliveCountMax=2']
        self._ssh = ['ssh', '-T', '-S', str(self.ssh_socket), *options]
        self._scp = ['scp', '-o', f'ControlPath={self.ssh_socket}', *options]
        self._lock = threading.RLock()
        self._cleanup_lock = threading.Lock()
        self._process_stop_lock = threading.Lock()
        self._stop = threading.Event()
        self._process = self._reader = self._stderr_reader = None
        self._remote_root = None
        self._cleanup_attempted = False
        self._state = 'idle'
        self._stderr_tail = ''
        self._error_reported = False
        self.source_session = str(uuid4())
        self._on_frame = self._on_error = None

    @property
    def alive(self):
        with self._lock:
            return self._process is not None and self._process.poll() is None and not self._stop.is_set()

    @property
    def state(self):
        with self._lock:
            return self._state

    def _notify_error(self, message):
        with self._lock:
            if self._error_reported:
                return
            self._error_reported = True
            callback = self._on_error
        if callback:
            try:
                callback(str(message))
            except Exception:
                pass

    def start(self, on_frame, on_error):
        """Prepare/upload in at most ten seconds, then read frames asynchronously.

        Camera warm-up happens remotely after this method returns. Each instance
        starts once; create a new instance for an explicitly requested restart.
        """
        if not callable(on_frame) or not callable(on_error):
            raise ValueError('stream callbacks must be callable')
        with self._lock:
            if self._state != 'idle':
                raise RuntimeError('CameraStream instances can only be started once')
            self._state = 'starting'; self._on_frame = on_frame; self._on_error = on_error
        deadline = time.monotonic() + 10.
        script = self.root / 'tools/stream_d435.py'
        try:
            if script.is_symlink() or not script.is_file():
                raise RuntimeError('reviewed tools/stream_d435.py is missing or is a symlink')
            _run([*self._ssh, '-O', 'check', '--', self.host], stage='检查已登录的相机 SSH 会话', timeout=3, deadline=deadline)
            created = _run([*self._ssh, '--', self.host, 'mktemp -d /tmp/g1d-vision-XXXXXXXX'],
                           stage='创建本次流临时目录', timeout=3, deadline=deadline)
            remote_root = created.stdout.strip()
            if not REMOTE_ROOT_PATTERN.fullmatch(remote_root):
                raise RuntimeError('板端临时目录不符合约定；不上传、不删除该路径。')
            self._remote_root = remote_root
            remote_script = remote_root + '/stream_d435.py'
            _run([*self._scp, str(script), f'{self.host}:{shlex.quote(remote_script)}'],
                 stage='上传相机流助手', timeout=4, deadline=deadline)
            if self._stop.is_set() or time.monotonic() >= deadline:
                raise RuntimeError('stream startup was cancelled or exceeded ten seconds')
            lifetime = ['--continuous'] if self.continuous else ['--max-seconds', str(self.max_seconds)]
            command = 'exec ' + shlex.join([BOARD_PYTHON, '-u', remote_script,
                '--source-session', self.source_session, '--serial', CAMERA_SERIAL,
                '--depth-width', str(self.depth_width), '--max-rgbd-skew-ms', str(self.max_rgbd_skew_ms),
                '--send-fps', str(self.send_fps), *lifetime,
                '--cleanup-root', remote_root])
            with self._lock:
                if self._stop.is_set():
                    raise RuntimeError('stream startup was cancelled')
                self._process = subprocess.Popen([*self._ssh, '--', self.host, command],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
                self._state = 'warming_up'
                self._stderr_reader = threading.Thread(target=self._read_stderr, name='d435-stderr', daemon=True)
                self._reader = threading.Thread(target=self._read_frames, name='d435-reader', daemon=True)
                self._stderr_reader.start(); self._reader.start()
        except (OSError, RuntimeError) as exc:
            with self._lock:
                self._state = 'failed'
            self._stop.set()
            self._terminate_own_process()
            self._cleanup_remote()
            self._notify_error(str(exc))
            raise RuntimeError(str(exc)) from exc

    def _read_stderr(self):
        try:
            while True:
                chunk = self._process.stderr.read(1024)
                if not chunk:
                    break
                with self._lock:
                    self._stderr_tail = (self._stderr_tail + chunk.decode(errors='replace'))[-4000:]
        except (OSError, ValueError):
            pass

    def _read_frames(self):
        previous = None
        timing = FrameTimingGuard(self.max_rgbd_skew_ms)
        try:
            while not self._stop.is_set():
                frame = read_frame(self._process.stdout, expected_session=self.source_session,
                                   max_rgbd_skew_ms=self.max_rgbd_skew_ms)
                if frame is None:
                    if not self._stop.is_set():
                        raise RuntimeError('camera stream ended: ' + self._stderr_tail)
                    break
                metadata = frame['metadata']
                native_width = metadata.get('native_depth_width')
                # Old 640 recordings/helpers have no native-profile fields.
                # Never allow this compatibility path to certify an 848 trial.
                if (native_width is not None and native_width != self.depth_width or
                        native_width is None and self.depth_width != 640):
                    raise FrameProtocolError('native depth profile differs from the requested depth_width')
                current = (metadata['seq'], metadata['depth_frame_number'], metadata['color_frame_number'])
                if previous is not None and any(a <= b for a, b in zip(current, previous)):
                    raise FrameProtocolError('duplicate or decreasing camera sequence/frame number')
                timing.check(metadata)
                previous = current
                if self._stop.is_set():
                    break
                with self._lock:
                    self._state = 'streaming'
                self._on_frame(frame)
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._state = 'failed'
                self._notify_error(str(exc))
        finally:
            self._stop.set()
            self._terminate_own_process()
            self._cleanup_remote()

    def _terminate_own_process(self):
        with self._lock:
            process = self._process
        if process is None:
            return
        with self._process_stop_lock:
            try:
                if process.stdin and not process.stdin.closed:
                    process.stdin.close()  # Remote stdin EOF requests the helper's normal finally path.
            except (OSError, ValueError):
                pass
            if process.poll() is not None:
                return
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait(timeout=2)
                except ProcessLookupError:
                    pass

    def _cleanup_remote(self):
        error = None
        with self._cleanup_lock:
            remote_root = self._remote_root
            if remote_root is None or self._cleanup_attempted:
                return
            self._cleanup_attempted = True
            if not REMOTE_ROOT_PATTERN.fullmatch(remote_root):
                error = 'refusing to clean an unvalidated remote directory'
            else:
                try:
                    _run([*self._ssh, '--', self.host, shlex.join(['rm', '-rf', '--', remote_root])],
                         stage='清理本次相机流临时目录', timeout=3, deadline=time.monotonic() + 3)
                    self._remote_root = None
                except RuntimeError as exc:
                    error = f'{exc}；本次目录可能保留：{remote_root}'
        if error:
            self._notify_error(error)

    def stop(self):
        """Stop only this SSH child; never exit the master or kill remote peers."""
        self._stop.set()
        self._terminate_own_process()
        thread = self._reader
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.5)
        self._cleanup_remote()
        for pipe in (getattr(self._process, 'stdout', None), getattr(self._process, 'stderr', None)):
            if pipe:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass
        with self._lock:
            if self._state != 'failed':
                self._state = 'stopped'
