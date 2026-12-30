#!/usr/bin/env python3
"""Camera-only D435 RGB-D stream; bounded by default, explicitly continuous.

Runs with the board's existing numpy/OpenCV/RealSense environment. No robot
transport, credentials, installation, subprocess, or persistent daemon is used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import struct
import sys
import threading
import time
from uuid import UUID


MAGIC = b'G1RGBD01'
HEADER = struct.Struct('!8sIII')
MAX_PACKET_BYTES = 8 * 1024 * 1024
MAX_METADATA_BYTES = 65536
WIDTH, HEIGHT, CAMERA_FPS = 640, 480, 30
CAMERA_SERIAL = '000000000001'
REMOTE_ROOT_PATTERN = re.compile(r'/tmp/g1d-vision-[A-Za-z0-9]{8}\Z')


class LatestFrame:
    def __init__(self):
        self._condition = threading.Condition()
        self._frame = None

    def publish(self, frame):
        with self._condition:
            self._frame = frame
            self._condition.notify_all()

    def after(self, seq, timeout):
        with self._condition:
            self._condition.wait_for(lambda: self._frame is not None and self._frame['metadata']['seq'] > seq,
                                     timeout=timeout)
            if self._frame is None or self._frame['metadata']['seq'] <= seq:
                return None
            return self._frame


def pack_frame(metadata, color_png, depth_png):
    info = json.dumps(metadata, allow_nan=False, separators=(',', ':')).encode('utf-8')
    lengths = (len(info), len(color_png), len(depth_png))
    if (not 0 < lengths[0] <= MAX_METADATA_BYTES or min(lengths[1:]) <= 0 or
            HEADER.size + sum(lengths) > MAX_PACKET_BYTES):
        raise ValueError('RGB-D packet exceeds the 8 MiB limit')
    return HEADER.pack(MAGIC, *lengths) + info + color_png + depth_png


def write_packet(fd, packet, stop, deadline):
    """Complete the current packet, or abort on shutdown without blocking forever."""
    view = memoryview(packet)
    while view:
        if stop.is_set() or time.monotonic() >= deadline:
            return False
        try:
            _, writable, _ = select.select([], [fd], [], .1)
            if not writable:
                continue
            written = os.write(fd, view)
            if written <= 0:
                raise BrokenPipeError('camera output pipe closed')
            view = view[written:]
        except BlockingIOError:
            continue
    return True


def monitor_stdin(fd, stop):
    try:
        while not stop.is_set():
            readable, _, _ = select.select([fd], [], [], .2)
            if readable and not os.read(fd, 1):
                stop.set()
                return
    except (OSError, ValueError):
        stop.set()


def shutdown_watchdog(stop, cleaned, max_seconds, *, cleanup_seconds=5.):
    """Bound shutdown stalls, including SDK start/stop, in this process only.

    Continuous mode has no lifetime cutoff: its watchdog waits for stdin EOF,
    a termination signal, or the normal finally path before starting the grace
    period. Bounded diagnostics also request shutdown at their lifetime limit.
    """
    stop.wait(max_seconds)
    stop.set()
    if not cleaned.wait(cleanup_seconds):
        os._exit(124)


def cleanup_owned_directory(root):
    if root is None:
        return
    directory = Path(root)
    script = Path(__file__).absolute()
    if (not REMOTE_ROOT_PATTERN.fullmatch(str(directory)) or directory != script.parent or
            directory.is_symlink() or script.name != 'stream_d435.py' or script.is_symlink()):
        raise ValueError('refusing to clean anything except this uploaded helper directory')
    # Only remove our known script; unexpected contents are retained, never recursively deleted here.
    script.unlink(missing_ok=True)
    directory.rmdir()


def native_depth_profile(profile, rs):
    """Read the SDK's active native stream, never the color-aligned output."""
    video = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    width, height, fps = video.width(), video.height(), video.fps()
    if (any(type(value) is not int for value in (width, height, fps)) or
            width not in (640, 848) or height != HEIGHT or fps != CAMERA_FPS):
        raise RuntimeError(f'active native depth profile is unsupported: {width}x{height}@{fps}')
    return {'native_depth_width': width, 'native_depth_height': height, 'native_depth_fps': fps}


def check_frame_timing(depth, color, previous=None, *, max_rgbd_skew_ms=50.):
    """Check SDK millisecond timestamps in one unchanged domain after warmup."""
    domains = (str(depth.get_frame_timestamp_domain()), str(color.get_frame_timestamp_domain()))
    stamps = (depth.get_timestamp(), color.get_timestamp())
    if not domains[0] or domains[0] != domains[1]:
        raise RuntimeError('RGB-D timestamp domains differ; restart camera capture')
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in stamps):
        raise RuntimeError('invalid RGB-D timestamp in milliseconds')
    if abs(stamps[0]-stamps[1]) > max_rgbd_skew_ms + 1e-9:
        raise RuntimeError(f'RGB-D timestamp skew exceeds {max_rgbd_skew_ms:g} ms')
    current = (domains[0], *stamps)
    if previous is not None:
        if current[0] != previous[0]:
            raise RuntimeError('camera timestamp domain changed; restart capture and tracking')
        if any(a <= b for a, b in zip(current[1:], previous[1:])):
            raise RuntimeError('duplicate or decreasing camera device timestamp; restart capture')
    return current


def capture_frames(pipeline, align, profile, rs, np, slot, stop, deadline, source_session, *, max_rgbd_skew_ms=50.):
    native_profile = native_depth_profile(profile, rs)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    serial = profile.get_device().get_info(rs.camera_info.serial_number)
    if serial != CAMERA_SERIAL:
        raise RuntimeError('active camera serial differs from the configured D435I')
    previous = None
    previous_timing = None
    warmed = 0
    seq = 0
    while not stop.is_set() and time.monotonic() < deadline:
        frames = pipeline.wait_for_frames(timeout_ms=1000)
        received_unix, received_monotonic = time.time(), time.monotonic()
        original_depth, original_color = frames.get_depth_frame(), frames.get_color_frame()
        if not original_depth or not original_color:
            raise RuntimeError('camera returned an incomplete frameset')
        numbers = (original_depth.get_frame_number(), original_color.get_frame_number())
        if previous is not None:
            if any(a < b for a, b in zip(numbers, previous)):
                if warmed < 30:
                    # RealSense startup can reset one sensor's frame counter.
                    # Discard the reset frame and require a fresh full warmup;
                    # it must never become an independent measurement.
                    previous = numbers
                    warmed = 0
                    continue
                raise RuntimeError(
                    'camera frame number moved backwards: '
                    f'previous depth={previous[0]}, color={previous[1]}; '
                    f'current depth={numbers[0]}, color={numbers[1]}')
            if any(a == b for a, b in zip(numbers, previous)):
                continue
        previous = numbers
        warmed += 1
        if warmed <= 30:
            continue
        previous_timing = check_frame_timing(original_depth, original_color, previous_timing,
                                             max_rgbd_skew_ms=max_rgbd_skew_ms)
        aligned = align.process(frames)
        depth, color = aligned.get_depth_frame(), aligned.get_color_frame()
        if not depth or not color:
            raise RuntimeError('camera alignment returned an incomplete frameset')
        color_array = np.asanyarray(color.get_data()).copy()
        depth_array = np.asanyarray(depth.get_data()).copy()
        if (color_array.shape != (HEIGHT, WIDTH, 3) or color_array.dtype != np.uint8 or
                depth_array.shape != (HEIGHT, WIDTH) or depth_array.dtype != np.uint16):
            raise RuntimeError('camera returned an unexpected pixel shape or format')
        intrinsics = color.profile.as_video_stream_profile().intrinsics
        seq += 1
        metadata = {
            'source_session': source_session, 'seq': seq, 'camera_serial': serial,
            **native_profile,
            'color_shape': list(color_array.shape), 'depth_shape': list(depth_array.shape),
            'depth_scale_m_per_unit': depth_scale,
            'color_intrinsics': {'fx': intrinsics.fx, 'fy': intrinsics.fy,
                'ppx': intrinsics.ppx, 'ppy': intrinsics.ppy, 'model': str(intrinsics.model),
                'coeffs': list(intrinsics.coeffs)},
            'depth_frame_number': int(numbers[0]), 'color_frame_number': int(numbers[1]),
            'depth_timestamp_ms': previous_timing[1],
            'color_timestamp_ms': previous_timing[2],
            'depth_timestamp_domain': previous_timing[0],
            'color_timestamp_domain': previous_timing[0],
            'board_received_monotonic_s': received_monotonic,
            'board_received_unix_s': received_unix, 'captured_unix_s': received_unix,
            'timestamp_semantics': 'board_receipt_not_exposure',
            'color_format': 'bgr8', 'depth_format': 'z16', 'aligned_to': 'color',
            'execution_allowed': False, 'hardware_commands_sent': 0, 'camera_only': True,
        }
        slot.publish({'metadata': metadata, 'color_bgr': color_array, 'depth_raw': depth_array})


def run_stream(args, rs, cv2, np, *, input_fd, output_fd):
    """Start exactly one configured camera pipeline and stop it on every exit path."""
    depth_width = getattr(args, 'depth_width', WIDTH)
    if type(depth_width) is not int or depth_width not in (640, 848):
        raise ValueError('depth_width must be an integer 640 or 848')
    stop = threading.Event(); cleaned = threading.Event(); slot = LatestFrame(); errors = []
    duration = None if getattr(args, 'continuous', False) else args.max_seconds
    deadline = math.inf if duration is None else time.monotonic() + duration
    pipeline = rs.pipeline(); config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, depth_width, HEIGHT, rs.format.z16, CAMERA_FPS)
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, CAMERA_FPS)
    previous_handlers = {}
    def request_stop(signum, frame):
        stop.set()
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous_handlers[signum] = signal.signal(signum, request_stop)
    reader = None; started = False
    watchdog = threading.Thread(target=shutdown_watchdog, args=(stop, cleaned, duration),
                                name='camera-shutdown-watchdog', daemon=True)
    watchdog.start()
    original_blocking = os.get_blocking(output_fd)
    os.set_blocking(output_fd, False)
    if input_fd is not None:
        threading.Thread(target=monitor_stdin, args=(input_fd, stop), name='camera-stdin', daemon=True).start()
    try:
        if stop.is_set():
            return
        profile = pipeline.start(config); started = True
        actual_profile = native_depth_profile(profile, rs)
        if actual_profile['native_depth_width'] != depth_width:
            raise RuntimeError('active native depth profile differs from the requested depth_width')
        align = rs.align(rs.stream.color)
        def capture():
            try:
                capture_frames(pipeline, align, profile, rs, np, slot, stop, deadline, args.source_session,
                               max_rgbd_skew_ms=getattr(args, 'max_rgbd_skew_ms', 50.))
            except Exception as exc:
                if not stop.is_set():
                    errors.append(str(exc)); stop.set()
        reader = threading.Thread(target=capture, name='camera-capture', daemon=True); reader.start()
        last_seq = 0; next_send = time.monotonic()
        while not stop.is_set() and time.monotonic() < deadline:
            if stop.wait(max(0., min(next_send - time.monotonic(), .2))):
                break
            if time.monotonic() < next_send:
                continue
            frame = slot.after(last_seq, min(.2, max(0., deadline - time.monotonic())))
            if frame is None:
                continue
            send_started = time.monotonic()
            last_seq = frame['metadata']['seq']
            color_ok, color_png = cv2.imencode('.png', frame['color_bgr'], [cv2.IMWRITE_PNG_COMPRESSION, 3])
            depth_ok, depth_png = cv2.imencode('.png', frame['depth_raw'], [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not color_ok or not depth_ok:
                raise RuntimeError('unable to encode lossless RGB-D PNG')
            encoded = time.monotonic()
            receipt = frame['metadata']['board_received_monotonic_s']
            metadata = {**frame['metadata'],
                'board_receive_to_encode_start_ms': (send_started-receipt)*1000.,
                'board_receive_to_encode_complete_ms': (encoded-receipt)*1000.}
            packet = pack_frame(metadata, color_png.tobytes(), depth_png.tobytes())
            if not write_packet(output_fd, packet, stop, deadline):
                break
            # Never catch up by replaying old frames after a slow pipe.
            next_send = max(time.monotonic(), send_started + 1. / args.send_fps)
        if errors:
            raise RuntimeError(errors[0])
    finally:
        stop.set()
        try:
            if started:
                pipeline.stop()
        finally:
            if reader is not None:
                reader.join(timeout=2)
            os.set_blocking(output_fd, original_blocking)
            for signum, previous in previous_handlers.items():
                signal.signal(signum, previous)
            if reader is None or not reader.is_alive():
                cleaned.set()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-session', required=True)
    parser.add_argument('--serial', default=CAMERA_SERIAL, choices=[CAMERA_SERIAL])
    parser.add_argument('--depth-width', type=int, choices=(640, 848), default=WIDTH)
    parser.add_argument('--send-fps', type=float, default=15.)
    parser.add_argument('--max-rgbd-skew-ms', type=float, default=50.)
    lifetime = parser.add_mutually_exclusive_group()
    lifetime.add_argument('--max-seconds', type=float, default=1800.,
                          help='bounded diagnostic lifetime, default 1800 seconds')
    lifetime.add_argument('--continuous', action='store_true',
                          help='stream until stdin EOF, a termination signal, or a camera error')
    parser.add_argument('--cleanup-root')
    args = parser.parse_args(argv)
    try:
        if str(UUID(args.source_session)) != args.source_session:
            raise ValueError('noncanonical UUID')
    except ValueError:
        parser.error('--source-session must be a canonical UUID')
    if not math.isfinite(args.max_rgbd_skew_ms) or not 0 < args.max_rgbd_skew_ms <= 100:
        parser.error('--max-rgbd-skew-ms must be within (0, 100] milliseconds')
    if not math.isfinite(args.send_fps) or not 0 < args.send_fps <= 30:
        parser.error('--send-fps must be within (0, 30]')
    if not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 1800:
        parser.error('--max-seconds must be within (0, 1800]')
    if args.cleanup_root is not None and (not REMOTE_ROOT_PATTERN.fullmatch(args.cleanup_root) or
            Path(args.cleanup_root) != Path(__file__).absolute().parent):
        parser.error('--cleanup-root must be this uploaded helper directory')
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        import cv2
        import numpy as np
        import pyrealsense2 as rs
        run_stream(args, rs, cv2, np, input_fd=sys.stdin.fileno(), output_fd=sys.stdout.fileno())
        return 0
    except Exception as exc:
        print('camera stream stopped: ' + str(exc), file=sys.stderr, flush=True)
        return 2
    finally:
        try:
            cleanup_owned_directory(args.cleanup_root)
        except (ValueError, OSError) as exc:
            print('camera temporary directory retained: ' + str(exc), file=sys.stderr, flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
