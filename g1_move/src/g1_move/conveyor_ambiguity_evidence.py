"""Bounded, diagnostic-only RGB-D evidence for ambiguous target observations.

The vision worker passes references to its exact, already processed frame.
Neither capture nor disk writes run in the robot controller. Successful frames
do not create directories, start threads, copy image arrays or write files.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
import json
from pathlib import Path
import queue
import threading

import numpy as np


MAX_AMBIGUITY_FRAMES = 11
RECENT_AMBIGUITY_FRAMES = 16
IDENTITY_FIELDS = ('host_clock_id', 'source_session', 'camera_serial', 'seq')


def frame_identity(metadata):
    identity = tuple(metadata.get(key) for key in IDENTITY_FIELDS)
    if (not all(isinstance(value, str) and value for value in identity[:3])
            or type(identity[3]) is not int or identity[3] < 0):
        raise ValueError('invalid_evidence_frame_identity')
    return identity


def evidence_path(directory, number, seq):
    return Path(directory) / f'frame_{number:02d}_seq_{seq}'


class AmbiguityFrameCache:
    """Hold exact recent arrays; only explicit controller requests reach disk."""

    def __init__(self, writer):
        self.writer = writer
        self._frames = OrderedDict()
        self._lock = threading.Lock()

    def remember(self, frame, packet):
        if packet.get('measurement', {}).get('reason_code') != 'multiple_supported_objects':
            return
        identity = frame_identity(frame['metadata'])
        if identity != frame_identity(packet.get('metadata', {})):
            raise ValueError('evidence_packet_frame_identity_mismatch')
        with self._lock:
            self._frames[identity] = (frame, packet)
            self._frames.move_to_end(identity)
            while len(self._frames) > RECENT_AMBIGUITY_FRAMES:
                self._frames.popitem(last=False)

    def request(self, request):
        if not isinstance(request, dict) or set(request) != {'identity', 'request_number'}:
            raise ValueError('invalid_ambiguity_evidence_request')
        metadata, number = request['identity'], request['request_number']
        if not isinstance(metadata, dict) or set(metadata) != set(IDENTITY_FIELDS):
            raise ValueError('invalid_ambiguity_evidence_identity')
        identity = frame_identity(metadata)
        if type(number) is not int or not 1 <= number <= MAX_AMBIGUITY_FRAMES:
            raise ValueError('invalid_ambiguity_evidence_request_number')
        with self._lock:
            item = self._frames.get(identity)
        if item is None:
            # Preserve a precise miss instead of silently saving the latest
            # frame under the requested frame's sequence number.
            packet = dict(metadata=metadata, measurement=dict(status='waiting',
                          reason_code='multiple_supported_objects'))
            return self.writer.submit(dict(metadata=metadata, color_bgr=None, depth_raw=None), packet,
                request_number=number, unavailable_reason='requested_frame_not_in_recent_cache')
        return self.writer.submit(*item, request_number=number)


class AmbiguityEvidenceWriter:
    """Save at most 11 distinct ambiguous frames; failures never affect vision."""

    def __init__(self, directory, *, max_frames=MAX_AMBIGUITY_FRAMES):
        if type(max_frames) is not int or not 1 <= max_frames <= MAX_AMBIGUITY_FRAMES:
            raise ValueError('invalid_ambiguity_evidence_limit')
        self.directory = Path(directory)
        self.max_frames = max_frames
        self._seen = {}
        self._queue = queue.Queue(maxsize=max_frames)
        self._thread = None
        self._closed = threading.Event()

    def submit(self, frame, packet, *, request_number=None, unavailable_reason=None):
        """Return a small reference; PNG/JSON completion is recorded on disk."""
        try:
            measurement = packet.get('measurement', {})
            if measurement.get('reason_code') != 'multiple_supported_objects':
                return None
            metadata = frame['metadata']
            identity = frame_identity(metadata)
            if any(packet.get('metadata', {}).get(key) != metadata.get(key) for key in
                   ('host_clock_id', 'source_session', 'camera_serial', 'seq')):
                raise ValueError('evidence_packet_frame_identity_mismatch')
            if identity in self._seen:
                return dict(self._seen[identity])
            if self._closed.is_set():
                return dict(status='unavailable', reason='evidence_writer_closed', diagnostic_only=True)
            if len(self._seen) >= self.max_frames:
                return dict(status='limit_reached', max_frames=self.max_frames, diagnostic_only=True)
            number = len(self._seen) + 1 if request_number is None else request_number
            if type(number) is not int or not 1 <= number <= self.max_frames:
                raise ValueError('invalid_ambiguity_evidence_request_number')
            path = evidence_path(self.directory, number, identity[3])
            reference = dict(status='queued', directory=str(path), frame_number=number,
                             source_session=identity[1], camera_serial=identity[2], seq=identity[3],
                             diagnostic_only=True, execution_allowed=False)
            # The decoded arrays are owned by this frame and are not mutated
            # by target detection. Only small metadata/measurement structures
            # are copied; queued arrays are bounded by max_frames.
            item = (path, frame['color_bgr'], frame['depth_raw'],
                    copy.deepcopy(metadata), copy.deepcopy(packet), unavailable_reason)
            self._queue.put_nowait(item)
            self._seen[identity] = reference
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name='ambiguity-evidence-writer', daemon=True)
                self._thread.start()
            return dict(reference)
        except Exception as exc:
            return dict(status='unavailable', reason=f'{type(exc).__name__}: {exc}', diagnostic_only=True)

    @staticmethod
    def _write(path, color, depth, metadata, packet, unavailable_reason=None):
        from PIL import Image
        path.mkdir(parents=True, exist_ok=False)
        report = dict(artifact_type='conveyor_ambiguous_target_frame', diagnostic_only=True,
                      execution_allowed=False, physical_grasp_verified=False,
                      exact_frame=unavailable_reason is None, observation=packet, metadata=metadata,
                      image_files=None if unavailable_reason else
                          dict(color_rgb='color.png', depth_raw='depth_raw.png'))
        try:
            if unavailable_reason is not None:
                raise ValueError(unavailable_reason)
            if (color.dtype != np.uint8 or depth.dtype != np.uint16 or depth.ndim != 2
                    or color.shape != (*depth.shape, 3)):
                raise ValueError('invalid_evidence_native_arrays')
            Image.fromarray(color[:, :, ::-1]).save(path/'color.png', compress_level=1)
            Image.fromarray(depth).save(path/'depth_raw.png', compress_level=1)
            (path/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False,
                                                        indent=2, allow_nan=False)+'\n')
            report['status'] = 'saved'
        except Exception as exc:
            report.update(status='error', reason=f'{type(exc).__name__}: {exc}')
        (path/'diagnostics.json').write_text(json.dumps(report, ensure_ascii=False,
                                                      indent=2, allow_nan=False)+'\n')

    def _run(self):
        while not self._closed.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=.05)
            except queue.Empty:
                continue
            try:
                self._write(*item)
            except Exception:
                # Disk full/permission problems must not terminate vision or
                # replace the original ambiguity classification.
                pass
            finally:
                self._queue.task_done()

    def close(self, timeout=.2):
        """Bound shutdown work; normal retry waits usually let writes finish."""
        self._closed.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0., float(timeout)))
