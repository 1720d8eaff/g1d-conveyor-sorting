"""Latest-only target observations from the existing localhost RGB-D service.

The system-Python worker owns OpenCV imports. The controller client only reads
small JSONL records; neither entry point opens a camera or controls hardware.
"""
from __future__ import annotations

import argparse
import copy
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

import numpy as np

DEFAULT_URL = "http://127.0.0.1:8773/api/live/rgbd.npz"
MAX_AGE_S = .7
OBJECT_COLORS = ("auto", "yellow", "green")
METADATA_FIELDS = ("host_clock_id", "host_received_monotonic_s", "board_received_monotonic_s",
                   "camera_serial", "source_session", "seq", "depth_timestamp_ms", "depth_timestamp_domain")
MEASUREMENT_FIELDS = ("status", "reason", "target_camera_m", "source_session", "seq", "sample_id",
                      "object_color",
                      "camera_serial", "target_definition", "width_m", "width_source", "pixel_bounds",
                      "belt_normal_camera", "support_plane_offset_m", "observed_top_center_camera_m",
                      "region_observation", "reason_code", "failure_stage", "color_component_count",
                      "supported_color_fragment_count", "supported_object_count",
                      "association_diagnostics", "fragment_grouping", "recognition_roi",
                      "supported_candidates", "color_selection")


def boot_clock_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def validate_url(url):
    parts = urlsplit(url)
    if (parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost")
            or parts.port != 8773 or parts.path != "/api/live/rgbd.npz"
            or parts.query or parts.fragment or parts.username or parts.password):
        raise ValueError("Only the existing localhost:8773 RGB-D endpoint is accepted")
    return url


def validate_object_color(object_color):
    if type(object_color) is not str or object_color not in OBJECT_COLORS:
        raise ValueError("Vision object color must be auto, yellow or green")
    return object_color


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        raise ValueError("rgbd_endpoint_redirect_rejected")


def _source_identity(metadata, clock_id):
    """Validate identity/receipt types before considering same-source dedup."""
    if not isinstance(metadata, dict) or metadata.get("host_clock_id") != clock_id:
        raise ValueError("source_host_clock_mismatch")
    stamp = metadata.get("host_received_monotonic_s")
    board_stamp = metadata.get("board_received_monotonic_s")
    if (type(stamp) not in (int, float) or not math.isfinite(stamp)
            or type(board_stamp) not in (int, float) or not math.isfinite(board_stamp)):
        raise ValueError("missing_source_receipt_time")
    if (type(metadata.get("seq")) is not int or metadata["seq"] < 0
            or not isinstance(metadata.get("source_session"), str) or not metadata["source_session"]
            or not isinstance(metadata.get("camera_serial"), str) or not metadata["camera_serial"]):
        raise ValueError("invalid_source_frame_identity")
    return metadata['source_session'], metadata['camera_serial']


def source_age(metadata, now, clock_id):
    _source_identity(metadata, clock_id)
    age = now - metadata['host_received_monotonic_s']
    if age < -.01:
        raise ValueError("source_receipt_time_in_future")
    if age > MAX_AGE_S:
        raise ValueError("source_frame_stale")
    return max(0., age)


class FrameInputError(ValueError):
    """Keep a rejected frame's identity visible to the controller."""
    def __init__(self, reason, metadata):
        super().__init__(str(reason))
        self.metadata = _error_metadata(metadata)


def decode_frame(payload, *, now, clock_id, previous_identity=None, previous_seq=-1):
    """Decode a new frame; an already seen same-source frame returns None.

    The optional previous identity is (source_session, camera_serial). Host
    clock and metadata validity are always checked before duplicate detection.
    Unseen frames retain the original age/array checks.
    """
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        try:
            identity = _source_identity(metadata, clock_id)
            if previous_identity == identity and metadata['seq'] <= previous_seq:
                return None
            source_age(metadata, now, clock_id)
            color, depth = archive["color_bgr"], archive["depth_raw"]
            if (color.dtype != np.uint8 or depth.dtype != np.uint16 or depth.ndim != 2
                    or color.shape != (*depth.shape, 3) or depth.size > 4_000_000):
                raise ValueError("invalid_rgbd_native_arrays")
            return dict(color_bgr=color.copy(), depth_raw=depth.copy(), metadata=metadata)
        except (ValueError, TypeError, KeyError) as exc:
            raise FrameInputError(exc, metadata) from exc


def compact_measurement(measurement):
    def plain(value):
        if isinstance(value, np.ndarray):
            if value.size > 32:
                raise ValueError("large_array_in_lightweight_measurement")
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items() if not key.startswith("_")}
        if isinstance(value, (tuple, list)):
            return [plain(item) for item in value]
        return value
    return {key: plain(measurement[key]) for key in MEASUREMENT_FIELDS if key in measurement}


def _error_metadata(metadata):
    # Keep usable identity on rejected frames without exporting nonfinite or
    # malformed receipt fields that could break the worker's strict JSON.
    if not isinstance(metadata, dict):
        return {}
    return {key: value for key in METADATA_FIELDS if key in metadata
            for value in [metadata[key]]
            if value is None or type(value) in (str, int, bool)
            or type(value) is float and math.isfinite(value)}


def error_packet(reason, *, now, metadata=None):
    return dict(metadata=_error_metadata(metadata),
                measurement=dict(status="error", reason=str(reason)), observed_local_monotonic_s=now,
                ready=False, error=str(reason), physical_grasp_verified=False)


class FrameObserver:
    """Check timestamps twice and never turn a duplicate into a new sample."""
    def __init__(self, observe, *, clock=time.monotonic, clock_id=None, include_display=False):
        self.observe, self.clock = observe, clock
        self.include_display = include_display
        self.clock_id = clock_id or boot_clock_id()
        self.last_identity, self.last_seq = None, -1

    def process(self, frame, *, lifting=False):
        metadata = frame["metadata"]
        identity = _source_identity(metadata, self.clock_id)
        seq = metadata['seq']
        if identity == self.last_identity and seq <= self.last_seq:
            return None
        source_age(metadata, self.clock(), self.clock_id)
        self.last_identity, self.last_seq = identity, seq
        started = self.clock()
        measurement = self.observe(frame, lift_extra_m=.05 if lifting else 0.)
        display = None
        if self.include_display:
            from .conveyor_target_display import display_payload
            display = display_payload(frame)
        now = self.clock()
        age = source_age(metadata, now, self.clock_id)
        result = dict(metadata={key: metadata[key] for key in METADATA_FIELDS if key in metadata},
                      measurement=compact_measurement(measurement), observed_local_monotonic_s=now,
                      source_age_s=age, lifting_observation=bool(lifting), error=None,
                      physical_grasp_verified=False)
        result["ready"] = result["measurement"].get("status") == "ready"
        if display is not None:
            result.update(display=display, processing_ms=1000*(now-started))
        return result


def run_worker(url=DEFAULT_URL, *, object_color="auto", include_display=False,
               ambiguity_evidence_dir=None):
    import sys
    object_color = validate_object_color(object_color)
    from .conveyor_real_anygrasp import observe_target_frame
    validate_url(url)
    clock_id = boot_clock_id()
    observer = FrameObserver(lambda frame, **kwargs:
        observe_target_frame(frame, color=object_color, live_fast=True, **kwargs), clock_id=clock_id,
        include_display=include_display)
    evidence, evidence_cache = None, None
    shapes = None
    if include_display:
        from .conveyor_shape_frames import ShapeFrameHistory
        shapes = ShapeFrameHistory()
    shape_reader = threading.BoundedSemaphore(1)
    if ambiguity_evidence_dir is not None:
        from .conveyor_ambiguity_evidence import AmbiguityEvidenceWriter, AmbiguityFrameCache
        evidence = AmbiguityEvidenceWriter(ambiguity_evidence_dir)
        evidence_cache = AmbiguityFrameCache(evidence)
    ended, changed = threading.Event(), threading.Event()
    lock, output_lock = threading.Lock(), threading.Lock()
    slot = dict(generation=0, frame=None, error=None, error_metadata=None,
                error_generation=-1, lifting=False)
    opener = build_opener(ProxyHandler({}), _NoRedirect())

    def emit(packet):
        with output_lock:
            print(json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)

    def read_shapes(query):
        try:
            report = shapes.read(query)
        except Exception:
            report = dict(status='shape_history_unavailable')
        finally:
            shape_reader.release()
        emit(dict(shape_audit_reply=query['id'], result=report))

    def fetch():
        previous_identity, previous_seq = None, -1
        while not ended.is_set():
            try:
                with opener.open(url, timeout=.5) as response:
                    validate_url(response.geturl())
                    payload = response.read(16_777_217)
                if len(payload) > 16_777_216:
                    raise ValueError("oversized_rgbd_response")
                frame = decode_frame(payload, now=time.monotonic(), clock_id=clock_id,
                                     previous_identity=previous_identity, previous_seq=previous_seq)
                if frame is not None:
                    metadata = frame['metadata']
                    previous_identity = (metadata['source_session'], metadata['camera_serial'])
                    previous_seq = metadata['seq']
                    with lock:
                        slot.update(generation=slot["generation"] + 1, frame=frame,
                                    error=None, error_metadata=None)
            except Exception as exc:
                with lock:
                    generation = slot["generation"] + 1
                    slot.update(generation=generation, frame=None, error=str(exc),
                                error_metadata=getattr(exc, 'metadata', None), error_generation=generation)
            changed.set()
            ended.wait(.05)

    def inputs():
        try:
            for line in sys.stdin:
                try:
                    packet = json.loads(line)
                    if isinstance(packet, dict) and set(packet) == {'shape_audit'}:
                        query = packet['shape_audit']
                        if isinstance(query, dict) and type(query.get('id')) is int:
                            if shapes is not None and shape_reader.acquire(blocking=False):
                                try:
                                    threading.Thread(target=read_shapes, args=(query,),
                                        name='vision-shape-audit', daemon=True).start()
                                except RuntimeError:
                                    shape_reader.release()
                                    emit(dict(shape_audit_reply=query['id'], result=dict(status='unavailable')))
                            else:
                                emit(dict(shape_audit_reply=query['id'], result=dict(status='unavailable')))
                        continue
                    if isinstance(packet, dict) and set(packet) == {'ambiguity_evidence'}:
                        if evidence_cache is not None:
                            try:
                                evidence_cache.request(packet['ambiguity_evidence'])
                            except Exception:
                                # A diagnostic request is never a new visual
                                # observation and cannot clear/replace errors.
                                pass
                        continue
                    if set(packet) != {"lifting"} or type(packet["lifting"]) is not bool:
                        raise ValueError("invalid_lifting_configuration")
                    with lock:
                        slot["lifting"] = packet["lifting"]
                except (ValueError, TypeError):
                    emit(error_packet("invalid_lifting_configuration", now=time.monotonic()))
        finally:
            ended.set()
            changed.set()

    threading.Thread(target=fetch, name="latest-rgbd-fetch", daemon=True).start()
    threading.Thread(target=inputs, name="vision-worker-input", daemon=True).start()
    last_generation = -1
    try:
        while not ended.is_set():
            changed.wait(.1)
            with lock:
                changed.clear()
                generation, frame, error, lifting, error_metadata = (
                    slot[key] for key in ("generation", "frame", "error", "lifting", "error_metadata"))
            if generation == last_generation:
                continue
            last_generation = generation
            if error:
                if shapes is not None:
                    shapes.clear()
                emit(error_packet(error, now=time.monotonic(), metadata=error_metadata))
                continue
            if frame is None:
                continue
            try:
                result = observer.process(frame, lifting=lifting)
                if result is None:
                    continue
                with lock:
                    # A newer frame may replace this one while processing;
                    # that is expected. A newer transport error must win.
                    superseded_error = slot["error_generation"] > generation
                if not superseded_error:
                    if evidence_cache is not None:
                        try:
                            evidence_cache.remember(frame, result)
                        except Exception:
                            pass
                    emit(result)
                    if shapes is not None:
                        try:
                            shapes.remember(frame, result)
                        except Exception:
                            shapes.clear()
            except Exception as exc:
                if shapes is not None:
                    shapes.clear()
                emit(error_packet(exc, now=time.monotonic(), metadata=frame["metadata"]))
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        ended.set()
        if evidence is not None:
            evidence.close()
    return 0


class LatestVision:
    def __init__(self, url=DEFAULT_URL, *, clock=time.monotonic, clock_id=None, popen=subprocess.Popen,
                 include_display=False, ambiguity_evidence_dir=None, object_color="auto"):
        self.url, self.clock = validate_url(url), clock
        self._object_color = validate_object_color(object_color)
        self.include_display = include_display
        self.ambiguity_evidence_dir = ambiguity_evidence_dir
        self._packet_limit = 1_000_000 if include_display else 65536
        self.clock_id, self._popen = clock_id or boot_clock_id(), popen
        self._lock, self._ended, self._configuration_changed = threading.Lock(), threading.Event(), threading.Event()
        self._process, self._latest = None, None
        self._lifting = False
        self._last_identity, self._last_seq = None, -1
        self._evidence_requested, self._evidence_requests = {}, []
        self._shape_query = self._shape_waiter = None
        self._shape_query_id = 0

    @property
    def object_color(self):
        return self._object_color

    def start(self):
        if self._process is not None or self._ended.is_set():
            raise RuntimeError("vision_worker_cannot_restart")
        env = dict(os.environ)
        source_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = source_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._process = self._popen(["/usr/bin/python3", "-u", "-m", "g1_move.conveyor_dynamic_vision",
                                     "--worker", "--url", self.url, "--object-color", self.object_color]
                                    + (["--display"] if self.include_display else [])
                                    + (["--ambiguity-evidence-dir", str(self.ambiguity_evidence_dir)]
                                       if self.ambiguity_evidence_dir is not None else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, env=env, bufsize=0, start_new_session=True)
        threading.Thread(target=self._read, name="vision-latest-reader", daemon=True).start()
        threading.Thread(target=self._write, name="vision-mode-writer", daemon=True).start()
        return self

    def _consume(self, packet):
        if not isinstance(packet, dict) or not isinstance(packet.get("measurement"), dict):
            raise ValueError("invalid_vision_worker_packet")
        # The worker only sends JSON, but validate freshness here too so a
        # stalled stdout pipe cannot make queued results look current.
        now = self.clock()
        is_error = packet['measurement'].get('status') == 'error'
        identity = None
        # An old stale-frame error can also have been queued by the worker.
        # Ignore only this identity-bound duplicate; real transport failures
        # still replace the slot, and an old target cannot clear that error.
        if not is_error or (packet.get('error') == 'source_frame_stale' and packet.get('metadata')):
            current = packet.get('metadata')
            identity = _source_identity(current, self.clock_id)
            with self._lock:
                if self._last_identity == identity and self._last_seq >= current['seq']:
                    return
            if not is_error:
                source_age(current, now, self.clock_id)
        result = copy.deepcopy(packet)
        result["received_local_monotonic_s"] = now
        result["ready"] = result["measurement"].get("status") == "ready"
        result["physical_grasp_verified"] = False
        with self._lock:
            if not is_error:
                current = result["metadata"]
                if self._last_identity == identity and self._last_seq >= current["seq"]:
                    return
                self._last_identity, self._last_seq = identity, current["seq"]
            self._latest = result

    def _cache_error(self, reason, metadata=None):
        with self._lock:
            self._latest = error_packet(reason, now=self.clock(), metadata=metadata)

    def _read(self):
        try:
            while not self._ended.is_set():
                line = self._process.stdout.readline(self._packet_limit+1)
                if not line:
                    raise OSError("vision_worker_eof")
                if len(line) > self._packet_limit:
                    raise ValueError("oversized_vision_worker_packet")
                if not line.lstrip().startswith(b"{"):
                    continue
                packet = None
                try:
                    packet = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                    if isinstance(packet, dict) and 'shape_audit_reply' in packet:
                        with self._lock:
                            waiter = self._shape_waiter
                            if waiter and packet['shape_audit_reply'] == waiter[0]:
                                report = packet.get('result')
                                if isinstance(report, dict):
                                    waiter[2].update(report)
                                waiter[1].set()
                        continue
                    self._consume(packet)
                except (ValueError, TypeError) as exc:
                    self._cache_error(exc, metadata=packet.get('metadata') if isinstance(packet, dict) else None)
        except (OSError, ValueError) as exc:
            if not self._ended.is_set():
                self._cache_error(exc)

    def _write(self):
        while not self._ended.is_set():
            self._configuration_changed.wait(.1)
            with self._lock:
                if not self._configuration_changed.is_set():
                    continue
                lifting = self._lifting
                requests, self._evidence_requests = self._evidence_requests, []
                shape, self._shape_query = self._shape_query, None
                self._configuration_changed.clear()
            try:
                self._process.stdin.write((json.dumps(dict(lifting=lifting)) + "\n").encode())
                for request in requests:
                    self._process.stdin.write((json.dumps(dict(ambiguity_evidence=request)) + "\n").encode())
                if shape is not None:
                    self._process.stdin.write(shape[1])
                self._process.stdin.flush()
            except (OSError, ValueError) as exc:
                if not self._ended.is_set():
                    self._cache_error(exc)
                return

    def read_shape_history(self, reference, missing_seqs, *, ready_at, include_next):
        """Audit thread only. Request already observed frames from the display worker."""
        if not self.include_display or self._ended.is_set() or self._process is None:
            return dict(status='vision_unavailable')
        event, result = threading.Event(), {}
        with self._lock:
            if self._shape_waiter is not None:
                return dict(status='audit_busy')
            self._shape_query_id += 1
            number = self._shape_query_id
            query = dict(id=number, ready_at=ready_at, include_next=include_next,
                missing_seqs=list(missing_seqs), seq=reference['seq'],
                source_session=reference['source_session'], camera_serial=reference['camera_serial'],
                host_clock_id=reference.get('host_clock_id'),
                reference_stamp=reference.get('host_received_monotonic_s'),
                object_color=reference['object_color'], recognition_roi=reference.get('recognition_roi'),
                center=reference.get('observed_object_center_camera_m'), width_m=reference.get('object_width_m'))
            try:
                payload = (json.dumps(dict(shape_audit=query), allow_nan=False) + "\n").encode()
            except (ValueError, TypeError):
                return dict(status='invalid_audit_metadata')
            self._shape_query = (number, payload)
            self._shape_waiter = (number, event, result)
            self._configuration_changed.set()
        try:
            event.wait(1.2)  # IPC allowance for replaying history. The evidence cutoff is ready_at + 0.5.
            return result or dict(status='vision_reply_unavailable')
        finally:
            with self._lock:
                self._shape_waiter = None
                if self._shape_query is not None and self._shape_query[0] == number:
                    self._shape_query = None

    def request_ambiguity_evidence(self, packet):
        """Queue only identity JSON; no frame acquisition, disk IO or waiting."""
        from .conveyor_ambiguity_evidence import (MAX_AMBIGUITY_FRAMES, IDENTITY_FIELDS,
                                                 frame_identity, evidence_path)
        try:
            if packet.get('measurement', {}).get('reason_code') != 'multiple_supported_objects':
                return None
            if self.ambiguity_evidence_dir is None:
                return dict(status='disabled', diagnostic_only=True)
            metadata = packet.get('metadata', {})
            identity = frame_identity(metadata)
            _source_identity(metadata, self.clock_id)
            with self._lock:
                if identity in self._evidence_requested:
                    return dict(self._evidence_requested[identity])
                if self._ended.is_set():
                    return dict(status='unavailable', reason='vision_worker_closed', diagnostic_only=True)
                if len(self._evidence_requested) >= MAX_AMBIGUITY_FRAMES:
                    return dict(status='limit_reached', max_frames=MAX_AMBIGUITY_FRAMES,
                                diagnostic_only=True)
                number = len(self._evidence_requested) + 1
                reference = dict(status='requested', directory=str(evidence_path(
                    self.ambiguity_evidence_dir, number, identity[3])), frame_number=number,
                    source_session=identity[1], camera_serial=identity[2], seq=identity[3],
                    diagnostic_only=True, execution_allowed=False)
                self._evidence_requests.append(dict(request_number=number,
                    identity={key: metadata[key] for key in IDENTITY_FIELDS}))
                self._evidence_requested[identity] = reference
                self._configuration_changed.set()
                return dict(reference)
        except Exception as exc:
            return dict(status='unavailable', reason=f'{type(exc).__name__}: {exc}', diagnostic_only=True)

    def set_lifting(self, lifting):
        if type(lifting) is not bool:
            raise ValueError("lifting must be a boolean")
        if self._ended.is_set():
            raise RuntimeError("vision_worker_closed")
        with self._lock:
            if lifting != self._lifting:
                self._lifting = lifting
                self._configuration_changed.set()

    def read_latest(self):
        with self._lock:
            result = copy.deepcopy(self._latest)
        if self._ended.is_set():
            return error_packet("vision_worker_closed", now=self.clock())
        if result is None:
            return error_packet("waiting_for_vision_worker", now=self.clock())
        if result["measurement"].get("status") != "error":
            try:
                result["source_age_s"] = source_age(result.get("metadata"), self.clock(), self.clock_id)
            except ValueError as exc:
                return error_packet(exc, now=self.clock(), metadata=result.get("metadata"))
        return result

    def close(self):
        self._ended.set()
        self._configuration_changed.set()
        process = self._process
        if process is None:
            return

        def reap():
            try:
                process.stdin.close()
                if self.ambiguity_evidence_dir is not None:
                    # Closing stdin lets the worker finish its bounded
                    # diagnostic queue. This grace period is confined to the
                    # reaper thread; the controller's close() never waits.
                    try:
                        process.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        pass
                    else:
                        return
                process.terminate()
                process.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            except (OSError, ValueError):
                pass
            finally:
                process.stdout.close()
        threading.Thread(target=reap, name="vision-worker-reaper", daemon=True).start()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--display", action="store_true", help="Include same-frame RGB and sampled cloud for read-only UI")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--object-color", choices=OBJECT_COLORS, default="auto",
                        help="Fixed target color for this worker; auto discovers a new object")
    parser.add_argument("--ambiguity-evidence-dir", type=Path,
                        help="Save at most 11 exact ambiguous RGB-D frames for this attempt")
    args = parser.parse_args(argv)
    return run_worker(args.url, object_color=args.object_color,
                      include_display=args.display, ambiguity_evidence_dir=args.ambiguity_evidence_dir)


if __name__ == "__main__":
    raise SystemExit(main())
