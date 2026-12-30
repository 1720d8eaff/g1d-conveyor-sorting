"""Shadow-only cube identity audit on an existing predictive confirmation.

Submit never waits for images, decisions or disk writes. The optional cache
reader may only reuse captures from the continuous stream. It must bind an
extra frame to the same object and recognition ROI before returning it.
"""
import importlib.util
import json
import logging
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

EXTRA_FRAME_WINDOW_S = 0.5
REPORT_NAME = 'cube_shape_audit.json'
_LOG = logging.getLogger(__name__)


def summarize_shape_frames(frames):
    measured = [frame['decision'] for frame in frames
                if frame.get('decision') in ('cube', 'non_cube', 'unknown')
                and frame.get('measurement_available') is not False]
    decisive = set(measured) - {'unknown'}
    if not measured:
        decision, reason = 'unavailable', 'no_shape_measurements'
    elif decisive == {'cube'}:
        decision, reason = 'would_pass', 'observed_square_evidence'
    elif decisive == {'non_cube'}:
        decision, reason = 'would_skip_non_cube', 'observed_non_cube_evidence'
    elif decisive:
        decision, reason = 'would_wait', 'conflicting_shape_evidence'
    else:
        decision, reason = 'would_wait', 'ambiguous_shape'
    return dict(shadow_decision=decision, reason=reason, measured_frame_count=len(measured),
                if_no_new_evidence=('would_skip_unresolved' if decision == 'would_wait' else None))


def _read_json(path):
    return json.loads(path.read_text())


def _confirmed_inputs(folder):
    track = _read_json(folder/'predictive_track.json')
    confirmation = track['confirmation']
    samples = track['samples']
    session, camera = track['source_session'], track['camera_serial']
    if (not isinstance(session, str) or not session or not isinstance(camera, str) or not camera
            or confirmation.get('ready') is not True or len(samples) < 3
            or (confirmation['source_session'], confirmation['camera_serial']) != (session, camera)
            or confirmation['latest_seq'] != samples[-1]['seq']):
        raise ValueError('unconfirmed_or_mismatched_track')

    inputs = []
    previous_seq, previous_time = -1, -math.inf
    for sample in samples:
        seq, stamp = sample['seq'], sample['board_received_monotonic_s']
        if (type(seq) is not int or seq <= previous_seq or type(stamp) not in (int, float)
                or not math.isfinite(stamp) or stamp <= previous_time):
            raise ValueError('track_samples_must_advance')
        path = Path(sample['request_path']).resolve()
        if not path.is_relative_to(folder) or path.name != 'request.json':
            raise ValueError('request_outside_confirmation')
        request = _read_json(path)
        snapshot = Path(request['snapshot_path']).resolve()
        if snapshot not in (path.parent, path.parent/'capture'):
            raise ValueError('snapshot_outside_request')
        meta = _read_json(snapshot/'metadata.json')
        if (any((record.get('source_session'), record.get('camera_serial'), record.get('seq'))
                != (session, camera, seq) for record in (sample, request, meta))
                or request['sample_id'] != f'{session}:{seq}'
                or meta['board_received_monotonic_s'] != stamp
                or request.get('object_color') not in ('green', 'yellow')):
            raise ValueError('frame_identity_mismatch')
        if inputs:
            first_request = inputs[0][0]
            if (request['object_color'] != first_request['object_color']
                    or request.get('recognition_roi') != first_request.get('recognition_roi')
                    or meta.get('host_clock_id') != inputs[0][2].get('host_clock_id')):
                raise ValueError('color_roi_or_clock_changed')
        inputs.append((request, snapshot, meta))
        previous_seq, previous_time = seq, stamp
    return inputs


def _shape_fields(shape):
    if not isinstance(shape, dict) or shape.get('decision') not in ('cube', 'non_cube', 'unknown'):
        return dict(decision='unavailable', measurement_available=False, reason='invalid_classifier_response')
    if shape.get('measurement_available') is False:
        return {**shape, 'decision': 'unavailable'}
    return shape


def _classify_batch(samples):
    from .conveyor_cube_shape import classify_cube_shape
    results = {}
    for request, snapshot in samples:
        try:
            results[str(request['seq'])] = _shape_fields(classify_cube_shape(request, Path(snapshot)))
        except Exception as exc:
            results[str(request['seq'])] = dict(decision='unavailable', measurement_available=False,
                                               reason='classification_failed', detail=str(exc))
    return results


def _retained_shapes(samples):
    if not samples:
        return {}
    if importlib.util.find_spec('cv2') is not None:
        return _classify_batch(samples)
    # The web interpreter has no OpenCV. Its existing perception runtime
    # processes the whole confirmation in one off-thread invocation.
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    src = str(Path(__file__).resolve().parents[1])
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (src, env.get('PYTHONPATH'))))
    result = subprocess.run(['/usr/bin/python3', '-m', 'g1_move.conveyor_shape_audit', '--retained'],
                            input=json.dumps(samples), text=True, capture_output=True, timeout=15,
                            env=env, check=True)
    return json.loads(result.stdout)


def _valid_extra(extra, request, meta, ready_at):
    if not isinstance(extra, dict):
        return False
    stamp = extra.get('host_received_monotonic_s')
    observed = extra.get('observed_local_monotonic_s', stamp)
    return (all(extra.get(k) == request[k] for k in ('source_session', 'camera_serial', 'object_color'))
            and isinstance(meta.get('host_clock_id'), str) and bool(meta['host_clock_id'])
            and extra.get('host_clock_id') == meta['host_clock_id']
            and type(extra.get('seq')) is int and extra['seq'] > request['seq']
            and type(stamp) in (float, int) and ready_at < stamp <= ready_at+EXTRA_FRAME_WINDOW_S
            and stamp > meta['host_received_monotonic_s']
            and type(observed) in (float, int) and stamp <= observed <= ready_at+EXTRA_FRAME_WINDOW_S)


def audit_observation_directory(observation_dir, *, read_live_shapes=None, ready_at=None):
    """Compute a report from retained files, and optionally target-bound cached frames."""
    folder = Path(observation_dir).resolve()
    started = time.monotonic()
    frames = []
    report = dict(schema_version=1, mode='log_only', execution_allowed=False,
                  actual_extra_wait_s=0.0, extra_frame_window_s=EXTRA_FRAME_WINDOW_S,
                  localization_ready_host_monotonic_s=ready_at, frames=frames,
                  hypothetical_extra_wait_s=None, extra_frame_status='not_requested')
    try:
        inputs = _confirmed_inputs(folder)
        request, _, meta = inputs[-1]
        report.update({k: request[k] for k in ('object_color', 'source_session', 'camera_serial')})
        report['confirmed_seq'] = request['seq']
        reference = {**request, 'host_clock_id': meta.get('host_clock_id'),
                     'host_received_monotonic_s': meta.get('host_received_monotonic_s')}
        retained = [(sample, str(snapshot)) for sample, snapshot, _ in inputs
                    if sample.get('source_mode') != 'continuous_target_confirmation_only']
        try:
            shapes = _retained_shapes(retained)
        except Exception as exc:
            shapes = {}
            report['retained_processing_error'] = str(exc)
        for sample, snapshot, _ in inputs:
            row = dict(seq=sample['seq'], source='retained_rgbd')
            if sample.get('source_mode') == 'continuous_target_confirmation_only':
                row.update(decision='unavailable', measurement_available=False, source='lightweight',
                           reason='lightweight_frame_has_no_retained_pixels')
            else:
                row.update(shapes.get(str(sample['seq'])) or dict(decision='unavailable',
                           measurement_available=False, reason='retained_batch_unavailable'))
            frames.append(row)
        missing = [frame['seq'] for frame in frames if frame['source'] == 'lightweight']
        live_available = read_live_shapes is not None and ready_at is not None
        if live_available and missing:
            try:
                reply = read_live_shapes(reference, missing, ready_at=ready_at, include_next=False)
                report['lightweight_cache_status'] = reply['status']
                for row in frames:
                    shape = reply.get('by_seq', {}).get(str(row['seq']))
                    if row['source'] == 'lightweight' and shape is not None:
                        bound = dict(_shape_fields(shape), seq=row['seq'], source='live_confirmation_cache')
                        row.update(bound)
            except Exception as exc:
                report['lightweight_cache_status'] = f'cache_unavailable: {exc}'

        summary = summarize_shape_frames(frames)
        report['at_localization_ready'] = dict(summary)
        report['confirmation_sample_count'] = len(frames)
        report['unmeasured_confirmation_count'] = len(frames) - summary['measured_frame_count']
        if summary['shadow_decision'] == 'would_wait' and live_available:
            try:
                reply = read_live_shapes(reference, [], ready_at=ready_at, include_next=True)
                extra = reply.get('extra')
                report['extra_frame_status'] = reply['status']
                if extra is not None:
                    if _valid_extra(extra, request, meta, ready_at):
                        shape = _shape_fields(extra.get('shape'))
                        frames.append(dict(shape, seq=extra['seq'], source='live_extra_frame'))
                        summary = summarize_shape_frames(frames)
                        report['extra_frame_received_after_s'] = extra['host_received_monotonic_s'] - ready_at
                        available_at = extra.get('observed_local_monotonic_s', extra['host_received_monotonic_s'])
                        report['hypothetical_extra_wait_s'] = available_at - ready_at
                        report['extra_frame_status'] = ('observed' if shape['decision'] != 'unavailable'
                                                        else 'extra_frame_unmeasured')
                    else:
                        report['extra_frame_status'] = 'extra_identity_or_time_mismatch'
                elif reply['status'] == 'window_elapsed':
                    report['hypothetical_extra_wait_s'] = EXTRA_FRAME_WINDOW_S
                if (summary['shadow_decision'] == 'would_wait' and not report['unmeasured_confirmation_count']
                        and report['extra_frame_status'] in ('observed', 'window_elapsed')):
                    summary.update(shadow_decision='would_skip_unresolved',
                                   reason='one_extra_frame_or_window_exhausted')
            except Exception as exc:
                report['extra_frame_status'] = f'cache_unavailable: {exc}'
        elif summary['shadow_decision'] == 'would_wait':
            report['extra_frame_status'] = 'no_followup_evidence'
        elif summary['shadow_decision'] != 'unavailable':
            report['hypothetical_extra_wait_s'] = 0.0
        report.update(summary)
    except Exception as exc:
        report.update(shadow_decision='unavailable', reason='confirmation_evidence_unavailable',
                      detail=str(exc))
    report['audit_duration_ms'] = (time.monotonic() - started)*1000
    return report


def _write_report(folder, report):
    dest = folder/REPORT_NAME
    tmp = dest.with_suffix(f'.{uuid4().hex}.tmp')
    try:
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


class _AuditQueue:
    def __init__(self, capacity=8):
        self.queue = queue.Queue(maxsize=capacity)
        self.lock = threading.Lock()
        self.thread = None
        self.latest = dict(status='no_reports')

    def submit(self, folder, reader):
        ready_at = time.monotonic()
        try:
            folder = Path(folder)
        except (TypeError, ValueError):
            return 'unavailable'
        info = dict(run_id=folder.parent.name, observation_dir=str(folder),
                    report_path=str(folder/REPORT_NAME), ready_at=ready_at, actual_extra_wait_s=0.0)
        if not self.lock.acquire(blocking=False):
            return 'queue_busy'
        try:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._work, name='cube-shape-audit', daemon=True)
                self.thread.start()
            self.queue.put_nowait((folder, reader, ready_at))
            self.latest = dict(info, status='queued')
        except queue.Full:
            self.latest = dict(info, status='queue_full')
            return 'queue_full'
        except Exception:
            self.latest = dict(info, status='unavailable')
            return 'unavailable'
        finally:
            self.lock.release()
        return 'queued'

    def _work(self):
        if sys.platform == 'linux':
            try:
                tid = threading.get_native_id()
                os.setpriority(os.PRIO_PROCESS, tid, max(10, os.getpriority(os.PRIO_PROCESS, tid)))
            except OSError:
                pass
        while True:
            folder, reader, ready_at = self.queue.get()
            try:
                delay = time.monotonic() - ready_at
                report = audit_observation_directory(folder, read_live_shapes=reader, ready_at=ready_at)
                report['background_queue_delay_ms'] = delay*1000
                _write_report(Path(folder), report)
                update = {k: report.get(k) for k in ('shadow_decision', 'reason', 'extra_frame_status',
                          'confirmed_seq', 'object_color', 'measured_frame_count', 'hypothetical_extra_wait_s',
                          'unmeasured_confirmation_count')}
                update.update(status='recorded', would_action=report.get('shadow_decision'))
            except Exception:
                update = dict(status='write_failed')
                _LOG.exception('Failed to save shadow-only cube shape audit in %s', folder)
            finally:
                with self.lock:
                    if self.latest.get('ready_at') == ready_at:
                        self.latest = dict(self.latest, **update)
                self.queue.task_done()


_AUDIT_QUEUE = _AuditQueue()


def submit_shape_audit(observation_dir, *, read_live_shapes=None):
    """Queue a disk-only or cache-assisted audit; no image reads or waits here."""
    return _AUDIT_QUEUE.submit(observation_dir, read_live_shapes)


def latest_shape_audit():
    """Read a compact UI snapshot without IO or a worker lock."""
    return dict(_AUDIT_QUEUE.latest)


if __name__ == '__main__' and sys.argv[1:] == ['--retained']:
    import cv2
    cv2.setNumThreads(1)
    print(json.dumps(_classify_batch(json.load(sys.stdin)), allow_nan=False, ensure_ascii=False))
