#!/usr/bin/env python3
"""Bounded DISARMED read-only gravity observation, run on the robot board.

Uses a previously verified isolated dynamics bundle; never imports a controller
or DDS publisher. Run with a new result filename; no automatic retry/resume.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import signal
import site
import sys
import time


class ObservationDeadline(TimeoutError):
    pass


@contextmanager
def time_budget(seconds):
    """POSIX absolute timer: socket trickles cannot extend the sampling run."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('positive finite deadline required')
    def expired(signum, frame):
        raise ObservationDeadline('absolute observation duration reached')
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def validate_model(model):
    if (not isinstance(model, dict) or model.get('model_verified') is not False
            or 'payload' not in model or model['payload'] is not None):
        raise ValueError('this empty-hand shadow requires explicit unverified, no-object model')


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    def quantile(p):
        index = (len(values)-1)*p
        lo = int(index)
        return values[lo]+(values[min(lo+1,len(values)-1)]-values[lo])*(index-lo)
    return dict(count=len(values), p50=quantile(.5), p95=quantile(.95),
                p99=quantile(.99), max=values[-1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--token-file', required=True, type=Path)
    parser.add_argument('--port', type=int, default=8877)
    parser.add_argument('--duration', type=float, default=20.)
    parser.add_argument('--rate', type=float, default=20.)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or not 0 < args.duration <= 60:
        parser.error('duration must be 0..60 seconds')
    if args.rate != 20:
        parser.error('this initial shadow profile requires 20 Hz')
    summary_path = args.output.with_suffix('.summary.json')
    if args.output.exists() or summary_path.exists():
        parser.error('output already exists; use a new run name')
    bundle = args.bundle.resolve()
    sys.dont_write_bytecode = True
    site.addsitedir(str(bundle/'site-packages'))
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    sys.path.insert(0,str(bundle/'package'))
    # The diagnostic modules may be installed beside this script. Production
    # service modules remain untouched; the bundle stays file-only by itself.
    import g1_move
    diagnostic_package = Path(__file__).resolve().parent/'package'/'g1_move'
    if diagnostic_package.is_dir():
        g1_move.__path__.append(str(diagnostic_package))
    from g1_move.dynamics import GravityCandidate
    from g1_move.shadow_gravity import ReadOnlyBoardClient, ShadowGravitySession
    from g1_move.motion_observer import MotionObserver, ObserverConfig
    model = json.loads((bundle/'model.json').read_text())
    model['_project_root'] = str(bundle)
    validate_model(model)
    candidate = GravityCandidate(model)
    session = ShadowGravitySession(ReadOnlyBoardClient(args.token_file, args.port), candidate,
        model_revision=model['model_id']+':'+model['geometry_revision'],
        payload_revision='candidate_RH56H1_no_object_unverified',
        observer=MotionObserver(ObserverConfig(max_gap_s=.075)))
    metadata = dict(kind='gravity_shadow_metadata', created_utc=datetime.now(timezone.utc).isoformat(),
        host=platform.node(), machine=platform.machine(), python=sys.version,
        pinocchio_version=candidate.pin.__version__,
        model_id=model['model_id'], geometry_revision=model['geometry_revision'],
        fixed_station_joints=model['fixed_joint_defaults'],
        fixed_station_measured=False, payload_calibrated=False, duration_limit_s=args.duration,
        requested_rate_hz=args.rate, required_control_state='DISARMED_released',
        observer_sampling_profile='20 Hz HTTP, max_gap_s=0.075; high-frequency events may be missed',
        scope='same-board read-only HTTP shadow, no actuator loop or admission authority',
        execution_allowed=False, torque_compensation_enabled=False, robot_control_requests_sent=0)
    # Files contain measurement data only, never credentials or raw /state.
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fd = os.open(str(args.output),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    timing = {k:[] for k in ('http_bracket','gravity','age_at_compute','age_at_result','observation')}
    samples, missed = 0, 0
    reason, failure = 'duration_complete', None
    started = time.monotonic()
    next_due = started
    last = None
    with os.fdopen(fd,'w',buffering=1) as stream:
        stream.write(json.dumps(metadata,allow_nan=False)+'\n')
        try:
            with time_budget(args.duration):
                while time.monotonic()-started < args.duration:
                    sample = session.observe()
                    stream.write(json.dumps(sample,allow_nan=False)+'\n')
                    samples += 1
                    last = sample
                    for key in timing: timing[key].append(sample['timing_ms'][key])
                    next_due += 1/args.rate
                    now = time.monotonic()
                    if now > next_due:
                        missed += 1
                        next_due = now+1/args.rate  # Never burst to catch up.
                    time.sleep(max(0.,min(next_due,started+args.duration)-now))
        except ObservationDeadline:
            reason = 'duration_deadline'
        except KeyboardInterrupt:
            reason = 'interrupted'
        except Exception as exc:
            reason, failure = 'diagnostic_ended_on_fault', type(exc).__name__
        summary = dict(kind='gravity_shadow_summary', exit_reason=reason, failure_type=failure,
            failure_reason=session.failure_reason,
            samples=samples, elapsed_s=time.monotonic()-started, requested_rate_hz=args.rate,
            scheduling_overruns=missed, timing_ms={k:distribution(v) for k,v in timing.items()},
            last_context=None if last is None else last['context'],
            last_observation=None if last is None else last['observation'],
            last_prediction_is_current=False, no_automatic_retry=True,
            robot_control_requests_sent=0, execution_allowed=False, entry_history_verified=False,
            physical_stop_verified=False, torque_compensation_enabled=False,
            hard_realtime_verified=False, physical_precision_verified=False,
            notice='End of diagnostic does not stop or release any controller.')
        stream.write(json.dumps(summary,allow_nan=False)+'\n')
    fd = os.open(str(summary_path),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as output:
        json.dump(summary,output,indent=2,allow_nan=False)
        output.write('\n')
    print(json.dumps({k:summary[k] for k in ('exit_reason','failure_type','samples','elapsed_s','timing_ms')},allow_nan=False))
    return 0 if reason in ('duration_complete','duration_deadline') and samples else 2


if __name__ == '__main__':
    raise SystemExit(main())
