"""Observe one legacy backend; HTTP defaults to stop/release only.

The original Unix frontend owns ARM and trajectory submission. This adapter
creates no writer, interpolation loop, SDK connection or teleop controller.
Explicit --enable-conveyor-stream permits authenticated latest-setpoint
sessions through that same already-armed backend and its existing writer.
Hardware imports occur only in the explicit CLI entry point.
"""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

from .joints import MOTOR_INDICES, UPPER_JOINTS


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class LegacyBackendObserver:
    def __init__(self, backend, *, endpoint_feedback_enabled, clock=time.monotonic,
                 allow_streaming=False):
        if endpoint_feedback_enabled is not True:
            raise ValueError('the legacy bounded endpoint feedback must remain enabled')
        self.backend, self.clock = backend, clock
        self.instance = str(uuid4())
        self._stop_lock = threading.RLock()
        self._stop_thread = None
        self._stop_record = None
        self._stop_writer = None
        self._shutting_down = False
        self.allow_streaming = allow_streaming is True
        self.clock_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()

    def _feedback(self):
        cache = self.backend._cache
        # Keep values, mode and receipt identity from the same DDS callback.
        with cache._lock:
            q, dq = list(cache._q), list(cache._dq)
            machine, mode, stamp = cache._mode_machine, cache._mode_pr, cache._receive_time
        now = self.clock()
        age = now - stamp if _finite(now) and _finite(stamp) else None
        valid = (len(q) == len(dq) == 35 and machine == 5 and mode == 0
                 and _finite(stamp) and stamp > 0 and _finite(age) and age >= 0
                 and all(_finite(value) for value in q + dq))
        return q, dq, machine, mode, stamp, age, valid

    def execution_state(self):
        q, dq, machine, mode, stamp, age, valid = self._feedback()
        if not valid:
            raise ValueError('complete finite LowState with expected modes and receipt time is required')
        # Matches BoardTrajectoryController's public state contract without
        # constructing that controller or changing its bounded execution path.
        return dict(schema_version=1, provenance='live', source='board raw LowState',
                    source_verified=True, age_sec=age, age_source='local_receive',
                    sample_id=self.instance + ':' + repr(stamp),
                    joint_positions={name: q[index] for name, index in MOTOR_INDICES.items()},
                    joint_velocities={name: dq[index] for name, index in MOTOR_INDICES.items()},
                    measured_joints=list(UPPER_JOINTS), measured_velocity_joints=list(UPPER_JOINTS),
                    mode_machine=machine, mode_pr=mode)

    def execution_control(self):
        backend = self.backend
        with backend._state_lock:
            state, writer = backend._state, backend._writer
            publisher = backend._lowcmd_publisher
            released_high_level = backend._high_level_released
        with backend._execution_lock:
            goal_id, worker = backend._active_goal_id, backend._execution_thread
        healthy, error = False, None
        if writer is not None:
            try:
                writer.raise_if_failed()
                healthy = writer.is_running() is True
            except Exception as exc:
                error = str(exc)
        _, _, machine, mode, _, age, _ = self._feedback()
        released = (state == 'DISARMED' and writer is None and publisher is None
                    and released_high_level is False and not backend._mode_operation_lock.locked())
        return dict(state=state, backend_state=state, active_goal_id=goal_id,
                    backend_instance=self.instance, lowcmd_active=healthy,
                    high_level_released=released_high_level,
                    holding=healthy, command_writer_error=error, control_released=released,
                    trajectory_updates_stopped=worker is None or not worker.is_alive(),
                    physical_stop_verified=False, measured_stopped=None,
                    mode_machine=machine, mode_pr=mode, lowstate_age=age,
                    age_sec=0., age_source='local_receive')

    def _stop_status(self):
        with self._stop_lock:
            if self._stop_record is None:
                return None
            record = dict(self._stop_record)
        control = self.execution_control()
        return dict(record, release_pending=not record['completed'],
                    backend_state=control['state'], control_released=control['control_released'],
                    trajectory_updates_stopped=control['trajectory_updates_stopped'],
                    physical_stop_verified=False, measured_stopped=None)

    def _waist_feedback_history(self):
        cache = self.backend._cache
        with cache._lock:
            available = hasattr(cache, '_waist_feedback_history')
            rows = list(getattr(cache, '_waist_feedback_history', ()))
        # Formatting happens outside the DDS cache lock. Polling never inserts
        # samples or gives old feedback a new receipt timestamp.
        now = self.clock()
        history = [dict(received_monotonic_s=stamp,
                        positions={'torso_Joint': yaw, 'Yaw_Joint': pitch})
                   for stamp, yaw, pitch in rows if 0. <= now-stamp <= 3.]
        return available, history

    def snapshot(self):
        q, dq, machine, mode, receipt, age, valid = self._feedback()
        control = self.execution_control()
        stop_status = self._stop_status()
        history_available, history = self._waist_feedback_history()
        fresh = valid and age <= .10
        backend_payload = self.backend._state_payload()
        return dict(mode='hardware', hardware_enabled=True, backend_state=control['state'],
                    backend_instance=self.instance, sample_monotonic=self.clock(),
                    feedback_fresh=fresh, lowstate_age=age if _finite(age) and age >= 0 else None,
                    positions={name: q[index] if valid else None for name, index in MOTOR_INDICES.items()},
                    velocities={name: dq[index] if valid else None for name, index in MOTOR_INDICES.items()},
                    mode_machine=machine, mode_pr=mode, control_released=control['control_released'],
                    holding=control['holding'], command_writer_error=control['command_writer_error'],
                    trajectory_updates_stopped=control['trajectory_updates_stopped'],
                    active_goal_id=control['active_goal_id'], measured_stopped=None,
                    physical_stop_verified=False, lift_measured=False,
                    scope='legacy_trajectory_observation', http_motion_allowed=self.allow_streaming,
                    http_arm_allowed=False,
                    feedback_received_monotonic_s=receipt if _finite(receipt) and receipt > 0 else None,
                    waist_feedback_history_available=history_available,
                    waist_feedback_history=history,
                    waist_feedback_history_time_semantics='board_lowstate_receipt_monotonic',
                    board_clock_id=self.clock_id,
                    continuous_control_available=self.allow_streaming,
                    stream=(backend_payload.get('stream') if self.allow_streaming else None),
                    preparation_trajectory_limits=backend_payload.get('preparation_trajectory_limits'),
                    conveyor_stop_available=True, stop_status=stop_status, stop_request=stop_status)

    def stream_request(self, action, payload):
        """Authenticated conveyor owner, same backend/writer; never ARM here."""
        if not self.allow_streaming:
            raise ValueError('当前原控制器尚未启用连续目标接口')
        operations = {'start': 'start_stream', 'update': 'update_stream',
                      'finish': 'finish_stream', 'stop': 'stop_stream'}
        if action not in operations or not isinstance(payload, dict):
            raise ValueError('无效的连续控制请求')
        if action in ('start', 'update'):
            with self._stop_lock:
                if self._shutting_down or (self._stop_record and not self._stop_record['completed']):
                    raise ValueError('停止交接期间不接收连续运动')
                success, message, result = self.backend._handle_request(operations[action], payload)
        else:
            success, message, result = self.backend._handle_request(operations[action], payload)
        return dict(result, success=success, accepted=success, message=message)

    def read(self, path):
        routes = {
            '/state/live': self.snapshot,
            '/execution/state': self.execution_state,
            '/execution/control': self.execution_control,
            '/execution/policy': lambda: dict(
                verified=True, endpoint_setpoint_compensation_enabled=True,
                backend_instance=self.instance, source='same-process legacy backend with enabled V2',
                age_sec=0., age_source='local_receive', http_motion_allowed=self.allow_streaming,
                http_arm_allowed=False, continuous_control_available=self.allow_streaming),
        }
        if path not in routes:
            raise KeyError(path)
        return routes[path]()

    def stop(self):
        """Cancel promptly; one worker owns the existing serialized DISARM path."""
        backend = self.backend
        with self._stop_lock:
            control = self.execution_control()
            # Repeated clicks in a failed recovery never retry. A later legacy
            # ARM is a new cycle, even if the intervening release was not polled.
            new_control = (self._stop_record is not None
                           and control['state'] in ('ENABLING', 'ARMED')
                           and (self._stop_record.get('completed_backend_state')
                                not in ('ENABLING', 'ARMED')
                                or backend._writer is not self._stop_writer))
            new_run = (self._stop_record is not None and self._stop_record['completed']
                       and (self._stop_record['success'] is True or new_control)
                       and not control['control_released'])
            if self._stop_record is not None and not new_run:
                return self._stop_status()
            self._stop_record = dict(request_id=str(uuid4()), accepted=True, completed=False,
                                     success=None, error=None, completed_backend_state=None,
                                     message='cancel requested; ai handover pending')
            self._stop_writer = backend._writer
            # Share the backend stream worker's update lock. Once this stop
            # request is acknowledged, an in-flight streaming tick cannot
            # publish one last target behind the cancellation flag.
            # No command target or gain is changed here.
            with backend._execution_lock:
                backend._cancel_event.set()
            if self._shutting_down:
                self._stop_record['message'] = 'original backend safe_shutdown is in progress'
            elif control['control_released']:
                self._stop_record.update(completed=True, success=True, completed_backend_state='DISARMED',
                                         message='control already released')
            else:
                self._stop_thread = threading.Thread(target=self._stop_worker,
                                                     name='legacy-stop-release', daemon=True)
                self._stop_thread.start()
            return self._stop_status()

    def _stop_worker(self):
        backend = self.backend
        success, message, error = False, 'release did not complete', None
        try:
            with backend._execution_lock:
                goal_id = backend._active_goal_id
            if goal_id:
                backend._cancel_trajectory(goal_id)
            # Identical mutual exclusion and methods to legacy set_control(false).
            # Wait for an in-progress ARM; never run two mode transitions together.
            with backend._mode_operation_lock:
                success, message = backend._disable_control()
                backend._send_backend_state(message)
            if success and not self.execution_control()['control_released']:
                success, message = False, 'DISARM returned success but release readback is incomplete'
            if not success:
                error = message
        except Exception as exc:
            error = message = str(exc)
            success = False
        finally:
            completed_state = self.execution_control()['state']
            with self._stop_lock:
                self._stop_record.update(completed=True, success=success, message=message, error=error,
                                         completed_backend_state=completed_state)

    def finish_before_shutdown(self):
        with self._stop_lock:
            self._shutting_down = True
            thread = self._stop_thread
        if thread is not None:
            thread.join()


def make_server(observer, token, *, port=8877):
    if not isinstance(token, str) or len(token) < 16 or any(c.isspace() for c in token):
        raise ValueError('a nonempty private token of at least 16 characters is required')

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(1.)

        def log_message(self, *args):
            pass

        def output(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def authorized(self):
            value = self.headers.get('Authorization', '').encode('utf-8')
            if hmac.compare_digest(value, ('Bearer ' + token).encode('utf-8')):
                return True
            self.output(403, {'error': 'board token required'})
            return False

        def do_GET(self):
            if not self.authorized():
                return
            try:
                self.output(200, observer.read(urlsplit(self.path).path))
            except KeyError:
                self.output(404, {'error': 'unknown observation endpoint'})
            except (ValueError, RuntimeError) as exc:
                self.output(503, {'error': str(exc)})

        def do_POST(self):
            if not self.authorized():
                return
            if self.path == '/conveyor/stop':
                return self.output(202, observer.stop())
            prefix = '/conveyor/stream/'
            if observer.allow_streaming and self.path.startswith(prefix):
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 4096:
                        raise ValueError('无效请求大小')
                    payload = json.loads(self.rfile.read(length), parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
                    result = observer.stream_request(self.path[len(prefix):], payload)
                    return self.output(200, result)
                except (ValueError, RuntimeError) as exc:
                    return self.output(400, {'error': str(exc)})
            return self.output(405, {'error': 'HTTP permits stop/release only; ARM and execute use legacy IPC'})

        def deny_write(self):
            if self.authorized():
                self.output(405, {'error': 'method not allowed'})

        do_PUT = do_PATCH = do_DELETE = do_OPTIONS = deny_write

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    server.observer = observer
    return server


def serve_backend(backend, server):
    """Keep observation alive throughout the original blocking safe handover."""
    http = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .05},
                            name='legacy-http-observer', daemon=True)
    http.start()
    try:
        backend.serve_forever()
    finally:
        backend.request_shutdown()
        server.observer.finish_before_shutdown()
        try:
            with backend._mode_operation_lock:
                backend.safe_shutdown()
        finally:
            server.shutdown()
            server.server_close()
            http.join()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface', default='eth0')
    parser.add_argument('--port', type=int, default=8877)
    parser.add_argument('--token-file', type=Path, required=True, help='existing private token; never rotated')
    parser.add_argument('--enable-conveyor-stream', action='store_true',
                        help='allow authenticated streaming through the same already-armed writer')
    args = parser.parse_args(argv)
    if os.environ.get('G1D_ENABLE_BOUNDED_ENDPOINT_FEEDBACK') != '1':
        parser.error('explicit export G1D_ENABLE_BOUNDED_ENDPOINT_FEEDBACK=1 is required')
    if not 1 <= args.port <= 65535:
        parser.error('port must be within 1..65535')
    token = args.token_file.read_text().strip()
    if len(token) < 16 or any(c.isspace() for c in token):
        parser.error('invalid existing board token')
    # No hardware import, instance or channel exists before this explicit entry.
    from g1_d_trajectory_bridge import trajectory_backend as base
    if base.LEFT_ARM_FINAL_FEEDBACK_ENABLED is not True:
        parser.error('installed legacy backend did not enable bounded endpoint feedback')
    backend = base.UnitreeTrajectoryBackend(interface=args.interface)
    observer = LegacyBackendObserver(backend, endpoint_feedback_enabled=base.LEFT_ARM_FINAL_FEEDBACK_ENABLED,
                                     allow_streaming=args.enable_conveyor_stream)
    try:
        server = make_server(observer, token, port=args.port)
    except BaseException:
        backend.safe_shutdown()
        raise
    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: backend.request_shutdown())
        print('Legacy backend + HTTP observation at 127.0.0.1:%d; DISARMED, V2 enabled. '
              'Conveyor streaming enabled=%s; ARM remains original IPC only.' %
              (args.port, args.enable_conveyor_stream), flush=True)
        serve_backend(backend, server)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    main()
