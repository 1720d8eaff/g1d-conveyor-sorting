"""Bounded local-file client for the official, reusable AnyGrasp detector.

Construction is passive. warmup() starts the configured Python and loads the
official model without sending fake points; infer() always consumes a new file.
There are no ROS/camera imports, network listeners, or authorization overrides.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
BACKEND_SCRIPT = ROOT/'tools/run_anygrasp_backend.py'
DEFAULT_CONFIG = ROOT.parent/'G1D_Grasp_Project/config/external_paths.json'


class AnyGraspWorkerError(RuntimeError):
    pass


class AnyGraspWorkerCancelled(AnyGraspWorkerError):
    pass


class AnyGraspWorkerTimeout(AnyGraspWorkerError):
    pass


def _read_json(path):
    value = json.loads(Path(path).read_text(), parse_constant=lambda _: (_ for _ in ()).throw(
        ValueError('nonfinite worker JSON')))
    if not isinstance(value, dict):
        raise ValueError('worker response must be an object')
    return value


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.pending')
    with temporary.open('x') as stream:
        json.dump(value, stream, allow_nan=False)
    os.link(temporary, path)
    temporary.unlink()


def _digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


class AnyGraspWorkerClient:
    def __init__(self, external_config=DEFAULT_CONFIG, *, ipc_root=None):
        self.external_config = Path(external_config).expanduser().resolve()
        self.ipc_root = Path(ipc_root).expanduser().resolve() if ipc_root is not None else None
        self._operation_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = threading.Event()
        self._process = None
        self._directory = None
        self._worker_id = None
        self._ready = None

    @staticmethod
    def _deadline(timeout_s):
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('timeout_s must be finite and positive')
        return time.monotonic()+timeout_s

    def _check(self, cancel_event, deadline):
        if self._closed.is_set() or (cancel_event is not None and cancel_event.is_set()):
            raise AnyGraspWorkerCancelled('AnyGrasp request cancelled')
        if time.monotonic() >= deadline:
            raise AnyGraspWorkerTimeout('AnyGrasp worker deadline exceeded')

    @contextmanager
    def _operation(self, cancel_event, deadline):
        # Cancelling a queued caller must not terminate another active request.
        while True:
            self._check(cancel_event, deadline)
            if self._operation_lock.acquire(timeout=.02):
                break
        try:
            self._check(cancel_event, deadline)
            yield
        except AnyGraspWorkerError:
            self._abort()
            raise
        except Exception as exc:
            self._abort()
            raise AnyGraspWorkerError(f'AnyGrasp local request failed ({type(exc).__name__})') from None
        finally:
            self._operation_lock.release()

    def _start(self):
        values = _read_json(self.external_config)['laptop']
        interpreter = values['anygrasp_python']
        if not isinstance(interpreter, str) or not interpreter.strip():
            raise ValueError('anygrasp_python must be a nonempty path')
        interpreter = Path(interpreter).expanduser()
        if not interpreter.is_absolute():
            interpreter = self.external_config.parent.parent/interpreter
        # Do not resolve this symlink: the venv path selects site-packages.
        interpreter = interpreter.absolute()
        if not interpreter.is_file():
            raise FileNotFoundError('configured AnyGrasp interpreter is unavailable')
        if self.ipc_root is not None:
            self.ipc_root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix='anygrasp-worker-', dir=self.ipc_root))
        worker_id = uuid4().hex
        env = dict(os.environ)
        for key in ('PYTHONPATH', 'PYTHONHOME'):
            env.pop(key, None)
        env.update(PYTHONNOUSERSITE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        argv = [str(interpreter), str(BACKEND_SCRIPT), '--external-config', str(self.external_config),
                '--worker-dir', str(directory), '--worker-id', worker_id, '--parent-pid', str(os.getpid())]
        with self._state_lock:
            if self._closed.is_set():
                raise AnyGraspWorkerCancelled('AnyGrasp client closed')
            # Native SDK logs can expose license data; structured IPC is the
            # only diagnostic channel, and errors there are sanitized.
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            self._process, self._directory, self._worker_id = process, directory, worker_id
            self._ready = None
        return process, directory, worker_id

    def _await(self, path, process, worker_id, cancel_event, deadline, request_id=None):
        while True:
            self._check(cancel_event, deadline)
            if path.exists():
                value = _read_json(path)
                if value.get('worker_id') != worker_id or (request_id is not None
                        and value.get('request_id') != request_id):
                    raise AnyGraspWorkerError('AnyGrasp worker response identity mismatch')
                if value.get('status') != 'ready':
                    raise AnyGraspWorkerError(value.get('error') or 'AnyGrasp worker rejected request')
                self._check(cancel_event, deadline)
                return value
            if process.poll() is not None:
                raise AnyGraspWorkerError('AnyGrasp worker exited without a response')
            self._closed.wait(.005)

    def _warmup(self, cancel_event, deadline):
        started = time.monotonic()
        with self._state_lock:
            process, directory, worker_id, ready = self._process, self._directory, self._worker_id, self._ready
        if process is not None and process.poll() is not None:
            # Never restart in response to a failed in-flight inference.
            self._abort()
            process = None
        if process is None:
            process, directory, worker_id = self._start()
        if ready is None or ready.get('worker_id') != worker_id:
            ready = self._await(directory/'ready.json', process, worker_id, cancel_event, deadline)
            if ready.get('pid') != process.pid:
                raise AnyGraspWorkerError('AnyGrasp worker process identity mismatch')
            with self._state_lock:
                self._ready = ready
        self._check(cancel_event, deadline)
        return dict(ready, client_wait_s=time.monotonic()-started)

    def warmup(self, cancel_event=None, timeout_s=120):
        deadline = self._deadline(timeout_s)
        with self._operation(cancel_event, deadline):
            return self._warmup(cancel_event, deadline)

    def infer(self, input_path, output_path, *, cancel_event=None, timeout_s=60,
              num_grasps=64, seed=0):
        if type(num_grasps) is not int or not 1 <= num_grasps <= 512 or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('invalid AnyGrasp count or seed')
        deadline = self._deadline(timeout_s)
        started = time.monotonic()
        with self._operation(cancel_event, deadline):
            ready = self._warmup(cancel_event, deadline)
            source, output = Path(input_path).expanduser().resolve(), Path(output_path).expanduser().resolve()
            digest = _digest(source)
            self._check(cancel_event, deadline)
            identifier = uuid4().hex
            with self._state_lock:
                process, directory, worker_id = self._process, self._directory, self._worker_id
            if process is None:
                raise AnyGraspWorkerCancelled('AnyGrasp worker closed')
            request = dict(request_id=identifier, worker_id=worker_id,
                input=str(source), output=str(output), input_content_sha256=digest,
                num_grasps=num_grasps, seed=seed)
            _write_json(directory/f'request-{identifier}.json', request)
            if ready.get('request_notification') == 'stdin_byte':
                # The existing lifetime pipe also wakes the idle worker. No
                # listening socket and no SDK stdout parsing are introduced.
                process.stdin.write(b'r')
                process.stdin.flush()
            answer = self._await(directory/f'response-{identifier}.json', process,
                worker_id, cancel_event, deadline, identifier)
            if (answer.get('input_file') != str(source) or answer.get('output') != str(output)
                    or answer.get('input_content_sha256') != digest or _digest(source) != digest
                    or answer.get('backend') != 'anygrasp' or answer.get('execution_allowed') is not False
                    or not output.is_file()):
                raise AnyGraspWorkerError('AnyGrasp response does not match this input/output')
            self._check(cancel_event, deadline)
            return dict(answer, client_request_s=time.monotonic()-started)

    def prime(self, input_path, *, cancel_event=None, timeout_s=60):
        """Run a saved real cloud only to initialize GPU kernels; discard poses.

        This is deliberately separate from warmup(), which only loads weights.
        The private output can never be confused with this trial's network.json.
        Normal infer() still processes each new frame and checks its identity.
        """
        self.warmup(cancel_event=cancel_event, timeout_s=timeout_s)
        with self._state_lock:
            directory = self._directory
        if directory is None:
            raise AnyGraspWorkerCancelled('AnyGrasp worker closed')
        answer = self.infer(input_path, directory/('discarded-prime-'+uuid4().hex+'.json'),
                            cancel_event=cancel_event, timeout_s=timeout_s)
        return dict(purpose='discarded_gpu_kernel_warmup', input_file=answer['input_file'],
                    timing=answer.get('timing', {}), client_request_s=answer['client_request_s'],
                    grasp_candidates_reused=False, execution_allowed=False)

    def _abort(self):
        # Independent of the operation lock, so STOP/close never waits for
        # native inference or a queued request. Keep private IPC for diagnosis.
        with self._state_lock:
            process, self._process = self._process, None
            self._ready = None
        if process is None:
            return
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    raise AnyGraspWorkerError('AnyGrasp worker termination not confirmed') from None
        else:
            process.wait()
        if process.stdin is not None:
            process.stdin.close()

    def close(self):
        self._closed.set()
        self._abort()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
