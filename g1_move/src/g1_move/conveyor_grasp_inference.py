"""Asynchronous, file-only network inference for a captured MuJoCo RGB-D frame.

The control thread copies one frame and polls immutable status. Projection,
model startup, GPU inference and point-cloud audit run outside that thread.
This module never advances simulation time, reads simulator object state, or
connects to a camera, hand or robot. A result remains tied to its capture time;
the caller owns target tracking and must not treat it as a current-time pose.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

import numpy as np


def _load_tool(root, name):
    spec = importlib.util.spec_from_file_location(name, Path(root)/'tools'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _json_copy(value):
    # Reject object arrays and nonfinite numbers; no mutable live references.
    return json.loads(json.dumps(value, allow_nan=False))


def _finite_time(value):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError('capture_time_s must be a finite nonnegative number')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('capture_time_s must be a finite nonnegative number')
    return value


class _Cancelled(Exception):
    pass


class AsyncConveyorGraspInference:
    """One in-flight job; reset/close revoke old-generation results immediately.

    ``submit`` returns False while a job runs rather than building a stale FIFO.
    ``poll`` never waits for the model. All elapsed times are wall-clock seconds,
    while ``capture_time_s`` is the unmodified simulation camera timestamp.
    """

    def __init__(self, root, backend='anygrasp', output_dir=None, timeout_s=90.,
                 num_grasps=64, seed=0):
        if backend not in ('anygrasp', 'graspnet'):
            raise ValueError('backend must be anygrasp or graspnet')
        if not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0:
            raise ValueError('timeout_s must be positive and finite')
        if isinstance(num_grasps, bool) or not isinstance(num_grasps, int) or not 1 <= num_grasps <= 512:
            raise ValueError('num_grasps must be an integer in 1..512')
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError('seed must be an integer in 0..4294967295')
        self.root = Path(root).expanduser().resolve()
        self.backend, self.timeout_s = backend, float(timeout_s)
        self.num_grasps, self.seed = num_grasps, seed
        self.session_id = uuid.uuid4().hex
        self.output_dir = Path(output_dir).expanduser().resolve() if output_dir else (
            self.root/'runs'/'conveyor_network_jobs'/self.session_id)
        self.generation = 0
        self._sequence = 0
        self._closed = False
        self._lock = threading.RLock()
        self._thread = None
        self._process = None
        self._cancel = threading.Event()
        self._status = self._empty_status()

    def _empty_status(self, state='idle'):
        return dict(state=state, stage=None, backend=self.backend,
                    session_id=self.session_id, generation=self.generation,
                    simulation_only=True, execution_allowed=False,
                    candidates=[], result=None, error=None)

    def submit(self, *, rgb, depth, camera_position, camera_rotation, fovy_deg,
               capture_time_s, observation=None, frame_id=None):
        timestamp = _finite_time(capture_time_s)
        observed = _json_copy(observation or {})
        if not isinstance(observed, dict):
            raise ValueError('observation must be a JSON object')
        if 'capture_time_s' in observed and observed['capture_time_s'] != timestamp:
            raise ValueError('visual observation timestamp differs from RGB-D capture')
        frozen_frame_id = _json_copy(frame_id)
        # Copy only the capture whitelist, never arbitrary episode diagnostics.
        arrays = dict(rgb=np.array(rgb, copy=True), depth=np.array(depth, copy=True),
                      camera_position=np.array(camera_position, copy=True),
                      camera_rotation=np.array(camera_rotation, copy=True),
                      fovy_deg=np.array(fovy_deg, copy=True),
                      capture_time_s=np.array(timestamp))
        with self._lock:
            if self._closed:
                raise RuntimeError('inference worker is closed')
            if self._status['state'] == 'running':
                return False
            self._sequence += 1
            token = (self.generation, self._sequence)
            self._cancel = cancel = threading.Event()
            job = dict(session_id=self.session_id, generation=self.generation,
                       job_id=f'g{self.generation:04d}_j{self._sequence:06d}',
                       backend=self.backend, frame_id=frozen_frame_id,
                       capture_time_s=timestamp, observation=observed,
                       simulation_only=True, execution_allowed=False)
            self._status = dict(self._empty_status('running'), **job,
                                stage='preparing', submitted_monotonic_s=time.monotonic())
            self._thread = threading.Thread(target=self._work,
                args=(token, cancel, job, arrays), daemon=True,
                name='conveyor-grasp-'+job['job_id'])
            self._thread.start()
            return True

    def poll(self):
        with self._lock:
            result = copy.deepcopy(self._status)
        if result['state'] == 'running':
            result['wall_elapsed_s'] = time.monotonic()-result['submitted_monotonic_s']
        return result

    def _current(self, token, cancel):
        return not self._closed and not cancel.is_set() and token == (self.generation, self._sequence)

    def reset(self):
        with self._lock:
            self.generation += 1
            self._cancel.set()
            process = self._process
            self._status = self._empty_status('closed' if self._closed else 'idle')
        self._terminate(process)

    def close(self):
        with self._lock:
            self._closed = True
        self.reset()

    @staticmethod
    def _terminate(process):
        if process is None:
            return
        try:
            # Every worker starts a new process group, including model children.
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    def _run_process(self, command, directory, token, cancel, deadline, stage):
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        env.pop('PYTHONHOME', None)
        env['OMP_NUM_THREADS'] = '2'
        env['OPENBLAS_NUM_THREADS'] = '2'
        # Both backends use local existing weights; prohibit implicit hub fetches.
        env['HF_HUB_OFFLINE'] = '1'
        env['TRANSFORMERS_OFFLINE'] = '1'
        with (directory/f'{stage}.log').open('wb') as log:
            with self._lock:
                if not self._current(token, cancel):
                    raise _Cancelled()
                self._status['stage'] = stage
                process = subprocess.Popen(command, cwd=self.root, env=env,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                self._process = process
            try:
                while process.poll() is None:
                    if cancel.wait(.025):
                        raise _Cancelled()
                    if time.monotonic() > deadline:
                        raise TimeoutError(f'{stage} exceeded job timeout')
                if process.returncode:
                    # Do not surface SDK/license dumps in the UI error string.
                    raise RuntimeError(f'{stage} exited with code {process.returncode}; see {stage}.log')
            finally:
                if process.poll() is None:
                    self._terminate(process)
                    try:
                        process.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                with self._lock:
                    if self._process is process:
                        self._process = None

    def _commands(self, directory):
        clouds = directory/'clouds'
        runtime = self.root/'config/grasp_backends.local.json'
        config = json.loads(runtime.read_text())
        graspnet = config['backends']['graspnet']
        if self.backend == 'anygrasp':
            external = self.root.parent/'G1D_Grasp_Project/config/external_paths.json'
            anygrasp = _load_tool(self.root, 'run_anygrasp_backend')
            paths = anygrasp.runtime_paths(external)
            infer = [str(paths['anygrasp_python']), '-s',
                     str(self.root/'tools/run_anygrasp_backend.py'),
                     '--external-config', str(external), '--input', str(clouds/'context_camera.npz')]
        else:
            infer = [str(graspnet['python']), str(self.root/'tools/run_grasp_backend.py'),
                     '--backend', 'graspnet', '--runtime-config', str(runtime),
                     '--input', str(clouds/'object_camera.npz')]
        infer += ['--output', str(directory/'network.json'),
                  '--num-grasps', str(self.num_grasps), '--seed', str(self.seed)]
        audit = [str(graspnet['python']), str(Path(__file__).resolve()), '--audit',
                 '--root', str(self.root), '--job-dir', str(directory),
                 '--num-grasps', str(self.num_grasps)]
        return infer, audit

    def _execute(self, directory, token, cancel, job, arrays, deadline):
        directory.mkdir(parents=True, exist_ok=False)
        (directory/'request.json').write_text(json.dumps(job, indent=2, allow_nan=False)+'\n')
        np.savez_compressed(directory/'capture.npz', **arrays)
        exporter = _load_tool(self.root, 'prepare_conveyor_grasp_cloud')
        exporter.export_capture(directory/'capture.npz', directory/'clouds')
        if cancel.is_set():
            raise _Cancelled()
        infer, audit = self._commands(directory)
        self._run_process(infer, directory, token, cancel, deadline, 'inference')
        self._run_process(audit, directory, token, cancel, deadline, 'collision_audit')
        result = json.loads((directory/'result.json').read_text())
        for key in ('session_id', 'generation', 'job_id', 'frame_id', 'capture_time_s', 'observation', 'backend'):
            if result.get(key) != job[key]:
                raise ValueError(f'audited result has mismatched {key}')
        if (result.get('execution_allowed') is not False or result.get('simulation_only') is not True
                or result.get('parallel_jaw_scene_audit') is not True):
            raise ValueError('audited result lacks required simulation provenance')
        return result

    def _work(self, token, cancel, job, arrays):
        started = time.monotonic()
        directory = self.output_dir/job['job_id']
        try:
            result = self._execute(directory, token, cancel, job, arrays, started+self.timeout_s)
            elapsed = time.monotonic()-started
            with self._lock:
                if self._current(token, cancel):
                    self._status.update(state='ready', stage='complete', result=result,
                        candidates=result['candidates'], wall_elapsed_s=elapsed,
                        output_dir=str(directory), result_file=str(directory/'result.json'),
                        timing=result.get('timing'), runtime=result.get('runtime'),
                        raw_count=result.get('raw_count'), error=None)
        except _Cancelled:
            pass
        except Exception as exc:
            with self._lock:
                if self._current(token, cancel):
                    self._status.update(state='error', stage='failed', error=f'{type(exc).__name__}: {exc}',
                                        wall_elapsed_s=time.monotonic()-started, output_dir=str(directory))


def audit_job(root, directory, num_grasps=64):
    """Run in the existing model environment, never in the control interpreter."""
    root, directory = Path(root).resolve(), Path(directory).resolve()
    runtime = json.loads((root/'config/grasp_backends.local.json').read_text())['backends']['graspnet']
    sys.path.insert(0, str(root.parent/'G1D_Grasp_Project'))
    sys.path.insert(0, str(Path(runtime['repo'])/'utils'))
    from graspnet_offline.evaluate import check_candidates
    from graspnetAPI import GraspGroup
    review = _load_tool(root, 'review_conveyor_grasps')
    backend_tool = _load_tool(root, 'run_grasp_backend')
    job = json.loads((directory/'request.json').read_text())
    result = json.loads((directory/'network.json').read_text())
    if (job['backend'] not in ('anygrasp', 'graspnet') or result.get('backend') != job['backend']
            or result.get('execution_allowed') is not False):
        raise ValueError('network backend or offline provenance mismatch')
    rgbd = directory/'capture.npz'
    with np.load(rgbd, allow_pickle=False) as source:
        if float(source['capture_time_s']) != job['capture_time_s']:
            raise ValueError('saved RGB-D timestamp differs from job')
        height, width = source['depth'].shape
        focal = height/2/np.tan(np.radians(float(source['fovy_deg']))/2)
        intrinsic = np.array([[focal, 0., (width-1)/2], [0., focal, (height-1)/2], [0., 0., 1.]])
        transform = np.eye(4)
        transform[:3, :3] = source['camera_rotation'] @ np.diag([1., -1., -1.])
        transform[:3, 3] = source['camera_position']
    scene, metadata = review.bound_cloud(directory/'clouds/scene_camera.npz', rgbd, intrinsic, transform)
    target, target_meta = review.bound_cloud(directory/'clouds/object_camera.npz', rgbd, intrinsic, transform)
    review.validate_target_membership(scene, target)
    observed = result.get('input_metadata', {})
    if (metadata['sim_timestamp_s'] != job['capture_time_s']
            or target_meta['sim_timestamp_s'] != job['capture_time_s']
            or observed.get('source_rgbd') != str(rgbd)
            or observed.get('sim_timestamp_s') != job['capture_time_s']
            or observed.get('frame') != 'color_optical_frame'
            or not np.allclose(observed.get('T_world_camera'), transform, atol=1e-9, rtol=0)):
        raise ValueError('network result is not bound to the submitted capture')
    raw_path = Path(result['raw_file']).resolve()
    if raw_path != directory/'network.raw.npz':
        raise ValueError('network raw output is outside its job')
    with np.load(raw_path, allow_pickle=False) as source:
        raw = source['rows']
    if raw.ndim != 2 or raw.shape[1] != 17:
        raise ValueError('network rows must be N x 17')
    valid = np.isfinite(raw).all(1) & (raw[:, 1:4] > 0).all(1) & (raw[:, 1] <= .1001)
    rows = raw[valid]
    # Validate rotations before passing native extension code or publishing poses.
    backend_tool.serialize_graspnet(rows)
    checks = check_candidates(rows, scene['points'], target['points'])
    usable = rows[checks['offline_usable']]
    distinct = GraspGroup(usable).nms().sort_by_score().grasp_group_array if len(usable) else usable
    candidates = backend_tool.serialize_graspnet(distinct[:num_grasps])
    for row, candidate in zip(distinct, candidates):
        candidate.update(T_world_grasp=(transform @ np.array(candidate['T_camera_grasp'])).tolist(),
                         height_m=float(row[2]), simulation_only=True,
                         execution_allowed=False, parallel_jaw_scene_audit=True)
    # Parallel-jaw NMS knows neither RH56H1 fingers nor their reference pose.
    # Preserve every audited pose so hand-specific selection runs before that
    # display-oriented reduction can discard an otherwise usable orientation.
    np.save(directory/'usable_parallel_jaw_rows.npy', usable)
    np.save(directory/'accepted_parallel_jaw_rows.npy', distinct)
    (directory/'checks.json').write_text(json.dumps(dict(raw_indices=np.flatnonzero(valid).tolist(),
        checks={key: value.tolist() for key, value in checks.items()}), indent=2)+'\n')
    audited = dict(job, schema_version=1, candidates=candidates, raw_count=len(raw),
                   valid_count=len(rows), usable_before_nms=len(usable), distinct_count=len(distinct),
                   parallel_jaw_scene_audit=True, scene_points=len(scene['points']),
                   target_points=len(target['points']), T_world_camera=transform.tolist(),
                   usable_parallel_jaw_rows_file=str(directory/'usable_parallel_jaw_rows.npy'),
                   hand_selection_pool='all_parallel_jaw_scene_audit_passed_rows_before_nms',
                   candidates_purpose='parallel_jaw_nms_reduced_display_candidates',
                   timing=result.get('timing'), runtime=result.get('runtime'),
                   model_result_file=str(directory/'network.json'),
                   raw_file=str(raw_path), rh56h1_collision_checked=False,
                   physical_grasp_verified=False, object_ground_truth_consumed=False,
                   time_basis='captured_simulation_time',
                   limitations=['Observed-cloud parallel-jaw audit is not an RH56H1 hand collision audit.',
                                'Candidates are at capture time; tracking compensation is external.',
                                'Simulation RGB-D has not validated real-camera reflection robustness.'])
    (directory/'result.json').write_text(json.dumps(audited, indent=2, allow_nan=False)+'\n')
    return audited


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true', required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--job-dir', type=Path, required=True)
    parser.add_argument('--num-grasps', type=int, default=64)
    args = parser.parse_args(argv)
    result = audit_job(args.root, args.job_dir, args.num_grasps)
    print(json.dumps(dict(backend=result['backend'], candidates=len(result['candidates']), execution_allowed=False)))


if __name__ == '__main__':
    main()
