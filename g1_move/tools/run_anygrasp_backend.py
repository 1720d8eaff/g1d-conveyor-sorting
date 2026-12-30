#!/usr/bin/env python3
"""File-only licensed AnyGrasp worker for saved optical-frame point clouds.

Run with the AnyGrasp interpreter declared in --external-config. This module
does not import ROS or camera/robot transports. Optional --worker-dir uses
private local files only; it never opens a network listener.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import sys
import time
import hashlib
import threading

IMPORT_STARTED = time.perf_counter()
import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from run_grasp_backend import (convention_for_backend, input_metadata, load_input,
                               serialize_graspnet, validate_output_paths,
                               _cuda, _metrics)
MODULE_IMPORT_S = time.perf_counter()-IMPORT_STARTED

DEFAULT_CONFIG = TOOLS.parents[1] / 'G1D_Grasp_Project/config/external_paths.json'


def runtime_paths(config):
    config = Path(config).expanduser().resolve()
    values = json.loads(config.read_text())['laptop']
    paths = {}
    for key in ('anygrasp_python', 'anygrasp_sdk_root', 'anygrasp_checkpoint'):
        value = values[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{key} must be a nonempty path')
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = config.parent.parent / path
        # Keep the venv interpreter symlink, which selects its site-packages.
        paths[key] = path.absolute()
        valid = path.is_dir() if key == 'anygrasp_sdk_root' else path.is_file()
        if not valid:
            raise FileNotFoundError(f'{key}: {path}')
    return paths


def load_request(path):
    points, colors = load_input(path)
    if np.any(points[:, 2] <= 0):
        raise ValueError('optical-frame point depth must be positive')
    with np.load(path, allow_pickle=False) as data:
        metadata = input_metadata(data)
        region = np.asarray(data['region']) if 'region' in data else None
    if region is not None:
        if region.dtype != np.dtype(bool) or region.shape != (len(points),):
            raise ValueError('region must be a boolean vector matching points')
        if not region.any():
            raise ValueError('region must contain target points; empty steering is forbidden')
        region = np.ascontiguousarray(region)
    return np.ascontiguousarray(points), colors, region, metadata


def require_new_outputs(source, output, config):
    validate_output_paths(source, output, config)
    output = Path(output).resolve()
    raw = output.with_suffix('.raw.npz')
    for path in (output, raw, output.with_suffix(output.suffix + '.tmp')):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'refusing to replace existing result: {path}')
    return output, raw


@contextmanager
def quiet_sdk_output():
    """Discard Python/native SDK output, which can contain license details."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    try:
        with open(os.devnull, 'w') as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            yield
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            ctypes.CDLL(None).fflush(None)
        finally:
            for fd, original in zip((1, 2), saved):
                os.dup2(original, fd)
                os.close(original)


class AnyGraspSession:
    """One officially loaded detector; callers serialize all access."""

    def __init__(self, paths, seed=0):
        self.paths, self.detector = paths, None
        self.seed = seed
        self.warmup_timing = {}

    @contextmanager
    def _sdk_directory(self):
        previous = Path.cwd()
        try:
            os.chdir(self.paths['anygrasp_sdk_root'])
            yield
        finally:
            os.chdir(previous)

    def _check_license(self):
        with quiet_sdk_output():
            try:
                licensed = self.gsnet.check_license(str(self.paths['anygrasp_sdk_root'] / 'license'))
            except Exception as exc:
                raise RuntimeError(f'AnyGrasp SDK/license check failed ({type(exc).__name__})') from None
        if licensed is not True:
            raise RuntimeError('AnyGrasp license validation failed')

    def warmup(self):
        if self.detector is not None:
            return dict(self.warmup_timing)
        start = time.perf_counter()
        sdk_root = self.paths['anygrasp_sdk_root']
        if str(sdk_root) not in sys.path:
            sys.path.insert(0, str(sdk_root))
        with self._sdk_directory(), quiet_sdk_output():
            try:
                self.torch = _cuda(self.seed)
                import gsnet
                self.gsnet = gsnet
            except Exception as exc:
                raise RuntimeError(f'AnyGrasp runtime import failed ({type(exc).__name__})') from None
            imported = time.perf_counter()
            self._check_license()
            licensed = time.perf_counter()
            try:
                detector = self.gsnet.create_detector(argparse.Namespace(
                    checkpoint_path=str(self.paths['anygrasp_checkpoint']), max_gripper_width=.1,
                    gripper_height=.03))
                self.torch.cuda.synchronize()
            except Exception as exc:
                raise RuntimeError(f'AnyGrasp model initialization failed ({type(exc).__name__})') from None
        if detector is None:
            raise RuntimeError('AnyGrasp detector initialization refused')
        self.detector = detector
        done = time.perf_counter()
        self.warmup_timing = dict(import_s=MODULE_IMPORT_S+imported-start,
            module_import_s=MODULE_IMPORT_S, runtime_import_s=imported-start, license_check_s=licensed-imported,
            model_load_s=done-licensed, warmup_s=done-start,
            process_to_ready_s=done-IMPORT_STARTED)
        return dict(self.warmup_timing)

    def infer(self, points, region, num_grasps, seed):
        self.warmup()
        torch = self.torch
        start = time.perf_counter()
        with self._sdk_directory(), quiet_sdk_output():
            # Revalidate the official license for EVERY request, even though
            # the detector remains loaded. No synthetic "warmup" input.
            self._check_license()
            torch.manual_seed(seed)
            np.random.seed(seed)
            torch.cuda.reset_peak_memory_stats()
            inference_start = time.perf_counter()
            try:
                grasps = self.detector.get_grasp(points, {
                    'region_steering': region, 'dense_grasp': False,
                    'collision_detection': True})
                torch.cuda.synchronize()
            except Exception as exc:
                raise RuntimeError(f'AnyGrasp inference failed ({type(exc).__name__})') from None
        inference_done = time.perf_counter()
        rows = (np.empty((0, 17), dtype=np.float32) if grasps is None
                else np.asarray(grasps.grasp_group_array).copy())
        serialize_graspnet(rows)
        with quiet_sdk_output():
            if len(rows):
                from graspnetAPI import GraspGroup
                selected = GraspGroup(rows.copy()).nms().sort_by_score().grasp_group_array
            else:
                selected = rows.copy()
        candidates = serialize_graspnet(selected[:num_grasps])
        info = _metrics(torch, start, inference_start, inference_done)
        info['timing'].update(import_s=0., model_load_s=0.,
            license_check_s=inference_start-start, inference_s=inference_done-inference_start,
            request_s=time.perf_counter()-start, warmup=dict(self.warmup_timing))
        info.update(input_points=len(points), target_region_points=(int(region.sum()) if region is not None else None),
                    raw_count=len(rows), nms_count=len(selected), sdk_root=str(self.paths['anygrasp_sdk_root']),
                    raw_rows_stage='sdk_collision_filtered_before_nms',
                    checkpoint=str(self.paths['anygrasp_checkpoint']), configured_python=str(self.paths['anygrasp_python']),
                    license_checked=True, license_passed=True, model_checkpoint_loaded=True,
                    model_inference_verified=True, sdk_api='create_detector',
                    sdk_collision_detection=True, colors_used_by_network=False)
        return candidates, dict(rows=rows, nms_rows=selected), info


def infer_anygrasp(points, region, paths, num_grasps, seed):
    session = AnyGraspSession(paths, seed)
    warmup = session.warmup()
    candidates, raw, info = session.infer(points, region, num_grasps, seed)
    info['timing'].update(import_s=warmup['import_s'], model_load_s=warmup['model_load_s'])
    info['timing']['total_s'] += warmup['warmup_s']
    return candidates, raw, info


def publish_request(source, output, config, paths, num_grasps=64, seed=0, *,
                    session=None, expected_digest=None, request_id=None):
    started = time.perf_counter()
    source, config = Path(source).resolve(), Path(config).resolve()
    output, raw_path = require_new_outputs(source, output, config)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError('input changed before worker request')
    points, _, region, metadata = load_request(source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError('input changed while loading worker request')
    if session is None:
        candidates, raw, info = infer_anygrasp(points, region, paths, num_grasps, seed)
    else:
        candidates, raw, info = session.infer(points, region, num_grasps, seed)
        info.update(detector_reused=True, worker_request_id=request_id)
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError('input changed during inference')
    info['timing']['request_total_s'] = time.perf_counter()-started
    result = dict(schema_version=1, backend='anygrasp', frame='color_optical_frame',
                  grasp_frame='graspnet_parallel_jaw', convention=convention_for_backend('graspnet'),
                  candidates=candidates, provenance='offline_inference', execution_allowed=False,
                  physical_grasp_verified=False, rh56h1_verified=False, hand_model_validated=False,
                  input_file=str(source), input_metadata=metadata, raw_file=str(raw_path),
                  seed=seed, num_grasps_requested=num_grasps,
                  timing=info.pop('timing'), resources=info.pop('resources'),
                  runtime=dict(python=sys.executable, **info),
                  limitations=[
                      'SDK collision filtering uses the supplied cloud and parallel-jaw model only.',
                      'Unseen surfaces and omitted scene context remain unknown.',
                      'No RH56H1 TCP mapping, full-hand collision or arm reachability validation.',
                      'Model confidence is not a calibrated physical grasp success probability.',
                      'Different backend point-cloud context and scores are not directly comparable.'])
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects previous evidence even if another process
    # creates a result after the earlier preflight check.
    with raw_path.open('xb') as stream:
        np.savez_compressed(stream, **raw)
    with output.open('x') as stream:
        stream.write(rendered)
    return dict(output=str(output), backend='anygrasp', candidates=len(candidates),
                input_file=str(source), input_content_sha256=digest,
                timing=result['timing'], execution_allowed=False)


def _write_ipc(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.pending')
    with temporary.open('x') as stream:
        json.dump(value, stream, allow_nan=False)
    # Atomic visibility and no overwrite, including the final response name.
    os.link(temporary, path)
    temporary.unlink()


def _safe_error(exc):
    # SDK exceptions are already sanitized at the boundary above. Do not leak
    # arbitrary native messages or license contents through IPC/stdout.
    if isinstance(exc, RuntimeError) and str(exc).startswith('AnyGrasp '):
        return str(exc)
    return f'AnyGrasp request failed ({type(exc).__name__})'


def serve_worker(folder, config, worker_id, parent_pid):
    if os.getppid() != parent_pid:
        return 0
    # The client holds this pipe open for the worker lifetime. EOF also occurs
    # when the parent service dies, including SIGKILL. Use a separate thread so
    # an idle loop or a long native inference does not defer normal cleanup.
    request_ready = threading.Event()
    def parent_disconnected():
        try:
            while sys.stdin.buffer.read(1):
                request_ready.set()
        finally:
            os._exit(124)
    threading.Thread(target=parent_disconnected, daemon=True,
                     name='anygrasp-parent-lifetime').start()
    folder = Path(folder).absolute()
    info = folder.lstat()
    if folder.is_symlink() or not folder.is_dir() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('worker directory must be private and owned by this user')
    with (folder/'owner.lock').open('x') as stream:
        stream.write(str(os.getpid()))
    try:
        paths = runtime_paths(config)
        session = AnyGraspSession(paths)
        timing = session.warmup()
        _write_ipc(folder/'ready.json', dict(status='ready', worker_id=worker_id,
                   pid=os.getpid(), timing=timing, request_notification='stdin_byte', execution_allowed=False))
    except Exception as exc:
        _write_ipc(folder/'ready.json', dict(status='error', worker_id=worker_id,
                   pid=os.getpid(), error=_safe_error(exc), execution_allowed=False))
        return 2
    while os.getppid() == parent_pid:
        request_ready.clear()
        for path in sorted(folder.glob('request-*.json')):
            identifier = path.stem[len('request-'):]
            if len(identifier) != 32 or any(char not in '0123456789abcdef' for char in identifier):
                continue
            response = folder/f'response-{identifier}.json'
            if response.exists():
                continue
            try:
                request = json.loads(path.read_text())
                if request.get('request_id') != identifier or request.get('worker_id') != worker_id:
                    raise ValueError('request identity mismatch')
                count, seed = request['num_grasps'], request['seed']
                if type(count) is not int or not 1 <= count <= 512 or type(seed) is not int or not 0 <= seed < 2**32:
                    raise ValueError('invalid request count or seed')
                answer = publish_request(request['input'], request['output'], config, paths,
                    count, seed, session=session, expected_digest=request['input_content_sha256'],
                    request_id=identifier)
                answer['status'] = 'ready'
            except Exception as exc:
                answer = dict(status='error', error=_safe_error(exc), execution_allowed=False)
            answer.update(request_id=identifier, worker_id=worker_id)
            _write_ipc(response, answer)
            if answer['status'] == 'error':
                return 2  # An explicit next warmup is needed after a failure.
        request_ready.wait(1.)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--external-config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--num-grasps', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--worker-dir', type=Path)
    parser.add_argument('--worker-id')
    parser.add_argument('--parent-pid', type=int)
    args = parser.parse_args(argv)
    if not 1 <= args.num_grasps <= 512:
        parser.error('--num-grasps must be 1..512')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be 0..4294967295')
    config = args.external_config.expanduser().resolve()
    if args.worker_dir is not None:
        if args.input is not None or args.output is not None or not args.worker_id or not args.parent_pid:
            parser.error('--worker-dir requires --worker-id/--parent-pid and no --input/--output')
        return serve_worker(args.worker_dir, config, args.worker_id, args.parent_pid)
    if args.input is None or args.output is None:
        parser.error('--input and --output are required for one-shot inference')
    source = args.input.expanduser().resolve()
    require_new_outputs(source, args.output, config)
    paths = runtime_paths(config)
    answer = publish_request(source, args.output, config, paths, args.num_grasps, args.seed)
    print(json.dumps(answer))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
