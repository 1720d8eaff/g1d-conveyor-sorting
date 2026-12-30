#!/usr/bin/env python3
"""Python 3.8 + NumPy, file-only static-gravity benchmark; no robot interface."""
import argparse
import json
import math
from pathlib import Path
import platform
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
from gravity_shadow import GravityModel


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError('finite numeric input required')
    return float(value)


def load_inputs(directory):
    fixture = json.loads((directory / 'fixtures.json').read_text())
    if fixture.get('schema_version') != 1 or fixture.get('execution_allowed') is not False or fixture.get('verified') is not False:
        raise ValueError('only explicitly unverified, non-executable fixtures are accepted')
    names = fixture['joint_names']
    if len(names) != 16 or len(set(names)) != 16:
        raise ValueError('exactly 16 unique joint names are required')
    poses = fixture['poses']
    if not isinstance(poses, list) or not 1 <= len(poses) <= 32:
        raise ValueError('1 to 32 fixture poses required')
    xml = (directory / 'upper16.urdf').read_text()
    tree = ET.fromstring(xml)
    movable = {j.get('name'): j for j in tree.findall('joint') if j.get('type') != 'fixed'}
    if set(movable) != set(names) or any(j.get('type') != 'revolute' for j in movable.values()):
        raise ValueError('URDF must have exactly the declared 16 revolute joints')
    for pose in poses:
        q = pose['joint_positions']
        if set(q) != set(names): raise ValueError('fixture joint set mismatch')
        for name in names:
            value = finite_number(q[name]); limit = movable[name].find('limit')
            if not float(limit.get('lower')) <= value <= float(limit.get('upper')):
                raise ValueError('fixture outside URDF limits: '+name)
        expected = pose['pinocchio_gravity_nm']
        if len(expected) != 16: raise ValueError('invalid expected torque count')
        for value in expected: finite_number(value)
    return fixture, xml


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--iterations', type=int, default=200, help='total evaluations, 1..2000; round robin poses')
    parser.add_argument('--warmup', type=int, default=20, help='untimed evaluations, 0..100')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.iterations <= 2000 or not 0 <= args.warmup <= 100:
        parser.error('iterations must be 1..2000 and warmup 0..100')
    fixture, xml = load_inputs(args.bundle)
    begin = time.perf_counter_ns()
    model = GravityModel(xml, 'AGV_link', fixture['joint_names'], {})
    load_ms = (time.perf_counter_ns()-begin)/1e6
    poses = fixture['poses']; gravity = [0., 0., -9.80665]
    numbers = []
    for pose in poses:
        value = model.evaluate(pose['joint_positions'], gravity)
        tau = np.array([value['torque_nm'][n] for n in fixture['joint_names']])
        error = float(np.max(np.abs(tau-np.array(pose['pinocchio_gravity_nm']))))
        if not np.isfinite(tau).all() or not math.isfinite(error): raise ValueError('nonfinite gravity result')
        numbers.append({'pose_id': pose['pose_id'], 'gravity_nm': tau.tolist(),
                        'max_torque_difference_nm': error, 'passed': error <= 1e-7})
    for i in range(args.warmup): model.evaluate(poses[i % len(poses)]['joint_positions'], gravity)
    elapsed = []
    for i in range(args.iterations):
        q = poses[i % len(poses)]['joint_positions']
        start = time.perf_counter_ns()
        model.evaluate(q, gravity)
        elapsed.append((time.perf_counter_ns()-start)/1e6)
    result = {'schema_version': 1, 'scope': 'file-only static gravity CPU benchmark; not a controller or deadline guarantee',
              'provenance': 'offline_calculation_on_exported_fixtures', 'python': sys.version,
              'numpy_version': np.__version__, 'platform': platform.platform(),
              'joint_names': fixture['joint_names'], 'iterations': args.iterations, 'warmup': args.warmup,
              'model_load_ms': load_ms, 'timing_ms': {'p50': float(np.percentile(elapsed, 50)),
                  'p95': float(np.percentile(elapsed, 95)), 'max': float(max(elapsed)), 'min': float(min(elapsed))},
              'numeric_pass': all(n['passed'] for n in numbers), 'numeric_results': numbers,
              'verified': False, 'execution_allowed': False, 'robot_commands_sent': 0,
              'timing_boundary': 'GravityModel.evaluate only, includes its per-call allocations; excludes sensor receive, writer, IPC, logging and scheduling jitter.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'output': str(args.output), 'numeric_pass': result['numeric_pass'], 'timing_ms': result['timing_ms'], 'execution_allowed': False}))
    return 0 if result['numeric_pass'] else 2


if __name__ == '__main__':
    sys.exit(main())
