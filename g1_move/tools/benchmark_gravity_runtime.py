#!/usr/bin/env python3
"""Bounded file-only Pinocchio timing; no robot transport, control or deployment.

Copied into a diagnostic bundle as benchmark.py. Run with that bundle's launcher
or an already configured Python runtime. Output files are never overwritten.
"""
import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import signal
import sys
import time


def finite(value):
    try:
        valid=isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
    except (TypeError,OverflowError):
        valid=False
    if not valid:raise ValueError('finite non-boolean number required')
    return float(value)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--iterations',type=int,default=2000)
    parser.add_argument('--warmup',type=int,default=20)
    parser.add_argument('--report-iterations',type=int,default=20)
    parser.add_argument('--max-seconds',type=int,default=30)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if not 1<=args.iterations<=10000 or not 0<=args.warmup<=100 or not 1<=args.report_iterations<=100:
        parser.error('iterations 1..10000, warmup 0..100, report-iterations 1..100 required')
    if not 1<=args.max_seconds<=60:parser.error('max-seconds must be 1..60')
    if args.output.exists():parser.error('output already exists; refusing overwrite')
    def deadline(signum,frame):raise TimeoutError('file-only benchmark time budget exceeded')
    signal.signal(signal.SIGALRM,deadline)
    signal.setitimer(signal.ITIMER_REAL,args.max_seconds)
    started=time.perf_counter()
    try:
        bundle=args.bundle.resolve()
        sys.dont_write_bytecode=True
        sys.path.insert(0,str(bundle/'package'))
        import numpy as np
        from g1_move.dynamics import GravityCandidate
        from g1_move.joints import UPPER_JOINTS
        fixture=json.loads((bundle/'fixtures.json').read_text())
        if (fixture.get('schema_version')!=1 or fixture.get('execution_allowed') is not False
                or fixture.get('verified') is not False or fixture.get('joint_names')!=UPPER_JOINTS):
            raise ValueError('invalid or executable fixture declaration')
        poses=fixture['poses']
        if not isinstance(poses,list) or not 1<=len(poses)<=32:raise ValueError('1..32 poses required')
        for pose in poses:
            if not isinstance(pose['joint_positions'],dict) or set(pose['joint_positions'])!=set(UPPER_JOINTS):
                raise ValueError('fixture must have exactly 16 measured joint coordinates')
            for value in pose['joint_positions'].values():finite(value)
            expected=pose['expected_gravity_nm']
            if not isinstance(expected,list) or len(expected)!=16:raise ValueError('16 expected torques required')
            for value in expected:finite(value)
        config=json.loads((bundle/'model.json').read_text())
        config['_project_root']=str(bundle)
        if config.get('model_verified') is not False:raise ValueError('candidate must remain unverified')
        begin=time.perf_counter_ns();candidate=GravityCandidate(config)
        load_ms=(time.perf_counter_ns()-begin)/1e6
        numeric=[]
        for pose in poses:
            value=candidate.gravity_only(pose['joint_positions'])
            error=float(np.max(np.abs(np.asarray(value)-pose['expected_gravity_nm'])))
            if not math.isfinite(error):raise ValueError('nonfinite numerical difference')
            numeric.append({'pose_id':pose['pose_id'],'gravity_nm':value,
                            'max_error_nm':error,'passed':error<1e-7,'provenance':pose['provenance']})
        for i in range(args.warmup):candidate.gravity_only(poses[i%len(poses)]['joint_positions'])
        def timing(fn,count):
            elapsed=[]
            for i in range(count):
                q=poses[i%len(poses)]['joint_positions']
                tick=time.perf_counter_ns();fn(q);elapsed.append((time.perf_counter_ns()-tick)/1e6)
            return {'iterations':count,'p50_ms':float(np.percentile(elapsed,50)),
                    'p95_ms':float(np.percentile(elapsed,95)),'p99_ms':float(np.percentile(elapsed,99)),
                    'min_ms':min(elapsed),'max_ms':max(elapsed)}
        fast=timing(candidate.gravity_only,args.iterations)
        reports=timing(candidate.evaluate,args.report_iterations)
        versions={}
        for name in ('pin','libpinocchio','numpy','eigenpy','cmeel','cmeel-boost'):
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:versions[name]=None
        output={'schema_version':1,'scope':'file-only offline gravity runtime timing; not a controller or deadline guarantee',
                'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
                'machine':platform.machine(),'libc':platform.libc_ver(),'versions':versions,
                'pinocchio_version':candidate.pin.__version__,'numpy_version':np.__version__,
                'model_id':config.get('model_id'),'geometry_revision':config.get('geometry_revision'),
                'joint_names':list(UPPER_JOINTS),'model_load_ms':load_ms,'warmup':args.warmup,
                'gravity_only':fast,'evaluate_report':reports,'numeric_results':numeric,
                'numeric_pass':all(p['passed'] for p in numeric),'numeric_tolerance_nm':1e-7,
                'elapsed_s':time.perf_counter()-started,'max_seconds':args.max_seconds,
                'timing_boundary':'gravity_only includes cached full input validation, lock, Pinocchio and detached output; evaluate additionally includes independent FK energy and report; excludes state receive, IPC, sender and scheduling guarantees',
                'verified':False,'execution_allowed':False,'torque_compensation_enabled':False,
                'robot_commands_sent':0,'hard_realtime_claim':False}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as stream:json.dump(output,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps({'output':str(args.output),'numeric_pass':output['numeric_pass'],
                          'gravity_only':fast,'evaluate_report':reports,'elapsed_s':output['elapsed_s']}))
        return 0 if output['numeric_pass'] else 2
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':sys.exit(main())
