#!/usr/bin/env python3
"""Read existing LowState JSON; log predicted gravity. Never sends commands."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'onboard/trajectory_bridge'))
from g1_d_trajectory_bridge.gravity_shadow import (
    GravityModel, LEFT_JOINTS, ShadowLimiter, decode_snapshot, load_config,
)


def read_state(path):
    # Read mtime from the opened inode: the state reader replaces the file atomically.
    with Path(path).open() as f:
        stamp = os.fstat(f.fileno()).st_mtime
        data = json.load(f)
    return decode_snapshot(data, time.time()-stamp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/gravity_shadow.json')
    parser.add_argument('--shadow', action='store_true', help='explicitly enable read-only recording')
    parser.add_argument('--state-file', type=Path, default=Path('/tmp/g1_lowstate.json'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--duration', type=float, default=10.)
    parser.add_argument('--hz', type=float, default=10.)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg['mode'] == 'disabled' and not args.shadow:
        print('gravity shadow disabled; no state read, no commands sent')
        return 0
    if not math.isfinite(args.duration) or not 0 < args.duration <= 3600:
        parser.error('duration must be 0..3600 seconds')
    if not math.isfinite(args.hz) or not 0 < args.hz <= 20:
        parser.error('hz must be 0..20')
    model_path = (args.config.resolve().parent/cfg['model_path']).resolve()
    raw_model = model_path.read_bytes()
    if hashlib.sha256(raw_model).hexdigest() != cfg['model_sha256']:
        raise ValueError('model checksum mismatch')
    model = GravityModel(raw_model.decode(), cfg['root_link'], LEFT_JOINTS, cfg['assumed_joint_positions'])
    def limiter():
        return ShadowLimiter(cfg['shadow_abs_torque_caps_nm'],cfg['shadow_rate_nm_s'])
    ramp = limiter()
    output = args.output or Path('/tmp')/('g1d_gravity_shadow_'+time.strftime('%Y%m%d_%H%M%S')+'.jsonl')
    if output.resolve() == args.state_file.resolve():
        raise ValueError('output cannot be state input')
    accepted = rejected = 0
    last = None
    with output.open('x') as f:
        metadata = dict(kind='metadata', execution_allowed=False, model_verified=False,
            mode='shadow', model_sha256=cfg['model_sha256'], config=cfg,
            missing_inertial_links=model.missing_inertial_links,
            subtree_mass_kg=model.total_mass_kg, command_messages_sent=0)
        f.write(json.dumps(metadata,allow_nan=False)+'\n');f.flush()
        print('SHADOW_LOG='+str(output),flush=True)
        deadline=time.monotonic()+args.duration
        try:
            while time.monotonic()<deadline:
                start=time.monotonic()
                try:
                    state=read_state(args.state_file)
                    prediction=model.evaluate(state['q'],cfg['gravity_torso_m_s2'])['torque_nm']
                    simulated=ramp.step(prediction,time.monotonic())
                    record=dict(kind='sample',unix=time.time(),state=state,
                        raw_gravity_nm=prediction, limited_shadow_nm=simulated,
                        measured_minus_model_nm={j:state['effort_nm'][j]-prediction[j] for j in LEFT_JOINTS},
                        stationary_comparison=state['stationary'], model_verified=False,
                        live_compensation_allowed=False, command_messages_sent=0)
                    accepted+=1;last=record
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    rejected+=1;ramp=limiter()
                    record=dict(kind='rejected',unix=time.time(),reason=str(exc),
                        limited_shadow_nm=None,command_messages_sent=0)
                f.write(json.dumps(record,allow_nan=False)+'\n');f.flush()
                time.sleep(max(0.,min(1/args.hz-(time.monotonic()-start),deadline-time.monotonic())))
        except KeyboardInterrupt:
            pass
        summary=dict(kind='summary',accepted=accepted,rejected=rejected,command_messages_sent=0)
        if last:
            joint='left_shoulder_roll_joint'
            summary.update(shoulder_q_deg=math.degrees(last['state']['q'][joint]),
                measured_torque_nm=last['state']['effort_nm'][joint],
                predicted_torque_nm=last['raw_gravity_nm'][joint],
                simulated_torque_nm=last['limited_shadow_nm'][joint])
        f.write(json.dumps(summary,allow_nan=False)+'\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return 0 if accepted else 2


if __name__ == '__main__':
    raise SystemExit(main())
