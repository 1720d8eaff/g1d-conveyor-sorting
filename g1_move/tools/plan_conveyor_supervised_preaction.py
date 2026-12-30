#!/usr/bin/env python3
"""Prepare the user-requested supervised first step; no motion or CAD calls."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from g1_move.conveyor_supervised_preaction import build_supervised_taught_plan, load_joint_limits
from g1_move.conveyor_preaction_mode import validate_preaction_mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--fixed-scene-plan',type=Path,required=True)
    parser.add_argument('--preaction-mode',type=validate_preaction_mode,default='with_waist')
    parser.add_argument('--state-snapshot',type=Path,help='Saved plan for offline validation; no board access')
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True,exist_ok=True)
    os.environ['G1D_RUN_DIR'] = str(args.run_dir.resolve())
    pipeline = ROOT.parent/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/pipeline'
    sys.path.insert(0,str(pipeline))
    # Reuse the original CDR loader, including its artifact identity check.
    from execute_left_taught_then_anygrasp import load_local_taught_artifacts
    from rosidl_runtime_py.convert import message_to_ordereddict
    from g1_move.conveyor_hardware_preaction import fixed_scene_geometry
    from run_conveyor_real_first_step import lift_reference_snapshot
    taught,metadata = load_local_taught_artifacts()
    cfg = json.loads((ROOT/'config/hardware.json').read_text())
    lift = lift_reference_snapshot(cfg)
    if args.state_snapshot:
        saved = json.loads(args.state_snapshot.read_text())
        sample = dict(name=list(saved['measured_state']),position=list(saved['measured_state'].values()),
                      metadata=deepcopy(saved['measured_state_provenance']))
        lift = {key:deepcopy(saved[key]) for key in ('lift_reference_m','lift_reference_source')}
    else:
        from g1_move.hardware_control import BoardHTTPClient
        from g1_move.conveyor_joint_state import JointStateReader
        reader = JointStateReader(BoardHTTPClient(cfg['forwarded_url'], ROOT/cfg['token_file']),
                                  lift_reference_m=lift['lift_reference_m'])
        sample = None
        deadline = time.monotonic()+3
        while time.monotonic() < deadline and sample is None:
            try: sample = reader.poll()
            except ValueError: pass
            if sample is None: time.sleep(.03)
        if sample is None:
            raise RuntimeError('新鲜真机关节反馈不可用，未准备动作')
    reference = json.loads(args.fixed_scene_plan.read_text())
    plan = build_supervised_taught_plan(sample,message_to_ordereddict(taught),load_joint_limits(ROOT),
                                        preaction_mode=args.preaction_mode)
    plan.update(fixed_scene_geometry(reference), **lift,
                fixed_scene_source=str(args.fixed_scene_plan.resolve()),
                scene_readback=deepcopy(reference['scene_readback']),
                scene_verified=False, scene_source='previous_fixed_scene_readback',
                taught_source_metadata=metadata,
                offline_snapshot_only=args.state_snapshot is not None)
    destination = args.run_dir/'moveit_preaction_plan.json'
    destination.write_text(json.dumps(plan,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps(dict(phase=plan['phase'],review_policy=plan['review_policy'],cad_checked=False,
        preaction_mode=args.preaction_mode,points=len(plan['combined']['joint_trajectory']['points']),
        output=str(destination)),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
