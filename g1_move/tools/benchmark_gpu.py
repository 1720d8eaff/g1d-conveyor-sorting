#!/usr/bin/env python3
"""Real CUDA benchmark; no ROS import, connection or execution."""
import argparse
import copy
import json
import time
from pathlib import Path
from g1_move.core import project_root,save_json,utc_now
from g1_move.service import ProjectService
from g1_move.model import forward_kinematics


def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',type=int,default=3);args=p.parse_args()
    root=project_root();service=ProjectService(root);state=service.state(offline=True);model=service.model
    records=[]
    for i in range(args.cases):
        q=dict(state['joint_positions'])
        q[model['joint_names'][0]]-=.08+.04*i
        q[model['joint_names'][3]]+=.06+.025*i
        target=forward_kinematics(model,q)
        print(f'CASE {i} target={target}',flush=True)
        result=service.plan({'frame':'torso_link',**target},state=state)
        records.append({'plan_id':result['plan_id'],'target':target,'checks':result['checks'],'timing':result['timing']})
        print(json.dumps(records[-1],ensure_ascii=False),flush=True)
    save_json(root/'runs/gpu_benchmark.json',{'created_at':utc_now(),'hardware_execution':False,'cases':records})
    return 0 if all(r['checks']['passed'] for r in records) else 2

if __name__=='__main__':raise SystemExit(main())
