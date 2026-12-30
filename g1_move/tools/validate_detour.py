#!/usr/bin/env python3
"""Actual obstacle detour + goal collision GPU acceptance, no hardware."""
import json
import numpy as np
import torch
from g1_move.core import project_root,load_json,save_json,utc_now
from g1_move.service import ProjectService
root=project_root();svc=ProjectService(root);folder=root/'config/examples'
state=load_json(folder/'detour_state.json');goal=load_json(folder/'detour_goal.json')
records=[]
for name,expected in [('detour',True),('goal_collision',False)]:
    scene=load_json(folder/(name+'_scene.json'))
    result=svc.plan(goal,state=state,scene=scene)
    item={'name':name,'expected_success':expected,'passed':result['checks']['passed']==expected,'plan_id':result['plan_id'],'checks':result['checks'],'timing':result['timing']}
    if name=='detour' and result['checks']['passed']:
        traj=result['trajectory'];q0=np.array(traj['points'][0]['positions']);q1=np.array(traj['points'][-1]['positions'])
        direct=torch.tensor(np.linspace(q0,q1,101),dtype=torch.float32,device='cuda')
        mask=svc._planner.planner.graph_planner.check_samples_feasibility(direct)
        item['direct_to_returned_ik_collision_count']=int((~mask).sum().item())
        item['direct_path_sample_count']=101
        item['requires_detour_for_returned_ik']=not bool(mask.all())
        item['passed']=item['passed'] and item['requires_detour_for_returned_ik']
    records.append(item);print(json.dumps(item,ensure_ascii=False),flush=True)
save_json(root/'runs/detour_acceptance.json',{'created_at':utc_now(),'hardware_execution':False,'cases':records,'passed':all(x['passed'] for x in records)})
raise SystemExit(0 if all(x['passed'] for x in records) else 2)
