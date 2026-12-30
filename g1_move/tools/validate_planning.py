#!/usr/bin/env python3
"""Bounded offline GPU acceptance cases; explicit report, never hardware."""
import copy
import json
from pathlib import Path
from g1_move.core import project_root,save_json,load_json,utc_now
from g1_move.service import ProjectService
from g1_move.model import forward_kinematics

root=project_root();svc=ProjectService(root);state=svc.state(offline=True);model=svc.model
base=forward_kinematics(model,state['joint_positions']); cases=[]
def run(name,goal,state_arg=None,scene=None,expected=True):
    try:
        result=svc.plan(goal,state=state_arg or state,scene=scene)
        got=result['checks']['passed'];record={'name':name,'expected_success':expected,'passed':got==expected,'planning_success':got,'plan_id':result['plan_id'],'checks':result['checks'],'timing':result['timing']}
    except Exception as exc:
        record={'name':name,'expected_success':expected,'passed':not expected,'planning_success':False,'reason':str(exc)}
    cases.append(record);print(json.dumps(record,ensure_ascii=False),flush=True)
# Position only keeps the FK orientation; this reaches by free IK, not taught points.
run('position_only_keep_orientation',{'position':[base['position'][0]+.012,*base['position'][1:]]})
q=dict(state['joint_positions']);q['left_wrist_roll_joint']+=.15
run('changed_orientation',{'frame':'torso_link',**forward_kinematics(model,q)})
run('unreachable',{'position':[2.5,0,0],'quaternion_xyzw':[0,0,0,1]},expected=False)
scene=svc.scene();scene['revision']+=100
scene['boxes'].append({'name':'target_block','position':[.65,.45,.35],'size':[.4,.4,.4],'quaternion_xyzw':[0,0,0,1]})
run('obstacle_covering_start',{'position':[.65,.45,.35],'quaternion_xyzw':base['quaternion_xyzw']},scene=scene,expected=False)
# The deliberately inward shoulder posture is checked before attempting planning.
bad=copy.deepcopy(state);bad['joint_positions']['left_shoulder_roll_joint']=-.8
run('self_collision_start',base,state_arg=bad,expected=False)
bad=copy.deepcopy(state);bad['joint_positions']['left_elbow_joint']=10.
run('joint_limit_start',base,state_arg=bad,expected=False)
run('invalid_quaternion',{'position':[.4,.3,.1],'quaternion_xyzw':[0,0,0,0]},expected=False)
save_json(root/'runs/planning_acceptance.json',{'created_at':utc_now(),'hardware_execution':False,'cases':cases,'passed':all(c['passed'] for c in cases)})
raise SystemExit(0 if all(c['passed'] for c in cases) else 2)
