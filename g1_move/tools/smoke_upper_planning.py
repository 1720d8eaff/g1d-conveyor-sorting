"""Offline right-arm and waist cuRobo smoke; never contacts the robot."""
import json
import sys
import traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from g1_move.model import load_model,forward_kinematics,transform_scene_for_model
from g1_move.planner import CuroboPlanner
from g1_move.core import save_json

def main():
    group=sys.argv[1]
    model=load_model(ROOT,group=group)
    state=json.loads((ROOT/'config/offline_state.json').read_text())
    scene=transform_scene_for_model(json.loads((ROOT/'config/scene.json').read_text()),state,model)
    fixed={n:state['joint_positions'][n] for n in model['observed_fixed_joint_names']}
    fixed.update(model['fixed_joint_defaults'])
    if group=='right_arm':
        pose=forward_kinematics(model,state)
        goal=dict(pose,frame=model['base_link']);goal['position'][0]+=.01
    else:
        goal={'type':'joint','frame':model['base_link'],'joint_positions':{n:state['joint_positions'][n] for n in model['joint_names']}}
        goal['joint_positions']['Yaw_Joint']+=.025
    planner=CuroboPlanner(ROOT,model)
    try:
        result=planner.plan(goal,state,scene,fixed)
    except Exception as exc:
        result={'error':str(exc),'stage':planner.stage,'traceback':traceback.format_exc()}
    result.update(group=group,provenance='offline',execution_allowed=False,model_verified=False)
    save_json(ROOT/f'runs/smoke_{group}.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
