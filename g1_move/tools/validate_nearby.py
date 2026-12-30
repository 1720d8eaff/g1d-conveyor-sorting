#!/usr/bin/env python3
"""Targeted real-GPU nearby-pose check. No ROS, ARM or execution calls."""
import copy
import json
from g1_move.core import project_root,save_json,utc_now
from g1_move.gpu_health import gpu_recovery_status
from g1_move.model import forward_kinematics
from g1_move.service import ProjectService


def main():
    root=project_root()
    report={'created_at':utc_now(),'hardware_execution':False,'gpu_health':gpu_recovery_status(),'cases':[]}
    if report['gpu_health']['requires_system_recovery']:
        report.update(status='blocked_by_gpu_driver',reason=report['gpu_health']['reason'])
        save_json(root/'runs/nearby_acceptance.json',report)
        print(json.dumps(report,ensure_ascii=False,indent=2))
        return 3
    service=ProjectService(root)
    try:
        state=service.state(offline=True)
        start=forward_kinematics(service.model,state['joint_positions'])
        report['start_pose']=start
        for axis in range(3):
            for sign in (-1,1):
                goal={'frame':'torso_link',**copy.deepcopy(start)}
                goal['position'][axis]+=.01*sign
                artifact=service.plan(goal,state=state)
                item={'case':f'{"xyz"[axis]}_{sign:+}_1cm','goal':goal,'plan_id':artifact['plan_id'],
                      'checks':artifact['checks'],'timing':artifact['timing'],
                      'planning_runtime':artifact.get('planning_runtime')}
                report['cases'].append(item)
                print(json.dumps(item,ensure_ascii=False),flush=True)
                if artifact['checks'].get('category')=='planner_runtime':
                    report['status']='blocked_by_planner_runtime'
                    break
            if report.get('status'):break
        if not report.get('status'):
            report['status']='passed' if all(case['checks']['passed'] for case in report['cases']) else 'failed'
        save_json(root/'runs/nearby_acceptance.json',report)
        return 0 if report['status']=='passed' else 2
    finally:
        service.close()


if __name__=='__main__':raise SystemExit(main())
