#!/usr/bin/env python3
"""Replay saved reported failures through the real planner; never execute a robot."""
import copy
import json
from g1_move.core import project_root,load_json,save_json,utc_now
from g1_move.gpu_health import gpu_recovery_status
from g1_move.model import forward_kinematics
from g1_move.service import ProjectService


def main():
    root=project_root();health=gpu_recovery_status()
    report={'created_at':utc_now(),'hardware_execution':False,'gpu_health':health,'cases':[]}
    if health['requires_system_recovery']:
        report.update(status='blocked_by_gpu_driver',reason=health['reason'])
        save_json(root/'runs/reported_goals_after_reboot.json',report)
        return 3
    service=ProjectService(root)
    try:
        seen=set()
        for case in load_json(root/'runs/nearby_failure_diagnosis.json')['cases']:
            old=service.load_plan(case['plan_id'])
            key=json.dumps([old['goal'],old['source_state'],old['scene']],sort_keys=True)
            if key in seen:continue
            seen.add(key)
            new=service.plan(old['goal'],state=old['source_state'],scene=old['scene'])
            result={'original_plan_id':old['plan_id'],'plan_id':new['plan_id'],'goal':new['goal'],
                    'distance_from_planning_start_m':case['distance_from_planning_start_m'],
                    'checks':new['checks'],'timing':new['timing'],'planning_runtime':new.get('planning_runtime')}
            report['cases'].append(result)
            print(json.dumps(result,ensure_ascii=False),flush=True)
            if new['checks'].get('category')=='planner_runtime':break
        # An ordinary rejected target must not poison the following valid request.
        if not any(c['checks'].get('category')=='planner_runtime' for c in report['cases']):
            state=service.state(offline=True)
            goal={'frame':'torso_link',**copy.deepcopy(forward_kinematics(service.model,state['joint_positions']))}
            goal['position'][0]+=.01
            result=service.plan(goal,state=state)
            report['nearby_after_rejections']={'plan_id':result['plan_id'],'checks':result['checks'],
                'timing':result['timing'],'planning_runtime':result.get('planning_runtime')}
        report['runtime_error_count']=sum(c['checks'].get('category')=='planner_runtime' for c in report['cases'])
        report['passed_count']=sum(c['checks']['passed'] for c in report['cases'])
        report['no_solution_count']=sum(c['checks'].get('category')=='no_solution' for c in report['cases'])
        report['status']='completed' if report['runtime_error_count']==0 and report.get('nearby_after_rejections',{}).get('checks',{}).get('passed') else 'failed'
        save_json(root/'runs/reported_goals_after_reboot.json',report)
        return 0 if report['status']=='completed' else 2
    finally:service.close()


if __name__=='__main__':raise SystemExit(main())
