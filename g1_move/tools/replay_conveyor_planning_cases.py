#!/usr/bin/env python3
"""Offline whole-stage search on saved states; no device or ROS connections."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    from g1_move.conveyor_dynamic_model import DynamicRobotModel
    from g1_move.conveyor_grasp_planner import GraspStagePlanner, mapped_candidates
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget-s', type=float, default=12.)
    parser.add_argument('--control-mode', choices=('coordinated', 'fixed'), default='coordinated')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.manifest.read_text())
    rows = []
    for case in cases:
        prepared = Path(case['prepared_run'])
        record = json.loads((prepared/'real_first_step.json').read_text())
        plan = json.loads((prepared/'moveit_preaction_plan.json').read_text())
        model = DynamicRobotModel(ROOT, plan, {'conveyor_grasp_control_mode': args.control_mode})
        try:
            positions, command = record['final_joint_positions'], record['nominal_joint_positions']
            torso = model.observe(positions)['T_base_torso']
            target = json.loads(Path(case['target']).read_text())
            result = GraspStagePlanner(model, budget_s=args.budget_s).plan(positions, command,
                mapped_candidates(target, torso))
            result.update(case=case, hardware_commands_sent=0, physical_grasp_verified=False,
                          control_mode=args.control_mode, joint_names=model.joint_names,
                          state_scope='saved_preaction_endpoint_not_exact_original_grasp_instant')
            (args.output/(case['name']+'.json')).write_text(json.dumps(result, indent=2))
            row = dict(name=case['name'], status=result['status'], elapsed_s=result['elapsed_s'],
                control_mode=args.control_mode, control_dofs=len(model.joint_names),
                candidate_count=case['candidate_count'], selected_candidate=result.get('candidate_id'),
                reasons=sorted({r.get('reason', 'unknown') for r in result['attempts']}),
                connector=next((r.get('connector') for r in result['attempts'] if r.get('reason')=='complete_stages'),None))
            rows.append(row)
            print(json.dumps(row), flush=True)
            (args.output/'summary.json').write_text(json.dumps(dict(cases=rows,
                hardware_commands_sent=0, physical_grasp_verified=False), indent=2))
        finally:
            model.close()


if __name__ == '__main__':
    main()
