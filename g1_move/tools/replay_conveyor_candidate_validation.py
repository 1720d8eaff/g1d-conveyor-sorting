#!/usr/bin/env python3
"""Read saved scenes and replay candidate validation offline; print JSON lines.

No robot/camera/hand transport is imported, and no run or experiment file is
written. Hardware configuration is reconstructed from each workflow_request,
not today's hardware.json. The prepared scene supplies the original table
geometry, column reference, and fixed right-arm baseline. Candidate offsets
and taught Z are already baked into the saved candidates and plan.

Example (from the repository, with an existing MuJoCo Python environment):
    PYTHONPATH=src python tools/replay_conveyor_candidate_validation.py

--run may select a saved web_grasp directory with a failed moving_path report.
Without --run, replay the three near-side failures recorded on 2026-11-04.
The original failure must reproduce before alternative candidates are tried.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from g1_move.conveyor_dynamic_model import DynamicRobotModel
from g1_move.conveyor_grasp_planner import GraspStagePlanner
from g1_move.conveyor_moving_reachability import check_moving_reachability


_DEFAULT_RUNS = (
    'web_grasp_20261104_101518_b38628a7',
    'web_grasp_20261104_101818_cd84ae73',
    'web_grasp_20261104_101900_7497b6fa',
)
_EVIDENCE_FIELDS = ('status', 'reason', 'stage', 'checked_samples', 'cad_queries',
                    'minimum_cad_distance_m', 'future_close_tcp_m', 'future_lift_tcp_m')


def _read(path):
    return json.loads(Path(path).read_text())


def _check(model, plan, saved, budget_s):
    return check_moving_reachability(model, plan, np.asarray(saved['velocity_m_s']),
        saved['base_estimated_closure_delay_s'],
        estimated_alignment_delay_s=saved['estimated_alignment_delay_s'],
        estimated_hand_close_s=saved['estimated_hand_close_s'],
        estimated_high_follow_s=saved['requested_high_follow_s'],
        lift_duration_s=saved['estimated_lift_duration_s'],
        budget_s=min(saved['budget_s'], budget_s))


def _check_summary(value):
    return {key: value.get(key) for key in (
        'status', 'reason', 'stage', 'checked_samples', 'cad_queries', 'elapsed_s',
        'minimum_cad_distance_m', 'minimum_pair', 'failed_cad_report')}


def replay_run(run, *, root=ROOT, budget_s=12.):
    """Replay an original failure, then search alternatives under one budget."""
    root, run = Path(root).resolve(), Path(run).resolve()
    request = _read(run/'workflow_request.json')
    failures = [(path, _read(path)) for path in sorted(run.glob('observation_*/motion/moving_path_*.json'))]
    failures = [(path, report) for path, report in failures
                if report.get('status') == 'search_failed']
    if not failures:
        raise ValueError('Run has no saved failed moving suffix: '+str(run))
    suffix_path, saved = failures[-1]
    motion = suffix_path.parent
    number = suffix_path.stem.removeprefix('moving_path_')
    original_plan = _read(motion/f'whole_stage_plan_{number}.json')
    prepared_path = Path(request['prepared_run'])/'moveit_preaction_plan.json'
    # Only the saved speed/control fields participate. Table geometry and lift
    # are read by DynamicRobotModel from this original prepared scene record.
    config = dict(conveyor_tracking_speed_profile=request['tracking_speed_profile'],
                  arm_speed_rad_s=request['arm_speed_rad_s'],
                  waist_speed_rad_s=request['waist_speed_rad_s'],
                  conveyor_grasp_control_mode=request['grasp_control_mode'])
    model = DynamicRobotModel(root, prepared_path, config)
    model._held_waist_command = {'Yaw_Joint': original_plan['start_positions']['Yaw_Joint']}
    replayed = _check(model, original_plan, saved, saved['budget_s'])
    matches = all(replayed.get(key) == saved.get(key) for key in _EVIDENCE_FIELDS)
    result = dict(run=str(run), saved_suffix=str(suffix_path),
        prepared_scene_source=str(prepared_path),
        configuration_source='saved_workflow_request_and_prepared_scene',
        current_hardware_config_read=False, experimental_records_written=False,
        hardware_commands_sent=0, physical_grasp_verified=False,
        original_evidence_matches=matches, original=_check_summary(replayed))
    if not matches:
        return dict(result, status='original_replay_mismatch', mismatched_fields=[
            key for key in _EVIDENCE_FIELDS if replayed.get(key) != saved.get(key)])
    taught = _read(motion/'taught_grasp_height_applied.json')
    original_candidate = next(row for row in taught['candidates']
                              if row['id'] == original_plan['candidate_id'])
    # All same-frame candidates receive the original plan's same trajectory
    # translation. Do not reapply today's bias, Z, or camera calibration.
    translation = (np.asarray(original_plan['target_position_m'])
                   -np.asarray(original_candidate['position_m']))
    candidates = [dict(row, position_m=np.asarray(row['position_m'])+translation,
                       rotation=np.asarray(row['rotation'])) for row in taught['candidates']]
    command = _read(motion/'reachable_entry.json')['command_origin']
    validations = []
    def validate(plan, *, budget_s):
        report = _check(model, plan, saved, budget_s)
        validations.append(dict(candidate_id=plan['candidate_id'],
                                target_position_m=plan['target_position_m'],
                                **_check_summary(report)))
        return report
    planner = GraspStagePlanner(model, budget_s=budget_s, min_wrist_margin_rad=.05,
        pregrasp_height_m=original_plan['pregrasp_height_over_grasp_tcp_m'],
        travel_height_m=original_plan['travel_height_over_grasp_tcp_m'],
        feedback_approach=original_plan['feedback_approach'])
    planned = planner.plan(original_plan['start_positions'], command, candidates,
                           plan_validator=validate)
    return dict(result, status=planned['status'], retry=dict(
        candidate_id=planned.get('candidate_id'), elapsed_s=planned['elapsed_s'],
        budget_s=planned['budget_s'],
        attempts=[{key: row.get(key) for key in ('candidate_id', 'seed_index', 'reason')}
                  for row in planned['attempts']], validations=validations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='append', help='Saved web_grasp directory; may repeat')
    parser.add_argument('--budget-s', type=float, default=12., help='Total plan plus suffix search budget')
    args = parser.parse_args()
    runs = args.run or [ROOT/'runs/hardware_baseline_20261026'/name for name in _DEFAULT_RUNS]
    failed = False
    for run in runs:
        result = replay_run(run, budget_s=args.budget_s)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        failed = failed or result['status'] != 'planned'
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
