#!/usr/bin/env python3
"""Offline replay of recorded RGB-D target locations and near-vertical CAD path.

Reads files only. There is deliberately no board, SSH, camera or hand client.
Run with the MuJoCo Python environment used by the existing CAD planner.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def replay(static_run, candidate_run):
    from g1_move.conveyor_predictive_grasp import ThreeFrameTrack
    from g1_move.conveyor_real_anygrasp import select_real_anygrasp_target
    from g1_move.conveyor_dynamic_model import DynamicRobotModel
    from g1_move.conveyor_grasp_planner import GraspStagePlanner, mapped_candidates
    rows = []
    for path in sorted(static_run.glob('observation_*/request.json')):
        request = json.loads(path.read_text())
        if request.get('status') != 'ready':
            rows.append(None)
            continue
        meta = json.loads((Path(request['snapshot_path'])/'metadata.json').read_text())
        transform = np.asarray(request['T_torso_camera'])
        center = transform[:3, :3]@np.asarray(request['observed_object_center_camera_m'])+transform[:3, 3]
        rows.append(dict(session=request['source_session'], camera=request['camera_serial'],
                         seq=request['seq'], time=meta['board_received_monotonic_s'],
                         center=center, source=str(path)))
    confirmed = None
    track = None
    for row in rows:
        if row is None:
            if track is not None:
                track.invalidate('target_not_observed')
            continue
        if track is None or row['session'] != track.session:
            track = ThreeFrameTrack(row['session'], row['camera'], 0.)
        track.observe(row['session'], row['camera'], row['seq'], row['time'], row['center'])
        if track.ready:
            confirmed = track
            break
    track_report = (dict(status='confirmed', **confirmed.snapshot(),
                         future_1s_torso_m=confirmed.predict(confirmed.samples[-1][1]+1.).tolist())
                    if confirmed is not None else dict(status='not_confirmed'))
    # The recorded static sequence is also a useful negative control: a
    # nonzero manual speed must not hallucinate direction from a still cube.
    if confirmed is not None:
        moving = ThreeFrameTrack(confirmed.session, confirmed.camera_serial, 4.)
        for seq, stamp, point in confirmed.samples:
            moving.observe(confirmed.session, confirmed.camera_serial, seq, stamp, point)
        track_report['manual_4cm_s_check'] = moving.snapshot()

    observation = candidate_run/'observation_0001'
    target = select_real_anygrasp_target(observation/'request.json', observation/'network.json',
                                          tilt_range_deg=(0., 25.))
    path_report = dict(selection_status=target['status'], selection_reason=target['reason'],
                       candidate_count=len(target.get('planning_candidates', [])),
                       selected_tilt_deg=(target.get('selected_candidate') or {}).get('tilt_deg'))
    if target['status'] == 'ready':
        spec = importlib.util.spec_from_file_location('offline_original_grasp',
                                                       ROOT/'tools/run_conveyor_real_grasp.py')
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        request = json.loads((candidate_run/'workflow_request.json').read_text())
        record, prepared, _ = original.load_prepared(Path(request['prepared_run']))
        cfg = json.loads((ROOT/'config/hardware.json').read_text())
        cfg['conveyor_grasp_control_mode'] = request['grasp_control_mode']
        model = DynamicRobotModel(ROOT, prepared, cfg)
        try:
            positions = {**prepared['measured_state'], **record['nominal_joint_positions']}
            torso = np.asarray(model.observe(positions)['T_base_torso'])
            candidates = mapped_candidates(target, torso)
            result = GraspStagePlanner(model, budget_s=12.).plan(positions, positions, candidates)
            path_report.update(status=result['status'], elapsed_s=result['elapsed_s'],
                candidate_id=result.get('candidate_id'),
                approach_points=len(result.get('approach_joint_path', [])),
                descent_points=len(result.get('descent_joint_path', [])),
                lift_points=len(result.get('lift_joint_path', [])),
                attempted_reasons=[row.get('reason') for row in result.get('attempts', [])],
                lift_command_m=.05 if result['status'] == 'planned' else None)
        finally:
            model.close()
    return dict(schema_version=1, source='recorded_real_rgbd_and_network_offline_replay',
                static_source=str(static_run), candidate_source=str(candidate_run),
                three_frame_prediction=track_report, near_vertical_full_path=path_report,
                hardware_commands_sent=0, physical_grasp_verified=False,
                boundary='Recorded frames and historical robot geometry only; no live motion or grip evidence.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT/'runs/hardware_baseline_20261026'
    parser.add_argument('--static-run', type=Path,
        default=base/'web_grasp_20261027_123240_08f30815')
    parser.add_argument('--candidate-run', type=Path,
        default=base/'web_grasp_20261027_152218_14b9118c')
    parser.add_argument('--output', type=Path,
        default=ROOT/'runs/offline_predictive_replay_20261027/report.json')
    args = parser.parse_args()
    report = replay(args.static_run.resolve(), args.candidate_run.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
