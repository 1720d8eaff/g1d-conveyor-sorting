"""Historical coordinates and labels cannot become live grasp calibration."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1]/'tools/replay_conveyor_grasp_consistency.py'
spec = importlib.util.spec_from_file_location('grasp_consistency_replay', SOURCE)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def saved_run(tmp_path):
    run = tmp_path/'run_A'
    observation = run/'observation_0001'
    confirmation = observation/'confirmation_03'
    capture = confirmation/'capture'
    identity = dict(source_session='session', camera_serial='camera', seq=123)
    camera = np.eye(4); camera[:3, 3] = [0., .2, 0.]
    torso = np.eye(4); torso[:3, 3] = [1., 0., 0.]
    geometry = dict(**identity, status='available', geometric_center_camera_m=[.11, .22, .275],
                    diagnostic_only=True, execution_allowed=False)
    request = dict(**identity, status='ready', input_npz_path=str(confirmation/'input.npz'),
        snapshot_path=str(capture), observed_object_center_camera_m=[.1, .2, .3],
        T_torso_camera=camera.tolist(), input_points=1800, target_region_points=300,
        observed_object_position_definition='visible_centroid',
        region_observation=dict(cube_geometry_shadow=geometry))
    target = dict(**identity, request_path=str(confirmation/'request.json'),
        selected_candidate=dict(id=1), planning_candidates=[dict(id=1, rank=2.), dict(id=2, rank=1.)])
    raw = np.eye(4); raw[:3, 3] = [.1, .2, .3]
    network = dict(input_metadata=identity, candidates=[dict(id=1, score=.9, T_camera_grasp=raw.tolist()),
        dict(id=2, score=.8, T_camera_grasp=raw.tolist())])
    fixed = dict(profile=dict(frame_id='AGV_link'), grasp_bias=dict(total_offset_agv_m=[0., 0., 0.]),
        candidates=[dict(id=1, position_m=[1.13, .4, .5], rotation=np.eye(3).tolist()),
                    dict(id=2, position_m=[1.12, .39, .5], rotation=np.eye(3).tolist())])
    track = dict(samples=[dict(**identity, T_base_torso_at_frame=torso.tolist())],
                 confirmation=dict(direction=[0., -1., 0.]))
    for path, data in ((confirmation/'request.json', request), (capture/'metadata.json', identity),
                       (observation/'real_target.json', target), (observation/'network.json', network),
                       (observation/'predictive_track.json', track),
                       (observation/'motion/taught_grasp_height_applied.json', fixed)):
        write(path, data)
    events = [dict(event='trajectory_locked', at_monotonic_s=1.,
                   intercept=dict(candidate_id=2, planned_tcp_agv_m=[1.12, .39, .5], planned_center_m=[1.1, .4, .3])),
              dict(event='close_sent', at_monotonic_s=2.),
              dict(event='grasp_stage_changed', stage='completed', at_monotonic_s=3.)]
    (observation/'motion/dynamic_events.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in events))
    return run, observation, confirmation


def test_saved_fixed_pose_offsets_use_exact_frame_transform_and_actual_close_candidate(tmp_path):
    run, _, _ = saved_run(tmp_path)
    report = replay.replay_runs([run])
    row = report['observations'][0]
    candidate = next(item for item in row['candidates'] if item['id'] == 2)
    assert row['same_frame_identity_verified']
    assert row['visible_centroid_agv_m'] == pytest.approx([1.1, .4, .3])
    assert candidate['tcp_minus_visible_centroid']['agv_mm'] == pytest.approx([20., -10., 200.])
    assert candidate['tcp_minus_visible_centroid']['along_belt_mm'] == pytest.approx(10.)
    assert candidate['tcp_minus_geometry_center']['agv_mm'] == pytest.approx([10., -30., 225.])
    assert row['network_selected_candidate_id'] == 1
    assert candidate['close_command_used_this_candidate'] is True
    assert row['attempts'][0]['close_command_candidate_id'] == 2
    assert row['target_region_point_count'] == 300 and row['planning_candidate_count'] == 2
    assert report['active_calibration_written'] is False and report['hardware_commands_sent'] == 0


def test_completed_logs_do_not_infer_success_and_explicit_label_only_attaches_to_close(tmp_path):
    run, observation, _ = saved_run(tmp_path)
    unknown = replay.replay_runs([run])['observations'][0]['attempts'][0]
    assert unknown['execution_completed'] is True and unknown['physical_outcome'] == 'unknown'
    labeled = replay.replay_runs([run], {run.name: dict(outcome='success', note='operator saw object lifted')})
    assert labeled['observations'][0]['attempts'][0]['physical_outcome'] == 'success'
    assert 'operator saw object lifted' in replay.format_text(labeled)
    event_path = observation/'motion/dynamic_events.jsonl'
    event_path.write_text('\n'.join(line for line in event_path.read_text().splitlines() if 'close_sent' not in line)+'\n')
    no_close = replay.replay_runs([run], {run.name: 'success'})['observations'][0]
    assert no_close['attempts'][0]['physical_outcome'] == 'unknown'
    assert not any(row['close_command_used_this_candidate'] for row in no_close['candidates'])


@pytest.mark.parametrize('artifact', ['capture', 'network', 'track'])
def test_missing_or_mismatched_frame_identity_never_joins_nearby_frames(tmp_path, artifact):
    run, observation, confirmation = saved_run(tmp_path)
    if artifact == 'capture':
        path = confirmation/'capture/metadata.json'
        data = json.loads(path.read_text()); data.pop('seq')
    elif artifact == 'network':
        path = observation/'network.json'
        data = json.loads(path.read_text()); data['input_metadata']['seq'] += 1
    else:
        path = observation/'predictive_track.json'
        data = json.loads(path.read_text()); data['samples'][0]['seq'] += 1
    write(path, data)
    row = replay.replay_runs([run])['observations'][0]
    assert row['visible_centroid_agv_m'] is None
    assert all(item['tcp_minus_visible_centroid'] is None for item in row['candidates'])
    assert row['warnings']


def test_failed_geometry_stays_unavailable_and_does_not_substitute_visible_centroid(tmp_path):
    run, _, confirmation = saved_run(tmp_path)
    path = confirmation/'request.json'
    request = json.loads(path.read_text())
    request['region_observation']['cube_geometry_shadow'].update(status='unavailable',
        reason='cube_shadow_fit_unavailable', diagnostic_error='ValueError: top face is incomplete',
        geometric_center_camera_m=None)
    write(path, request)
    row = replay.replay_runs([run])['observations'][0]
    assert row['cube_geometry']['diagnostic_error'] == 'ValueError: top face is incomplete'
    assert row['geometric_center_agv_m'] is None
    assert all(item['tcp_minus_geometry_center'] is None for item in row['candidates'])
    assert all(item['tcp_minus_visible_centroid'] is not None for item in row['candidates'])


def test_missing_geometry_identity_is_unavailable_not_inherited_from_request(tmp_path):
    run, _, confirmation = saved_run(tmp_path)
    path = confirmation/'request.json'
    request = json.loads(path.read_text())
    request['region_observation']['cube_geometry_shadow'].pop('seq')
    write(path, request)
    row = replay.replay_runs([run])['observations'][0]
    assert row['geometric_center_camera_m'] is None
    assert row['cube_geometry']['reason'] == 'saved_geometry_identity_missing_or_mismatch'


def test_default_replay_reads_only_saved_inputs_and_writes_report_outside_source(tmp_path):
    run, _, _ = saved_run(tmp_path)
    before = {str(path): path.read_bytes() for path in run.rglob('*') if path.is_file()}
    output = tmp_path/'report.json'
    assert replay.main([str(run), '--output', str(output)]) == 0
    report = json.loads(output.read_text())
    assert report['network_inference_performed'] is False
    assert report['observations'][0]['recomputed_geometry'] is None
    assert before == {str(path): path.read_bytes() for path in run.rglob('*') if path.is_file()}
    with pytest.raises(SystemExit):
        replay.main([str(run), '--output', str(run/'report.json')])
    with pytest.raises(SystemExit):
        replay.main([str(run), '--output', str(output)])


def test_optional_geometry_recompute_keeps_original_and_uses_historical_roi(tmp_path, monkeypatch):
    run, _, confirmation = saved_run(tmp_path)
    request_path = confirmation/'request.json'
    request = json.loads(request_path.read_text())
    request['recognition_roi'] = dict(roi=[1, 2, 30, 40])
    write(request_path, request)
    calls = []

    def observe(capture, **kwargs):
        calls.append((capture, kwargs))
        return dict(source_session='session', camera_serial='camera', seq=123, status='ready',
            target_camera_m=[.1, .2, .3], region_observation=dict(cube_geometry_shadow=dict(
                status='unavailable', reason='replayed_fit_failed')))

    monkeypatch.setitem(sys.modules, 'g1_move.conveyor_real_anygrasp',
                        SimpleNamespace(_read_target_region=observe))
    row = replay.replay_runs([run], recompute_geometry=True)['observations'][0]
    assert calls == [(confirmation/'capture', dict(color='yellow', placement_roi=[1, 2, 30, 40], live_fast=True))]
    assert row['cube_geometry']['status'] == 'available'
    assert row['recomputed_geometry']['geometry']['status'] == 'unavailable'
    assert row['recomputed_geometry']['original_geometry_unchanged'] is True
