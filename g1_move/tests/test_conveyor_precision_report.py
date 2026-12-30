"""Reports preserve physical evidence boundaries and observation identity."""
import json

import pytest

from g1_move.conveyor_precision_report import compare_runs, format_text, summarize_attempt


def save_attempt(run, name, events):
    path = run/name/'motion'/'dynamic_events.jsonl'
    path.parent.mkdir(parents=True)
    path.write_text('\n'.join(json.dumps(row) for row in events)+'\n')
    return path


def event(kind, timestamp, **fields):
    return dict(event=kind, at_monotonic_s=timestamp, **fields)


def closing_events():
    return [
        event('planning_vision_update', 99., source_board_s=10., seq=1),
        event('trajectory_locked', 100., source_board_s=10., observation_age_s=.2,
              center_agv_m=[.4,.2,.8], velocity_agv_m_s=[0.,-.015,0.],
              intercept=dict(candidate_id=12, speed_source='visual',
                  planned_tcp_agv_m=[.39,.13,.815], planned_center_m=[.4,.12,.8])),
        event('tracking_sample', 100.5, stage='descending', control_period_s=.2,
              proposal_elapsed_s=.08, command_elapsed_s=.01),
        event('close_sent', 115., close_precommand_board_sample_s=25.,
              measured_tcp_agv_m=[.391,.129,.816], planned_grasp_tcp_agv_m=[.39,.13,.815]),
        event('close_first_finger_motion', 115.2, finger_motion_feedback_board_s=25.15,
              close_ack_to_finger_motion_s=.1),
        event('close_lift_started', 115.4, board_sample_s=25.4,
              measured_tcp_agv_m=[.39,.124,.815], locked_tcp_agv_m=[.39,.124,.815]),
        event('grasp_stage_changed', 118., stage='completed'),
    ]


def test_completed_does_not_mean_physical_success_and_errors_are_prediction_only(tmp_path):
    path = save_attempt(tmp_path, 'observation_0001', closing_events())
    before = path.read_bytes()
    report = compare_runs([tmp_path])
    row, = report['attempts']
    assert row['execution_completed'] is True
    assert row['physical_outcome'] == 'unknown'
    assert report['physical_outcomes_inferred_from_execution'] is False
    error = row['tcp_relative_to_prediction']['at_close']
    assert error['along_mm'] == pytest.approx(1.)
    assert error['cross_mm'] == pytest.approx(1.)
    assert error['vertical_mm'] == pytest.approx(1.)
    assert error['actual_object_measured'] is False
    assert 'not_actual_object' in error['reference']
    assert row['candidate']['offset_agv_mm'] == pytest.approx([-10.,10.,15.])
    assert row['candidate']['actual_object_or_contact_center_measured'] is False
    assert 'not_contact_center' in row['candidate']['reference']
    assert row['timing']['lock_to_close_host_s'] == 15.
    assert row['timing']['last_planning_observation_to_close_board_s'] == 15.
    assert row['timing']['close_precommand_to_finger_motion_board_s'] == pytest.approx(.15)
    assert row['control_timing_ms']['proposal_elapsed_s']['p95'] == 80.
    assert path.read_bytes() == before


def test_missing_fields_and_no_close_are_unknown(tmp_path):
    save_attempt(tmp_path, 'observation_0001', [event('grasp_stage_changed', 1., stage='completed')])
    row, = compare_runs([tmp_path], {tmp_path.name:'success'})['attempts']
    assert row['physical_outcome'] == 'unknown'
    assert row['run_outcome_annotation']['outcome'] == 'success'
    assert row['close_command_sent'] is False
    assert row['timing']['lock_to_close_host_s'] is None
    assert row['candidate']['offset_agv_mm'] is None
    assert row['control_timing_ms']['proposal_elapsed_s']['count'] == 0
    assert row['vision']['paired_frames'] is None
    assert row['vision']['observation_covers_close'] is None
    assert row['vision']['last_observation_age_at_close_s'] is None
    assert row['vision']['precision_shadow_sampler']['rejected_frame_count'] is None
    assert '未知' in format_text({'attempts':[row]})


def test_unique_close_gets_run_label_only_in_its_actual_observation(tmp_path):
    save_attempt(tmp_path, 'observation_0001', [event('planning_finished', 1., status='search_failed')])
    save_attempt(tmp_path, 'observation_0002', closing_events())
    rows = compare_runs([tmp_path], {tmp_path.name: 'success'})['attempts']
    assert [row['physical_outcome'] for row in rows] == ['unknown', 'success']
    assert rows[1]['attempt_id'] == 'observation_0002/motion'
    assert rows[1]['outcome_source'] == 'explicit_user_annotation'


def test_multiple_close_attempts_require_explicit_label_binding(tmp_path):
    for name in ('observation_0001', 'observation_0002'):
        save_attempt(tmp_path, name, closing_events())
    report = compare_runs([tmp_path], {tmp_path.name: 'success'})
    assert [row['physical_outcome'] for row in report['attempts']] == ['unknown','unknown']
    assert all(row['run_outcome_annotation']['outcome']=='success' for row in report['attempts'])
    explicit = {tmp_path.name: {'outcome':'success', 'attempt_id':'observation_0002/motion'},
                tmp_path.name+'/observation_0001/motion':'failure'}
    assert [row['physical_outcome'] for row in compare_runs([tmp_path],explicit)['attempts']] == ['failure','success']


def test_multiple_close_in_one_file_is_not_collapsed(tmp_path):
    first = closing_events()
    second = [{**row, 'at_monotonic_s':row['at_monotonic_s']+100.} for row in closing_events()]
    save_attempt(tmp_path, 'observation_0001', first+second)
    rows = compare_runs([tmp_path], {tmp_path.name:'failure'})['attempts']
    assert len(rows)==2
    assert [row['attempt_id'] for row in rows] == ['observation_0001/motion#close_1','observation_0001/motion#close_2']
    assert [row['timing']['lock_to_close_host_s'] for row in rows] == [15.,15.]
    assert all(row['physical_outcome']=='unknown' for row in rows)


def test_repeated_close_without_new_lock_does_not_inherit_previous_completion(tmp_path):
    save_attempt(tmp_path,'observation_0001',closing_events()+[event('close_sent',119.)])
    rows=summarize_attempt(tmp_path)
    assert len(rows)==2
    assert rows[0]['execution_completed'] is True
    assert rows[1]['execution_completed'] is False
    assert rows[1]['timing']['lift_started']['event'] is None
    assert rows[1]['timing']['lock_to_close_host_s']==19.


def test_corrupt_line_nonfinite_fields_and_clock_domains_are_not_guessed(tmp_path):
    path = save_attempt(tmp_path, 'observation_0001', [
        event('trajectory_locked', 100., source_board_s=500.),
        event('close_sent', 99., close_precommand_board_sample_s=499.,
              moving_along_error_m=.123, measured_tcp_agv_m=[float('nan'),0,0])])
    with path.open('a') as stream:
        stream.write('{bad\n')
    row, = summarize_attempt(tmp_path)
    assert row['timing']['lock_to_close_host_s'] is None
    assert row['timing']['last_planning_observation_to_close_board_s'] is None
    assert row['tcp_relative_to_prediction']['at_close']['along_mm'] is None
    assert row['warnings']
    json.dumps(row, allow_nan=False)


def test_recorded_same_frame_input_fallback_and_legacy_lift_sample(tmp_path):
    values = closing_events()
    values[1]['intercept'] = dict(candidate_id=12)
    values = [row for row in values if row['event'] not in ('close_lift_started','close_first_finger_motion')]
    values.insert(-1,event('grasp_stage_changed',115.5,stage='lifting'))
    values.insert(-1,event('tracking_sample',115.51,stage='lifting',
                          measured_tcp_agv_m=[.39,.12,.815],predicted_tcp_agv_m=[.39,.121,.815]))
    path=save_attempt(tmp_path,'observation_0001',values)
    (path.parent/'planning_input_2.json').write_text(json.dumps(dict(
        candidates=[dict(id=12,position_m=[.39,.13,.815])],
        source_observation=dict(latest_center_m=[.4,.2,.8],latest_timestamp_s=10.),
        velocity_m_s=[0.,-.01,0.],planned_arrival_board_s=18.)))
    row,=summarize_attempt(tmp_path)
    assert row['candidate']['offset_agv_mm']==pytest.approx([-10.,10.,15.])
    assert row['timing']['first_finger_motion']['event'] is None
    assert row['timing']['lift_started']['source']=='stage_change_not_exact_command_or_contact_time'
    assert row['tcp_relative_to_prediction']['at_lift_or_first_lifting_sample']['along_mm']==pytest.approx(1.)


def test_invalid_outcome_is_rejected(tmp_path):
    with pytest.raises(ValueError,match='Outcomes'):
        compare_runs([tmp_path],{tmp_path.name:'completed'})


def test_new_sampler_summary_is_distinct_from_legacy_and_never_reads_raw_frames(tmp_path,monkeypatch):
    values=closing_events()
    values[1]['precision_shadow_mode']='asynchronous_recording_only'
    sampler=dict(buffered_frame_count=6,captured_frame_count=8,overwritten_frame_count=2,
                 rejected_frame_count=3,worker_still_running=False,finish_join_timeout_s=.2,
                 reasons={'frame_not_fresh':3})
    values.append(event('precision_shadow_recorded',119.,paired_frames=6,
        observation_covers_close=True,last_observation_age_at_close_s=.25,
        geometry_anchor_available=False,sampler=sampler))
    path=save_attempt(tmp_path,'observation_0001',values)
    small_report=dict(close_precommand_board_sample_s=25.,observation_covers_close=True,
        last_observation_age_at_close_s=.25,geometry_anchor_available=False,
        sampler=sampler,observations=[{}]*6)
    (path.parent/'precision_shadow_report.json').write_text(json.dumps(small_report))
    raw=path.parent/'precision_shadow_frames.jsonl'
    raw.write_text('raw evidence must not be read')
    original_open=type(raw).open
    def protected_open(self,*args,**kwargs):
        if self.name=='precision_shadow_frames.jsonl':
            raise AssertionError('raw frames were read')
        return original_open(self,*args,**kwargs)
    monkeypatch.setattr(type(raw),'open',protected_open)
    row,=summarize_attempt(tmp_path)
    vision=row['vision']
    assert vision['legacy_online_visual_events']==0
    assert vision['paired_frames']==6
    assert vision['precision_shadow_mode']=='asynchronous_recording_only'
    assert vision['precision_shadow_summary_source']=='report_and_event'
    assert vision['observation_covers_close'] is True
    assert vision['last_observation_age_at_close_s']==.25
    assert vision['geometry_anchor_available'] is False
    assert vision['precision_shadow_sampler']['overwritten_frame_count']==2
    assert vision['precision_shadow_sampler']['rejected_frame_count']==3
    assert vision['precision_shadow_sampler']['worker_still_running'] is False
    assert '末次有效观测距闭手=0.25 s' in format_text({'attempts':[row]})
    assert '闭手前视觉覆盖=有' in format_text({'attempts':[row]})


def test_new_sampler_event_only_and_report_only_remain_usable(tmp_path):
    values=closing_events()+[event('precision_shadow_recorded',119.,paired_frames=0,
        observation_covers_close=False,geometry_anchor_available=False,
        sampler=dict(worker_still_running=True,finish_join_timeout_s=.2))]
    save_attempt(tmp_path,'observation_0001',values)
    second=save_attempt(tmp_path,'observation_0002',closing_events())
    (second.parent/'precision_shadow_report.json').write_text(json.dumps(dict(
        close_precommand_board_sample_s=25.,observation_covers_close=True,
        last_observation_age_at_close_s=.3,geometry_anchor_available=True,
        sampler=dict(buffered_frame_count=7))))
    first,second=summarize_attempt(tmp_path)
    assert first['vision']['precision_shadow_summary_source']=='event_only'
    assert first['vision']['paired_frames']==0
    assert first['vision']['observation_covers_close'] is False
    assert first['vision']['precision_shadow_sampler']['worker_still_running'] is True
    assert second['vision']['precision_shadow_summary_source']=='report_only'
    assert second['vision']['paired_frames']==7
    assert second['vision']['last_observation_age_at_close_s']==.3


def test_other_close_shadow_report_not_attached(tmp_path):
    path=save_attempt(tmp_path,'observation_0001',closing_events())
    (path.parent/'precision_shadow_report.json').write_text(json.dumps(dict(
        close_precommand_board_sample_s=999.,observation_covers_close=True,
        last_observation_age_at_close_s=.1,sampler=dict(buffered_frame_count=6))))
    row,=summarize_attempt(tmp_path)
    assert row['vision']['paired_frames'] is None
    assert row['vision']['observation_covers_close'] is None
    assert row['vision']['precision_shadow_summary_source'] is None
    assert any('mismatched' in warning for warning in row['warnings'])
