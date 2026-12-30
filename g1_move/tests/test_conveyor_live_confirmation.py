"""Shared passive target observations, final original-frame input, no hardware."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_hardware_adapter import RealHardwareAdapter, Cancelled
from g1_move.conveyor_recognition_roi import normalize_settings
from g1_move.joints import UPPER_JOINTS, WAIST_JOINTS
from test_conveyor_hardware_adapter import FakeInference


class ClockCancel:
    def __init__(self, clock): self.clock, self.cancelled = clock, False
    def is_set(self): return self.cancelled
    def set(self): self.cancelled = True
    def wait(self, dt): self.clock.now += dt; return self.cancelled


@pytest.fixture
def live_confirmation(tmp_path, monkeypatch):
    from g1_move import conveyor_hardware_adapter as module
    from g1_move import conveyor_dynamic_vision
    root = tmp_path/'g1_move'
    (root/'config').mkdir(parents=True)
    (root/'config/hardware.json').write_text(json.dumps(dict(
        lift_reference_m=.15, lift_reference_source=dict(boot_id='board-boot'))))
    (root/'config/grasp_calibration.json').write_text(json.dumps(dict(
        T_torso_camera=np.eye(4).tolist(), camera_serial='camera')))
    urdf = tmp_path/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/ros_packages/g1_d_description/g1_d_ros.urdf'
    urdf.parent.mkdir(parents=True)
    urdf.write_text('<robot><joint name="torso" type="fixed"><parent link="AGV_link"/>'
                   '<child link="torso_link"/><origin xyz="0 0 0" rpy="0 0 0"/></joint></robot>')
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(conveyor_dynamic_vision, 'boot_clock_id', lambda: 'host-boot')
    roi = normalize_settings(dict(roi=None))
    def packet(seq, host, board, y):
        return dict(metadata=dict(source_session='session',camera_serial='camera',seq=seq,
            host_clock_id='host-boot',host_received_monotonic_s=host,board_received_monotonic_s=board),
            measurement=dict(status='ready',source_session='session',camera_serial='camera',seq=seq,
                sample_id=f'session:{seq}',object_color='yellow',recognition_roi=roi,target_camera_m=[.1,y,.7],width_m=.05))
    packets = [packet(10,100.01,1.,0.), packet(11,100.41,1.4,-.0056)]
    live = dict(board_clock_id='board-boot',positions=dict.fromkeys(UPPER_JOINTS,0.),
        waist_feedback_history_available=True,waist_feedback_history=[
            dict(received_monotonic_s=t,positions=dict.fromkeys(WAIST_JOINTS,0.)) for t in (1.,1.4,1.8)])
    class Board:
        def request(self,path):
            assert path == '/state/live'
            return deepcopy(live)
    adapter = RealHardwareAdapter(root,Board(),inference=FakeInference())
    calls=[]
    def observe(folder,cancel,object_color='auto'):
        calls.append(folder)
        request=dict(status='ready',source_session='session',camera_serial='camera',seq=12,
            snapshot_path=str(folder),observed_object_center_camera_m=[.1,-.0112,.7],
            object_width_m=.05,object_color=object_color,recognition_roi=roi,T_torso_camera=np.eye(4).tolist())
        (folder/'metadata.json').write_text(json.dumps(dict(board_received_monotonic_s=1.8)))
        (folder/'request.json').write_text(json.dumps(request))
        return dict(status='ready',request_path=str(folder/'request.json'))
    adapter._observe=observe
    cancel=ClockCancel(clock)
    def bind(items):
        remaining=iter(items)
        def reader():
            item=deepcopy(next(remaining,dict(metadata={},measurement=dict(status='error'))))
            clock.now=max(clock.now+.01,(item.get('metadata') or {}).get('host_received_monotonic_s',clock.now)+.01)
            return item
        adapter.bind_target_observation(reader)
    run=root/'attempt';run.mkdir()
    settings=dict(mode='manual',manual_speed_cm_s=1.4,manual_direction='robot_right')
    return SimpleNamespace(adapter=adapter,clock=clock,packets=packets,live=live,calls=calls,
        cancel=cancel,bind=bind,run=run,settings=settings,roi=roi,root=root)


def confirm(f):
    return f.adapter._confirm_live_target(f.run,f.cancel,lambda **_:None,f.settings)


@pytest.mark.parametrize('color', ['green', 'yellow'])
def test_shared_detection_locks_raw_network_input_to_selected_color(live_confirmation, color):
    f = live_confirmation
    for packet in f.packets:
        packet['measurement']['object_color'] = color
    f.bind(f.packets)
    result = confirm(f)
    assert json.loads(Path(result['request_path']).read_text())['object_color'] == color
    track = json.loads((f.run/'predictive_track.json').read_text())
    assert track['object_color'] == color
    assert len(f.calls) == 1


def test_shared_auto_yellow_on_green_retry_requests_dedicated_raw_path(live_confirmation):
    f = live_confirmation
    f.bind(f.packets)
    assert f.adapter._confirm_live_target(f.run, f.cancel, lambda **_: None, f.settings,
                                          locked_color='green') is None
    assert not f.calls


def test_two_shared_observations_prepare_only_the_final_rgbd(live_confirmation):
    f=live_confirmation;f.bind(f.packets)
    result=confirm(f)
    assert result['status']=='ready'
    assert f.calls==[f.run/'confirmation_03']
    track=json.loads((f.run/'predictive_track.json').read_text())
    assert track['confirmation']['observation_count']==3
    assert track['confirmation']['observation_span_s']==pytest.approx(.8)
    assert track['confirmation']['manual_speed_cm_s']==1.4
    assert track['confirmation']['direction']==[0.,-1.,0.]
    assert [s['seq'] for s in track['samples']]==[10,11,12]
    for index in (1,2):
        folder=f.run/f'light_observation_{index:02d}'
        request=json.loads((folder/'request.json').read_text())
        assert request['status']=='observed_only' and request['input_npz_path'] is None
        assert not list(folder.glob('*.png')) and not list(folder.glob('*.npz'))
    assert all(row['camera_pose_evidence']['board_clock_id']=='board-boot' for row in track['samples'])


def test_saved_rgbd_frame_that_expires_is_recaptured_once_without_losing_target(live_confirmation):
    f = live_confirmation
    original = f.adapter._observe
    def stale_once(folder, cancel, object_color):
        if not f.calls:
            f.calls.append(folder)
            return dict(status='waiting', reason_code='camera_capture_failed',
                        failure_stage='camera_consistency',
                        diagnostic_error='ValueError: source_frame_stale')
        return original(folder, cancel, object_color)
    f.adapter._observe = stale_once
    f.bind(f.packets)
    assert confirm(f)['status'] == 'ready'
    assert f.calls == [f.run/'confirmation_03', f.run/'confirmation_03_capture_retry']
    failure = json.loads((f.calls[0]/'capture_failure.json').read_text())
    assert failure['diagnostic_error'] == 'ValueError: source_frame_stale'
    track = json.loads((f.run/'predictive_track.json').read_text())
    assert [sample['seq'] for sample in track['samples']] == [10, 11, 12]


def test_detection_failure_does_not_retry_a_new_rgbd_frame(live_confirmation):
    f = live_confirmation
    def no_target(folder, cancel, object_color):
        f.calls.append(folder)
        return dict(status='waiting', reason_code='target_not_visible',
                    diagnostic_error='target_not_visible')
    f.adapter._observe = no_target
    f.bind(f.packets)
    assert confirm(f) is None
    assert f.calls == [f.run/'confirmation_03']
    assert not (f.run/'predictive_track.json').exists()


def test_duplicate_frame_is_not_a_second_observation(live_confirmation):
    f=live_confirmation;f.bind([f.packets[0],f.packets[0],f.packets[1]])
    assert confirm(f)['status']=='ready'
    assert len(f.calls)==1


def test_expired_duplicate_does_not_erase_accepted_observation(live_confirmation):
    f=live_confirmation
    second=deepcopy(f.packets[1])
    second['metadata']['host_received_monotonic_s']=100.85
    repeated=dict(metadata=deepcopy(f.packets[0]['metadata']),
        measurement=dict(status='error',reason='source_frame_stale'),error='source_frame_stale')
    items=iter([(100.02,f.packets[0]),(100.76,repeated),(100.86,second)])
    def reader():
        at,packet=next(items,(f.clock.now+.05,dict(metadata={},measurement=dict(status='error'))))
        f.clock.now=at
        return deepcopy(packet)
    f.adapter.bind_target_observation(reader)
    assert confirm(f)['status']=='ready'
    assert f.calls==[f.run/'confirmation_03']
    track=json.loads((f.run/'predictive_track.json').read_text())
    assert [sample['seq'] for sample in track['samples']]==[10,11,12]
    assert track['confirmation']['observation_span_s']==pytest.approx(.8)


@pytest.mark.parametrize('invalid',['new_stale','new_waiting','different_host','different_session'])
def test_new_or_unrelated_invalid_packet_still_breaks_confirmation(live_confirmation,invalid):
    f=live_confirmation
    bad=deepcopy(f.packets[0])
    bad['metadata']['seq']=bad['measurement']['seq']=11
    bad['measurement']['sample_id']='session:11'
    bad['metadata']['board_received_monotonic_s']=1.2
    bad['metadata']['host_received_monotonic_s']=100.2
    now=100.21
    if invalid=='new_stale': now=100.95
    if invalid=='new_waiting': bad['measurement']['status']='waiting'
    if invalid=='different_host':
        bad['metadata']['seq']=bad['measurement']['seq']=10
        bad['metadata']['host_clock_id']='another-host-boot'
    if invalid=='different_session':
        bad['metadata']['seq']=bad['measurement']['seq']=10
        bad['metadata']['source_session']=bad['measurement']['source_session']='another-session'
    fresh=deepcopy(f.packets[1])
    fresh['metadata']['seq']=fresh['measurement']['seq']=12
    fresh['measurement']['sample_id']='session:12'
    fresh['metadata']['host_received_monotonic_s']=101.
    items=iter([(100.02,f.packets[0]),(now,bad),(101.01,fresh)])
    def reader():
        at,packet=next(items,(f.clock.now+.05,dict(metadata={},measurement=dict(status='error'))))
        f.clock.now=at
        return deepcopy(packet)
    f.adapter.bind_target_observation(reader)
    assert confirm(f) is None and f.calls==[]


@pytest.mark.parametrize('change',['stale','pre_step','roi','measurement_seq','session','host_clock','waiting','nonfinite','short_span'])
def test_invalid_light_samples_cannot_make_a_confirmed_network_request(live_confirmation,change):
    f=live_confirmation;items=deepcopy(f.packets)
    if change=='stale':items[0]['metadata']['host_received_monotonic_s']=98.
    if change=='pre_step':items[0]['metadata']['host_received_monotonic_s']=99.9
    if change=='roi':items[1]['measurement']['recognition_roi']['revision']=1
    if change=='measurement_seq':items[1]['measurement']['seq']=99
    if change=='session':
        items[1]['metadata']['source_session']=items[1]['measurement']['source_session']='other'
        items[1]['measurement']['sample_id']='other:11'
    if change=='host_clock':items[1]['metadata']['host_clock_id']='old-boot'
    if change=='waiting':items[1]['measurement']['status']='waiting'
    if change=='nonfinite':items[1]['measurement']['target_camera_m'][0]=float('nan')
    if change=='short_span':items[1]['metadata']['board_received_monotonic_s']=1.2
    f.bind(items)
    assert confirm(f) is None
    assert f.calls==[] and not (f.run/'predictive_track.json').exists()


def test_new_step_cannot_reuse_previous_step_packets(live_confirmation):
    f=live_confirmation;f.bind(f.packets)
    assert confirm(f)['status']=='ready'
    f.clock.now=101.;f.calls.clear();f.run=f.root/'next-attempt';f.run.mkdir();f.bind(f.packets)
    assert confirm(f) is None and f.calls==[]


def test_frame_without_matching_waist_history_cannot_prepare(live_confirmation):
    f=live_confirmation;f.live['waist_feedback_history']=[];f.bind(f.packets)
    assert confirm(f) is None and f.calls==[]


def test_rebooted_waist_cannot_use_previous_height_reference(live_confirmation):
    f=live_confirmation;f.live['board_clock_id']='another-boot';f.bind(f.packets)
    with pytest.raises(ValueError,match='boot'):confirm(f)
    assert f.calls==[]


def test_roi_change_on_final_raw_frame_cannot_finish_confirmation(live_confirmation):
    f=live_confirmation;original=f.adapter._observe
    def observe(*args):
        result=original(*args);path=Path(result['request_path']);request=json.loads(path.read_text())
        request['recognition_roi']['revision']=1;path.write_text(json.dumps(request));return result
    f.adapter._observe=observe;f.bind(f.packets)
    assert confirm(f) is None and len(f.calls)==1
    assert not (f.run/'predictive_track.json').exists()


def test_cancel_during_shared_read_prevents_final_capture(live_confirmation):
    f=live_confirmation
    def reader():f.cancel.set();return f.packets[0]
    f.adapter.bind_target_observation(reader)
    with pytest.raises(Cancelled):confirm(f)
    assert f.calls==[]
