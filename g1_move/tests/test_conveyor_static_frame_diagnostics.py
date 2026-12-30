"""Static high-hold pose evidence through fake board reads and local URDF FK."""
from copy import deepcopy
import json
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_hardware_adapter import RealHardwareAdapter, Cancelled
from g1_move.joints import UPPER_JOINTS, WAIST_JOINTS
from test_conveyor_hardware_adapter import FakeInference
from test_conveyor_candidate_consistency_adapter import make_adapter, NoSleepCancel
from test_conveyor_live_confirmation import live_confirmation
from test_conveyor_static_alignment_adapter import STATIC, HELD


def static_fixture(tmp_path, *, diagnostic_state=None, metadata_change=None, cancel=None):
    root = tmp_path/'g1_move'
    (root/'config').mkdir(parents=True)
    (root/'config/hardware.json').write_text(json.dumps(dict(
        lift_reference_m=.15, lift_reference_source=dict(boot_id='boot'))))
    urdf = tmp_path/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/ros_packages/g1_d_description/g1_d_ros.urdf'
    urdf.parent.mkdir(parents=True)
    urdf.write_text('<robot><joint name="torso_Joint" type="revolute">'
        '<parent link="AGV_link"/><child link="torso_link"/>'
        '<origin xyz="0 0 0.5" rpy="0 0 0"/><axis xyz="0 0 1"/>'
        '<limit lower="-3" upper="3"/></joint></robot>')
    calls = []
    held = dict(board_clock_id='boot', positions=dict.fromkeys(UPPER_JOINTS, 0.))
    held['positions']['torso_Joint'] = .3
    class Board:
        def request(self, path):
            assert path == '/state/live', 'diagnostics must never submit a command'
            calls.append(path)
            if len(calls) == 1:
                return deepcopy(held)
            index = len(calls)-2
            stamp = 1.+index*.2
            state = deepcopy(held)
            state['positions']['torso_Joint'] = .7
            state.update(waist_feedback_history_available=True,
                waist_feedback_history=[dict(received_monotonic_s=stamp+shift,
                    positions={**dict.fromkeys(WAIST_JOINTS, 0.),
                               'torso_Joint': .02*(index+1)+shift/2})
                    for shift in (-.02, .02)])
            if diagnostic_state is not None:
                return diagnostic_state(state)
            return state
    adapter = RealHardwareAdapter(root, Board(), inference=FakeInference())
    samples = []
    for index in range(3):
        seq = 10+index
        folder = root/f'frame_{seq}'
        folder.mkdir()
        identity = dict(source_session='session', camera_serial='camera', seq=seq)
        metadata = {**identity, 'board_received_monotonic_s': 1.+index*.2}
        if metadata_change:
            metadata.update(metadata_change)
        (folder/'metadata.json').write_text(json.dumps(metadata))
        path = folder/'request.json'
        path.write_text(json.dumps(dict(**identity, snapshot_path=str(folder),
            observed_object_center_camera_m=[.4, .1, .2], T_torso_camera=np.eye(4).tolist())))
        samples.append(dict(status='ready', request_path=str(path)))
    remaining = iter(samples[1:])
    adapter._observe = lambda *_: next(remaining)
    run = root/'observation'
    run.mkdir()
    return SimpleNamespace(adapter=adapter, run=run, samples=samples, calls=calls,
                           cancel=cancel or Event())


def confirm(f, **kwargs):
    value = f.adapter._confirm_predictive_target(f.samples[0], f.run, f.cancel,
                                                lambda **_: None, STATIC, **kwargs)
    artifact = json.loads((f.run/'predictive_track.json').read_text())
    return value, artifact


def test_ordinary_static_confirmation_has_no_extra_reads_or_new_pose_fields(tmp_path):
    f = static_fixture(tmp_path, diagnostic_state=lambda _: pytest.fail('extra board read'))
    result, track = confirm(f)
    assert result == f.samples[-1] and track['confirmation']['ready'] is True
    assert f.calls == ['/state/live']
    assert all('diagnostic_frame_pose' not in row and 'T_base_torso_at_frame' not in row
               for row in track['samples'])


def test_static_high_hold_saves_frame_matched_diagnostics_without_changing_active_centers(tmp_path):
    f = static_fixture(tmp_path)
    result, track = confirm(f, capture_static_diagnostics=True)
    assert result == f.samples[-1] and track['confirmation']['ready'] is True
    assert f.calls == ['/state/live']*4
    held_rotation = np.array([[np.cos(.3), -np.sin(.3), 0.],
                              [np.sin(.3), np.cos(.3), 0.], [0., 0., 1.]])
    for index, row in enumerate(track['samples']):
        np.testing.assert_allclose(row['center_agv_m'],
            held_rotation@np.array([.4, .1, .2])+[0., 0., .5])
        assert 'T_base_torso_at_frame' not in row, 'static active mapping must not be relabelled'
        evidence = row['diagnostic_frame_pose']
        assert evidence['status'] == 'available' and evidence['same_frame_bound'] is True
        assert evidence['applied_to_motion'] is False
        assert evidence['active_mapping'] == 'held_torso_snapshot'
        assert (evidence['source_session'], evidence['camera_serial'], evidence['seq']) == ('session', 'camera', 10+index)
        assert evidence['time_semantics'] == 'board_receipt_not_exposure'
        assert evidence['camera_pose_evidence']['method'] == 'interpolated_measured_receipts'
        assert evidence['camera_pose_evidence']['board_clock_id'] == 'boot'
        assert evidence['camera_pose_evidence']['same_frame_bound'] is True
        assert evidence['camera_pose_evidence']['seq'] == row['seq']
        transform = np.asarray(evidence['T_base_torso_at_frame'])
        assert np.arctan2(transform[1, 0], transform[0, 0]) == pytest.approx(.02*(index+1))
        assert evidence['source_board_s'] == pytest.approx(1.+index*.2)


@pytest.mark.parametrize('fault', ['missing_history', 'outside_history', 'clock_changed', 'request_error'])
def test_optional_static_diagnostic_failure_never_rejects_existing_confirmation(tmp_path, fault):
    def broken(state):
        if fault == 'missing_history':
            state['waist_feedback_history_available'] = False
        elif fault == 'outside_history':
            for row in state['waist_feedback_history']:
                row['received_monotonic_s'] += 10.
        elif fault == 'clock_changed':
            state['board_clock_id'] = 'new-boot'
        else:
            raise RuntimeError('optional state unavailable')
        return state
    f = static_fixture(tmp_path, diagnostic_state=broken)
    result, track = confirm(f, capture_static_diagnostics=True)
    assert result == f.samples[-1] and track['confirmation']['ready'] is True
    for row in track['samples']:
        evidence = row['diagnostic_frame_pose']
        assert evidence['status'] == 'unavailable' and not evidence['same_frame_bound']
        assert not evidence['applied_to_motion'] and evidence['reason']
        assert 'T_base_torso_at_frame' not in evidence


@pytest.mark.parametrize('change', [{'source_session': 'other'}, {'camera_serial': 'other'},
                                   {'seq': True}, {'seq': 10.0}])
def test_diagnostic_requires_complete_same_frame_identity_without_breaking_baseline(tmp_path, change):
    f = static_fixture(tmp_path, metadata_change=change)
    result, track = confirm(f, capture_static_diagnostics=True)
    assert result == f.samples[-1] and f.calls == ['/state/live']
    assert all(row['diagnostic_frame_pose']['status'] == 'unavailable' for row in track['samples'])


def test_cancel_during_optional_read_is_not_swallowed_as_unavailable(tmp_path):
    cancel = Event()
    def cancelled(state):
        cancel.set()
        return state
    f = static_fixture(tmp_path, diagnostic_state=cancelled, cancel=cancel)
    with pytest.raises(Cancelled):
        confirm(f, capture_static_diagnostics=True)
    assert len(f.calls) == 2
    assert not (f.run/'predictive_track.json').exists()


def test_actual_confirmation_output_reaches_cube_preview_with_paired_pose(tmp_path, monkeypatch):
    from g1_move import conveyor_cube_anchor_session as session
    f = static_fixture(tmp_path)
    confirmed, track = confirm(f, capture_static_diagnostics=True)
    request = json.loads(open(confirmed['request_path']).read())
    target = {key: request[key] for key in ('source_session', 'camera_serial', 'seq')}
    active_held_pose = np.eye(4).tolist()
    before = deepcopy(track)
    captured = []
    def builder(*args, **kwargs):
        captured.append(kwargs)
        return dict(status='available', applied_to_motion=False)
    monkeypatch.setattr(session, 'build_cube_anchor_preview', builder)
    result = session.confirmed_cube_anchor_preview(target, request, track,
        candidates=[dict(id=0)], T_agv_torso=active_held_pose)
    assert result['status'] == 'available' and result['applied_to_motion'] is False
    assert len(captured) == 1
    assert captured[0]['T_agv_torso'] == track['samples'][-1]['diagnostic_frame_pose']['T_base_torso_at_frame']
    assert captured[0]['candidate_T_agv_torso'] == active_held_pose
    assert captured[0]['transform_evidence']['seq'] == request['seq']
    assert track == before


@pytest.mark.parametrize('static_only', [False, True])
@pytest.mark.parametrize('lightweight', [False, True])
def test_grasp_only_passes_extra_capture_flag_for_explicit_high_hold(tmp_path, monkeypatch, static_only, lightweight):
    adapter, _, _ = make_adapter(tmp_path, monkeypatch, ['good'], results=[HELD] if static_only else None)
    received = []
    if lightweight:
        adapter._target_packet_reader = lambda: None
        def live(run, cancel, progress, motion, **kwargs):
            received.append(kwargs)
            return adapter._observe(run, cancel)
        adapter._confirm_live_target = live
    else:
        adapter._confirm_predictive_target = lambda first, *args, **kwargs: (received.append(kwargs) or first)
    adapter.grasp(NoSleepCancel(), lambda **_: None, target_motion=STATIC,
        **(dict(static_alignment_only=True, operator_static_confirmed=True) if static_only else {}))
    assert received == ([{'capture_static_diagnostics': True}] if static_only else [{}])


@pytest.mark.parametrize('capture', [False, True])
def test_live_confirmation_forwards_diagnostic_flag_only_when_requested(live_confirmation, capture):
    f = live_confirmation
    f.bind(f.packets)
    received = []
    f.adapter._confirm_predictive_target = lambda first, *args, **kwargs: (received.append(kwargs) or first)
    f.adapter._confirm_live_target(f.run, f.cancel, lambda **_: None, {**f.settings, 'manual_speed_cm_s': 0.},
        **({'capture_static_diagnostics': True} if capture else {}))
    assert len(received) == 1
    assert received[0]['max_observations'] == 3
    assert received[0].get('capture_static_diagnostics') is (True if capture else None)
