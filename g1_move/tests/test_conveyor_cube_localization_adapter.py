"""Cube localization binds geometry and measured frame poses without devices."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_cube_localization import CUBE_MODE
from g1_move.conveyor_hardware_adapter import RealHardwareAdapter, Cancelled
from g1_move.joints import UPPER_JOINTS, WAIST_JOINTS
from test_conveyor_hardware_adapter import FakeInference
from test_conveyor_candidate_consistency_adapter import make_adapter, NoSleepCancel, motion_calls
from test_conveyor_live_confirmation import live_confirmation


NETWORK_MODE = 'network_candidate'


def geometry(identity, center):
    return dict(**identity, status='available', frame_id='color_optical_frame',
        position_definition='cube_geometric_center_shadow_not_active_target',
        full_footprint_within_observed_hull=True, geometric_center_camera_m=list(center))


def cube_fixture(tmp_path, *, moving=False, mutate_request=None, mutate_metadata=None,
                 mutate_live=None, cancel=None):
    root = tmp_path/'g1_move'
    (root/'config').mkdir(parents=True)
    (root/'config/hardware.json').write_text(json.dumps(dict(lift_reference_m=.15,
        lift_reference_source=dict(boot_id='boot'), conveyor_localization_mode=CUBE_MODE)))
    urdf = tmp_path/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/laptop/ros_packages/g1_d_description/g1_d_ros.urdf'
    urdf.parent.mkdir(parents=True)
    urdf.write_text('<robot><joint name="torso_Joint" type="revolute">'
        '<parent link="AGV_link"/><child link="torso_link"/>'
        '<origin xyz="0 0 0.5" rpy="0 0 0"/><axis xyz="0 0 1"/>'
        '<limit lower="-3" upper="3"/></joint></robot>')
    calls, samples, world_centers, originals = [], [], [], {}
    stamps = [1., 1.2, 1.4]
    angles = [.1, .2, .3]
    live = dict(board_clock_id='boot', positions=dict.fromkeys(UPPER_JOINTS, 0.),
        waist_feedback_history_available=True, waist_feedback_history=[
            dict(received_monotonic_s=stamp,
                 positions={**dict.fromkeys(WAIST_JOINTS, 0.), 'torso_Joint': angle})
            for stamp, angle in zip(stamps, angles)])
    live['positions']['torso_Joint'] = .9
    class Board:
        def request(self, path):
            assert path == '/state/live'
            calls.append(path)
            value = deepcopy(live)
            return mutate_live(value, len(calls)) if mutate_live else value
    adapter = RealHardwareAdapter(root, Board(), inference=FakeInference())
    for index, (stamp, angle) in enumerate(zip(stamps, angles)):
        identity = dict(source_session='session', camera_serial='camera', seq=index+10)
        world = np.array([.4, .1-(stamp-1.)*.04 if moving else .1, .7])
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                             [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        center = rotation.T@(world-[0., 0., .5])
        folder = root/f'frame_{index}'
        folder.mkdir()
        metadata = dict(**identity, board_received_monotonic_s=stamp, board_clock_id='boot')
        request = dict(**identity, status='ready', snapshot_path=str(folder), object_width_m=.05,
            observed_object_center_camera_m=[.32+index*.015, .11, .22],
            T_torso_camera=np.eye(4).tolist(),
            region_observation=dict(accepted=True, cube_geometry_shadow=geometry(identity, center)))
        if mutate_request:
            mutate_request(request, index)
        if mutate_metadata:
            mutate_metadata(metadata, index)
        (folder/'metadata.json').write_text(json.dumps(metadata))
        path = folder/'request.json'
        path.write_text(json.dumps(request))
        originals[path] = path.read_bytes()
        samples.append(dict(status='ready', request_path=str(path)))
        world_centers.append(world)
    remaining = iter(samples[1:])
    reads = []
    def observe(*args):
        reads.append(args[0])
        return next(remaining)
    adapter._observe = observe
    run = root/'attempt'
    run.mkdir()
    settings = dict(mode='manual', manual_speed_cm_s=4. if moving else 0., manual_direction='robot_right')
    return SimpleNamespace(adapter=adapter, calls=calls, samples=samples, run=run, settings=settings,
        world_centers=world_centers, angles=angles, originals=originals, reads=reads,
        cancel=cancel or Event(), progress=[])


def confirm(f, **kwargs):
    return f.adapter._confirm_predictive_target(f.samples[0], f.run, f.cancel,
        lambda **row: f.progress.append(row), f.settings, localization_mode_override=CUBE_MODE, **kwargs)


@pytest.mark.parametrize('moving', [False, True])
@pytest.mark.parametrize('diagnostics', [False, True])
def test_cube_center_and_frame_waist_are_bound_for_every_confirmation(tmp_path, moving, diagnostics):
    f = cube_fixture(tmp_path, moving=moving)
    assert confirm(f, capture_static_diagnostics=diagnostics) == f.samples[-1]
    track = json.loads((f.run/'predictive_track.json').read_text())
    assert track['localization_mode'] == CUBE_MODE
    assert track['position_definition'] == 'cube_geometric_center'
    assert track['confirmation_frame_id'] == 'AGV_link'
    assert f.calls == ['/state/live']*3
    for index, row in enumerate(track['samples']):
        assert row['localization_mode'] == CUBE_MODE
        assert row['position_definition'] == 'cube_geometric_center'
        np.testing.assert_allclose(row['center_agv_m'], f.world_centers[index], atol=1e-12)
        assert row['T_base_torso_at_frame'][0][0] == pytest.approx(np.cos(f.angles[index]))
        evidence = row['camera_pose_evidence']
        assert evidence['same_frame_bound'] is True
        assert evidence['source_session'] == 'session' and evidence['camera_serial'] == 'camera'
        assert evidence['seq'] == index+10 and evidence['board_clock_id'] == 'boot'
        assert evidence['time_semantics'] == 'board_receipt_not_exposure'
        assert 'diagnostic_frame_pose' not in row
    assert all(path.read_bytes() == saved for path, saved in f.originals.items())


@pytest.mark.parametrize('kind', ['missing_geometry', 'geometry_identity', 'metadata_identity',
    'metadata_clock', 'live_clock_change', 'old_lift_boot', 'missing_waist', 'outside_history'])
def test_cube_failure_never_falls_back_to_visible_center_or_held_torso(tmp_path, kind):
    def request_change(request, index):
        if index != 0:
            return
        if kind == 'missing_geometry':
            request['region_observation'].pop('cube_geometry_shadow')
        elif kind == 'geometry_identity':
            request['region_observation']['cube_geometry_shadow']['seq'] += 1
    def metadata_change(metadata, index):
        if index == 0 and kind == 'metadata_identity':
            metadata['camera_serial'] = 'other'
        if index == 0 and kind == 'metadata_clock':
            metadata['board_clock_id'] = 'old-boot'
        if kind == 'old_lift_boot':
            metadata['board_clock_id'] = 'new-boot'
        if index == 0 and kind == 'outside_history':
            metadata['board_received_monotonic_s'] = 2.
    def state_change(live, count):
        if kind == 'live_clock_change' and count > 1 or kind == 'old_lift_boot':
            live['board_clock_id'] = 'new-boot'
        if kind == 'missing_waist':
            live['waist_feedback_history_available'] = False
        return live
    f = cube_fixture(tmp_path, mutate_request=request_change, mutate_metadata=metadata_change,
                     mutate_live=state_change)
    assert confirm(f) is None
    assert not (f.run/'predictive_track.json').exists()
    assert f.progress[-1]['stage'] == 'confirming_target'
    assert len(f.calls) <= 2


def test_cube_stop_during_frame_pose_read_cannot_write_confirmed_track(tmp_path):
    cancel = Event()
    def state(live, count):
        cancel.set()
        return live
    f = cube_fixture(tmp_path, mutate_live=state, cancel=cancel)
    with pytest.raises(Cancelled):
        confirm(f)
    assert f.calls == ['/state/live'] and f.reads == []
    assert not (f.run/'predictive_track.json').exists()


def test_cube_light_confirmation_reuses_two_geometric_observations(live_confirmation):
    f = live_confirmation
    for packet in f.packets:
        identity = {name: packet['metadata'][name] for name in ('source_session', 'camera_serial', 'seq')}
        center = packet['measurement']['target_camera_m']
        packet['measurement']['region_observation'] = dict(accepted=True,
            cube_geometry_shadow=geometry(identity, center))
    f.bind(f.packets)
    original_observe = f.adapter._observe
    def observe(folder, cancel, object_color):
        result = original_observe(folder, cancel, object_color)
        path = Path(result['request_path'])
        request = json.loads(path.read_text())
        identity = {name: request[name] for name in ('source_session', 'camera_serial', 'seq')}
        request['region_observation'] = dict(accepted=True,
            cube_geometry_shadow=geometry(identity, request['observed_object_center_camera_m']))
        path.write_text(json.dumps(request))
        metadata_path = folder/'metadata.json'
        metadata_path.write_text(json.dumps({**json.loads(metadata_path.read_text()), **identity}))
        return result
    f.adapter._observe = observe
    result = f.adapter._confirm_live_target(f.run, f.cancel, lambda **_: None, f.settings,
                                           localization_mode_override=CUBE_MODE)
    assert result['status'] == 'ready'
    assert f.calls == [f.run/'confirmation_03']
    track = json.loads((f.run/'predictive_track.json').read_text())
    assert track['localization_mode'] == CUBE_MODE and len(track['samples']) == 3
    for index in (1, 2):
        request = json.loads((f.run/f'light_observation_{index:02d}'/'request.json').read_text())
        assert request['status'] == 'observed_only' and request['execution_allowed'] is False
        assert request['source_mode'] == 'continuous_target_confirmation_only'
        assert request['region_observation']['cube_geometry_shadow']['seq'] == 9+index


def test_cube_light_missing_geometry_does_not_masquerade_as_geometric_center(live_confirmation):
    f = live_confirmation
    f.bind(f.packets)
    assert f.adapter._confirm_live_target(f.run, f.cancel, lambda **_: None, f.settings,
        localization_mode_override=CUBE_MODE) is None
    assert f.calls == [] and not (f.run/'predictive_track.json').exists()


@pytest.mark.parametrize('start_mode', [NETWORK_MODE, CUBE_MODE])
def test_grasp_freezes_one_mode_for_confirmation_workflow_and_child(tmp_path, monkeypatch, start_mode):
    adapter, calls, snapshots = make_adapter(tmp_path, monkeypatch, ['good'])
    path = tmp_path/'config/hardware.json'
    configured = json.loads(path.read_text())
    configured['conveyor_localization_mode'] = start_mode
    path.write_text(json.dumps(configured))
    received, audits = [], []
    def full_audit_queue(folder, **kwargs):
        audits.append(folder)
        return 'queue_full'
    monkeypatch.setattr('g1_move.conveyor_hardware_adapter.submit_shape_audit', full_audit_queue)
    def confirmation(first, run, cancel, progress, motion, **kwargs):
        received.append(kwargs.get('localization_mode_override', NETWORK_MODE))
        return first
    adapter._confirm_predictive_target = confirmation
    original_observe = adapter._observe
    def observe(*args):
        # Editing live settings after the round starts must not change its
        # definition, even when going from the default route to the new one.
        changed = {**configured, 'conveyor_localization_mode':
                   NETWORK_MODE if start_mode == CUBE_MODE else CUBE_MODE}
        path.write_text(json.dumps(changed))
        return original_observe(*args)
    adapter._observe = observe
    assert adapter.grasp(NoSleepCancel(), lambda **_: None)['completed'] is True
    assert received == [start_mode]
    (_, command), = motion_calls(calls)
    assert command[command.index('--localization-mode')+1] == start_mode
    folder, = snapshots
    assert audits == ([folder] if start_mode == CUBE_MODE else [])
    workflow = json.loads((folder.parent/'workflow_request.json').read_text())
    assert workflow['localization_mode'] == start_mode
    assert workflow['localization_experimental'] is (start_mode == CUBE_MODE)


@pytest.mark.parametrize('execution_mode', ['continuous_tracking', 'legacy_planned'])
def test_cube_mode_misconfiguration_is_rejected_before_observation(tmp_path, monkeypatch, execution_mode):
    adapter, calls, snapshots = make_adapter(tmp_path, monkeypatch, ['good'], mode=execution_mode)
    adapter._hardware_config['conveyor_localization_mode'] = CUBE_MODE
    with pytest.raises(ValueError, match='predictive_topdown'):
        adapter.grasp(NoSleepCancel(), lambda **_: None)
    assert snapshots == {} and motion_calls(calls) == []
