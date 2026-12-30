"""Cube diagnostics must compare like centers without changing baseline control."""
from copy import deepcopy
import math

import numpy as np
import pytest

from g1_move.conveyor_cube_localization import NETWORK_MODE, CUBE_MODE
from g1_move.conveyor_online_visual import observe_latest_locked_frame
from g1_move.conveyor_precision_diagnostics import analyze_precision_shadow
from test_conveyor_online_visual import (
    correction, frame_packet, live_at, observe_series, RotatingCameraModel,
)
from test_conveyor_precision_shadow import (
    sampler, CachedVision, packet as shadow_packet, sample_once,
)
from test_conveyor_precision_diagnostics import (
    frame as diagnostic_frame, locked, Model, close_event,
)


def add_geometry(packet, point):
    identity = {key: packet['metadata'][key]
                for key in ('source_session', 'camera_serial', 'seq')}
    packet['measurement']['region_observation'] = dict(accepted=True,
        cube_geometry_shadow=dict(identity, status='available', diagnostic_only=True,
            frame_id='color_optical_frame', full_footprint_within_observed_hull=True,
            position_definition='cube_geometric_center_shadow_not_active_target',
            geometric_center_camera_m=list(point)))
    return packet


def observe(packet, model, yaw=0.):
    return observe_latest_locked_frame(packet,
        live=live_at(packet['metadata']['board_received_monotonic_s'], yaw),
        model=RotatingCameraModel(), mount=np.eye(4), correction=model)


def test_cube_online_uses_geometry_and_its_frame_pose_without_mutating_centroid():
    model = correction(localization_mode=CUBE_MODE)
    first = add_geometry(frame_packet(11, 100.4, [.3, .5, .825]), [.3, .394, .8])
    original = deepcopy(first)
    result = observe(first, model)
    assert result['accepted'] is True
    assert result['raw_xy_residual_m'] == pytest.approx(0.)
    assert result['center_definition'] == 'cube_geometric_center'
    assert result['localization_mode'] == CUBE_MODE
    assert first == original
    rotated = add_geometry(frame_packet(12, 100.8, [.5, -.3, .825]), [.388, -.3, .8])
    result = observe(rotated, model, math.pi/2)
    assert result['accepted'] is True
    assert result['center_agv_m'] == pytest.approx([.3, .388, .8])
    assert result['raw_xy_residual_m'] == pytest.approx(0., abs=1e-12)


def test_default_network_keeps_visible_centroid_even_when_geometry_differs():
    source = add_geometry(frame_packet(11, 100.4, [.3, .394, .8]), [.4, .5, .7])
    source['measurement']['observed_object_center_camera_m'] = [.5, .6, .7]
    default = observe(source, correction())
    explicit = observe(source, correction(localization_mode=NETWORK_MODE))
    assert default == explicit
    assert default['accepted'] is True
    assert default['center_agv_m'] == pytest.approx([.3, .394, .8])
    assert default['center_definition'] == 'visible_point_cloud_centroid'


@pytest.mark.parametrize('fault', ['missing', 'wrong_seq', 'wrong_camera', 'unavailable', 'unsupported'])
def test_cube_geometry_rejection_never_falls_back_to_a_valid_centroid(fault):
    source = add_geometry(frame_packet(11, 100.4, [.3, .394, .8]), [.3, .394, .8])
    geometry = source['measurement']['region_observation']['cube_geometry_shadow']
    if fault == 'missing':
        del source['measurement']['region_observation']
    elif fault == 'wrong_seq':
        geometry['seq'] = 10
    elif fault == 'wrong_camera':
        geometry['camera_serial'] = 'other'
    elif fault == 'unavailable':
        geometry['status'] = 'unavailable'
    else:
        geometry['full_footprint_within_observed_hull'] = False
    model = correction(localization_mode=CUBE_MODE)
    result = observe(source, model)
    assert result['accepted'] is False
    assert result['reason'] == 'localization_unavailable'
    assert result['localization_reason']
    assert model.last_seq == 10 and not model.samples and model.fit is None
    assert 'raw_residual_agv_m' not in result


def test_missing_cube_frame_retains_old_fit_and_existing_occlusion_expiry():
    model = correction(localization_mode=CUBE_MODE)
    observe_series(model)
    previous = deepcopy(model.fit)
    rejected = observe(frame_packet(17, 102.8, [.3, .358, .8]), model)
    assert rejected['reason'] == 'localization_unavailable'
    assert model.fit == previous and model.last_seq == 16
    frozen = model.estimate(103.25)
    stale = model.estimate(104.45)
    assert frozen['status'] == 'frozen_correction'
    assert stale['status'] == 'stale_correction' and stale['ready'] is False
    assert stale['center_agv_m'][1] < frozen['center_agv_m'][1]


def test_mismatched_shadow_mode_cannot_be_used_for_a_locked_residual():
    source = add_geometry(frame_packet(11, 100.4, [.3, .394, .8]), [.3, .394, .8])
    source['precision_shadow'] = dict(localization_mode=NETWORK_MODE)
    model = correction(localization_mode=CUBE_MODE)
    result = observe(source, model)
    assert result['reason'] == 'localization_mode_mismatch'
    assert not model.samples


def test_shadow_records_selected_geometry_separately_from_original_visible_point():
    source = add_geometry(shadow_packet(), [.32, .42, .775])
    original = deepcopy(source)
    recorder = sampler(CachedVision(source), localization_mode=CUBE_MODE)
    sample_once(recorder)
    result = recorder.finish()
    assert result['stats']['captured_frame_count'] == 1
    assert result['stats']['localization_mode'] == CUBE_MODE
    saved = result['frames'][0][0]
    assert saved['measurement']['target_camera_m'] == [.3, .4, .8]
    assert saved['precision_shadow']['selected_center_camera_m'] == [.32, .42, .775]
    assert saved['precision_shadow']['center_definition'] == 'cube_geometric_center'
    assert source == original


def test_shadow_missing_geometry_is_diagnostic_rejection_not_centroid_capture():
    recorder = sampler(localization_mode=CUBE_MODE)
    sample_once(recorder)
    result = recorder.finish()
    assert not result['frames']
    reasons = result['stats']['reasons']
    assert len(reasons) == 1 and next(iter(reasons)).startswith('localization:')


def test_old_shadow_schema_and_default_mode_retain_network_center():
    source = shadow_packet()
    source['measurement']['observed_object_center_camera_m'] = [.6, .7, .8]
    recorder = sampler(CachedVision(source))
    sample_once(recorder)
    result = recorder.finish()
    assert result['stats']['localization_mode'] == NETWORK_MODE
    assert result['frames'][0][0]['precision_shadow']['selected_center_camera_m'] == [.3, .4, .8]


def test_unknown_mode_cannot_start_a_shadow_or_online_correction():
    with pytest.raises(ValueError):
        correction(localization_mode='typo')
    recorder = sampler(localization_mode='typo')
    recorder.start()
    assert recorder._thread is None
    assert recorder.finish()['stats']['configuration_error']


def test_cube_precision_report_never_labels_cube_residual_as_visible_centroid():
    frames = [diagnostic_frame(11, 101.), diagnostic_frame(12, 101.5, yaw=math.pi/2)]
    for packet, _ in frames:
        packet['measurement']['region_observation']['accepted'] = True
        packet['measurement']['region_observation']['cube_geometry_shadow']['position_definition'] = (
            'cube_geometric_center_shadow_not_active_target')
    original = deepcopy(frames)
    lock = dict(locked(), localization_mode=CUBE_MODE, center_agv_m=[.3, .41, .775])
    report = analyze_precision_shadow(frames, stats={}, locked=lock,
        events=[close_event()], model=Model(), mount=np.eye(4))
    assert report['active_target_definition'] == 'cube_geometric_center'
    for row in report['observations']:
        assert row['accepted'] is True
        assert row['raw_xy_residual_m'] == pytest.approx(0., abs=1e-12)
        assert row['geometric_minus_visible_m'] == pytest.approx([0., .01, -.025])
        assert row['visible_reference'] is None
        assert row['active_reference'] == 'cube_geometric_center_minus_locked_cube_geometric_center'
    assert frames == original


def test_cube_report_missing_geometry_does_not_publish_any_centroid_residual():
    frame = diagnostic_frame(11, 101.)
    del frame[0]['measurement']['region_observation']
    report = analyze_precision_shadow([frame], stats={},
        locked=dict(locked(), localization_mode=CUBE_MODE), events=[],
        model=Model(), mount=np.eye(4))
    row = report['observations'][0]
    assert row['accepted'] is False and row['reason'] == 'localization_unavailable'
    assert 'raw_residual_agv_m' not in row
    assert report['last_observation_paired_before_close'] is None


def test_declared_locked_cube_center_cannot_silently_use_legacy_centroid_mode():
    with pytest.raises(ValueError, match='center definition'):
        analyze_precision_shadow([diagnostic_frame(11, 101.)], stats={},
            locked=dict(locked(), center_definition='cube_geometric_center'), events=[],
            model=Model(), mount=np.eye(4))
