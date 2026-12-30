"""Exercise the runner's actual nested receiver without any hardware I/O."""
from copy import deepcopy

import numpy as np
import pytest

from g1_move.conveyor_cube_localization import NETWORK_MODE
from test_conveyor_prestart_runtime import setup_vision


@pytest.mark.parametrize('field,value', [
    ('source_session', 'restarted-camera-session'),
    ('camera_serial', 'replacement-camera'),
])
@pytest.mark.parametrize('seq', [1, 3, 4])
@pytest.mark.parametrize('error', [None, 'source_frame_stale'])
def test_identity_change_precedes_sequence_and_stale_filters(field, value, seq, error):
    h = setup_vision()
    live, _ = h.sample()
    h.clock.packet['metadata'].update({field: value, 'seq': seq})
    if error:
        h.clock.packet['error'] = error
    with pytest.raises(RuntimeError, match='采集会话'):
        h.accept(live)
    assert not h.track.ready
    assert h.track.reason == 'camera_identity_changed'
    assert not h.events


@pytest.mark.parametrize('seq', [1, 3])
def test_same_identity_old_packet_cannot_replace_confirmed_location(seq):
    h = setup_vision()
    before = deepcopy(h.track.snapshot())
    live, _ = h.sample(age=10.)
    h.clock.packet['metadata']['seq'] = seq
    h.accept(live)
    assert h.track.snapshot() == before
    assert not h.events


@pytest.mark.parametrize('frozen', [False, True])
def test_manual_speed_association_jump_ends_old_anygrasp_attempt(frozen):
    h = setup_vision()
    if frozen:
        assert h.track.freeze_prediction_speed(100.)['source'] == 'manual'
    h.clock.now = 100.2
    live, _ = h.sample(h.reference + np.array([.35, 0., 0.]))
    with pytest.raises(RuntimeError, match='目标关联'):
        h.accept(live)
    assert not h.track.ready
    assert h.track.reason == 'object_association_changed'
    assert not h.events


def test_manual_track_can_still_reconfirm_after_temporary_invisibility():
    h = setup_vision()
    h.clock.now = 100.1
    live, _ = h.sample()
    h.clock.packet['measurement'].update(status='waiting', reason='target_depth_missing')
    h.accept(live)
    assert not h.track.ready
    for stamp in (100.3, 100.5, 100.7):
        h.clock.now = stamp
        live, _ = h.sample()
        h.accept(live)
    assert h.track.ready
    assert h.track.velocity_m_s == pytest.approx([0., -.014, 0.])


@pytest.mark.parametrize('field,value', [
    ('source_session', 'old-session'), ('camera_serial', 'wrong-camera'),
    ('seq', 1), ('seq', True), ('seq', None),
])
def test_mismatched_optional_geometry_cannot_pollute_current_frame_diagnostics(field, value):
    h = setup_vision(localization_mode=NETWORK_MODE)
    h.clock.now = 100.2
    live, _ = h.sample()
    identity = {key: h.clock.packet['metadata'][key]
                for key in ('source_session', 'camera_serial', 'seq')}
    shadow = dict(identity, diagnostic_only=True)
    shadow[field] = value
    h.clock.packet['measurement']['region_observation'] = {'cube_geometry_shadow': shadow}
    h.accept(live)
    assert h.track.ready and h.track.last_seq == identity['seq']
    update = h.events[-1]
    assert update['event'] == 'planning_vision_update'
    assert 'cube_geometry_shadow' not in update
    assert 'T_agv_camera' not in update
    assert any(e['event'] == 'cube_geometry_shadow_rejected' for e in h.events)


def test_matching_geometry_is_logged_with_the_capture_pose_only():
    h = setup_vision(localization_mode=NETWORK_MODE)
    h.clock.now = 100.2
    live, _ = h.sample(yaw=.4)
    shadow = {key: h.clock.packet['metadata'][key]
              for key in ('source_session', 'camera_serial', 'seq')}
    shadow['diagnostic_only'] = True
    h.clock.packet['measurement']['region_observation'] = {'cube_geometry_shadow': shadow}
    h.accept(live)
    assert h.events[-1]['cube_geometry_shadow'] == shadow
    assert np.asarray(h.events[-1]['T_agv_camera']).shape == (4, 4)
    assert h.track.samples[-1][2] == pytest.approx(h.reference + [0., -.0026, 0.])
