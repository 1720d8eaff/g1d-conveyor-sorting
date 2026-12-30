"""Exercise the production prestart color gate with synthetic camera packets only."""

import pytest

from test_conveyor_prestart_runtime import setup_vision


@pytest.mark.parametrize('observed_color', ['green', None])
def test_ready_target_must_match_color_locked_by_grasp_request(observed_color):
    h = setup_vision()
    h.clock.now = 101.
    live, _ = h.sample()
    if observed_color is None:
        h.clock.packet['measurement'].pop('object_color')
    else:
        h.clock.packet['measurement']['object_color'] = observed_color

    with pytest.raises(RuntimeError, match='目标颜色与本轮已锁定方块不一致'):
        h.accept(live)

    assert not h.track.ready
    assert h.track.reason == 'target_color_changed'
    assert h.track.snapshot()['observation_count'] == 0
    assert not any(e['event'] == 'planning_vision_update' for e in h.events)
    rejected = [e for e in h.events if e['event'] == 'planning_target_color_rejected']
    assert len(rejected) == 1
    assert rejected[0]['seq'] == h.clock.seq
    assert rejected[0]['expected_color'] == 'yellow'
    assert rejected[0]['observed_color'] == observed_color


@pytest.mark.parametrize('locked_color', ['yellow', 'green'])
def test_matching_ready_color_still_updates_the_locked_target(locked_color):
    h = setup_vision()
    h.namespace['request']['object_color'] = locked_color
    h.clock.now = 101.
    live, _ = h.sample()
    h.clock.packet['measurement']['object_color'] = locked_color

    h.accept(live)

    assert h.track.last_seq == h.clock.seq
    assert h.track.snapshot()['observation_count'] == 4
    assert h.events[-1]['event'] == 'planning_vision_update'
    assert not any(e['event'] == 'planning_target_color_rejected' for e in h.events)


def test_unknown_color_in_waiting_packet_keeps_existing_wait_behavior():
    h = setup_vision()
    h.clock.now = 101.
    live, _ = h.sample()
    h.clock.packet['measurement'].update(status='waiting', reason='no_color_component')
    h.clock.packet['measurement'].pop('object_color')

    h.accept(live)

    assert not h.track.ready
    assert h.track.reason == 'no_color_component'
    assert h.events[-1]['event'] == 'planning_vision_unavailable'
    assert h.events[-1]['reason'] == 'no_color_component'
    assert not any(e['event'] == 'planning_target_color_rejected' for e in h.events)


def test_camera_identity_rejection_precedes_target_color_rejection():
    h = setup_vision()
    h.clock.now = 101.
    live, _ = h.sample()
    h.clock.packet['metadata']['source_session'] = 'new-camera-session'
    h.clock.packet['measurement']['object_color'] = 'green'

    with pytest.raises(RuntimeError, match='相机采集会话改变'):
        h.accept(live)

    assert h.track.reason == 'camera_identity_changed'
    assert not any(e['event'] == 'planning_target_color_rejected' for e in h.events)
