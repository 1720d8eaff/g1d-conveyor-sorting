import base64
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from g1_move.conveyor_dynamic_vision import FrameObserver
from g1_move.conveyor_target_display import display_payload, target_observation_view


def frame():
    return dict(color_bgr=np.full((24, 32, 3), [0, 200, 255], dtype=np.uint8),
        depth_raw=np.full((24, 32), 500, dtype=np.uint16), metadata=dict(
            source_session='camera-a', seq=12, camera_serial='D435', host_clock_id='boot',
            host_received_monotonic_s=10., board_received_monotonic_s=5.,
            depth_scale_m_per_unit=.001, color_intrinsics=dict(fx=100., fy=100., ppx=16., ppy=12.)))


def packet(status='ready'):
    source = frame()
    measurement = dict(status=status, target_camera_m=[0., 0., .5], pixel_bounds=[4, 5, 20, 22],
        sample_id='camera-a:12', source_session='camera-a', seq=12, reason='test', object_color='yellow',
        association_diagnostics=[dict(color_component_id=1, pixel_bounds=[4, 5, 20, 22],
                                     reason='insufficient_color_depth', accepted=False)])
    return dict(metadata=source['metadata'], measurement=measurement,
                display=display_payload(source), source_age_s=.1, processing_ms=20.)


def test_display_is_exact_frame_rgb_and_optical_point_cloud():
    display = display_payload(frame())
    with Image.open(BytesIO(base64.b64decode(display['jpeg_base64']))) as image:
        assert image.size == (32, 24)
        assert np.allclose(np.asarray(image)[0, 0], [255, 200, 0], atol=3)
    assert display['sample_id'] == 'camera-a:12'
    assert display['geometry']['frame'] == 'camera_optical_frame'
    assert 0 < len(display['geometry']['points']) <= 2000
    result = target_observation_view(packet())
    assert result['current'] and result['available']
    assert result['width'] == 32 and result['height'] == 24
    target = result['localizations'][0]
    assert target['pixel_bounds'] == [4, 5, 20, 22]
    assert target['center_camera_m'] == [0., 0., .5]
    assert target['center_torso_m'] is None
    assert target['object_color'] == 'yellow'
    assert result['execution_allowed'] is False and result['hardware_commands_sent'] == 0
    assert 'jpeg_base64' not in str(result)


def test_failed_localization_is_candidate_box_not_target_position():
    result = target_observation_view(packet('waiting'))
    assert result['current'] and result['detection']['status'] == 'waiting'
    assert not result['localizations']
    assert result['candidates'][0]['pixel_bounds'] == [4, 5, 20, 22]
    assert result['candidates'][0]['reason'] == 'insufficient_color_depth'


def test_display_uses_observed_green_and_never_labels_unknown_as_yellow():
    green = packet()
    green['measurement']['object_color'] = 'green'
    localization = target_observation_view(green)['localizations'][0]
    assert localization['id'] == 'green-target'
    assert localization['object_class'] == '绿色目标'
    unknown = packet()
    unknown['measurement']['object_color'] = 'unknown'
    assert target_observation_view(unknown)['localizations'] == []


def test_stale_frame_has_no_current_position_and_mismatched_image_is_rejected():
    value = packet()
    value['source_age_s'] = 1.5
    result = target_observation_view(value)
    assert result['available'] and not result['current']
    assert not result['localizations'] and not result['candidates']
    value['display']['sample_id'] = 'camera-a:11'
    with pytest.raises(ValueError, match='identity'):
        target_observation_view(value)


def test_display_opt_in_does_not_expand_controller_packets():
    observe = lambda source, **kwargs: dict(status='ready')
    normal = FrameObserver(observe, clock=lambda: 10.1, clock_id='boot').process(frame())
    assert 'display' not in normal
    display = FrameObserver(observe, clock=lambda: 10.1, clock_id='boot', include_display=True).process(frame())
    assert display['display']['sample_id'] == 'camera-a:12'


def test_missing_depth_is_not_projected_into_the_cloud():
    source = frame()
    source['depth_raw'][:] = 0
    assert display_payload(source)['geometry']['points'] == []


def test_hardware_observation_caches_exact_images_without_opening_another_camera():
    from g1_move.conveyor_hardware_observation import HardwareObservation
    value = packet()
    class Vision:
        closed = False
        def start(self): return self
        def read_latest(self): return value
        def close(self): self.closed = True
    vision = Vision()
    view = HardwareObservation(vision_factory=lambda: vision)
    assert view.snapshot()['localizations'][0]['center_camera_m'] == [0., 0., .5]
    assert view.image('camera-a:12') == base64.b64decode(value['display']['jpeg_base64'])
    with pytest.raises(ValueError): view.image('camera-a:13')
    view.close()
    assert vision.closed


def test_light_confirmation_shares_ui_worker_and_reset_drops_previous_packets():
    from copy import deepcopy
    from g1_move.conveyor_hardware_observation import HardwareObservation
    workers = []
    class Vision:
        closed = False
        reads = 0
        def start(self): return self
        def read_latest(self):
            self.reads += 1
            return deepcopy(packet())
        def close(self): self.closed = True
    def factory():
        workers.append(Vision())
        return workers[-1]
    view = HardwareObservation(vision_factory=factory)
    view.snapshot()
    light = view.read_target_packet()
    assert len(workers) == 1 and workers[0].reads == 2
    assert light['metadata']['seq'] == 12 and 'display' not in light
    view.reset()
    assert workers[0].closed
    view.read_target_packet()
    assert len(workers) == 2 and workers[1].reads == 1
    view.close()
    assert workers[1].closed
    with pytest.raises(ValueError, match='关闭'):
        view.read_target_packet()
