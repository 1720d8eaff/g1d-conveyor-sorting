"""Latest-frame protocol checks without HTTP, camera or robot access."""
from io import BytesIO
import json
import sys
import types

import numpy as np
import pytest

from g1_move.conveyor_dynamic_vision import (
    FrameObserver, LatestVision, decode_frame, error_packet, validate_url, source_age,
)
import g1_move.conveyor_dynamic_vision as vision


def frame(seq=1):
    return dict(color_bgr=np.zeros((2, 3, 3), np.uint8), depth_raw=np.ones((2, 3), np.uint16),
                metadata=dict(host_clock_id="boot", host_received_monotonic_s=10.,
                              board_received_monotonic_s=1000., camera_serial="camera",
                              source_session="session", seq=seq, depth_scale_m_per_unit=.001))


def test_npz_decoding_preserves_native_arrays_and_checks_boot_clock():
    source = frame()
    payload = BytesIO()
    np.savez_compressed(payload, color_bgr=source["color_bgr"], depth_raw=source["depth_raw"],
                        metadata=json.dumps(source["metadata"]))
    decoded = decode_frame(payload.getvalue(), now=10.1, clock_id="boot")
    assert decoded["depth_raw"].dtype == np.uint16 and decoded["color_bgr"].dtype == np.uint8
    with pytest.raises(ValueError, match="clock_mismatch"):
        decode_frame(payload.getvalue(), now=10.1, clock_id="previous_boot")
    with pytest.raises(ValueError, match="stale"):
        decode_frame(payload.getvalue(), now=10.8, clock_id="boot")


def test_future_receipt_is_not_classified_as_recoverable_old_frame():
    with pytest.raises(ValueError, match='source_receipt_time_in_future'):
        source_age(frame()['metadata'], 9.9, 'boot')
    with pytest.raises(ValueError, match='source_frame_stale'):
        source_age(frame()['metadata'], 10.8, 'boot')


def test_worker_drops_duplicate_frames_and_never_exports_mask_arrays():
    now, calls = [10.1], []

    def observe(source, **kwargs):
        calls.append(kwargs)
        return dict(status="ready", reason="measured", object_color='green',
                    target_camera_m=np.array([.1, .2, .5]),
                    _pixel_mask=np.ones((720, 1280), bool), belt_evidence=dict(large="not exported"))

    observer = FrameObserver(observe, clock=lambda: now[0], clock_id="boot")
    first = observer.process(frame())
    assert observer.process(frame(), lifting=True) is None
    second = observer.process(frame(seq=2), lifting=True)
    assert calls == [dict(lift_extra_m=0.), dict(lift_extra_m=.05)]
    assert first["measurement"]["target_camera_m"] == [.1, .2, .5]
    assert first['measurement']['object_color'] == 'green'
    assert "_pixel_mask" not in first["measurement"] and "belt_evidence" not in first["measurement"]
    assert second["lifting_observation"] is True
    assert len(json.dumps(first)) < 1000


def test_frame_that_ages_during_processing_is_not_published_as_ready():
    now = [10.1]

    def observe(source, **kwargs):
        now[0] = 10.8
        return dict(status="ready", target_camera_m=[.1, .2, .5])

    observer = FrameObserver(observe, clock=lambda: now[0], clock_id="boot")
    with pytest.raises(ValueError, match="stale"):
        observer.process(frame())


def test_latest_client_read_is_cache_only_and_errors_cannot_refresh_old_target():
    now = [10.1]
    client = LatestVision(clock=lambda: now[0], clock_id="boot")
    observer = FrameObserver(lambda source, **kw: dict(status="ready", target_camera_m=[.1, .2, .5]),
                             clock=lambda: now[0], clock_id="boot")
    packet = observer.process(frame())
    client._consume(packet)
    assert client.read_latest()["ready"]
    client._consume(error_packet("HTTP timeout", now=10.2))
    client._consume(packet)  # Repeated seq cannot overwrite the error with the old target.
    error = client.read_latest()
    assert error["error"] == "HTTP timeout" and "target_camera_m" not in error["measurement"]
    now[0] = 10.8
    client._consume(packet)  # An aged duplicate must not replace the real error either.
    assert client.read_latest()['error'] == 'HTTP timeout'
    assert 'target_camera_m' not in client.read_latest()['measurement']
    client.close()


def test_cache_expires_and_lifting_updates_do_not_require_a_process_or_io():
    now = [10.1]
    client = LatestVision(clock=lambda: now[0], clock_id="boot")
    packet = dict(metadata=frame()["metadata"], measurement=dict(status="ready", target_camera_m=[.1, .2, .5]),
                  observed_local_monotonic_s=10.1)
    client._consume(packet)
    client.set_lifting(True)
    client.set_lifting(False)
    assert client._lifting is False
    now[0] = 10.8
    latest = client.read_latest()
    assert latest["measurement"]["status"] == "error"
    assert "target_camera_m" not in latest["measurement"]
    client.close()
    assert client.read_latest()["error"] == "vision_worker_closed"


def test_only_the_existing_localhost_camera_endpoint_is_allowed():
    for url in ("http://example.org:8773/api/live/rgbd.npz", "http://localhost:8774/api/live/rgbd.npz",
                "http://localhost:8773/api/live/start", "http://localhost:8773/api/live/rgbd.npz?start=1"):
        with pytest.raises(ValueError):
            validate_url(url)


def test_worker_preserves_localization_failure_stage_and_component_evidence():
    observation = dict(status='waiting', reason='target depth missing',
                       failure_stage='depth', reason_code='insufficient_color_depth',
                       color_component_count=1, supported_object_count=0,
                       association_diagnostics=[dict(color_component_id=4, color_pixels=200,
                                                     valid_color_depth_points=0, accepted=False)])
    observer = FrameObserver(lambda source, **kw: observation, clock=lambda: 10.1, clock_id='boot')
    packet = observer.process(frame())
    assert packet['ready'] is False
    assert packet['measurement'] == observation


@pytest.mark.parametrize('object_color', ('auto', 'yellow', 'green'))
def test_latest_client_starts_worker_with_fixed_object_color(object_color):
    class CapturedStart(Exception):
        pass

    launched = []

    def popen(argv, **kwargs):
        launched.append((argv, kwargs))
        raise CapturedStart

    client = LatestVision(clock_id='boot', object_color=object_color, popen=popen)
    with pytest.raises(CapturedStart):
        client.start()
    argv, _ = launched[0]
    assert argv[argv.index('--object-color') + 1] == object_color
    assert client.object_color == object_color
    with pytest.raises(AttributeError):
        client.object_color = 'green'


def test_latest_client_defaults_to_auto_discovery():
    assert LatestVision(clock_id='boot').object_color == 'auto'


@pytest.mark.parametrize('object_color', ('auto', 'yellow', 'green'))
def test_worker_observer_uses_its_fixed_object_color(monkeypatch, object_color):
    class CapturedObserver(Exception):
        pass

    calls = []
    fake_real = types.ModuleType('g1_move.conveyor_real_anygrasp')

    def observe_target_frame(source, **kwargs):
        calls.append((source, kwargs))

    fake_real.observe_target_frame = observe_target_frame
    monkeypatch.setitem(sys.modules, 'g1_move.conveyor_real_anygrasp', fake_real)

    def observer(observe, **kwargs):
        observe('frame', lift_extra_m=0.)
        raise CapturedObserver

    monkeypatch.setattr(vision, 'FrameObserver', observer)
    with pytest.raises(CapturedObserver):
        vision.run_worker(object_color=object_color)
    assert calls == [('frame', dict(color=object_color, live_fast=True, lift_extra_m=0.))]


@pytest.mark.parametrize('bad_color', (None, True, 1, '', 'Yellow', 'purple'))
def test_object_color_rejects_invalid_values_before_worker_start(bad_color):
    with pytest.raises(ValueError, match='object color'):
        LatestVision(clock_id='boot', object_color=bad_color)
    with pytest.raises(ValueError, match='object color'):
        vision.run_worker(object_color=bad_color)


def test_worker_cli_passes_fixed_color_and_defaults_to_auto(monkeypatch):
    calls = []

    def run_worker(url, **kwargs):
        calls.append(kwargs)
        return 0

    monkeypatch.setattr(vision, 'run_worker', run_worker)
    assert vision.main(['--worker']) == 0
    assert calls[-1]['object_color'] == 'auto'
    assert vision.main(['--worker', '--object-color', 'green']) == 0
    assert calls[-1]['object_color'] == 'green'
    with pytest.raises(SystemExit) as error:
        vision.main(['--worker', '--object-color', 'purple'])
    assert error.value.code == 2
