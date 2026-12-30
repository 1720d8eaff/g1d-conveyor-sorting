"""Shape auditing uses old pixels, never a new detector or a motion command."""
import json
import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_dynamic_vision import LatestVision
from g1_move.conveyor_shape_frames import ShapeFrameHistory


def query(**extra):
    return dict(dict(seq=18, source_session='session', camera_serial='D435', host_clock_id='boot',
                     center=[0., 0., .7], reference_stamp=9.9, ready_at=10., width_m=.05,
                     object_color='yellow', recognition_roi={}, include_next=True, missing_seqs=[]), **extra)


def remember(cache, seq, stamp, *, published=None, center=0., color='yellow', count=1):
    frame = dict(color_bgr=np.zeros((2, 2, 3), np.uint8), depth_raw=np.ones((2, 2), np.uint16),
        metadata=dict(host_clock_id='boot', source_session='session', camera_serial='D435',
                      seq=seq, host_received_monotonic_s=stamp))
    measurement = dict(status='ready', object_color=color, target_camera_m=[center, 0., .7],
                       supported_object_count=count, recognition_roi={})
    cache.remember(frame, dict(measurement=measurement,
                              observed_local_monotonic_s=published if published is not None else stamp+.01))


@pytest.fixture
def cache(monkeypatch):
    from g1_move import conveyor_cube_shape
    monkeypatch.setattr(conveyor_cube_shape, 'classify_cube_frame',
        lambda measurement, frame: dict(decision='cube', seq=frame['metadata']['seq']))
    history = ShapeFrameHistory(clock=lambda: 11.)
    remember(history, 16, 9.55)
    remember(history, 17, 9.71)
    remember(history, 18, 9.90)
    return history


def test_first_new_frame_only_and_exact_light_frames(cache):
    remember(cache, 19, 9.98)
    remember(cache, 20, 10.15)
    remember(cache, 21, 10.32)
    result = cache.read(query(missing_seqs=[16, 17]))
    assert result['extra']['shape']['seq'] == 20
    assert set(result['by_seq']) == {'16', '17'}
    assert 'extra' not in cache.read(query(include_next=False, missing_seqs=[17]))


@pytest.mark.parametrize('change', [dict(color='green'), dict(count=2), dict(center=.06)])
def test_cannot_switch_objects_and_reuse_the_later_one(cache, change):
    remember(cache, 19, 9.99, **change)
    remember(cache, 20, 10.19)
    assert cache.read(query())['status'] == 'target_continuity_unverified'


def test_expired_frames_not_eligible_even_when_captured_before_deadline(cache):
    remember(cache, 19, 10.49, published=10.51)
    assert cache.read(query())['status'] == 'window_elapsed'
    assert 'extra' not in cache.read(query())


def test_history_loss_is_not_an_observed_timeout(cache):
    cache.clear()
    remember(cache, 20, 10.22)
    assert cache.read(query())['status'] == 'window_evidence_unavailable'
    assert cache.read(query(missing_seqs=[16], include_next=False))['by_seq'] == {}


def test_reply_never_overwrites_latest_target_packet():
    client = LatestVision(clock=lambda: 10., clock_id='boot', include_display=True)
    r_in, w_in = os.pipe()
    r_out, w_out = os.pipe()
    with (os.fdopen(r_in, 'rb') as server_in, os.fdopen(w_out, 'wb') as server_out,
          os.fdopen(w_in, 'wb', buffering=0) as stdin, os.fdopen(r_out, 'rb') as stdout):
        client._process = SimpleNamespace(stdin=stdin, stdout=stdout)
        client._latest = dict(metadata={}, measurement=dict(status='waiting', reason='original target'))
        def respond():
            for raw in server_in:
                message = json.loads(raw)
                if 'shape_audit' in message:
                    server_out.write(json.dumps(dict(shape_audit_reply=message['shape_audit']['id'],
                        result=dict(status='cache_only', by_seq={}))).encode()+b'\n')
                    server_out.flush()
                    return
        threads = [threading.Thread(target=f, daemon=True) for f in (respond, client._read, client._write)]
        for thread in threads:
            thread.start()
        try:
            assert client.read_shape_history(query(), [], ready_at=10., include_next=False)['status'] == 'cache_only'
            assert client._latest['measurement']['reason'] == 'original target'
        finally:
            client._ended.set()
            client._configuration_changed.set()
            server_out.write(b'\n')
            server_out.flush()
            for thread in threads:
                thread.join(timeout=1)
