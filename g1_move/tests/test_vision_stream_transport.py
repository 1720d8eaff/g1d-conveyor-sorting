import io
import json
from pathlib import Path
import struct
import subprocess
import threading
from uuid import uuid4

import numpy as np
from PIL import Image
import pytest

from g1_move import vision_stream_transport as transport


def packet(session=None, seq=1, *, metadata_change=None, legacy_native=False):
    metadata = {'source_session': session or str(uuid4()), 'seq': seq,
        'camera_serial': '000000000001', 'native_depth_width': 640, 'native_depth_height': 480, 'native_depth_fps': 30, 'color_shape': [480, 640, 3], 'depth_shape': [480, 640],
        'depth_scale_m_per_unit': .001,
        'color_intrinsics': {'fx': 600., 'fy': 600., 'ppx': 320., 'ppy': 240., 'coeffs': [0.] * 5, 'model': 'none'},
        'depth_frame_number': seq, 'color_frame_number': seq,
        'depth_timestamp_ms': seq * 33.3, 'color_timestamp_ms': seq * 33.3,
        'depth_timestamp_domain': 'hardware_clock', 'color_timestamp_domain': 'hardware_clock',
        'board_received_monotonic_s': 10., 'board_received_unix_s': 100.,
        'captured_unix_s': 100., 'timestamp_semantics': 'board_receipt_not_exposure'}
    if legacy_native:
        for key in ('native_depth_width', 'native_depth_height', 'native_depth_fps'):
            metadata.pop(key)
    metadata.update(metadata_change or {})
    color = np.full((480, 640, 3), [13, 71, 201], dtype=np.uint8)
    depth = np.full((480, 640), 65000, dtype=np.uint16)
    encoded = []
    for array in (color, depth):
        stream = io.BytesIO(); Image.fromarray(array).save(stream, format='PNG'); encoded.append(stream.getvalue())
    info = json.dumps(metadata).encode()
    return struct.pack('!8sIII', b'G1RGBD01', len(info), len(encoded[0]), len(encoded[1])) + info + b''.join(encoded)


def test_lossless_protocol_roundtrip_and_fragmented_reads():
    session = str(uuid4())
    class Fragmented(io.BytesIO):
        def read(self, count=-1): return super().read(min(count, 7))
    frame = transport.read_frame(Fragmented(packet(session)), expected_session=session)
    assert frame['color_bgr'].dtype == np.uint8
    assert frame['color_bgr'][0, 0].tolist() == [201, 71, 13]
    assert frame['depth_raw'].dtype == np.uint16
    assert frame['depth_raw'][0, 0] == 65000
    assert frame['metadata']['timestamp_semantics'] == 'board_receipt_not_exposure'
    assert transport.read_frame(io.BytesIO(b'')) is None


@pytest.mark.parametrize('kind', ['magic', 'size', 'truncated', 'session', 'serial', 'shape', 'nan'])
def test_bad_frames_are_rejected_without_partial_callback(kind):
    session = str(uuid4()); data = packet(session)
    if kind == 'magic': data = b'INVALID!' + data[8:]
    elif kind == 'size': data = struct.pack('!8sIII', b'G1RGBD01', 64, 8 * 1024 * 1024, 1)
    elif kind == 'truncated': data = data[:-10]
    elif kind == 'session': data = packet(str(uuid4()))
    elif kind == 'serial': data = packet(session, metadata_change={'camera_serial': 'other'})
    elif kind == 'shape': data = packet(session, metadata_change={'depth_shape': [1, 1]})
    else: data = packet(session, metadata_change={'depth_timestamp_ms': float('nan')})
    with pytest.raises(transport.FrameProtocolError):
        transport.read_frame(io.BytesIO(data), expected_session=session)


def test_invalid_remote_root_never_uploads_or_deletes(tmp_path, monkeypatch):
    root = tmp_path; (root / 'tools').mkdir(); (root / 'tools/stream_d435.py').write_text('# reviewed fixture')
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0,
            '/tmp/g1d-vision-../../danger\n' if command[-1].startswith('mktemp') else '', '')
    monkeypatch.setattr(transport.subprocess, 'run', run)
    stream = transport.CameraStream(root, tmp_path / 'socket')
    with pytest.raises(RuntimeError): stream.start(lambda frame: None, lambda error: None)
    assert len(calls) == 2 and not stream.alive
    assert all('ProxyCommand=false' in call and 'BatchMode=yes' in call for call in calls)


def test_start_requires_existing_master_and_never_reauthenticates(tmp_path, monkeypatch):
    (tmp_path / 'tools').mkdir(); (tmp_path / 'tools/stream_d435.py').write_text('# reviewed fixture')
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 255, '', 'session absent')
    monkeypatch.setattr(transport.subprocess, 'run', run)
    stream = transport.CameraStream(tmp_path, tmp_path / 'socket')
    with pytest.raises(RuntimeError, match='SSH'): stream.start(lambda frame: None, lambda error: None)
    assert len(calls) == 1 and '-O' in calls[0] and 'check' in calls[0]
    assert 'ControlMaster=no' in calls[0] and 'NumberOfPasswordPrompts=0' in calls[0]


@pytest.mark.parametrize('sequences', [[1], [1, 1]])
@pytest.mark.parametrize('depth_width', [640, 848])
@pytest.mark.parametrize('continuous', [False, True])
def test_reader_calls_only_complete_frames_and_stop_cleans_only_owned_process(tmp_path, monkeypatch, sequences, depth_width, continuous):
    (tmp_path / 'tools').mkdir(); (tmp_path / 'tools/stream_d435.py').write_text('# reviewed fixture')
    calls, popens, received, errors = [], [], [], []
    finished = threading.Event()
    class Process:
        def __init__(self, command, **kwargs):
            popens.append((command, kwargs)); self.returncode = None; self.terminated = False
            self.stdin = io.BytesIO(); self.stderr = io.BytesIO(b'camera log\n')
            self.stdout = io.BytesIO(b''.join(packet(stream.source_session, seq, metadata_change={'native_depth_width': depth_width}) for seq in sequences))
        def poll(self): return self.returncode
        def terminate(self): self.terminated = True; self.returncode = -15
        def kill(self): self.returncode = -9
        def wait(self, timeout=None):
            if self.returncode is None: raise subprocess.TimeoutExpired('own ssh', timeout)
            return self.returncode
    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, '/tmp/g1d-vision-Abc123xy\n' if command[-1].startswith('mktemp') else '', '')
    monkeypatch.setattr(transport.subprocess, 'run', run)
    monkeypatch.setattr(transport.subprocess, 'Popen', Process)
    stream = transport.CameraStream(tmp_path, tmp_path / 'socket', depth_width=depth_width, continuous=continuous)
    def on_frame(frame): received.append(frame)
    def on_error(error): errors.append(error); finished.set()
    stream.start(on_frame, on_error)
    assert finished.wait(2)
    stream.stop(); stream.stop()
    assert len(received) == 1 and errors
    if len(sequences) == 2: assert 'duplicate' in errors[0]
    assert 'stream_d435.py' in popens[0][0][-1]
    assert f'--depth-width {depth_width}' in popens[0][0][-1]
    assert ('--continuous' in popens[0][0][-1]) is continuous
    assert ('--max-seconds 1800.0' in popens[0][0][-1]) is not continuous
    assert 'exec ' in popens[0][0][-1] and not popens[0][1].get('shell', False)
    assert calls[-1][-1] == 'rm -rf -- /tmp/g1d-vision-Abc123xy'
    assert not any('pkill' in str(command) or '-O exit' in str(command) for command in calls)


def test_transport_continuous_mode_requires_explicit_boolean():
    assert transport.CameraStream('.', '/tmp/unused').continuous is False
    for value in (None, 'true', 1, 0):
        with pytest.raises(ValueError, match='continuous'):
            transport.CameraStream('.', '/tmp/unused', continuous=value)


@pytest.mark.parametrize('width', [True, False, '640', 640., 848., 0, 1280, None])
def test_invalid_depth_width_is_rejected_without_starting_transport(tmp_path, width):
    with pytest.raises(ValueError, match='depth_width'):
        transport.CameraStream(tmp_path, tmp_path / 'socket', depth_width=width)


def test_camera_stream_depth_width_default():
    assert transport.CameraStream('.', '/tmp/test-unused-socket').depth_width == 640


@pytest.mark.parametrize('change', [
    {'native_depth_width': 848}, {'native_depth_width': 640},
])
def test_native_profile_does_not_change_aligned_pixels_or_intrinsics(change):
    frame = transport.read_frame(io.BytesIO(packet(metadata_change=change)))
    assert frame['depth_raw'].shape == (480, 640)
    assert frame['metadata']['native_depth_width'] == change['native_depth_width']
    assert frame['metadata']['color_intrinsics']['fx'] == 600.


@pytest.mark.parametrize('change', [
    {'native_depth_width': 1280}, {'native_depth_width': 848.},
    {'native_depth_height': 720}, {'native_depth_fps': 15},
    {'native_depth_fps': True},
])
def test_invalid_native_profile_metadata_is_rejected(change):
    with pytest.raises(transport.FrameProtocolError, match='native depth profile'):
        transport.read_frame(io.BytesIO(packet(metadata_change=change)))


@pytest.mark.parametrize('requested,actual,legacy,accepted', [
    (640, 640, False, True), (848, 848, False, True),
    (640, 848, False, False), (848, 640, False, False),
    (848, 640, True, False), (640, 640, True, True),
])
def test_reader_only_publishes_matching_native_profile(requested, actual, legacy, accepted, tmp_path):
    stream = transport.CameraStream(tmp_path, tmp_path / 'unused-socket', depth_width=requested)
    received, errors = [], []
    data = packet(stream.source_session, legacy_native=legacy,
                  metadata_change=None if legacy else {'native_depth_width': actual})
    class FinishedProcess:
        stdout = io.BytesIO(data)
        stdin = None
        def poll(self): return 0
    stream._process = FinishedProcess()
    stream._on_frame = received.append
    stream._on_error = errors.append
    stream._read_frames()
    assert bool(received) is accepted
    assert errors
    if not accepted:
        assert 'native depth profile' in errors[0]


def test_legacy_recorded_packet_is_read_without_inventing_native_profile():
    frame = transport.read_frame(io.BytesIO(packet(legacy_native=True)))
    assert 'native_depth_width' not in frame['metadata']
    assert frame['depth_raw'].shape == (480, 640)


def test_partial_native_metadata_is_rejected():
    data = packet(legacy_native=True, metadata_change={'native_depth_width': 848})
    with pytest.raises(transport.FrameProtocolError, match='native depth profile'):
        transport.read_frame(io.BytesIO(data))


@pytest.mark.parametrize('change,reason', [
    ({'color_timestamp_domain': 'system_time'}, 'domains differ'),
    ({'color_timestamp_ms': 84.}, 'skew'),
    ({'depth_timestamp_domain': ''}, 'domain'),
])
def test_rgbd_requires_comparable_synchronous_device_timestamps(change, reason):
    with pytest.raises(transport.FrameProtocolError, match=reason):
        transport.read_frame(io.BytesIO(packet(metadata_change=change)))


def test_rgbd_skew_limit_is_explicit_milliseconds_and_configurable():
    data = packet(metadata_change={'depth_timestamp_ms': 1000., 'color_timestamp_ms': 1012.})
    assert transport.read_frame(io.BytesIO(data), max_rgbd_skew_ms=12.)
    with pytest.raises(transport.FrameProtocolError, match='skew'):
        transport.read_frame(io.BytesIO(data), max_rgbd_skew_ms=10.)
    for invalid in (True, 0, -1, 101, float('nan')):
        with pytest.raises(ValueError, match='max_rgbd_skew_ms'):
            transport.CameraStream('.', '/tmp/unused', max_rgbd_skew_ms=invalid)


@pytest.mark.parametrize('change,reason', [
    ({'depth_timestamp_domain': 'system_time', 'color_timestamp_domain': 'system_time'}, 'domain changed'),
    ({'depth_timestamp_ms': 100., 'color_timestamp_ms': 100.}, 'device timestamp'),
    ({'depth_timestamp_ms': 99., 'color_timestamp_ms': 99.}, 'device timestamp'),
    ({'source_session': 'another'}, 'source session'),
])
def test_timing_guard_rejects_epoch_change_or_nonincreasing_time_without_advancing(change, reason):
    first = dict(source_session='source', depth_timestamp_domain='hardware_clock',
                 color_timestamp_domain='hardware_clock', depth_timestamp_ms=100., color_timestamp_ms=100.)
    guard = transport.FrameTimingGuard()
    guard.check(first)
    accepted = guard.previous
    following = {**first, 'depth_timestamp_ms': 133., 'color_timestamp_ms': 133., **change}
    with pytest.raises(transport.FrameProtocolError, match=reason):
        guard.check(following)
    assert guard.previous == accepted
    guard.check({**first, 'depth_timestamp_ms': 150., 'color_timestamp_ms': 150.})


def test_transport_rejects_timestamp_reset_even_when_sequence_and_frame_numbers_increase(tmp_path):
    stream = transport.CameraStream(tmp_path, tmp_path/'unused')
    payload = packet(stream.source_session, 1) + packet(stream.source_session, 2,
        metadata_change={'depth_timestamp_ms': 20., 'color_timestamp_ms': 20.})
    class FinishedProcess:
        stdout = io.BytesIO(payload)
        stdin = None
        def poll(self): return 0
    stream._process = FinishedProcess()
    received, errors = [], []
    stream._on_frame, stream._on_error = received.append, errors.append
    stream._read_frames()
    assert len(received) == 1
    assert 'device timestamp' in errors[0]


def test_optional_board_timing_is_local_only_and_cannot_go_backwards():
    valid = dict(board_receive_to_encode_start_ms=12., board_receive_to_encode_complete_ms=22.)
    metadata = transport.read_frame(io.BytesIO(packet(metadata_change=valid)))['metadata']
    assert metadata['board_receive_to_encode_complete_ms'] == 22.
    for change in ({'board_receive_to_encode_start_ms': 12.},
                   {**valid, 'board_receive_to_encode_complete_ms': 2.}):
        with pytest.raises(transport.FrameProtocolError, match='board-local'):
            transport.read_frame(io.BytesIO(packet(metadata_change=change)))
