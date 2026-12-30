import importlib.util
import os
import signal
from pathlib import Path
import threading
import time
from uuid import uuid4
from types import SimpleNamespace

import numpy as np
import pytest


def helper():
    path = Path(__file__).parents[1] / 'tools/stream_d435.py'
    spec = importlib.util.spec_from_file_location('camera_stream_helper', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_latest_frame_slot_discards_queued_history():
    module = helper(); slot = module.LatestFrame()
    for seq in range(1, 100): slot.publish({'metadata': {'seq': seq}})
    assert slot.after(0, .01)['metadata']['seq'] == 99
    assert slot.after(99, .01) is None


def test_packet_limits_and_clean_json_only():
    module = helper()
    with pytest.raises(ValueError): module.pack_frame({'x': float('nan')}, b'a', b'b')
    with pytest.raises(ValueError): module.pack_frame({}, b'a' * (8 * 1024 * 1024), b'b')
    assert module.pack_frame({}, b'a', b'b').startswith(b'G1RGBD01')


def test_nonblocking_packet_writer_stops_when_pipe_is_full():
    module = helper(); read_fd, write_fd = os.pipe(); stop = threading.Event()
    outcome = []
    try:
        os.set_blocking(write_fd, False)
        def writer(): outcome.append(module.write_packet(write_fd, b'x' * (1024 * 1024), stop, time.monotonic() + 5))
        thread = threading.Thread(target=writer); thread.start()
        stop.set(); thread.join(1)
        assert not thread.is_alive() and outcome == [False]
    finally:
        os.close(read_fd); os.close(write_fd)


def test_stdin_eof_requests_shutdown():
    module = helper(); read_fd, write_fd = os.pipe(); os.close(write_fd)
    stop = threading.Event()
    try:
        module.monitor_stdin(read_fd, stop)
        assert stop.is_set()
    finally: os.close(read_fd)


def test_cleanup_can_only_remove_its_exact_temporary_script_parent(tmp_path):
    module = helper()
    with pytest.raises(ValueError): module.cleanup_owned_directory(str(tmp_path))
    assert tmp_path.exists()


@pytest.mark.parametrize('depth_width', [640, 848])
def test_pipeline_always_stops_on_capture_failure_and_fixed_configuration(monkeypatch, depth_width):
    module = helper(); settings = []; stopped = []
    class Config:
        def enable_device(self, value): settings.append(('device', value))
        def enable_stream(self, *values): settings.append(values)
    class Pipeline:
        def start(self, config): return active_profile(depth_width)
        def stop(self): stopped.append(True)
    rs = SimpleNamespace(pipeline=Pipeline, config=Config, align=lambda value: object(),
        stream=SimpleNamespace(depth='depth', color='color'), format=SimpleNamespace(z16='z16', bgr8='bgr8'))
    def fail(*args, **kwargs): raise RuntimeError('synthetic camera failure')
    monkeypatch.setattr(module, 'capture_frames', fail)
    read_fd, write_fd = os.pipe()
    args = SimpleNamespace(serial='000000000001', max_seconds=2., send_fps=15., source_session=str(uuid4()), depth_width=depth_width)
    try:
        with pytest.raises(RuntimeError, match='synthetic camera failure'):
            module.run_stream(args, rs, None, np, input_fd=None, output_fd=write_fd)
        assert stopped == [True]
        assert settings == [('device', '000000000001'), ('depth', depth_width, 480, 'z16', 30), ('color', 640, 480, 'bgr8', 30)]
    finally: os.close(read_fd); os.close(write_fd)


@pytest.mark.parametrize('native_width', [640, 848])
def test_capture_warmup_dedup_and_original_frame_metadata(native_width):
    module = helper(); slot = module.LatestFrame(); stop = threading.Event()
    numbers = iter([*range(1, 31), 31, 31, 32])
    intrinsics = SimpleNamespace(fx=600., fy=600., ppx=320., ppy=240., model='none', coeffs=[0.] * 5)
    class Frame:
        def __init__(self, number, depth=False, width=640): self.number, self.depth, self.width = number, depth, width
        def get_frame_number(self): return self.number
        def get_timestamp(self): return self.number * 33.
        def get_frame_timestamp_domain(self): return 'hardware_clock'
        def get_data(self):
            return np.full((480, self.width) if self.depth else (480, 640, 3), 1000 if self.depth else 42,
                           dtype=np.uint16 if self.depth else np.uint8)
        @property
        def profile(self): return SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(intrinsics=intrinsics))
    class Frames:
        def __init__(self, number, aligned=False): self.number, self.aligned = number, aligned
        def get_depth_frame(self): return Frame(self.number, True, 640 if self.aligned else native_width)
        def get_color_frame(self): return Frame(self.number)
    class Pipeline:
        def wait_for_frames(self, timeout_ms):
            number = next(numbers)
            if number == 32: stop.set()
            return Frames(number)
    profile = active_profile(native_width)
    module.capture_frames(Pipeline(), SimpleNamespace(process=lambda frames: Frames(frames.number, aligned=True)), profile,
        fake_rs(), np, slot, stop,
        time.monotonic() + 5, str(uuid4()))
    frame = slot.after(0, .01)
    assert frame['metadata']['seq'] == 2
    assert frame['metadata']['depth_frame_number'] == frame['metadata']['color_frame_number'] == 32
    assert frame['metadata']['depth_timestamp_ms'] == 1056.
    assert frame['metadata']['captured_unix_s'] == frame['metadata']['board_received_unix_s']
    assert frame['metadata']['timestamp_semantics'] == 'board_receipt_not_exposure'
    assert frame['depth_raw'].dtype == np.uint16
    assert frame['depth_raw'].shape == (480, 640)
    assert frame['metadata']['native_depth_width'] == native_width
    assert frame['metadata']['native_depth_height'] == 480
    assert frame['metadata']['native_depth_fps'] == 30
    assert frame['metadata']['color_intrinsics']['fx'] == 600.


def _capture_sequence(module, values, published):
    """Feed only synthetic frames; collect every frame the helper publishes."""
    stop = threading.Event()
    sequence = iter(enumerate(values))
    intrinsics = SimpleNamespace(fx=600., fy=600., ppx=320., ppy=240., model='none', coeffs=[0.] * 5)
    class Frame:
        def __init__(self, number, depth=False, timestamp=0.): self.number, self.depth, self.timestamp = number, depth, timestamp
        def get_frame_number(self): return self.number
        def get_timestamp(self): return self.timestamp
        def get_frame_timestamp_domain(self): return 'hardware_clock'
        def get_data(self):
            return np.zeros((480, 640) if self.depth else (480, 640, 3),
                            dtype=np.uint16 if self.depth else np.uint8)
        @property
        def profile(self): return SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(intrinsics=intrinsics))
    class Pipeline:
        def wait_for_frames(self, timeout_ms):
            index, pair = next(sequence)
            if index == len(values) - 1: stop.set()
            depth, color = pair if isinstance(pair, tuple) else (pair, pair)
            return SimpleNamespace(get_depth_frame=lambda: Frame(depth, True, index*33.),
                                   get_color_frame=lambda: Frame(color, timestamp=index*33.))
    device = SimpleNamespace(first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: .001),
                             get_info=lambda key: '000000000001')
    module.capture_frames(Pipeline(), SimpleNamespace(process=lambda frames: frames),
        active_profile(), fake_rs(), np,
        SimpleNamespace(publish=published.append), stop, time.monotonic() + 5, str(uuid4()))


@pytest.mark.parametrize('values,expected', [
    ([100, 101, 1, *range(2, 33)], (32, 32)),
    ([*range(1, 30), (30, 1), *[(n, n - 29) for n in range(31, 62)]], (61, 32)),
])
def test_warmup_reset_restarts_baseline_and_never_publishes_reset_frames(values, expected):
    published = []
    _capture_sequence(helper(), values, published)
    assert len(published) == 1
    metadata = published[0]['metadata']
    assert metadata['seq'] == 1
    assert (metadata['depth_frame_number'], metadata['color_frame_number']) == expected


@pytest.mark.parametrize('values,previous,current', [
    ([*range(1, 31), 20], (30, 30), (20, 20)),
    ([*range(1, 32), (32, 12)], (31, 31), (32, 12)),
])
def test_frame_reset_after_warmup_is_fatal_with_previous_and_current_numbers(values, previous, current):
    published = []
    with pytest.raises(RuntimeError) as caught:
        _capture_sequence(helper(), values, published)
    assert 'frame number moved backwards' in str(caught.value)
    assert f'previous depth={previous[0]}, color={previous[1]}' in str(caught.value)
    assert f'current depth={current[0]}, color={current[1]}' in str(caught.value)
    assert all(frame['metadata']['depth_frame_number'] != current[0] for frame in published)


def fake_rs():
    return SimpleNamespace(camera_info=SimpleNamespace(serial_number='serial'),
                           stream=SimpleNamespace(depth='depth', color='color'))


def active_profile(width=640, height=480, fps=30):
    device = SimpleNamespace(first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: .001),
                             get_info=lambda key: '000000000001')
    video = SimpleNamespace(width=lambda: width, height=lambda: height, fps=lambda: fps)
    return SimpleNamespace(get_device=lambda: device,
        get_stream=lambda stream: SimpleNamespace(as_video_stream_profile=lambda: video))


def test_helper_depth_width_defaults_to_640_and_accepts_848():
    module = helper(); session = str(uuid4())
    assert module.parse_args(['--source-session', session]).depth_width == 640
    assert module.parse_args(['--source-session', session, '--depth-width', '848']).depth_width == 848


@pytest.mark.parametrize('value', ['0', '1280', '640.0', 'true'])
def test_helper_rejects_invalid_depth_width_before_camera_import(value):
    with pytest.raises(SystemExit) as exc:
        helper().parse_args(['--source-session', str(uuid4()), '--depth-width', value])
    assert exc.value.code == 2


def test_active_profile_mismatch_stops_pipeline_before_publishing(monkeypatch):
    module = helper(); stopped = []; called = []
    class Config:
        def enable_device(self, value): pass
        def enable_stream(self, *values): pass
    class Pipeline:
        def start(self, config): return active_profile(640)
        def stop(self): stopped.append(True)
    rs = fake_rs(); rs.pipeline=Pipeline; rs.config=Config; rs.align=lambda value: object()
    rs.format=SimpleNamespace(z16='z16', bgr8='bgr8')
    monkeypatch.setattr(module, 'capture_frames', lambda *args: called.append(True))
    args = module.parse_args(['--source-session', str(uuid4()), '--depth-width', '848', '--max-seconds', '.1'])
    read_fd, write_fd = os.pipe()
    try:
        with pytest.raises(RuntimeError, match='native depth profile'):
            module.run_stream(args, rs, None, np, input_fd=None, output_fd=write_fd)
        assert stopped == [True]
        assert called == []
    finally:
        os.close(read_fd); os.close(write_fd)


def test_capture_timing_rejects_domain_switch_duplicate_and_rgbd_skew():
    module = helper()
    def frame(timestamp, domain='hardware_clock'):
        return SimpleNamespace(get_timestamp=lambda: timestamp,
                               get_frame_timestamp_domain=lambda: domain)
    first = module.check_frame_timing(frame(1000.), frame(1010.))
    assert first == ('hardware_clock', 1000., 1010.)
    for depth, color, reason in (
        (frame(1033., 'system_time'), frame(1043., 'system_time'), 'domain changed'),
        (frame(1000.), frame(1010.), 'device timestamp'),
        (frame(1033.), frame(1090.), 'skew'),
        (frame(1033.), frame(1033., 'system_time'), 'domains differ'),
    ):
        with pytest.raises(RuntimeError, match=reason):
            module.check_frame_timing(depth, color, first)
    assert module.check_frame_timing(frame(1033.), frame(1043.), first, max_rgbd_skew_ms=10.)


def test_helper_has_explicit_bounded_millisecond_sync_option():
    module = helper()
    args = ['--source-session', str(uuid4())]
    assert module.parse_args(args).max_rgbd_skew_ms == 50.
    assert module.parse_args(args+['--max-rgbd-skew-ms', '15']).max_rgbd_skew_ms == 15.
    for value in ('0', '-1', '101', 'nan'):
        with pytest.raises(SystemExit):
            module.parse_args(args+['--max-rgbd-skew-ms', value])


def test_continuous_is_explicit_and_bounded_diagnostics_remain_default():
    module = helper(); argv = ['--source-session', str(uuid4())]
    args = module.parse_args(argv)
    assert args.continuous is False and args.max_seconds == 1800.
    assert module.parse_args(argv+['--continuous']).continuous is True
    assert module.parse_args(argv+['--max-seconds', '5']).max_seconds == 5.
    with pytest.raises(SystemExit):
        module.parse_args(argv+['--continuous', '--max-seconds', '5'])


@pytest.mark.parametrize('trigger', ['eof', 'sigterm'])
def test_continuous_ignores_lifetime_limit_but_stops_pipeline_on_shutdown(monkeypatch, trigger):
    module = helper(); stopped = []; deadlines = []; timers = []
    incoming, input_writer = os.pipe(); output_reader, outgoing = os.pipe()
    class Config:
        def enable_device(self, value): pass
        def enable_stream(self, *values): pass
    class Pipeline:
        def start(self, config):
            callback = (lambda: os.close(input_writer)) if trigger == 'eof' else (
                lambda handler=signal.getsignal(signal.SIGTERM): handler(signal.SIGTERM, None))
            timer = threading.Timer(.08, callback); timers.append(timer); timer.start()
            return active_profile()
        def stop(self): stopped.append(True)
    rs = fake_rs(); rs.pipeline=Pipeline; rs.config=Config; rs.align=lambda value: object()
    rs.format=SimpleNamespace(z16='z16', bgr8='bgr8')
    def capture(*args, **kwargs):
        deadlines.append(args[7])
        args[6].wait(1.)
    monkeypatch.setattr(module, 'capture_frames', capture)
    args = SimpleNamespace(serial='000000000001', max_seconds=.01, continuous=True,
                           send_fps=15., source_session=str(uuid4()))
    began = time.monotonic()
    try:
        module.run_stream(args, rs, None, np, input_fd=incoming, output_fd=outgoing)
        assert time.monotonic()-began >= .06
        assert deadlines == [float('inf')]
        assert stopped == [True]
    finally:
        for timer in timers: timer.join(1.)
        for fd in (incoming, input_writer, output_reader, outgoing):
            try: os.close(fd)
            except OSError: pass


def test_cleanup_watchdog_waits_for_shutdown_then_exits_only_own_process(monkeypatch):
    module = helper(); stop = threading.Event(); cleaned = threading.Event(); exited = threading.Event(); codes = []
    monkeypatch.setattr(module.os, '_exit', lambda code: (codes.append(code), exited.set()))
    thread = threading.Thread(target=module.shutdown_watchdog, args=(stop, cleaned, None),
                              kwargs={'cleanup_seconds': .02}, daemon=True)
    thread.start()
    assert not exited.wait(.03)  # Continuous streaming has no wall-clock cutoff.
    stop.set()
    assert exited.wait(.3)
    thread.join(.3)
    assert codes == [124]


def test_cleanup_watchdog_keeps_bounded_deadline_and_allows_clean_shutdown(monkeypatch):
    module = helper(); stop = threading.Event(); cleaned = threading.Event(); codes = []
    monkeypatch.setattr(module.os, '_exit', codes.append)
    thread = threading.Thread(target=module.shutdown_watchdog, args=(stop, cleaned, .02),
                              kwargs={'cleanup_seconds': .2}, daemon=True)
    thread.start()
    assert stop.wait(.3)
    cleaned.set(); thread.join(.3)
    assert not thread.is_alive() and codes == []


@pytest.mark.parametrize('stall', ['start', 'stop'])
def test_continuous_eof_still_bounds_a_stalled_sdk_call(monkeypatch, stall):
    module = helper(); entered = threading.Event(); release = threading.Event(); exited = threading.Event()
    incoming, input_writer = os.pipe(); output_reader, outgoing = os.pipe(); failures = []
    watchdog = module.shutdown_watchdog
    monkeypatch.setattr(module, 'shutdown_watchdog', lambda *args: watchdog(*args, cleanup_seconds=.03))
    monkeypatch.setattr(module.os, '_exit', lambda code: exited.set())
    class Config:
        def enable_device(self, value): pass
        def enable_stream(self, *values): pass
    class Pipeline:
        def start(self, config):
            entered.set()
            if stall == 'start': release.wait(2.)
            return active_profile()
        def stop(self):
            if stall == 'stop': release.wait(2.)
    rs = fake_rs(); rs.pipeline=Pipeline; rs.config=Config; rs.align=lambda value: object()
    rs.format=SimpleNamespace(z16='z16', bgr8='bgr8')
    monkeypatch.setattr(module, 'capture_frames', lambda *args, **kwargs: args[6].wait(1.))
    args = SimpleNamespace(serial='000000000001', max_seconds=.01, continuous=True,
                           send_fps=15., source_session=str(uuid4()))
    def run():
        try: module.run_stream(args, rs, None, np, input_fd=incoming, output_fd=outgoing)
        except Exception as exc: failures.append(exc)
    worker = threading.Thread(target=run); worker.start()
    try:
        assert entered.wait(1.)
        os.close(input_writer)
        assert exited.wait(1.)
    finally:
        release.set(); worker.join(2.)
        for fd in (incoming, input_writer, output_reader, outgoing):
            try: os.close(fd)
            except OSError: pass
    assert not worker.is_alive() and not failures
