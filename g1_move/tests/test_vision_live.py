"""Offline service/recording contracts; the stream never invokes SSH or a camera."""
import csv
import json
from pathlib import Path
import shutil
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from g1_move import vision_live
from g1_move.vision_live import FrameRecording, LiveVision


pytest.importorskip("norfair")


def wait_for(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    assert predicate(), "offline worker did not reach the expected state"


def frame(seq=0, session="camera_session", *, tiny=False):
    height, width = (3, 4) if tiny else (480, 640)
    color = np.zeros((height, width, 3), dtype=np.uint8)
    color[:] = [10, 20, 30]
    return {"color_bgr": color, "depth_raw": np.full((height, width), 523, dtype=np.uint16),
            "metadata": {"camera_serial": "000000000001", "source_session": session,
                         "seq": seq, "depth_timestamp_ms": 1000 + seq * 200,
                         "color_timestamp_ms": 1000 + seq * 200,
                         "depth_timestamp_domain": "hardware_clock", "color_timestamp_domain": "hardware_clock",
                         "depth_scale_m_per_unit": .001,
                         "color_shape": [height, width, 3], "depth_shape": [height, width]}}


def location(x=.1, state="observed"):
    return {"id": "object_001", "track_id": "track_1", "state": state,
            "center_camera_m": [x, 0, .5] if state == "observed" else None,
            "filtered_camera_m": [9, 9, 9],
            "last_observed_m": [.1, 0, .5],
            "position_method": "observed_cluster_centroid", "measurement_source": "geometry"}


def result(seq, rows=None, **extra):
    return {"sample_id": f"camera_session:{seq}", "processing_ms": 12.5,
            "localizations": [location()] if rows is None else rows, **extra}


def processor(source, calibration, config, roi):
    row = location(.1 + source["metadata"]["seq"] * .001)
    row.pop("track_id")
    row.pop("state")
    row.pop("filtered_camera_m")
    return {"localizations": [row], "geometry": {"clusters": [{"id": "object_001"}]},
            "visual_blockers": [], "width": 640, "height": 480,
            "execution_allowed": False, "hardware_commands_sent": 0}


class FakeStream:
    def __init__(self):
        self.ready = threading.Event()
        self.stop_calls = 0

    def start(self, on_frame, on_error):
        self.on_frame, self.on_error = on_frame, on_error
        self.ready.set()

    def emit(self, source):
        self.on_frame(source)

    def stop(self):
        self.stop_calls += 1


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "config").mkdir(parents=True)
    originals = Path(__file__).resolve().parents[1] / "config"
    for name in ("grasp_calibration.json", "perception_scene.json"):
        shutil.copyfile(originals / name, root / "config" / name)
    session = root / "runs" / "test_vision"
    (session / "snapshots").mkdir(parents=True)
    return root, session


def test_default_web_camera_requests_continuous_mode_and_explicit_stop(project, monkeypatch):
    from g1_move import vision_stream_transport
    calls = []; stream = FakeStream()
    def camera(*args, **kwargs):
        calls.append(kwargs)
        return stream
    monkeypatch.setattr(vision_stream_transport, 'CameraStream', camera)
    live = LiveVision(*project, ssh_socket='/tmp/offline-unused', processor=processor)
    try:
        live.start()
        assert stream.ready.wait(3)
        assert calls[0]['continuous'] is True
    finally:
        live.stop()
    assert stream.stop_calls >= 1


def test_running_only_snapshot_refuses_stopped_state_without_starting_stream(project):
    live = LiveVision(*project, stream_factory=lambda: pytest.fail('opened another camera'))
    with live.lock:
        live.latest = frame(1)
        live._last_received = time.monotonic()
        live.state = 'stopped'
    with pytest.raises(ValueError, match='运行'):
        live.save_snapshot(require_running=True)
    assert list((project[1]/'snapshots').iterdir()) == []


@pytest.mark.parametrize('change', ['stop', 'generation', 'source_session', 'saved_frame_stale'])
def test_running_only_snapshot_rechecks_stream_identity_after_file_save(project, monkeypatch, change):
    live = LiveVision(*project, stream_factory=lambda: pytest.fail('opened another camera'))
    with live.lock:
        live.latest = frame(1)
        live._source_session = 'camera_session'
        live._last_received = time.monotonic()
        live.state = 'running'
        live.stop_event.clear()
    write_json = vision_live._write_json
    def changed(path, value):
        write_json(path, value)
        with live.lock:
            if change == 'stop':
                live.state = 'stopped'; live.stop_event.set()
            elif change == 'generation': live._generation += 1
            elif change == 'source_session': live._source_session = 'new_camera_session'
            else: monkeypatch.setattr(vision_live.time, 'monotonic', lambda: live._last_received+2.)
    monkeypatch.setattr(vision_live, '_write_json', changed)
    with pytest.raises(ValueError, match='变化|停止|过期'):
        live.save_snapshot(require_running=True)


def test_running_only_snapshot_returns_same_frame_path_without_new_stream(project):
    live = LiveVision(*project, stream_factory=lambda: pytest.fail('opened another camera'))
    with live.lock:
        live.latest = frame(1)
        live._source_session = 'camera_session'
        live._last_received = time.monotonic()
        live.state = 'running'
        live.stop_event.clear()
    path = live.save_snapshot(require_running=True)
    metadata = json.loads((path/'metadata.json').read_text())
    assert metadata['source_session'] == 'camera_session' and metadata['seq'] == 1


def test_live_reflection_prediction_uses_capture_time_and_not_host_now(project):
    stream = FakeStream()

    def moving_cube(source, *args):
        seq = source['metadata']['seq']
        value = processor(source, *args)
        if seq >= 20:
            value['localizations'] = []
            value['geometry']['clusters'] = []
        else:
            value['localizations'][0]['center_camera_m'] = [.1 + .15 * seq * .2, 0., .5]
        return value

    live = LiveVision(*project, stream_factory=lambda: stream, processor=moving_cube, target_hz=50)
    try:
        live.start()
        assert stream.ready.wait(3)
        identifier = None
        for seq in range(30):
            stream.emit(frame(seq))
            wait_for(lambda: live.status()['metrics']['processed_frames'] == seq + 1)
            result = live.status()['last_result']
            row = result['localizations'][0]
            identifier = identifier or row['track_id']
            assert row['track_id'] == identifier
            assert row['prediction']['reason'] == 'source_to_host_clock_unverified'
            if seq >= 20:
                assert row['state'] == 'missing' and row['center_camera_m'] is None
                prediction = row['capture_prediction']
                assert prediction['state'] == 'available', prediction
                assert prediction['position_camera_m'] == pytest.approx([.1+.15*seq*.2, 0., .5], abs=.005)
                assert prediction['target_timestamp_s'] == pytest.approx(1.+seq*.2)
                assert prediction['time_basis'] == 'current_frame_capture_time'
                assert prediction['camera_motion_compensated'] is False
                assert prediction['execution_allowed'] is False
        live.stop()
        prediction = live.status()['last_result']['localizations'][0]['capture_prediction']
        assert prediction['state'] == 'unavailable'
        assert prediction['position_camera_m'] is None
    finally:
        live.stop()


def test_live_lifecycle_latest_slot_duplicate_rejection_and_old_generation(project):
    streams, calls = [], []
    entered, release = threading.Event(), threading.Event()

    def factory():
        stream = FakeStream()
        streams.append(stream)
        return stream

    def blocking_processor(source, *args):
        seq = source["metadata"]["seq"]
        calls.append(seq)
        if len(calls) == 1:
            entered.set()
            assert release.wait(3)
        return processor(source, *args)

    live = LiveVision(*project, stream_factory=factory, processor=blocking_processor, target_hz=50)
    try:
        live.start()
        wait_for(lambda: streams and streams[0].ready.is_set())
        streams[0].emit(frame(0))
        assert entered.wait(3)
        streams[0].emit(frame(1))
        streams[0].emit(frame(1))  # duplicate source sequence
        streams[0].emit(frame(0))  # out of order
        streams[0].emit(frame(2))  # replaces unprocessed frame 1
        assert live.status()["metrics"]["received_frames"] == 3
        assert live.status()["metrics"]["skipped_frames"] == 1
        release.set()
        wait_for(lambda: live.status()["metrics"]["processed_frames"] == 2)
        assert calls == [0, 2]
        status = live.status()
        assert status["state"] == "running"
        assert status["last_result"]["sample_id"] == "camera_session:2"
        assert status["last_result"]["localizations"][0]["center_camera_m"] == pytest.approx([.102, 0, .5])
        assert status["last_result"]["localizations"][0]["state"] == "observed"
        assert status["hardware_commands_sent"] == 0 and not status["execution_allowed"]
        assert live.image("camera_session:2").startswith(b"\xff\xd8")
        saved = live.save_snapshot()
        assert {p.name for p in saved.iterdir()} == {"color.png", "depth_raw.png", "depth_preview.png", "metadata.json"}
        assert len(streams) == 1  # saving a snapshot must not open another stream
        live.stop()
        assert not live.worker.is_alive()
        assert streams[0].stop_calls >= 1
        live.start()
        wait_for(lambda: len(streams) == 2 and streams[1].ready.is_set())
        streams[0].emit(frame(3))  # old callback cannot pollute the new run
        assert live.status()["metrics"]["received_frames"] == 0
        streams[1].emit(frame(0, "new_session"))
        wait_for(lambda: live.status()["metrics"]["processed_frames"] == 1)
        assert live.status()["last_result"]["sample_id"] == "new_session:0"
    finally:
        release.set()
        live.stop()


def test_live_processing_failure_is_recorded_in_denominator_and_recovery_uses_new_frame(project):
    stream = FakeStream()

    def fail_once(source, *args):
        if source["metadata"]["seq"] == 1:
            raise ValueError("injected geometry failure")
        return processor(source, *args)

    live = LiveVision(*project, stream_factory=lambda: stream, processor=fail_once, target_hz=50)
    try:
        live.start()
        assert stream.ready.wait(3)
        stream.emit(frame(0))
        wait_for(lambda: live.status()["state"] == "running")
        live.record(3)
        stream.emit(frame(1))
        wait_for(lambda: live.status()["metrics"]["processed_frames"] == 2)
        assert live.status()["last_result"]["localizations"] == []
        assert "injected geometry failure" in live.status()["last_result"]["error"]
        stream.emit(frame(2))
        wait_for(lambda: live.status()["metrics"]["processed_frames"] == 3)
        wait_for(lambda: live.recording.status()["sample_count"] == 2)
        recorded = live.stop_recording()
        assert recorded["finished"] and not recorded["active"]
        assert recorded["summary"]["total_samples"] == 2
        assert recorded["summary"]["failed_samples"] == 1
        track = recorded["summary"]["tracks"][0]
        assert track["n_valid"] == 1 and track["missing_count"] == 1
        assert track["history"][0]["xyz_mm"] is None
        assert live.recording_file(recorded["id"], "json").is_file()
        assert live.recording_file(recorded["id"], "csv").is_file()
        with pytest.raises(ValueError):
            live.recording_file("unknown", "json")
    finally:
        live.stop()


def test_live_stream_session_change_is_error_and_stops_fake_stream(project):
    stream = FakeStream()
    live = LiveVision(*project, stream_factory=lambda: stream, processor=processor, target_hz=50)
    try:
        live.start()
        assert stream.ready.wait(3)
        stream.emit(frame(0))
        wait_for(lambda: live.status()["state"] == "running")
        stream.emit(frame(1, "unexpected_session"))
        wait_for(lambda: not live.worker.is_alive())
        assert live.status()["state"] == "error"
        assert "会话" in live.status()["error"]
        assert stream.stop_calls >= 1
        assert live.status()["metrics"]["received_frames"] == 1
    finally:
        live.stop()


def test_depth_configuration_validates_without_starting_camera(project):
    live = LiveVision(*project, stream_factory=lambda: pytest.fail('camera started'))
    initial = live.status()
    assert initial.get('capture_settings', {}).get('depth_width') == 640
    revision = initial['capture_revision']
    for invalid in (True, '848', 848.0, 1280, None):
        with pytest.raises(ValueError):
            live.set_capture({'depth_width': invalid}, expected_revision=revision)
    with pytest.raises(ValueError):
        live.set_capture({'depth_width': 848, 'robot': True}, expected_revision=revision)
    status = live.set_capture({'depth_width': 848}, expected_revision=revision)
    assert status['state'] == 'stopped' and live.worker is None
    assert status['capture_settings']['depth_width'] == 848
    assert status['capture_revision'] > revision
    with pytest.raises(ValueError, match='设置已改变'):
        live.set_capture({'depth_width': 640}, expected_revision=revision)


def test_depth_switch_finishes_recording_and_rejects_old_frames(project):
    streams = []
    def factory():
        stream = FakeStream(); streams.append(stream); return stream
    live = LiveVision(*project, stream_factory=factory, processor=processor, target_hz=50)
    try:
        live.start(); wait_for(lambda: streams and streams[0].ready.is_set())
        streams[0].emit(frame(1, 'old'))
        wait_for(lambda: live.state == 'running')
        live.record(30)
        live.set_capture({'depth_width': 848}, expected_revision=live.status()['capture_revision'])
        wait_for(lambda: len(streams) == 2 and streams[1].ready.is_set())
        assert live.recording.finished
        assert live.last_result is None and live.latest is None
        streams[0].emit(frame(2, 'old'))
        assert live.status()['metrics']['received_frames'] == 0
        new = frame(1, 'new'); new['metadata']['native_depth_width'] = 848
        streams[1].emit(new)
        wait_for(lambda: live.last_result is not None)
        assert live.last_result['source_session'] == 'new'
        assert live._processing_context['capture_settings']['depth_width'] == 848
        assert live.last_result['capture_revision'] == live.status()['capture_revision']
    finally:
        live.stop()


def test_wrong_native_depth_profile_is_not_published(project):
    stream = FakeStream()
    live = LiveVision(*project, stream_factory=lambda: stream, processor=processor)
    live.set_capture({'depth_width': 848}, expected_revision=live.status()['capture_revision'])
    try:
        live.start(); assert stream.ready.wait(3)
        stream.emit(frame(1))
        wait_for(lambda: live.state == 'error')
        assert live.last_result is None
        assert '深度分辨率' in live.error
    finally:
        live.stop()


def test_recording_duration_preserves_raw_missing_error_and_deduplicated_statistics(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(vision_live, "time", SimpleNamespace(monotonic=lambda: clock.now))
    recording = FrameRecording(tmp_path, 3)
    try:
        recording.add(frame(0, tiny=True), result(0))
        clock.now = 10.2
        recording.add(frame(1, tiny=True), result(1, [location(state="missing")]))
        clock.now = 10.4
        recording.add(frame(2, tiny=True), result(2, [], error="geometry failed"))
        recording.add(frame(2, tiny=True), result(2, [location(100)]))
        wait_for(lambda: recording.status()["sample_count"] == 4)
        clock.now = 13.01
        recording.add(frame(3, tiny=True), result(3))  # outside the recording interval
        wait_for(lambda: recording.finished)
        status = recording.status()
        assert not status["active"] and status["elapsed_s"] == 3
        assert status["sample_count"] == 4
        assert status["summary"]["total_samples"] == 3
        assert status["summary"]["duplicate_samples"] == 1
        track = status["summary"]["tracks"][0]
        assert track["n_valid"] == 1 and track["missing_count"] == 2
        assert track["history"][0]["xyz_mm"] == [100, 0, 500]
        raw = [json.loads(line) for line in (recording.path / "observations.jsonl").read_text().splitlines()]
        assert raw[0]["localizations"][0]["center_camera_m"] == [.1, 0, .5]
        assert raw[0]["localizations"][0]["filtered_camera_m"] == [9, 9, 9]
        assert raw[1]["localizations"][0]["center_camera_m"] is None
        with (recording.path / "tracks.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [rows[0][axis] for axis in ("x_m", "y_m", "z_m")] == ["0.1", "0", "0.5"]
        assert [rows[1][axis] for axis in ("x_m", "y_m", "z_m")] == ["", "", ""]
        assert rows[2]["state"] == "processing_failed"
        assert np.asarray(Image.open(recording.path / "frames/000000/depth_raw.png"))[0, 0] == 523
        assert np.asarray(Image.open(recording.path / "frames/000000/color.png"))[0, 0].tolist() == [30, 20, 10]
    finally:
        recording.stop()


def test_recording_queue_is_bounded_and_write_overload_is_explicit(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original_save = Image.Image.save

    def block_first_save(image, *args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(3)
        return original_save(image, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", block_first_save)
    recording = FrameRecording(tmp_path, 30)
    try:
        recording.add(frame(0, tiny=True), result(0))
        assert entered.wait(3)
        for seq in range(1, 14):
            recording.add(frame(seq, tiny=True), result(seq))
        assert recording.queue.qsize() == 12
        assert recording.write_dropped_count == 1
        assert not recording.accepting
        assert "写盘" in recording.error
        release.set()
        wait_for(lambda: recording.finished)
        status = recording.status()
        assert status["sample_count"] == 13
        assert status["write_dropped_count"] == 1
        assert status["error"]
        assert status["summary"]["total_samples"] == 13
    finally:
        release.set()
        recording.stop()


def test_recording_successful_empty_scene_is_not_a_processing_failure(tmp_path):
    recording = FrameRecording(tmp_path, 3)
    try:
        recording.add(frame(0, tiny=True), result(0, []))
        wait_for(lambda: recording.status()["sample_count"] == 1)
        recording.stop()
        with (recording.path / "tracks.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 1
        assert rows[0]["state"] == "no_observation"
        assert [rows[0][axis] for axis in ("x_m", "y_m", "z_m")] == ["", "", ""]
        assert recording.status()["summary"]["failed_samples"] == 0
        assert recording.status()["summary"]["total_samples"] == 1
    finally:
        recording.stop()


def test_invalid_roi_and_old_source_do_not_stop_running_stream_or_recording(project):
    stream = FakeStream()
    live = LiveVision(*project, stream_factory=lambda: stream, processor=processor, target_hz=50)
    try:
        live.start()
        assert stream.ready.wait(3)
        stream.emit(frame(0))
        wait_for(lambda: live.status()["state"] == "running")
        live.record(3)
        original_roi = list(live.roi)
        original_worker, original_generation = live.worker, live._generation
        invalid_rois = [None, [0, 0, 0, 480], [-1, 0, 640, 480], [0, 0, 641, 480],
                        [0, 0, 640, 481], [0, 0, 640.0, 480], [False, 0, 640, 480],
                        [20, 20, 10, 10], [0, 0, 640]]
        for invalid in invalid_rois:
            with pytest.raises(ValueError):
                live.set_roi(invalid, source_session="camera_session")
        with pytest.raises(ValueError, match="会话"):
            live.set_roi([0, 0, 640, 480], source_session="old_source_session")
        assert live.roi == original_roi
        assert live.worker is original_worker and live.worker.is_alive()
        assert live._generation == original_generation
        assert stream.stop_calls == 0
        assert live.state == "running"
        assert live.recording.status()["active"]
        assert live.status()["last_result"]["sample_id"] == "camera_session:0"
    finally:
        live.stop()


def test_running_roi_update_finishes_recording_and_restarts_with_new_frame_session(project):
    streams, processed_rois = [], []

    def factory():
        stream = FakeStream()
        streams.append(stream)
        return stream

    def capture_roi(source, calibration, config, roi):
        processed_rois.append(list(roi))
        return processor(source, calibration, config, roi)

    live = LiveVision(*project, stream_factory=factory, processor=capture_roi, target_hz=50)
    try:
        live.start()
        wait_for(lambda: streams and streams[0].ready.is_set())
        streams[0].emit(frame(0))
        wait_for(lambda: live.state == "running")
        old_result = live.status()["last_result"]
        old_roi = list(live.roi)
        live.record(3)
        old_recording = live.recording
        streams[0].emit(frame(1))
        wait_for(lambda: old_recording.status()["sample_count"] == 1)
        old_generation = live._generation
        changed = live.set_roi([0, 0, 640, 480], source_session="camera_session")
        assert changed["workspace_roi"] == [0, 0, 640, 480]
        assert old_recording.finished and not old_recording.accepting
        assert old_recording.status()["source_session"] == "camera_session"
        assert streams[0].stop_calls >= 1
        assert live._generation > old_generation
        wait_for(lambda: len(streams) == 2 and streams[1].ready.is_set())
        assert live.last_result is None and not live.images
        streams[0].emit(frame(2))
        assert live.status()["metrics"]["received_frames"] == 0
        streams[1].emit(frame(0, "new_roi_session"))
        wait_for(lambda: live.status()["metrics"]["processed_frames"] == 1)
        new_result = live.status()["last_result"]
        assert new_result["source_session"] == "new_roi_session"
        assert processed_rois[-1] == [0, 0, 640, 480]
        # Track IDs are scoped to their source session, never compared alone.
        old_identity = (old_result["source_session"], old_result["localizations"][0]["track_id"])
        new_identity = (new_result["source_session"], new_result["localizations"][0]["track_id"])
        assert new_identity != old_identity
        context = json.loads((old_recording.path / "session.json").read_text())["processing_context"]
        assert context["source_session"] == "camera_session"
        assert context["workspace_roi"] == old_roi
        assert json.loads((old_recording.path / "summary.json").read_text())["source_session"] == "camera_session"
        new_record = live.record(3)
        assert new_record["source_session"] == "new_roi_session"
    finally:
        live.stop()


def test_stopped_roi_update_accepts_full_image_without_starting_stream(project):
    created = []

    def factory():
        created.append(True)
        return FakeStream()

    live = LiveVision(*project, stream_factory=factory, processor=processor)
    status = live.set_roi([0, 0, 640, 480])
    assert status["workspace_roi"] == [0, 0, 640, 480]
    assert status["state"] == "stopped"
    assert created == []
    assert live.worker is None and live.stream is None
    assert status["last_result"] is None


def test_recording_source_session_is_present_while_active_and_in_saved_summary(tmp_path):
    context = {"source_session": "recording_source", "workspace_roi": [0, 0, 640, 480],
               "tracking": {"backend": "norfair", "backend_version": "2.3.0"}}
    recording = FrameRecording(tmp_path, 3, context=context)
    try:
        assert recording.status()["source_session"] == "recording_source"
        recording.add(frame(0, "recording_source", tiny=True),
                      {**result(0), "sample_id": "recording_source:0"})
        wait_for(lambda: recording.status()["sample_count"] == 1)
        recording.stop()
        assert recording.status()["source_session"] == "recording_source"
        summary = json.loads((recording.path / "summary.json").read_text())
        session = json.loads((recording.path / "session.json").read_text())
        assert summary["finished"] and summary["source_session"] == "recording_source"
        assert session["processing_context"] == context
    finally:
        recording.stop()


def test_geometry_settings_validate_before_stop_and_persist_without_start(project):
    from g1_move.vision_geometry import default_config
    root, session = project
    live = LiveVision(root, session, processor=processor)
    settings = default_config()
    revision = live.geometry_revision
    assert live.status()['geometry_settings'] == settings
    settings['matching_enabled'] = True
    with pytest.raises(ValueError, match='改变'):
        live.set_geometry(settings, expected_revision=revision-1)
    with pytest.raises(ValueError):
        live.set_geometry({**settings, 'matching_enabled': 'yes'}, expected_revision=revision)
    assert live.worker is None and not live.geometry_path.exists()
    changed = live.set_geometry(settings, expected_revision=revision)
    assert changed['state'] == 'stopped' and changed['geometry_revision'] == revision+1
    assert changed['last_result'] is None and live.worker is None
    assert json.loads(live.geometry_path.read_text()) == settings
    restarted = LiveVision(root, session, processor=processor)
    assert restarted.geometry_settings == settings
    changed['geometry_settings']['matching_enabled'] = False
    assert live.geometry_settings['matching_enabled'] is True


@pytest.mark.parametrize('feature', ['matching_enabled', 'boundary_enabled', 'detail_enabled'])
def test_geometry_update_restarts_and_records_the_exact_configuration(project, feature):
    from g1_move.vision_geometry import default_config
    streams, settings_seen = [], []
    def factory():
        stream = FakeStream(); streams.append(stream); return stream
    def annotated(source, calibration, config, roi, **optional):
        settings_seen.append(optional.get('geometry_settings'))
        output = processor(source, calibration, config, roi)
        if optional:
            output['localizations'][0]['geometry_annotation'] = {'matching': {'state': 'candidate'}}
        return output
    live = LiveVision(*project, stream_factory=factory, processor=annotated, target_hz=50)
    revision = live.geometry_revision
    try:
        live.start()
        wait_for(lambda: streams and streams[0].ready.is_set())
        streams[0].emit(frame(0))
        wait_for(lambda: live.state == 'running')
        assert settings_seen == [None]  # baseline call stays unchanged
        live.record(30)
        first_recording = live.recording
        settings = default_config(); settings[feature] = True
        with pytest.raises(ValueError):
            live.set_geometry({**settings, 'models': 'invalid'}, expected_revision=revision)
        assert first_recording.accepting and not streams[0].stop_calls
        changed = live.set_geometry(settings, expected_revision=revision)
        assert first_recording.finished and first_recording.geometry_settings == default_config()
        assert changed['last_result'] is None
        wait_for(lambda: len(streams) == 2 and streams[1].ready.is_set())
        streams[1].emit(frame(0, 'geometry_session'))
        wait_for(lambda: live.state == 'running')
        assert settings_seen[-1] == settings
        assert live.last_result['geometry_revision'] == revision+1
        assert live.last_result['localizations'][0]['geometry_annotation']['matching']['state'] == 'candidate'
        live.record(3)
        record = live.recording
        streams[1].emit(frame(1, 'geometry_session'))
        wait_for(lambda: record.status()['sample_count'] == 1)
        live.stop_recording()
        assert record.status()['geometry_settings'] == settings
        context = json.loads((record.path/'session.json').read_text())['processing_context']
        assert context['geometry_settings'] == settings and context['geometry_revision'] == revision+1
        raw = json.loads((record.path/'observations.jsonl').read_text())
        assert raw['localizations'][0]['geometry_annotation']['matching']['state'] == 'candidate'
        # Closing every feature recovers the same original processor call signature.
        off = {**settings, feature: False}
        live.set_geometry(off, expected_revision=revision+1)
        wait_for(lambda: len(streams) == 3 and streams[2].ready.is_set())
        streams[2].emit(frame(0, 'baseline_again'))
        wait_for(lambda: live.state == 'running')
        assert settings_seen[-1] is None
        assert 'geometry_annotation' not in live.last_result['localizations'][0]
    finally:
        live.stop()


def test_geometry_persistence_failure_keeps_old_settings(project, monkeypatch):
    from g1_move.vision_geometry import default_config
    live = LiveVision(*project, processor=processor)
    revision = live.geometry_revision
    settings = default_config(); settings['boundary_enabled'] = True
    def fail(*args):
        raise OSError('disk write failed')
    monkeypatch.setattr(vision_live.os, 'replace', fail)
    with pytest.raises(OSError, match='disk write'):
        live.set_geometry(settings, expected_revision=revision)
    assert live.geometry_settings == default_config() and live.geometry_revision == revision
    assert not live.geometry_path.exists()
    assert not list(live.geometry_path.parent.glob('.vision_geometry-*.tmp'))


@pytest.mark.parametrize('detailed', [False, True])
def test_geometry_failure_preserves_same_frame_localization(monkeypatch, detailed):
    from g1_move import perception_scene, vision_geometry
    points = np.array([[.1, .1, .5], [.11, .1, .5], [.1, .11, .51]])
    monkeypatch.setattr(vision_live, 'observation_from_rgbd', lambda *a, **k: {
        'points_camera': points, 'colors': np.ones_like(points)})
    monkeypatch.setattr(perception_scene, 'build_scene', lambda *a, **k: {
        'objects': [{'id': 'object_1', 'points_torso': points, 'size': [.04]*3, 'box': {}}],
        'scene': {'boxes': []}, 'support_plane': None, 'blockers': [], 'diagnostics': {}})
    def fail(*args, **kwargs):
        raise RuntimeError('boundary backend failed')
    monkeypatch.setattr(vision_geometry, 'annotate_objects', fail)
    if detailed:
        from g1_move import vision_detail
        monkeypatch.setattr(vision_detail, 'analyze_detail', fail)
    source = frame()
    source['metadata']['color_intrinsics'] = {'fx': 400., 'fy': 400., 'ppx': 320., 'ppy': 240.}
    calibration = {'T_torso_camera': np.eye(4).tolist()}
    baseline = vision_live.process_frame(source, calibration, {}, [0, 0, 640, 480])
    settings = vision_geometry.default_config(); settings['boundary_enabled'] = True
    settings['detail_enabled'] = detailed
    failed = vision_live.process_frame(source, calibration, {}, [0, 0, 640, 480], geometry_settings=settings)
    assert failed.pop('geometry_feature_error') == '几何分析失败，定位结果保留：boundary backend failed'
    assert failed == baseline


def test_detail_only_exposes_diagnostics_without_replacing_baseline_positions(monkeypatch):
    from g1_move import perception_scene, vision_geometry, vision_detail
    points = np.array([[.1, .1, .5], [.11, .1, .5], [.1, .11, .51]])
    monkeypatch.setattr(vision_live, 'observation_from_rgbd', lambda *a, **k: {
        'points_camera': points, 'colors': np.ones_like(points)})
    monkeypatch.setattr(perception_scene, 'build_scene', lambda *a, **k: {
        'objects': [{'id': 'object_1', 'points_torso': points, 'size': [.04]*3, 'box': {}}],
        'scene': {'boxes': []}, 'support_plane': None, 'blockers': [], 'diagnostics': {}})
    calls = []
    annotation = {'refinement': {'reason': '局部支撑证据不足'},
                  'matching': {'state': 'disabled'}, 'boundary': {'state': 'disabled'}}
    def detailed(*args):
        calls.append(args[-1])
        return {'object_1': annotation}
    monkeypatch.setattr(vision_detail, 'analyze_detail', detailed)
    source = frame()
    source['metadata']['color_intrinsics'] = {'fx': 400., 'fy': 400., 'ppx': 320., 'ppy': 240.}
    calibration = {'T_torso_camera': np.eye(4).tolist()}
    off = vision_geometry.default_config()
    baseline = vision_live.process_frame(source, calibration, {}, [0, 0, 640, 480], geometry_settings=off)
    assert not calls
    on = {**off, 'detail_enabled': True}
    output = vision_live.process_frame(source, calibration, {}, [0, 0, 640, 480], geometry_settings=on)
    assert calls == [on]
    assert output['localizations'][0].pop('geometry_annotation') == annotation
    assert output == baseline


def test_geometry_failure_is_separate_from_recording_position_failure(tmp_path):
    recording = FrameRecording(tmp_path, 3)
    try:
        recording.add(frame(0, tiny=True), result(0, geometry_feature_error='边界后端失败'))
        wait_for(lambda: recording.status()['sample_count'] == 1)
        recording.stop()
        saved = json.loads((recording.path/'summary.json').read_text())
        assert saved['summary']['failed_samples'] == 0
        assert saved['geometry_summary'] == {'failed_samples': 1, 'failure_reasons': ['边界后端失败']}
    finally:
        recording.stop()


def test_scene_reference_passes_same_frame_plane_and_ambiguity_to_detail(monkeypatch):
    from g1_move import perception_scene, vision_geometry, vision_detail
    points = np.array([[.1, .1, .5], [.11, .1, .5], [.1, .11, .51]])
    monkeypatch.setattr(vision_live, 'observation_from_rgbd', lambda *a, **k: {
        'points_camera': points, 'colors': np.ones_like(points)})
    support = {'normal_torso': [0, 0, 1], 'offset_m': -.45}
    report = {'objects': [], 'scene': {'boxes': []}, 'support_plane': support,
              'blockers': [], 'diagnostics': {'eligible_support_planes': 1}}
    monkeypatch.setattr(perception_scene, 'build_scene', lambda *a, **k: report)
    seen = []
    def analyze(*args, **kwargs):
        seen.append(kwargs); return {}
    monkeypatch.setattr(vision_detail, 'analyze_detail', analyze)
    source = frame(); source['metadata']['color_intrinsics'] = {'fx': 400., 'fy': 400., 'ppx': 320., 'ppy': 240.}
    settings = {**vision_geometry.default_config(), 'detail_enabled': True, 'support_mode': 'scene_reference'}
    vision_live.process_frame(source, {'T_torso_camera': np.eye(4)}, {}, [0, 0, 640, 480], geometry_settings=settings)
    assert seen[-1].get('scene_support') == support
    assert seen[-1]['scene_support_context']['candidate_count'] == 1
    report['blockers'] = ['support_plane_selection_ambiguous']
    report['diagnostics']['eligible_support_planes'] = 2
    vision_live.process_frame(source, {'T_torso_camera': np.eye(4)}, {}, [0, 0, 640, 480], geometry_settings=settings)
    assert seen[-1]['scene_support'] is None
    assert seen[-1]['scene_support_context']['candidate_count'] == 2


@pytest.mark.parametrize('service_state,age,expected', [
    ('running', 1.01, 'stale'), ('error', .1, 'unavailable'), ('stopped', .1, 'unavailable'),
])
def test_backend_withdraws_current_coordinates_and_estimates_without_mutating_evidence(project, monkeypatch, service_state, age, expected):
    live = LiveVision(*project, stream_factory=FakeStream, processor=processor)
    row = location()
    row.update(center_torso_m=[1., 2., 3.],
               kinematics={'state': 'available', 'confirmed': True, 'timestamp_s': 1.,
                           'velocity_camera_m_s': [1., 0., 0.], 'velocity_covariance_m2_s2': [[1.]]},
               prediction={'state': 'available', 'position_camera_m': [2., 3., 4.],
                           'measurement_source': 'prediction', 'target_timestamp_s': 1.2},
               geometry_annotation={'model_center': {'state': 'available',
                    'center_camera_m': [1., 2., 3.], 'center_torso_m': [3., 4., 5.]}})
    raw = result(1, [row])
    original = json.loads(json.dumps(raw))
    live.last_result, live._last_result_received, live.state = raw, 10., service_state
    monkeypatch.setattr(vision_live, 'time', SimpleNamespace(monotonic=lambda: 10.+age))
    published = live.status()['last_result']
    assert published['freshness'] == {'state': expected, 'receive_age_s': pytest.approx(age),
        'max_age_s': 1., 'current_observation_valid': False, 'total_age_known': False,
        'source_age_s': None, 'reason': 'local_receive_age_exceeded' if service_state == 'running' else 'stream_'+service_state}
    current = published['localizations'][0]
    assert current['center_camera_m'] is None and current['center_torso_m'] is None
    assert current['filtered_camera_m'] is None
    assert current['last_observed_m'] == [.1, 0, .5]
    assert current['geometry_annotation']['model_center']['state'] == 'unavailable'
    assert current['geometry_annotation']['model_center']['center_camera_m'] is None
    for name in ('kinematics', 'prediction'):
        assert current[name]['state'] == 'unavailable'
        assert current[name]['velocity_camera_m_s'] is None
        assert current[name]['position_camera_m'] is None
        assert not current[name]['execution_allowed']
    assert raw == original


def test_freshness_is_only_a_local_receive_age_and_processing_errors_are_unavailable(project, monkeypatch):
    live = LiveVision(*project, stream_factory=FakeStream, processor=processor)
    live.last_result, live._last_result_received, live.state = result(0), 10., 'running'
    monkeypatch.setattr(vision_live, 'time', SimpleNamespace(monotonic=lambda: 10.1))
    published = live.status()['last_result']
    assert published['freshness']['state'] == 'fresh'
    assert published['freshness']['current_observation_valid']
    assert published['freshness']['source_age_s'] is None
    assert not published['freshness']['total_age_known']
    assert published['localizations'][0]['center_camera_m'] == [.1, 0, .5]
    live.last_result['error'] = 'geometry failed'
    failed = live.status()['last_result']
    assert failed['freshness']['reason'] == 'frame_processing_failed'
    assert failed['localizations'][0]['center_camera_m'] is None


def test_current_fps_decays_during_silence_then_reaches_zero():
    events = [0., .2, .4]
    assert LiveVision._fps(events, .4) == 5.
    assert 0. < LiveVision._fps(events, 1.4) < 2.
    assert LiveVision._fps(events, 2.41) == 0.
    assert LiveVision._fps([], 100.) == 0.


@pytest.mark.parametrize('change', [
    {'depth_timestamp_domain': 'system_time', 'color_timestamp_domain': 'system_time'},
    {'depth_timestamp_ms': 1000., 'color_timestamp_ms': 1000.},
    {'color_timestamp_ms': 1300.},
])
def test_live_timestamp_fault_rejects_frame_and_withdraws_previous_coordinates(project, change):
    stream = FakeStream()
    live = LiveVision(*project, stream_factory=lambda: stream, processor=processor)
    try:
        live.start()
        assert stream.ready.wait(3)
        stream.emit(frame(0))
        wait_for(lambda: live.status()['metrics']['processed_frames'] == 1)
        initial = live.status()['last_result']
        assert initial['freshness']['current_observation_valid']
        assert initial['localizations'][0]['prediction']['reason'] == 'source_to_host_clock_unverified'
        invalid = frame(1)
        invalid['metadata'].update(change)
        stream.emit(invalid)
        wait_for(lambda: live.state == 'error')
        state = live.status()
        assert state['metrics']['received_frames'] == 1
        assert not state['last_result']['freshness']['current_observation_valid']
        assert state['last_result']['localizations'][0]['center_camera_m'] is None
        assert state['last_result']['localizations'][0]['last_observed_m'] is not None
        assert live.last_result['localizations'][0]['center_camera_m'] is not None
    finally:
        live.stop()


def test_recording_source_sampling_time_is_independent_of_processing_jitter(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=10.)
    monkeypatch.setattr(vision_live, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    recording = FrameRecording(tmp_path, 3)
    try:
        recording.add(frame(0, tiny=True), result(0, timing={
            'receive_monotonic_s': 9.9, 'publish_monotonic_s': 10.}))
        clock.now = 10.9  # Processing/transport varied; source sampling stayed 200 ms.
        recording.add(frame(1, tiny=True), result(1, timing={
            'receive_monotonic_s': 10.6, 'publish_monotonic_s': 10.9}))
        wait_for(lambda: recording.status()['sample_count'] == 2)
        recording.stop()
        rows = [json.loads(line) for line in (recording.path/'observations.jsonl').read_text().splitlines()]
        assert rows[1]['capture_elapsed_s'] == pytest.approx(.2)
        assert rows[1]['elapsed_s'] == pytest.approx(.9)
        assert rows[1]['capture_clock_domain'] == 'hardware_clock'
        assert rows[1]['source_timing_valid']
        assert rows[1]['elapsed_time_basis'] == 'laptop_record_enqueue_monotonic'
        assert rows[1]['timing']['receive_monotonic_s'] == 10.6
        assert rows[1]['timing']['publish_monotonic_s'] == 10.9
        with (recording.path/'tracks.csv').open() as stream:
            csv_rows = list(csv.DictReader(stream))
        assert float(csv_rows[1]['capture_elapsed_s']) == pytest.approx(.2)
        assert csv_rows[1]['capture_clock_domain'] == 'hardware_clock'
    finally:
        recording.stop()
