"""Exact-frame diagnostics never choose targets or change control outcomes."""
import copy
import json
from pathlib import Path
import threading
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from g1_move.conveyor_ambiguity_evidence import AmbiguityEvidenceWriter, AmbiguityFrameCache, IDENTITY_FIELDS
from g1_move.conveyor_dynamic_vision import FrameObserver, LatestVision


def sample(seq=7, *, ambiguous=True):
    metadata = dict(host_clock_id='host-boot', source_session='capture-A', camera_serial='D435',
                    seq=seq, host_received_monotonic_s=10., board_received_monotonic_s=20.,
                    depth_scale_m_per_unit=.001, color_intrinsics=dict(fx=300., fy=300., ppx=1., ppy=1.))
    color = np.array([[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [100, 110, 120]]], dtype=np.uint8)
    depth = np.array([[0, 500], [999, 65535]], dtype=np.uint16)
    frame = dict(metadata=metadata, color_bgr=color, depth_raw=depth)
    measurement = dict(status='waiting' if ambiguous else 'ready',
                       reason_code='multiple_supported_objects' if ambiguous else 'target_observed',
                       supported_object_count=2 if ambiguous else 1,
                       association_diagnostics=[dict(color_component_id=1, accepted=True,
                           pixel_bounds=[1, 2, 3, 4]), dict(color_component_id=2, accepted=False,
                           reason='insufficient_color_depth')],
                       supported_candidates=[dict(target_camera_m=[.1, .2, .4], pixel_bounds=[1, 2, 3, 4])],
                       fragment_grouping=[dict(component_ids=[1, 3], grouped=False,
                           reason='no_continuous_observed_raised_surface')])
    observer = FrameObserver(lambda source, **kw: measurement, clock=lambda: 10.1, clock_id='host-boot')
    return frame, observer.process(frame)


def test_ambiguous_evidence_preserves_exact_rgb_depth_metadata_and_candidates(tmp_path):
    frame, packet = sample()
    before = copy.deepcopy(packet)
    writer = AmbiguityEvidenceWriter(tmp_path/'frames')
    result = writer.submit(frame, packet)
    writer.close(timeout=2.)
    directory = Path(result['directory'])
    assert result['status'] == 'queued'  # Enqueue is not a claim of completed IO.
    assert packet == before and packet['ready'] is False
    assert np.array_equal(np.asarray(Image.open(directory/'color.png')), frame['color_bgr'][:, :, ::-1])
    assert np.array_equal(np.asarray(Image.open(directory/'depth_raw.png')), frame['depth_raw'])
    assert json.loads((directory/'metadata.json').read_text()) == frame['metadata']
    report = json.loads((directory/'diagnostics.json').read_text())
    assert report['status'] == 'saved' and report['exact_frame'] is True
    assert report['observation'] == before
    assert report['observation']['measurement']['supported_candidates'][0]['pixel_bounds'] == [1, 2, 3, 4]
    assert report['execution_allowed'] is False


def test_success_frames_do_not_create_files_start_threads_or_queue_arrays(tmp_path):
    writer = AmbiguityEvidenceWriter(tmp_path/'not-created')
    frame, packet = sample(ambiguous=False)
    assert writer.submit(frame, packet) is None
    assert writer._thread is None and writer._queue.empty()
    writer.close()
    assert not writer.directory.exists()


def test_bound_is_eleven_unique_frames_duplicate_retains_original_reference(tmp_path):
    writer = AmbiguityEvidenceWriter(tmp_path/'frames')
    frame, packet = sample()
    first = writer.submit(frame, packet)
    assert writer.submit(frame, packet) == first
    for seq in range(8, 18):
        assert writer.submit(*sample(seq))['status'] == 'queued'
    assert writer.submit(*sample(18))['status'] == 'limit_reached'
    writer.close(timeout=2.)
    assert len(list(writer.directory.glob('frame_*'))) == 11


def test_mismatched_packet_is_never_attributed_to_another_frame(tmp_path):
    frame, packet = sample()
    packet['metadata']['seq'] = 8
    writer = AmbiguityEvidenceWriter(tmp_path/'frames')
    result = writer.submit(frame, packet)
    writer.close()
    assert result['status'] == 'unavailable'
    assert 'identity_mismatch' in result['reason']
    assert not writer.directory.exists()


def test_disk_error_does_not_replace_ambiguity_or_stop_future_processing(tmp_path):
    root = tmp_path/'not-a-directory'
    root.write_text('existing file')
    writer = AmbiguityEvidenceWriter(root/'frames')
    frame, packet = sample()
    before = copy.deepcopy(packet)
    assert writer.submit(frame, packet)['status'] == 'queued'
    assert writer.submit(*sample(8))['status'] == 'queued'
    writer.close(timeout=2.)
    assert packet == before
    assert root.read_text() == 'existing file'
    assert writer._thread.is_alive() is False


def test_slow_diagnostics_cannot_block_submission_or_close(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class SlowWriter(AmbiguityEvidenceWriter):
        @staticmethod
        def _write(*args):
            entered.set()
            release.wait(2.)

    writer = SlowWriter(tmp_path/'frames')
    frame, packet = sample()
    assert writer.submit(frame, packet)['status'] == 'queued'
    assert entered.wait(1.)
    assert writer.submit(*sample(8))['status'] == 'queued'
    writer.close(timeout=0.)
    assert writer._thread.is_alive()
    release.set()
    writer.close(timeout=2.)
    assert not writer._thread.is_alive()


def test_no_unbounded_limit_can_be_requested(tmp_path):
    for limit in (0, 12, True, 1.5):
        with pytest.raises(ValueError, match='invalid_ambiguity_evidence_limit'):
            AmbiguityEvidenceWriter(tmp_path, max_frames=limit)


def request(packet, number=1):
    return dict(request_number=number,
                identity={key: packet['metadata'][key] for key in IDENTITY_FIELDS})


def test_unrequested_ambiguity_only_keeps_sixteen_array_references_and_spends_no_disk_budget(tmp_path):
    writer = AmbiguityEvidenceWriter(tmp_path/'frames')
    cache = AmbiguityFrameCache(writer)
    for seq in range(30):
        frame, packet = sample(seq)
        cache.remember(frame, packet)
    assert len(cache._frames) == 16
    assert not writer._seen and writer._thread is None and not writer.directory.exists()
    stored_frame, stored_packet = next(reversed(cache._frames.values()))
    assert stored_frame['color_bgr'] is frame['color_bgr']
    assert stored_frame['depth_raw'] is frame['depth_raw']
    assert cache.request(request(packet))['status'] == 'queued'
    writer.close(timeout=2.)
    assert len(list(writer.directory.glob('frame_*'))) == 1


def test_late_request_saves_requested_frame_not_newest_frame(tmp_path):
    writer = AmbiguityEvidenceWriter(tmp_path/'frames')
    cache = AmbiguityFrameCache(writer)
    first, packet = sample(7)
    latest, later_packet = sample(8)
    latest['color_bgr'][:] = 255
    latest['depth_raw'][:] = 4000
    cache.remember(first, packet)
    cache.remember(latest, later_packet)
    reference = cache.request(request(packet))
    writer.close(timeout=2.)
    directory = Path(reference['directory'])
    assert np.array_equal(np.asarray(Image.open(directory/'depth_raw.png')), first['depth_raw'])
    assert json.loads((directory/'diagnostics.json').read_text())['metadata']['seq'] == 7


def test_cache_eviction_records_explicit_miss_without_saving_wrong_frame(tmp_path):
    writer = AmbiguityEvidenceWriter(tmp_path/'frames')
    cache = AmbiguityFrameCache(writer)
    old_frame, old_packet = sample(1)
    cache.remember(old_frame, old_packet)
    for seq in range(2, 18):
        cache.remember(*sample(seq))
    reference = cache.request(request(old_packet))
    writer.close(timeout=2.)
    directory = Path(reference['directory'])
    report = json.loads((directory/'diagnostics.json').read_text())
    assert report['status'] == 'error' and report['exact_frame'] is False
    assert 'requested_frame_not_in_recent_cache' in report['reason']
    assert report['metadata']['seq'] == 1 and report['image_files'] is None
    assert not (directory/'color.png').exists() and not (directory/'depth_raw.png').exists()


def test_client_requests_are_bounded_deduplicated_and_cannot_clear_transport_error(tmp_path):
    client = LatestVision(clock_id='host-boot', clock=lambda: 10.1,
                          ambiguity_evidence_dir=tmp_path/'frames')
    client._cache_error('HTTP timeout')
    first = client.request_ambiguity_evidence(sample(7)[1])
    assert first['status'] == 'requested'
    assert client.request_ambiguity_evidence(sample(7)[1]) == first
    for seq in range(8, 18):
        assert client.request_ambiguity_evidence(sample(seq)[1])['status'] == 'requested'
    assert client.request_ambiguity_evidence(sample(18)[1])['status'] == 'limit_reached'
    assert len(client._evidence_requests) == len(client._evidence_requested) == 11
    assert len(json.dumps(client._evidence_requests)) < 3000
    assert client.read_latest()['error'] == 'HTTP timeout'
    assert not (tmp_path/'frames').exists()


def test_client_writer_sends_identity_only_request_after_configuration(tmp_path):
    client = LatestVision(clock_id='host-boot', clock=lambda: 10.1,
                          ambiguity_evidence_dir=tmp_path/'frames')
    packet = sample()[1]
    reference = client.request_ambiguity_evidence(packet)
    writes = []
    client._process = SimpleNamespace(stdin=SimpleNamespace(
        write=lambda line: writes.append(json.loads(line)), flush=client._ended.set))
    client._write()
    assert writes == [dict(lifting=False), dict(ambiguity_evidence=request(packet))]
    assert reference['seq'] == packet['metadata']['seq'] and not client._evidence_requests


def test_client_passes_diagnostic_directory_without_creating_it(tmp_path, monkeypatch):
    from g1_move import conveyor_dynamic_vision as module
    commands = []
    monkeypatch.setattr(module.threading, 'Thread', lambda *a, **kw: SimpleNamespace(start=lambda: None))
    client = module.LatestVision(clock_id='boot', ambiguity_evidence_dir=tmp_path/'frames',
        popen=lambda command, **kw: commands.append(command) or object())
    client.start()
    command = commands[0]
    assert command[command.index('--ambiguity-evidence-dir')+1] == str(tmp_path/'frames')
    assert not (tmp_path/'frames').exists()


def test_worker_cli_forwards_optional_diagnostic_directory(tmp_path, monkeypatch):
    from g1_move import conveyor_dynamic_vision as module
    calls = []
    monkeypatch.setattr(module, 'run_worker', lambda *a, **kw: calls.append(kw) or 0)
    assert module.main(['--worker']) == 0
    assert calls[-1]['ambiguity_evidence_dir'] is None
    assert module.main(['--worker', '--ambiguity-evidence-dir', str(tmp_path/'frames')]) == 0
    assert calls[-1]['ambiguity_evidence_dir'] == tmp_path/'frames'


@pytest.mark.parametrize('enabled,grace_expires', [(False, False), (True, False), (True, True)])
def test_close_grace_is_only_for_diagnostics_and_runs_outside_controller(tmp_path, monkeypatch,
                                                                       enabled, grace_expires):
    from g1_move import conveyor_dynamic_vision as module
    background, actions = [], []

    def make_thread(*args, **kwargs):
        return SimpleNamespace(start=lambda: background.append(kwargs['target']))

    def wait(*, timeout):
        actions.append(('wait', timeout))
        if grace_expires and timeout == .25:
            raise subprocess.TimeoutExpired('worker', timeout)

    monkeypatch.setattr(module.threading, 'Thread', make_thread)
    client = module.LatestVision(clock_id='boot',
        ambiguity_evidence_dir=tmp_path/'frames' if enabled else None)
    client._process = SimpleNamespace(
        stdin=SimpleNamespace(close=lambda: actions.append('stdin_closed')),
        stdout=SimpleNamespace(close=lambda: actions.append('stdout_closed')),
        terminate=lambda: actions.append('terminate'), wait=wait,
        kill=lambda: actions.append('kill'))
    client.close()
    assert not actions and len(background) == 1
    background[0]()
    assert actions[0] == 'stdin_closed' and actions[-1] == 'stdout_closed'
    assert (('wait', .25) in actions) is enabled
    assert ('terminate' in actions) is (not enabled or grace_expires)
