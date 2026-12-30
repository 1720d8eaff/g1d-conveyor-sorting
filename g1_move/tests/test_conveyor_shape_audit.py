import json
import threading
from pathlib import Path

import pytest

from g1_move import conveyor_shape_audit as audit


def confirmed(root, *, lightweight=False):
    folder = root/'run'/'observation_0001'
    samples = []
    for i in (1, 2, 3):
        light = lightweight and i < 3
        attempt = (folder/f'light_observation_{i:02d}' if light else
                   folder if i == 1 else folder/f'confirmation_{i:02d}')
        snapshot = attempt if light else attempt/'capture'
        snapshot.mkdir(parents=True)
        identity = dict(source_session='s', camera_serial='c', seq=i)
        meta = dict(identity, board_received_monotonic_s=8+i*0.25,
                    host_clock_id='host1', host_received_monotonic_s=9+i*0.25)
        (snapshot/'metadata.json').write_text(json.dumps(meta))
        request = dict(identity, snapshot_path=str(snapshot), sample_id=f's:{i}', object_color='yellow',
                       recognition_roi={'roi': [10, 20, 400, 420]},
                       source_mode='continuous_target_confirmation_only' if light else 'real')
        path = attempt/'request.json'
        path.write_text(json.dumps(request))
        samples.append(dict(identity, board_received_monotonic_s=meta['board_received_monotonic_s'],
                            request_path=str(path)))
    track = dict(source_session='s', camera_serial='c', samples=samples,
                 confirmation=dict(source_session='s', camera_serial='c', ready=True, latest_seq=3))
    (folder/'predictive_track.json').write_text(json.dumps(track))
    return folder


def shape(decision):
    return dict(decision=decision, reason='test', measurement_available=True)


def set_decisions(monkeypatch, decisions):
    monkeypatch.setattr(audit, '_retained_shapes', lambda samples: {
        str(r['seq']):shape(decisions[r['seq']-1]) for r, _ in samples})


def extra(t=10.4, **overrides):
    return dict(dict(source_session='s', camera_serial='c', seq=4, host_clock_id='host1',
                     object_color='yellow', host_received_monotonic_s=t, shape=shape('cube')), **overrides)


def test_past_confirmation_reuses_early_cube_only_within_that_attempt(monkeypatch, tmp_path):
    folder = confirmed(tmp_path)
    set_decisions(monkeypatch, ['cube', 'unknown', 'unknown'])
    def forbidden(*args, **kwargs):
        pytest.fail('clear target must not request another frame')
    result = audit.audit_observation_directory(folder, read_live_shapes=forbidden, ready_at=10)
    assert result['shadow_decision'] == 'would_pass'
    assert result['actual_extra_wait_s'] == result['hypothetical_extra_wait_s'] == 0
    assert result['measured_frame_count'] == 3
    assert not (folder/audit.REPORT_NAME).exists()


@pytest.mark.parametrize('change', ['session', 'duplicate', 'roi', 'color', 'unconfirmed'])
def test_mixed_or_invalid_tracks_never_classified(tmp_path, monkeypatch, change):
    folder = confirmed(tmp_path)
    path = folder/'predictive_track.json'
    track = json.loads(path.read_text())
    if change == 'session':
        track['samples'][1]['source_session'] = 'other'
    if change == 'duplicate':
        track['samples'][1]['seq'] = 1
    if change == 'unconfirmed':
        track['confirmation']['ready'] = False
    if change in ('color','roi'):
        request = Path(track['samples'][0]['request_path'])
        row = json.loads(request.read_text())
        row['object_color' if change == 'color' else 'recognition_roi'] = ('green' if change == 'color' else None)
        request.write_text(json.dumps(row))
    path.write_text(json.dumps(track))
    monkeypatch.setattr(audit, '_retained_shapes', lambda *_: pytest.fail('mismatched source'))
    assert audit.audit_observation_directory(folder)['shadow_decision'] == 'unavailable'


def test_light_cache_returns_same_frame_without_a_new_wait(tmp_path, monkeypatch):
    folder = confirmed(tmp_path, lightweight=True)
    set_decisions(monkeypatch, ['unknown']*3)
    calls = []
    def cache(reference, seqs, *, ready_at, include_next):
        calls.append((seqs,include_next,ready_at))
        assert reference['host_clock_id'] == 'host1' and reference['host_received_monotonic_s'] == 9.75
        return {'by_seq': {'1': shape('cube'), '2': shape('unknown')}, 'status': 'ok'}
    result = audit.audit_observation_directory(folder, read_live_shapes=cache, ready_at=10.)
    assert calls == [([1,2],False,10.)]
    assert result['shadow_decision'] == 'would_pass' and result['measured_frame_count'] == 3
    assert result['frames'][0]['source'] == 'live_confirmation_cache'


@pytest.mark.parametrize('bad', [extra(t=10),extra(t=10.501),extra(seq=3),extra(host_clock_id='old'),
                                  extra(observed_local_monotonic_s=10.6),extra(observed_local_monotonic_s=10.2),
                                  extra(source_session='other'),extra(camera_serial='other'),extra(object_color='green')])
def test_extra_requires_same_bound_new_frame_received_within_half_second(monkeypatch, tmp_path, bad):
    set_decisions(monkeypatch,['unknown']*3)
    folder = confirmed(tmp_path)
    result = audit.audit_observation_directory(folder, ready_at=10., read_live_shapes=lambda *a,**kw:
        dict(status='ok', extra=bad))
    assert result['shadow_decision'] == 'would_wait'
    assert result['extra_frame_status'] == 'extra_identity_or_time_mismatch'
    assert result['actual_extra_wait_s'] == 0 and result['hypothetical_extra_wait_s'] is None


def test_ambiguous_confirmation_checks_at_most_one_newer_frame(monkeypatch, tmp_path):
    set_decisions(monkeypatch,['unknown']*3)
    calls = []
    def cache(reference, seqs, *, ready_at, include_next):
        calls.append((seqs,include_next,ready_at))
        return {'extra': extra(t=10.25, observed_local_monotonic_s=10.5), 'status':'ok'}
    result = audit.audit_observation_directory(confirmed(tmp_path), ready_at=10., read_live_shapes=cache)
    assert calls == [([],True,10.)]
    assert result['shadow_decision'] == 'would_pass'
    assert result['at_localization_ready']['shadow_decision'] == 'would_wait'
    assert result['actual_extra_wait_s'] == 0 and result['hypothetical_extra_wait_s'] == .5
    assert result['extra_frame_received_after_s'] == .25


@pytest.mark.parametrize('status,decision',[('window_elapsed','would_skip_unresolved'),
                                           ('window_evidence_unavailable','would_wait'),
                                           ('target_continuity_unverified','would_wait')])
def test_only_observed_end_of_window_reports_would_skip(monkeypatch, tmp_path,status,decision):
    set_decisions(monkeypatch,['unknown']*3)
    result = audit.audit_observation_directory(confirmed(tmp_path), ready_at=10.,
        read_live_shapes=lambda *a,**kw: {'status':status})
    assert result['shadow_decision'] == decision
    assert result['hypothetical_extra_wait_s'] == (.5 if status=='window_elapsed' else None)


def test_missing_or_failed_measurements_are_not_non_cubes_or_timeouts(monkeypatch, tmp_path):
    folder = confirmed(tmp_path, lightweight=True)
    def broken(*args,**kwargs):
        raise OSError('measurement unavailable')
    monkeypatch.setattr(audit,'_retained_shapes',broken)
    result = audit.audit_observation_directory(folder, ready_at=10., read_live_shapes=broken)
    assert result['shadow_decision'] == 'unavailable'
    assert result['measured_frame_count'] == 0
    assert result['hypothetical_extra_wait_s'] is None


def test_summary_distinguishes_unknown_from_contradiction_and_non_cube():
    summarize = lambda *decisions: audit.summarize_shape_frames([shape(x) for x in decisions])
    assert summarize('non_cube','unknown')['shadow_decision'] == 'would_skip_non_cube'
    assert summarize('non_cube','cube')['reason'] == 'conflicting_shape_evidence'
    assert summarize('unknown','unknown')['reason'] == 'ambiguous_shape'
    assert audit.summarize_shape_frames([dict(decision='unknown', measurement_available=False)])['shadow_decision'] == 'unavailable'


def test_queue_does_not_block_or_backpressure_grasp_and_writes_atomically(monkeypatch, tmp_path):
    started, release = threading.Event(),threading.Event()
    def compute(*args, **kwargs):
        started.set()
        assert release.wait(3)
        return dict(mode='log_only', shadow_decision='would_pass', actual_extra_wait_s=0)
    monkeypatch.setattr(audit,'audit_observation_directory',compute)
    worker = audit._AuditQueue(capacity=1)
    monkeypatch.setattr(audit,'_AUDIT_QUEUE',worker)
    a,b,c = (tmp_path/f'observation_{i}' for i in (1,2,3))
    for folder in (a,b,c):folder.mkdir()
    try:
        assert audit.submit_shape_audit(a) == 'queued'
        assert started.wait(1)
        assert audit.submit_shape_audit(b) == 'queued'
        assert audit.submit_shape_audit(c) == 'queue_full'
        assert audit.latest_shape_audit()['status'] == 'queue_full'
        assert not any(folder.joinpath(audit.REPORT_NAME).exists() for folder in (a,b,c))
    finally:
        release.set()
    worker.queue.join()
    for folder in (a,b):
        report = json.loads((folder/audit.REPORT_NAME).read_text())
        assert report['mode'] == 'log_only'
        assert report['background_queue_delay_ms'] >= 0
    assert not (c/audit.REPORT_NAME).exists()
    assert audit.submit_shape_audit(c) == 'queued'
    worker.queue.join()
    assert audit.latest_shape_audit()['would_action'] == 'would_pass'
