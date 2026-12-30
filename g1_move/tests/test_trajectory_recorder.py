import csv
import io
import json
import threading
import time

import pytest

import g1_move.trajectory_recorder as recorder_module
from g1_move.trajectory_recorder import TrajectoryRecorder


def live():
    return dict(feedback_fresh=True, lowstate_age=.01, board_clock_id='boot-A',
                sample_monotonic=42., feedback_received_monotonic_s=41.99,
                backend_state='ARMED', positions={'shoulder': .2, 'wrist': -.5},
                velocities={'shoulder': .03, 'wrist': 0.},
                stream={'joint_names': ['shoulder', 'wrist'], 'positions': [.21, -.49],
                        'stream_token': 'never-save-auth', 'seq': 7, 'session_id': 'session'})


def wait_until(predicate, timeout=3.):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.005)
    raise AssertionError('recorder background operation did not finish')


def pending(recorder, episode=None):
    return wait_until(lambda: next((row for row in recorder.status()['recent']
        if row['status'] == 'pending_save' and (episode is None or row['id'] == episode)), None))


def rows(recorder, episode):
    return [json.loads(line) for line in recorder.artifact(episode, 'samples.jsonl').decode().splitlines()]


def assert_no_data(directory):
    assert [p.name for p in directory.iterdir()] == ['.recorder.lock']


@pytest.fixture
def recorder(tmp_path):
    value = TrajectoryRecorder(tmp_path, live, lambda: dict(stage='prepared'), rate_hz=100)
    yield value
    value.close()


def capture(recorder, samples=2):
    episode = recorder.start()['active']['id']
    wait_until(lambda: recorder.status()['active']['sample_count'] >= samples)
    recorder.stop()
    pending(recorder, episode)
    return episode


def test_capture_stop_and_close_never_write_episode_data(recorder, tmp_path):
    episode = recorder.start()['active']['id']
    wait_until(lambda: recorder.status()['active']['sample_count'] >= 2)
    assert recorder.status()['active']['effective_rate_hz'] > 0
    assert recorder.status()['active']['persisted'] is False
    assert_no_data(tmp_path)
    recorder.stop()
    result = pending(recorder, episode)
    assert result['label'] == 'unlabeled' and result['persisted'] is False
    assert_no_data(tmp_path)
    recorder.close()
    assert_no_data(tmp_path)
    assert recorder.status()['recent'] == []
    reopened = TrajectoryRecorder(tmp_path, live, lambda: {})
    try:
        assert reopened.status()['recent'] == []
    finally:
        reopened.close()


@pytest.mark.parametrize('stage', ['completed', 'error', 'stopped'])
def test_workflow_end_waits_for_explicit_save_even_on_failure(recorder, tmp_path, stage):
    recorder.operation_started('prepare', 'first')
    episode = recorder.status()['active']['id']
    wait_until(lambda: recorder.status()['active']['sample_count'] >= 2)
    recorder.operation_finished('prepare', 'first', {'stage': 'prepared', 'result': {'completed': True}})
    assert recorder.status()['recording']
    recorder.operation_started('grasp', 'second')
    assert recorder.status()['active']['id'] == episode
    recorder.operation_finished('grasp', 'second', {'stage': stage, 'result': {'completed': stage == 'completed'}})
    result = pending(recorder, episode)
    assert result['label'] == 'unlabeled'
    assert [v['operation'] for v in result['operations']] == ['prepare', 'grasp']
    assert_no_data(tmp_path)
    recorder.save(episode)
    events = [r['event'] for r in rows(recorder, episode) if r['type'] == 'event']
    assert events == ['operation_started', 'operation_finished', 'operation_started', 'operation_finished']
    assert recorder.status()['recent'][0]['label'] == 'unlabeled'


def test_explicit_save_writes_all_samples_and_failure_note_once(recorder, tmp_path):
    episode = capture(recorder)
    count = pending(recorder, episode)['sample_count']
    assert_no_data(tmp_path)
    answer = recorder.save(episode, 'failure', '食指碰到方块上表面，未夹住。')
    assert answer['accepted'] and not answer['idempotent']
    record = answer['recent'][0]
    assert record['persisted'] and record['status'] == 'finished'
    assert record['note'] == '食指碰到方块上表面，未夹住。'
    assert record['sample_count'] == count
    assert len([v for v in rows(recorder, episode) if v['type'] == 'sample']) == count
    assert answer['buffer_bytes'] == 0
    metadata = json.loads(recorder.artifact(episode, 'metadata.json'))
    assert metadata['persistence_consent'] == 'explicit_post_run_save'
    assert metadata['annotation_history'][-1]['label'] == 'failure'
    original = recorder.artifact(episode, 'metadata.json')
    assert recorder.save(episode, 'success', 'HTTP 重试不应覆盖原备注')['idempotent']
    assert recorder.artifact(episode, 'metadata.json') == original
    assert len(list(tmp_path.glob('*/metadata.json'))) == 1


def test_saved_failure_note_is_editable_with_history_and_persists(recorder, tmp_path):
    episode = capture(recorder)
    with pytest.raises(ValueError, match='尚未保存'):
        recorder.annotate(episode, 'failure', '尚在内存')
    recorder.save(episode, 'failure', '手指碰到上表面。')
    recorder.annotate(episode, 'failure', '回看后确认：闭手过早，抓空。')
    value = json.loads(recorder.artifact(episode, 'metadata.json'))
    assert value['label'] == 'failure'
    assert value['note'] == '回看后确认：闭手过早，抓空。'
    assert len(value['annotation_history']) == 2
    recorder.close()
    reopened = TrajectoryRecorder(tmp_path, live, lambda: {})
    try:
        assert reopened.status()['recent'][0]['note'] == value['note']
        assert reopened.status()['recent'][0]['persisted'] is True
    finally:
        reopened.close()


@pytest.mark.parametrize('label,note', [('automatic_success', ''), ('failure', 42), ('failure', '字'*2001)])
def test_save_rejects_bad_input_without_writing(recorder, tmp_path, label, note):
    episode = capture(recorder)
    with pytest.raises(ValueError):
        recorder.save(episode, label, note)
    assert_no_data(tmp_path)


def test_pending_artifacts_unavailable_and_discard_never_deletes_saved_data(recorder, tmp_path):
    episode = capture(recorder)
    with pytest.raises(ValueError, match='保存后'):
        recorder.artifact(episode, 'samples.jsonl')
    result = recorder.discard(episode)
    assert result['discarded_episode_id'] == episode and result['recent'] == []
    assert result['buffer_bytes'] == 0
    assert_no_data(tmp_path)
    saved = capture(recorder)
    recorder.save(saved)
    original = recorder.artifact(saved, 'samples.jsonl')
    with pytest.raises(ValueError, match='尚未保存'):
        recorder.discard(saved)
    assert recorder.artifact(saved, 'samples.jsonl') == original


def test_export_includes_joint_commands_derived_pose_and_frames_without_auth(tmp_path):
    telemetry = {'frame_id': 'AGV_link', 'target_position_source': 'locked_intercept',
                 'alignment_dimensions': 'xy',
                 'recording': {'hand': {'angles': [10, 20], 'authorization': 'hidden-hand'},
                               'stream': {'stream_token': 'nested-hidden'}},
                 'huge_image': 'never-persist-image'}
    recorder = TrajectoryRecorder(tmp_path, live,
        lambda: dict(stage='descending', operation='grasp', request_id='req', telemetry=telemetry),
        metadata_provider=lambda: {'manual_speed_m_s': .04, 'secret': 'hide-config'},
        pose_reader=lambda state: dict(frame_id='AGV_link', position_m=[.3, .1, .785],
                                      rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]), rate_hz=100)
    try:
        episode = capture(recorder, 3)
        assert_no_data(tmp_path)
        recorder.save(episode)
        raw = recorder.artifact(episode, 'samples.jsonl').decode()
        assert not any(s in raw for s in ('never-save-auth', 'hidden-hand', 'nested-hidden', 'never-persist-image'))
        sample = next(r for r in rows(recorder, episode) if r['type'] == 'sample')
        assert sample['measured_positions_rad']['shoulder'] == .2
        assert sample['measured_velocities_rad_s']['shoulder'] == .03
        assert sample['commanded_positions_rad']['shoulder'] == .21
        assert sample['valid'] is True
        assert sample['tcp_pose']['source'] == 'forward_kinematics_from_measured_joints_and_model'
        assert sample['workflow']['telemetry']['frame_id'] == 'AGV_link'
        assert sample['workflow']['telemetry']['target_position_source'] == 'locked_intercept'
        assert sample['workflow']['telemetry']['alignment_dimensions'] == 'xy'
        assert sample['host_request_finished_monotonic_s'] >= sample['host_request_started_monotonic_s']
        assert 'hide-config' not in recorder.artifact(episode, 'metadata.json').decode()
        exported = list(csv.DictReader(io.StringIO(recorder.artifact(episode, 'trajectory.csv').decode('utf-8-sig'))))
        assert len(exported) >= 3
        assert float(exported[0]['q_rad:shoulder']) == .2
        assert float(exported[0]['q_command_rad:shoulder']) == .21
        assert float(exported[0]['tcp_z_m']) == .785
        assert exported[0]['stage'] == 'descending'
    finally:
        recorder.close()


def test_read_gaps_and_pose_errors_remain_in_ram_until_save(tmp_path):
    count = 0

    def read():
        nonlocal count
        count += 1
        if count == 1:
            raise OSError('network lost')
        if count == 2:
            return dict(live(), feedback_fresh=False, lowstate_age=2.)
        return live()

    def pose(_):
        raise ValueError('model unavailable')

    recorder = TrajectoryRecorder(tmp_path, read, lambda: {}, pose_reader=pose, rate_hz=100)
    try:
        episode = capture(recorder, 3)
        assert_no_data(tmp_path)
        assert recorder.status()['error'] is None
        recorder.save(episode)
        samples = rows(recorder, episode)
        assert samples[0]['valid'] is False and samples[0]['gap_reason'] == 'read_error'
        assert samples[0]['measured_positions_rad'] == {}
        assert samples[1]['gap_reason'] == 'feedback_stale_or_unavailable'
        assert 'tcp_pose' not in samples[1]
        assert samples[2]['valid'] and samples[2]['tcp_pose_error'] == 'model unavailable'
        assert recorder.status()['recent'][0]['read_error_count'] == 1
    finally:
        recorder.close()


def test_hooks_do_not_wait_for_feedback_or_workflow_lock(tmp_path):
    reading, release = threading.Event(), threading.Event()
    workflow_lock = threading.Lock()

    def read():
        reading.set()
        release.wait(2.)
        return live()

    def workflow():
        with workflow_lock:
            return {}

    recorder = TrajectoryRecorder(tmp_path, read, workflow)
    try:
        recorder.operation_started('prepare', 'prepare-1')
        assert reading.wait(1.)
        with workflow_lock:
            before = time.monotonic()
            recorder.operation_finished('prepare', 'prepare-1', {'stage': 'error'})
            recorder.operation_started('prepare', 'prepare-2')
            recorder.operation_finished('prepare', 'prepare-2', {'stage': 'stopped'})
            assert time.monotonic()-before < .1
        release.set()
        wait_until(lambda: all(r['status'] == 'pending_save' for r in recorder.status()['recent']))
        assert len(recorder.status()['recent']) == 2
        assert all(r['label'] == 'unlabeled' for r in recorder.status()['recent'])
        assert_no_data(tmp_path)
    finally:
        release.set()
        recorder.close()


def test_multiple_pending_episodes_survive_next_capture_until_explicit_action(recorder, tmp_path):
    first = capture(recorder)
    first_count = pending(recorder, first)['sample_count']
    second = capture(recorder)
    assert {r['id'] for r in recorder.status()['recent']} == {first, second}
    assert_no_data(tmp_path)
    recorder.save(first, 'failure', '第一轮抓空')
    assert len(rows(recorder, first)) == first_count
    assert pending(recorder, second)['persisted'] is False
    recorder.discard(second)
    assert [r['id'] for r in recorder.status()['recent']] == [first]


def test_memory_limit_stops_capture_without_spilling_or_discarding_earlier_samples(tmp_path):
    recorder = TrajectoryRecorder(tmp_path, live, lambda: {}, rate_hz=100, max_buffer_bytes=5000)
    try:
        episode = recorder.start()['active']['id']
        result = pending(recorder, episode)
        assert result['capture_incomplete'] is True
        assert result['sample_count'] > 0
        assert '缓存已满' in result['error']
        assert recorder.status()['buffer_bytes'] <= 5000
        assert_no_data(tmp_path)
        recorder.save(episode, 'failure', '采集缓存已满，数据不完整')
        assert recorder.status()['recent'][0]['status'] == 'interrupted'
        assert len(rows(recorder, episode)) == result['sample_count']
    finally:
        recorder.close()


def test_save_disk_error_keeps_ram_and_retry_saves_exact_original_data(recorder, tmp_path, monkeypatch):
    episode = capture(recorder)
    before = recorder.status()['buffer_bytes']
    original = recorder_module._atomic_json

    def fail(*_):
        raise OSError('disk full')

    monkeypatch.setattr(recorder_module, '_atomic_json', fail)
    result = recorder.save(episode, 'failure', '失败备注不能丢')
    assert result['accepted'] is False and 'disk full' in result['error']
    assert result['buffer_bytes'] == before
    assert pending(recorder, episode)['persisted'] is False
    assert_no_data(tmp_path)
    monkeypatch.setattr(recorder_module, '_atomic_json', original)
    assert recorder.save(episode, 'failure', '失败备注不能丢')['accepted']
    assert json.loads(recorder.artifact(episode, 'metadata.json'))['note'] == '失败备注不能丢'


def test_slow_explicit_save_never_blocks_control_hooks(recorder, monkeypatch):
    first = capture(recorder)
    entered, release = threading.Event(), threading.Event()
    original = recorder_module._atomic_json
    answers = []

    def delayed(path, value):
        entered.set()
        assert release.wait(3.)
        original(path, value)

    monkeypatch.setattr(recorder_module, '_atomic_json', delayed)
    thread = threading.Thread(target=lambda: answers.append(recorder.save(first, 'failure', '保存中')))
    thread.start()
    try:
        assert entered.wait(1.)
        before = time.monotonic()
        recorder.operation_started('prepare', 'new')
        recorder.operation_finished('prepare', 'new', {'stage': 'stopped'})
        assert time.monotonic()-before < .1
        assert next(v for v in recorder.status()['recent'] if v['id'] == first)['status'] == 'saving'
        release.set()
        thread.join(timeout=2.)
        assert answers[0]['accepted']
        assert pending(recorder)['persisted'] is False
    finally:
        release.set()
        thread.join(timeout=2.)


def test_save_rejects_finishing_until_queued_events_are_complete(recorder, tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = recorder._handle

    def delayed(action, episode, value):
        if action == 'finish':
            entered.set()
            assert release.wait(3.)
        original(action, episode, value)

    monkeypatch.setattr(recorder, '_handle', delayed)
    recorder.operation_started('grasp', 'last-operation')
    episode = recorder.status()['active']['id']
    recorder.operation_finished('grasp', 'last-operation', {'stage': 'completed'})
    try:
        assert entered.wait(1.)
        with pytest.raises(ValueError, match='待保存'):
            recorder.save(episode)
        assert_no_data(tmp_path)
        release.set()
        pending(recorder, episode)
        recorder.save(episode)
        assert rows(recorder, episode)[-1]['event'] == 'operation_finished'
    finally:
        release.set()


def test_existing_metadata_is_never_rewritten_during_recovery(tmp_path):
    episode = 'a'*32
    folder = tmp_path/episode
    folder.mkdir()
    source = json.dumps(dict(id=episode, started_at='2026-10-30T01:00:00+00:00',
        status='recording', sample_count=0, label='failure', note='原来的人工备注', annotation_history=[])).encode()
    (folder/'metadata.json').write_bytes(source)
    samples = b'{"type":"sample","sequence":0}\n{"type":"sample"'
    (folder/'samples.jsonl').write_bytes(samples)
    recorder = TrajectoryRecorder(tmp_path, live, lambda: {})
    try:
        record = recorder.status()['recent'][0]
        assert record['status'] == 'interrupted' and record['persisted']
        assert record['sample_count'] == 1
        assert record['label'] == 'failure' and record['note'] == '原来的人工备注'
        assert (folder/'metadata.json').read_bytes() == source
        assert (folder/'samples.jsonl').read_bytes() == samples
        assert recorder.artifact(episode, 'trajectory.csv').startswith(b'\xef\xbb\xbf')
    finally:
        recorder.close()
    assert (folder/'metadata.json').read_bytes() == source


def test_directory_has_one_owner_and_is_released_after_close(tmp_path):
    first = TrajectoryRecorder(tmp_path, live, lambda: {})
    try:
        with pytest.raises(RuntimeError, match='其他记录器'):
            TrajectoryRecorder(tmp_path, live, lambda: {})
    finally:
        first.close()
    next_owner = TrajectoryRecorder(tmp_path, live, lambda: {})
    next_owner.close()


def test_artifact_save_and_annotation_reject_path_traversal(recorder):
    for episode in ('../config', '/etc/passwd', 'bad-id'):
        for call in (lambda: recorder.artifact(episode, 'metadata.json'),
                     lambda: recorder.annotate(episode, 'failure', ''),
                     lambda: recorder.save(episode), lambda: recorder.discard(episode)):
            with pytest.raises(ValueError):
                call()
    episode = capture(recorder)
    recorder.save(episode)
    with pytest.raises(ValueError):
        recorder.artifact(episode, '../../secret')


def test_callback_failures_are_data_not_persistence_permission(tmp_path):
    def fail():
        raise RuntimeError('callback failed')

    recorder = TrajectoryRecorder(tmp_path, live, fail, metadata_provider=fail, rate_hz=100)
    try:
        episode = capture(recorder)
        assert_no_data(tmp_path)
        recorder.save(episode)
        assert 'callback failed' in rows(recorder, episode)[0]['workflow']['error']
        assert 'callback failed' in json.loads(recorder.artifact(episode, 'metadata.json'))['configuration']['error']
    finally:
        recorder.close()


def test_raw_lift_is_not_mislabeled_as_joint_radians_or_calibrated_height(tmp_path):
    def read():
        state = live()
        state['positions']['lift'] = 12345
        state['velocities']['lift'] = 20
        return state

    recorder = TrajectoryRecorder(tmp_path, read, lambda: {}, rate_hz=100)
    try:
        episode = capture(recorder)
        recorder.save(episode)
        sample = rows(recorder, episode)[0]
        assert 'lift' not in sample['measured_positions_rad']
        assert 'lift' not in sample['measured_velocities_rad_s']
        assert sample['raw_lift_feedback']['positions']['lift'] == 12345
        assert 'q_rad:lift' not in recorder.artifact(episode, 'trajectory.csv').decode('utf-8-sig')
    finally:
        recorder.close()


def test_all_pending_trials_remain_selectable_after_more_than_thirty(recorder, tmp_path):
    episodes = []
    for _ in range(32):
        episodes.append(recorder.start()['active']['id'])
        recorder.stop()
    wait_until(lambda: all(v['status'] == 'pending_save' for v in recorder.status()['recent']))
    status = recorder.status()
    assert status['unsaved_count'] == 32
    assert {v['id'] for v in status['recent']} == set(episodes)
    assert_no_data(tmp_path)
    recorder.discard(episodes[0])
    assert len(recorder.status()['recent']) == 31


def test_failed_save_cleanup_error_still_restores_pending_editable_data(recorder, monkeypatch):
    episode = capture(recorder)
    original_write, original_remove = recorder_module._atomic_json, recorder_module.shutil.rmtree

    def failed_write(*_):
        raise OSError('disk full')

    def failed_remove(*_):
        raise OSError('cleanup denied')

    monkeypatch.setattr(recorder_module, '_atomic_json', failed_write)
    monkeypatch.setattr(recorder_module.shutil, 'rmtree', failed_remove)
    response = recorder.save(episode, 'failure', '备注还在输入框中')
    assert response['accepted'] is False
    assert 'disk full' in response['error'] and 'cleanup denied' in response['error']
    assert pending(recorder, episode)['persisted'] is False
    assert response['buffer_bytes'] > 0
    monkeypatch.setattr(recorder_module, '_atomic_json', original_write)
    monkeypatch.setattr(recorder_module.shutil, 'rmtree', original_remove)
    assert recorder.save(episode, 'failure', '再次保存成功')['accepted']
    assert json.loads(recorder.artifact(episode, 'metadata.json'))['note'] == '再次保存成功'
