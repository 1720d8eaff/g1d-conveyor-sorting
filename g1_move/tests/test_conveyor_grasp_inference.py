"""Async isolation tests use CPU subprocesses; they never claim model inference."""
import json
from pathlib import Path
import sys
import threading
import time
import types

import numpy as np
import pytest

from g1_move.conveyor_grasp_inference import AsyncConveyorGraspInference, audit_job


ROOT = Path(__file__).resolve().parents[1]


def capture():
    return dict(rgb=np.full((12, 12, 3), [200, 100, 20], dtype=np.uint8),
                depth=np.ones((12, 12), dtype=np.float32), camera_position=np.array([1., 2., 3.]),
                camera_rotation=np.eye(3), fovy_deg=60., capture_time_s=12.2,
                frame_id='rgbd-122', observation=dict(position_world_m=[1., 2., 2.],
                    velocity_world_m_s=[0., -.15, 0.], yaw_world_rad=0., capture_time_s=12.2))


def wait_for(predicate, timeout=3.):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError('condition did not become true')


def empty_result(job):
    return dict(job, candidates=[], parallel_jaw_scene_audit=True,
                raw_count=0, timing={'inference_s': .01}, runtime={'test_fake': True})


def test_submit_and_poll_do_not_wait_for_model_and_inputs_are_frozen(tmp_path, monkeypatch):
    worker = AsyncConveyorGraspInference(ROOT, output_dir=tmp_path)
    entered, finish = threading.Event(), threading.Event()
    seen = {}
    def execute(directory, token, cancel, job, arrays, deadline):
        entered.set()
        assert finish.wait(2.)
        seen.update(job=job, arrays=arrays)
        return empty_result(job)
    monkeypatch.setattr(worker, '_execute', execute)
    values = capture()
    started = time.monotonic()
    assert worker.submit(**values)
    assert time.monotonic()-started < .2
    assert entered.wait(1.)
    assert worker.poll()['state'] == 'running'
    assert not worker.submit(**capture())  # no accumulating stale queue
    values['rgb'][:] = 0
    values['observation']['position_world_m'][0] = 999
    finish.set()
    wait_for(lambda: worker.poll()['state'] == 'ready')
    status = worker.poll()
    assert status['capture_time_s'] == 12.2
    assert seen['arrays']['rgb'][0, 0].tolist() == [200, 100, 20]
    assert seen['job']['observation']['position_world_m'][0] == 1.
    status['result']['observation']['position_world_m'][0] = 123
    assert worker.poll()['result']['observation']['position_world_m'][0] == 1.
    assert status['execution_allowed'] is False
    worker.close()


def test_reset_discards_even_a_late_result_and_new_generation_can_finish(tmp_path, monkeypatch):
    worker = AsyncConveyorGraspInference(ROOT, output_dir=tmp_path)
    entered, finish = threading.Event(), threading.Event()
    def execute(directory, token, cancel, job, arrays, deadline):
        if job['generation'] == 0:
            entered.set()
            assert finish.wait(2.)
        return empty_result(job)
    monkeypatch.setattr(worker, '_execute', execute)
    assert worker.submit(**capture())
    assert entered.wait(1.)
    old_thread = worker._thread
    worker.reset()
    assert worker.poll()['state'] == 'idle'
    assert worker.poll()['generation'] == 1
    assert worker.submit(**capture())
    wait_for(lambda: worker.poll()['state'] == 'ready')
    new_job = worker.poll()['job_id']
    finish.set()
    old_thread.join(1.)
    assert not old_thread.is_alive()
    assert worker.poll()['job_id'] == new_job
    assert worker.poll()['generation'] == 1
    worker.close()


def test_close_revokes_pending_result_and_forbids_submit(tmp_path, monkeypatch):
    worker = AsyncConveyorGraspInference(ROOT, output_dir=tmp_path)
    entered, finish = threading.Event(), threading.Event()
    def execute(directory, token, cancel, job, arrays, deadline):
        entered.set()
        assert finish.wait(2.)
        return empty_result(job)
    monkeypatch.setattr(worker, '_execute', execute)
    worker.submit(**capture())
    assert entered.wait(1.)
    thread = worker._thread
    worker.close()
    finish.set()
    thread.join(1.)
    assert worker.poll()['state'] == 'closed'
    assert worker.poll()['result'] is None
    with pytest.raises(RuntimeError, match='closed'):
        worker.submit(**capture())


def cpu_process(worker, monkeypatch, program):
    def execute(directory, token, cancel, job, arrays, deadline):
        directory.mkdir(parents=True)
        worker._run_process([sys.executable, '-c', program], directory,
                            token, cancel, deadline, 'cpu_fixture')
        return empty_result(job)
    monkeypatch.setattr(worker, '_execute', execute)


def test_reset_terminates_real_subprocess_without_blocking_caller(tmp_path, monkeypatch):
    worker = AsyncConveyorGraspInference(ROOT, output_dir=tmp_path)
    cpu_process(worker, monkeypatch, 'import time; time.sleep(30)')
    worker.submit(**capture())
    wait_for(lambda: worker._process is not None)
    process = worker._process
    started = time.monotonic()
    worker.reset()
    assert time.monotonic()-started < .2
    wait_for(lambda: process.poll() is not None)
    worker._thread.join(1.)
    assert not worker._thread.is_alive()
    assert worker.poll()['state'] == 'idle'
    worker.close()


def test_timeout_terminates_process_and_publishes_error(tmp_path, monkeypatch):
    worker = AsyncConveyorGraspInference(ROOT, output_dir=tmp_path, timeout_s=.15)
    cpu_process(worker, monkeypatch, 'import time; time.sleep(30)')
    worker.submit(**capture())
    wait_for(lambda: worker.poll()['state'] == 'error')
    assert 'TimeoutError' in worker.poll()['error']
    assert worker._process is None
    assert worker.poll()['candidates'] == []
    worker.close()


def test_process_error_does_not_echo_child_stdout(tmp_path, monkeypatch):
    worker = AsyncConveyorGraspInference(ROOT, output_dir=tmp_path)
    cpu_process(worker, monkeypatch, 'print("sensitive SDK diagnostic"); raise SystemExit(7)')
    worker.submit(**capture())
    wait_for(lambda: worker.poll()['state'] == 'error')
    assert 'code 7' in worker.poll()['error']
    assert 'sensitive' not in worker.poll()['error']
    worker.close()


@pytest.mark.parametrize('change', [dict(capture_time_s=-1), dict(capture_time_s=np.nan),
    dict(capture_time_s=True), dict(observation={'capture_time_s': 1.}),
    dict(observation={'position_world_m': [float('nan'), 1., 2.]})])
def test_invalid_capture_binding_is_rejected_before_start(tmp_path, change):
    worker = AsyncConveyorGraspInference(ROOT, output_dir=tmp_path)
    data = capture()
    data.update(change)
    with pytest.raises(ValueError):
        worker.submit(**data)
    assert worker.poll()['state'] == 'idle'
    assert worker._thread is None
    worker.close()


def test_commands_reuse_existing_model_interpreters_and_saved_clouds(tmp_path):
    any_worker = AsyncConveyorGraspInference(ROOT, output_dir=tmp_path)
    grasp_worker = AsyncConveyorGraspInference(ROOT, backend='graspnet', output_dir=tmp_path)
    any_command, audit = any_worker._commands(tmp_path/'job')
    grasp_command, _ = grasp_worker._commands(tmp_path/'job')
    assert any_command[0].endswith('g1d-anygrasp/venv310/bin/python')
    assert any_command[1] == '-s'
    assert str(ROOT/'tools/run_anygrasp_backend.py') in any_command
    assert str(tmp_path/'job/clouds/context_camera.npz') in any_command
    assert grasp_command[0].endswith('g1d-graspnet/venv310/bin/python')
    assert str(tmp_path/'job/clouds/object_camera.npz') in grasp_command
    assert '--audit' in audit
    any_worker.close()
    grasp_worker.close()


def mocked_audit_fixture(tmp_path, monkeypatch):
    from g1_move.conveyor_grasp_inference import _load_tool
    data = capture()
    observation = data.pop('observation')
    frame_id = data.pop('frame_id')
    np.savez(tmp_path/'capture.npz', **data)
    _load_tool(ROOT, 'prepare_conveyor_grasp_cloud').export_capture(tmp_path/'capture.npz', tmp_path/'clouds')
    job = dict(session_id='test_session', generation=2, job_id='test_job', backend='anygrasp',
               frame_id=frame_id, capture_time_s=12.2, observation=observation,
               simulation_only=True, execution_allowed=False)
    (tmp_path/'request.json').write_text(json.dumps(job))
    with np.load(tmp_path/'clouds/context_camera.npz', allow_pickle=False) as cloud:
        metadata = json.loads(str(cloud['metadata'].item()))
    rows = np.zeros((2, 17))
    rows[:, 0] = [.7, .8]
    rows[:, 1:4] = [.06, .03, .02]
    rows[:, 4:13] = np.eye(3).reshape(1, 9)
    rows[:, 13:16] = [[0., 0., 1.], [.01, 0., 1.]]
    np.savez(tmp_path/'network.raw.npz', rows=rows)
    result = dict(backend='anygrasp', execution_allowed=False, input_metadata=metadata,
                  raw_file=str(tmp_path/'network.raw.npz'), timing={'inference_s': .42}, runtime={'test_fake': True})
    (tmp_path/'network.json').write_text(json.dumps(result))
    # Test source/transform binding while replacing only native collision/NMS.
    class Group:
        def __init__(self, rows): self.grasp_group_array = rows
        def nms(self): return self
        def sort_by_score(self): return self
    def checks(rows, points, target):
        assert len(points) == len(target) == 144
        return dict(offline_usable=np.array([True, False]),
                    target_associated=np.ones(2, dtype=bool),
                    observed_cloud_collision=np.array([False, True]))
    package = types.ModuleType('graspnet_offline')
    evaluate = types.ModuleType('graspnet_offline.evaluate')
    evaluate.check_candidates = checks
    api = types.ModuleType('graspnetAPI')
    api.GraspGroup = Group
    monkeypatch.setitem(sys.modules, 'graspnet_offline', package)
    monkeypatch.setitem(sys.modules, 'graspnet_offline.evaluate', evaluate)
    monkeypatch.setitem(sys.modules, 'graspnetAPI', api)
    return job, result


def test_audit_returns_only_screened_candidates_with_capture_pose_and_hand_dimensions(tmp_path, monkeypatch):
    job, _ = mocked_audit_fixture(tmp_path, monkeypatch)
    result = audit_job(ROOT, tmp_path)
    assert result['capture_time_s'] == job['capture_time_s']
    assert result['raw_count'] == 2
    assert len(result['candidates']) == 1
    candidate = result['candidates'][0]
    assert candidate['height_m'] == .03 and candidate['depth_m'] == .02
    np.testing.assert_allclose(np.array(candidate['T_world_grasp'])[:3, 3], [1., 2., 2.])
    assert candidate['execution_allowed'] is False
    assert result['rh56h1_collision_checked'] is False
    pool = np.load(result['usable_parallel_jaw_rows_file'], allow_pickle=False)
    assert pool.shape == (1, 17)
    assert pool[0, 0] == .7  # The higher-scored collision row remains rejected.


def test_hand_pool_keeps_all_audited_rows_before_parallel_jaw_nms(tmp_path, monkeypatch):
    mocked_audit_fixture(tmp_path, monkeypatch)
    def checks(rows, points, target):
        return dict(offline_usable=np.ones(2, dtype=bool))
    sys.modules['graspnet_offline.evaluate'].check_candidates = checks
    class CollapsingNMS:
        def __init__(self, rows): self.grasp_group_array = rows
        def nms(self):
            self.grasp_group_array = self.grasp_group_array[:1]
            return self
        def sort_by_score(self): return self
    sys.modules['graspnetAPI'].GraspGroup = CollapsingNMS
    result = audit_job(ROOT, tmp_path)
    assert result['usable_before_nms'] == 2
    assert len(result['candidates']) == result['distinct_count'] == 1
    pool = np.load(result['usable_parallel_jaw_rows_file'], allow_pickle=False)
    assert pool.shape == (2, 17)
    assert pool[:, 0].tolist() == [.7, .8]
    assert result['hand_selection_pool'] == 'all_parallel_jaw_scene_audit_passed_rows_before_nms'
    assert result['candidates_purpose'] == 'parallel_jaw_nms_reduced_display_candidates'


@pytest.mark.parametrize('field,value', [('source_rgbd', '/other/frame.npz'), ('sim_timestamp_s', 99.),
    ('frame', 'world'), ('T_world_camera', np.eye(4).tolist())])
def test_audit_rejects_model_output_bound_to_different_capture(tmp_path, monkeypatch, field, value):
    _, result = mocked_audit_fixture(tmp_path, monkeypatch)
    result['input_metadata'][field] = value
    (tmp_path/'network.json').write_text(json.dumps(result))
    with pytest.raises(ValueError, match='bound to'):
        audit_job(ROOT, tmp_path)
    assert not (tmp_path/'result.json').exists()


def test_audit_rejects_raw_output_outside_job(tmp_path, monkeypatch):
    _, result = mocked_audit_fixture(tmp_path, monkeypatch)
    result['raw_file'] = str(tmp_path.parent/'other.raw.npz')
    (tmp_path/'network.json').write_text(json.dumps(result))
    with pytest.raises(ValueError, match='outside'):
        audit_job(ROOT, tmp_path)
