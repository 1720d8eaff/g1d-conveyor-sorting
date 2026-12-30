"""CPU-only process/IPC tests. Fake workers never import SDK or any device API."""
import json
import errno
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest
import numpy as np

from g1_move import anygrasp_worker as module


FAKE_WORKER = r'''
import argparse, hashlib, json, os, pathlib, sys, threading, time
p=argparse.ArgumentParser()
for key in ('external-config','worker-dir','worker-id','parent-pid'): p.add_argument('--'+key)
a=p.parse_args(); folder=pathlib.Path(a.worker_dir)
def lifetime():
    sys.stdin.buffer.read(1)
    os._exit(124)
threading.Thread(target=lifetime, daemon=True).start()
def publish(path,value):
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(value)); os.link(temp,path); temp.unlink()
publish(folder/'ready.json',dict(status='ready',worker_id=a.worker_id,pid=os.getpid(),timing={},
    environment={k:os.environ.get(k) for k in ('PYTHONPATH','PYTHONHOME','PYTHONNOUSERSITE','OMP_NUM_THREADS')}))
while True:
    for path in sorted(folder.glob('request-*.json')):
        request=json.loads(path.read_text()); ident=request['request_id']
        response=folder/('response-'+ident+'.json')
        if response.exists(): continue
        source=pathlib.Path(request['input']); output=pathlib.Path(request['output'])
        if source.name.startswith('hang'):
            (folder/'entered').write_text('yes')
            time.sleep(60)
        answer=dict(worker_id=a.worker_id,request_id=ident,execution_allowed=False)
        if source.name.startswith('error'):
            answer.update(status='error',error='AnyGrasp license validation failed')
        else:
            with output.open('x') as f: json.dump(dict(input_file=str(source)),f)
            answer.update(status='ready',backend='anygrasp',output=str(output),input_file=str(source),
                input_content_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),candidates=1)
            if source.name.startswith('mismatch'): answer['request_id']='old'
        publish(response,answer)
    time.sleep(.01)
'''


@pytest.fixture
def client(tmp_path, monkeypatch):
    script = tmp_path/'fake_backend.py'; script.write_text(FAKE_WORKER)
    config = tmp_path/'external.json'
    config.write_text(json.dumps({'laptop': {'anygrasp_python': sys.executable}}))
    monkeypatch.setattr(module, 'BACKEND_SCRIPT', script)
    result = module.AnyGraspWorkerClient(config, ipc_root=tmp_path/'ipc')
    yield result
    result.close()


def wait_for(path):
    until = time.monotonic()+3
    while not path.exists() and time.monotonic() < until:
        time.sleep(.01)
    assert path.exists()


def test_construction_and_unstarted_close_are_passive(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('started a process'))
    client = module.AnyGraspWorkerClient(tmp_path/'missing-config.json')
    client.close(); client.close()
    with pytest.raises(module.AnyGraspWorkerCancelled): client.warmup()


def test_warmup_once_distinct_requests_and_clean_environment(client, tmp_path, monkeypatch):
    monkeypatch.setenv('PYTHONPATH', 'bad-path')
    monkeypatch.setenv('PYTHONHOME', 'bad-home')
    first = client.warmup(timeout_s=3)
    second = client.warmup(timeout_s=3)
    assert first['pid'] == second['pid']
    assert first['environment'] == {'PYTHONPATH': None, 'PYTHONHOME': None,
        'PYTHONNOUSERSITE': '1', 'OMP_NUM_THREADS': '2'}
    assert client._directory.stat().st_mode & 0o077 == 0
    answers = []
    for i in range(2):
        source = tmp_path/f'input{i}.npz'; source.write_text(f'new-input-{i}')
        answers.append(client.infer(source, tmp_path/f'out{i}.json', timeout_s=3))
    assert answers[0]['worker_id'] == answers[1]['worker_id']
    assert answers[0]['request_id'] != answers[1]['request_id']
    assert answers[0]['input_content_sha256'] != answers[1]['input_content_sha256']


@pytest.mark.parametrize('kind,error', [('error', module.AnyGraspWorkerError),
                                      ('mismatch', module.AnyGraspWorkerError),
                                      ('hang', module.AnyGraspWorkerTimeout)])
def test_failure_identity_and_timeout_terminate_worker(client, tmp_path, kind, error):
    client.warmup(timeout_s=3); process = client._process
    source = tmp_path/f'{kind}.npz'; source.write_text('input')
    started = time.monotonic()
    with pytest.raises(error):
        client.infer(source, tmp_path/'out.json', timeout_s=.15 if kind == 'hang' else 3)
    assert time.monotonic()-started < 2
    assert process.poll() is not None and client._process is None


@pytest.mark.parametrize('mode', ['cancel', 'close'])
def test_cancel_or_close_does_not_wait_for_inference_lock(client, tmp_path, mode):
    client.warmup(timeout_s=3); process = client._process
    source = tmp_path/'hang.npz'; source.write_text('input')
    cancel, errors = threading.Event(), []
    def run():
        try: client.infer(source, tmp_path/'out.json', cancel_event=cancel, timeout_s=30)
        except BaseException as exc: errors.append(exc)
    thread = threading.Thread(target=run); thread.start()
    wait_for(client._directory/'entered')
    started = time.monotonic()
    if mode == 'cancel': cancel.set()
    else: client.close()
    thread.join(2)
    assert not thread.is_alive() and time.monotonic()-started < 2
    assert len(errors) == 1 and isinstance(errors[0], module.AnyGraspWorkerCancelled)
    assert process.poll() is not None
    assert not (tmp_path/'out.json').exists()


def test_cancelled_waiter_does_not_abort_other_active_request(client, tmp_path):
    client.warmup(timeout_s=3); process = client._process
    client._operation_lock.acquire()
    cancel = threading.Event(); cancel.set()
    try:
        with pytest.raises(module.AnyGraspWorkerCancelled): client.warmup(cancel, 1)
        assert process.poll() is None
    finally:
        client._operation_lock.release()


def test_parent_service_exit_closes_worker_pipe(client, tmp_path):
    script = tmp_path/'parent.py'
    script.write_text('import os, sys\n'
        +f'sys.path.insert(0, {str(module.ROOT/"src")!r})\n'
        +'from g1_move import anygrasp_worker as m\n'
        +f'm.BACKEND_SCRIPT=m.Path({str(module.BACKEND_SCRIPT)!r})\n'
        +f'c=m.AnyGraspWorkerClient({str(client.external_config)!r})\n'
        +'print(c.warmup(timeout_s=3)["pid"], flush=True)\nos._exit(0)\n')
    parent = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=5)
    assert parent.returncode == 0, parent.stderr
    pid = int(parent.stdout.strip())
    deadline = time.monotonic()+3
    while time.monotonic() < deadline:
        status = Path(f'/proc/{pid}/stat')
        try:
            if status.read_text().split()[2] == 'Z':
                break
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH):
                break
            raise
        time.sleep(.01)
    else:
        pytest.fail('worker remained alive after parent process exited')


def test_official_worker_file_loop_with_cpu_session_only(tmp_path, monkeypatch):
    script = tmp_path/'cpu_session_shim.py'
    script.write_text('import sys\n'
        +f'sys.path.insert(0, {str(module.ROOT/"tools")!r})\n'
        +'''import run_anygrasp_backend as backend
import numpy as np
from pathlib import Path
class Session:
    def __init__(self, paths, seed=0):
        self.count=0
    def warmup(self):
        return dict(import_s=0, model_load_s=0)
    def infer(self, points, region, count, seed):
        self.count+=1
        row=np.r_[.8,.06,.02,.03,np.eye(3).ravel(),points[0],-1.][None]
        return backend.serialize_graspnet(row), dict(rows=row,nms_rows=row), dict(
            timing=dict(model_load_s=0,inference_s=.001), resources={},
            fake_session_request_number=self.count, license_checked=True, license_passed=True,
            model_checkpoint_loaded=True, model_inference_verified=True, sdk_collision_detection=True)
backend.AnyGraspSession=Session
backend.runtime_paths=lambda config: {}
raise SystemExit(backend.main())
''')
    config = tmp_path/'external.json'
    config.write_text(json.dumps({'laptop': {'anygrasp_python': sys.executable}}))
    monkeypatch.setattr(module, 'BACKEND_SCRIPT', script)
    with module.AnyGraspWorkerClient(config, ipc_root=tmp_path/'ipc') as client:
        ready = client.warmup(timeout_s=5)
        for index in (1, 2):
            source, output = tmp_path/f'in{index}.npz', tmp_path/f'out{index}.json'
            points = np.ones((120, 3), dtype=np.float32)*.01*index; points[:, 2] = .6
            metadata = dict(frame='color_optical_frame', units='metres', source_session='new-camera', seq=index)
            np.savez(source, points=points, colors=np.ones_like(points)*.5,
                     metadata=json.dumps(metadata), region=np.ones(120, dtype=bool))
            answer = client.infer(source, output, timeout_s=5)
            result = json.loads(output.read_text())
            assert answer['worker_id'] == ready['worker_id']
            assert result['input_metadata'] == metadata
            assert result['runtime']['fake_session_request_number'] == index
            assert result['runtime']['worker_request_id'] == answer['request_id']
            assert result['candidates'][0]['T_camera_grasp'][0][3] == pytest.approx(.01*index)
            assert result['physical_grasp_verified'] is False


def test_configuration_error_is_structured_worker_error(tmp_path):
    config = tmp_path/'broken.json'; config.write_text('{}')
    with module.AnyGraspWorkerClient(config) as client:
        with pytest.raises(module.AnyGraspWorkerError, match='KeyError'):
            client.warmup(timeout_s=1)


def test_gpu_priming_discards_candidates_and_next_request_uses_its_new_file(client,tmp_path):
    reference=tmp_path/'recorded-real-cloud';reference.write_bytes(b'saved recorded cloud')
    priming=client.prime(reference,timeout_s=3)
    assert priming['purpose']=='discarded_gpu_kernel_warmup'
    assert priming['grasp_candidates_reused'] is False and priming['execution_allowed'] is False
    assert 'candidates' not in priming and 'output' not in priming
    current=tmp_path/'current-frame';current.write_bytes(b'new current observed cloud')
    result=client.infer(current,tmp_path/'current.json',timeout_s=3)
    assert result['input_file']==str(current)
    assert json.loads((tmp_path/'current.json').read_text())['input_file']==str(current)
    assert len(list(client._directory.glob('discarded-prime-*.json')))==1
