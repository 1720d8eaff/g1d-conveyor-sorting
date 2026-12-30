"""Exercise the shell launcher with a fake SSH executable; no network access."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


SCRIPT = Path(__file__).parents[1]/'tools/start_conveyor_control_tunnel.sh'
SOCKET = '/tmp/g1d-conveyor-control.sock'
FORWARD = '127.0.0.1:8878:127.0.0.1:8877'


def run_launcher(tmp_path, mode):
    project = tmp_path/'project'
    (project/'tools').mkdir(parents=True)
    (project/'config').mkdir()
    shutil.copyfile(SCRIPT,project/'tools'/SCRIPT.name)
    (project/'config/hardware.json').write_text(json.dumps(dict(board='unitree@192.168.123.164')))
    binary = tmp_path/'bin'
    binary.mkdir()
    log = tmp_path/'ssh.jsonl'
    (binary/'ssh').write_text('''#!/usr/bin/python3
import json,os,sys
from pathlib import Path
args=sys.argv[1:]
log=Path(os.environ['MOCK_SSH_LOG'])
with log.open('a') as stream: stream.write(json.dumps(args)+'\\n')
mode=os.environ['MOCK_SSH_MODE']
if '-O' in args:
    action=args[args.index('-O')+1]
    if action=='check' and mode=='new' and len(log.read_text().splitlines())==1: sys.exit(1)
    if action=='forward' and mode=='forward_failed': sys.exit(1)
sys.exit(0)
''')
    (binary/'ssh').chmod(0o755)
    env=dict(os.environ,PATH=str(binary)+os.pathsep+os.environ['PATH'],
             MOCK_SSH_LOG=str(log),MOCK_SSH_MODE=mode)
    result=subprocess.run(['bash',str(project/'tools'/SCRIPT.name)],env=env,
                          capture_output=True,text=True,timeout=5)
    calls=[json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return result,calls


@pytest.mark.parametrize('mode',['new','existing'])
def test_dedicated_tunnel_creates_or_reuses_only_its_own_master(tmp_path,mode):
    result,calls=run_launcher(tmp_path,mode)
    assert result.returncode==0,result.stderr
    assert calls[0][calls[0].index('-O')+1]=='check'
    assert all(call[call.index('-S')+1]==SOCKET for call in calls)
    assert all(call[-1]=='unitree@192.168.123.164' for call in calls)
    assert any('-L' in call and call[call.index('-L')+1]==FORWARD for call in calls)
    created=[call for call in calls if '-M' in call]
    assert len(created)==int(mode=='new')
    if created:
        for option in ('StrictHostKeyChecking=yes','ExitOnForwardFailure=yes',
                       'ServerAliveInterval=10','ServerAliveCountMax=3','ControlPersist=3600'):
            assert option in created[0]
    else:
        assert any('-O' in call and call[call.index('-O')+1]=='forward' for call in calls)
    assert '8878' in result.stdout


def test_failed_forward_does_not_fall_back_to_shared_camera_master(tmp_path):
    result,calls=run_launcher(tmp_path,'forward_failed')
    assert result.returncode!=0
    assert all(call[call.index('-S')+1]==SOCKET for call in calls)
    assert not any('-M' in call for call in calls)
    assert '就绪' not in result.stdout
