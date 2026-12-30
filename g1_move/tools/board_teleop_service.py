"""Private deployment helper, executed on the board with Python 3.8."""
import argparse
import shlex
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path('/home/unitree/g1_move')
RUN = ROOT / 'run'
PID = RUN / 'teleop.pid'


def state():
    token = (RUN / 'teleop.token').read_text().strip()
    req = Request('http://127.0.0.1:8877/state', headers={'Authorization': 'Bearer ' + token})
    with urlopen(req, timeout=2) as response:
        return json.load(response)


def live_pid():
    if not PID.exists(): return None
    pid = int(PID.read_text())
    try: command = Path('/proc/%d/cmdline' % pid).read_bytes().split(b'\0')
    except FileNotFoundError: return None
    if b'g1_move.teleop_board' not in command:
        raise RuntimeError('PID 已被其他程序复用，拒绝操作，请检查 ' + str(PID))
    return pid


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    os.chmod(str(RUN), 0o700)
    pid = live_pid()
    if pid:
        current = state()
        if current.get('backend_state') != 'DISARMED' or current.get('control_released') is not True:
            raise RuntimeError('真机服务仍持有控制权或正在交接，禁止覆盖/重启；先在控制台明确释放控制')
        os.kill(pid, signal.SIGTERM)
        for _ in range(40):
            if not Path('/proc/%d' % pid).exists(): break
            time.sleep(.1)
        else: raise RuntimeError('服务未正常退出；保留现场，不强制结束')
    print('板端独立目录已就绪；原项目未修改')


def start_command(execution_models=None, precision_pilot_config=None, gravity_runtime_config=None):
    command = ('source /home/unitree/g1_trajectory_bridge_env.sh && '
               'export PYTHONPATH=/home/unitree/g1_move/src:$PYTHONPATH && '
               'export G1D_ENABLE_BOUNDED_ENDPOINT_FEEDBACK=0 && '
               'exec /usr/bin/python3 -m g1_move.teleop_board --interface eth0 '
               '--port 8877 --token-file /home/unitree/g1_move/run/teleop.token '
               '--config /home/unitree/g1_move/config/teleop.json')
    for path in execution_models or []:
        path = Path(path).resolve()
        if not path.is_file(): raise ValueError('显式执行模型文件不存在：' + str(path))
        command += ' --execution-model ' + shlex.quote(str(path))
    if precision_pilot_config is not None:
        path = Path(precision_pilot_config).resolve()
        if not path.is_file(): raise ValueError('单次实验审阅文件不存在：' + str(path))
        command += ' --precision-pilot-config ' + shlex.quote(str(path))
    if gravity_runtime_config is not None:
        if precision_pilot_config is None:
            raise ValueError('完整重力运行环境需要显式试验方案')
        path = Path(gravity_runtime_config).resolve()
        if not path.is_file(): raise ValueError('重力运行环境文件不存在：' + str(path))
        command += ' --gravity-runtime-config ' + shlex.quote(str(path))
    return command


def start(execution_models=None, precision_pilot_config=None, gravity_runtime_config=None):
    command = start_command(execution_models, precision_pilot_config, gravity_runtime_config)
    if live_pid(): raise RuntimeError('服务已运行，拒绝重复启动')
    with (RUN / 'teleop.log').open('ab') as log:
        process = subprocess.Popen(['/bin/bash', '-c', command], stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, start_new_session=True, cwd=str(ROOT))
    PID.write_text(str(process.pid) + '\n')
    for _ in range(80):
        if process.poll() is not None:
            raise RuntimeError('板端服务启动失败，请查看 ' + str(RUN / 'teleop.log'))
        try:
            current = state()
            if current.get('backend_state') != 'DISARMED' or current.get('control_released') is not True:
                raise RuntimeError('服务启动状态异常；未执行任何接管请求')
            if current.get('feedback_fresh'):
                print(json.dumps({key: current.get(key) for key in
                      ('mode', 'backend_state', 'control_released', 'feedback_fresh', 'lowstate_age',
                       'running_guards', 'running_guard_scope')}, ensure_ascii=False))
                return
        except (OSError, ValueError): pass
        time.sleep(.1)
    raise RuntimeError('已启动服务，但尚无新鲜关节反馈；不允许接管')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='板端服务管理；仅 start 使用明确提供的模型文件')
    parser.add_argument('action', choices=['prepare', 'start', 'state'])
    parser.add_argument('--execution-model', type=Path, action='append', default=[])
    parser.add_argument('--precision-pilot-config', type=Path)
    parser.add_argument('--gravity-runtime-config', type=Path)
    args = parser.parse_args()
    if args.execution_model and args.action != 'start': parser.error('--execution-model only applies to start')
    if args.precision_pilot_config and args.action != 'start': parser.error('--precision-pilot-config only applies to start')
    if args.gravity_runtime_config and args.action != 'start': parser.error('--gravity-runtime-config only applies to start')
    if args.action == 'start': start(args.execution_model, args.precision_pilot_config, args.gravity_runtime_config)
    elif args.action == 'prepare': prepare()
    else: print(json.dumps(state()))
