"""Explicit, exclusive column actions; imports and snapshots never contact hardware.

The original board-side height.py owns the feedback controller and mechanical
zero. This module never invents a zero or treats an SSH exit as a physical stop.
"""
from copy import deepcopy
import base64
import json
import math
from pathlib import Path
import shlex
import subprocess
import tempfile
import threading
import time
from uuid import UUID, uuid4


class SSHColumnRunner:
    """Fixed destination, original environment and explicit remote stop protocol."""
    REMOTE_DIRECTORY = '/home/unitree/G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/column_height'

    def __init__(self, root, board_host):
        self.root, self.board_host = Path(root), board_host
        if not isinstance(board_host, str) or not board_host or board_host.startswith('-'):
            raise ValueError('立柱 SSH 目标无效')

    def __call__(self, action, cancel):
        if cancel.is_set():
            return dict(completed=False, cancelled=True, stop_confirmed=True)
        source = Path(__file__).with_name('conveyor_column_remote.py').read_bytes()
        bootstrap = 'import base64;exec(compile(base64.b64decode('+repr(base64.b64encode(source).decode())+'),"column-supervisor","exec"))'
        remote = shlex.join(['/usr/bin/python3', '-c', bootstrap, self.REMOTE_DIRECTORY, action])
        command = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
            '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=3',
            '-o', 'ControlPath=/tmp/g1d-legacy-ssh.sock', self.board_host, remote]
        with tempfile.TemporaryFile() as output:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output,
                stderr=subprocess.STDOUT, start_new_session=True)
            sent, deadline = False, time.monotonic()+95.
            try:
                while process.poll() is None:
                    if sent:
                        time.sleep(.05)
                    if cancel.wait(0. if sent else .05) and not sent:
                        # Do not terminate SSH as STOP: wait for remote cleanup.
                        try:
                            process.stdin.write(b'STOP\n'); process.stdin.flush()
                        except (BrokenPipeError, OSError):
                            pass
                        sent = True
                    if time.monotonic() >= deadline:
                        raise TimeoutError('远端立柱停止回执超时；请确认现场状态')
                output.seek(0)
                text = output.read().decode('utf-8', errors='replace')
                records = [line[len('COLUMN_RESULT '):] for line in text.splitlines()
                           if line.startswith('COLUMN_RESULT ')]
                if process.returncode != 0 or len(records) != 1:
                    return dict(completed=False, stop_confirmed=False,
                                error='远端立柱未返回停止确认：'+text[-1500:].strip())
                result = json.loads(records[0])
                run = self.root/'runs/column_web'/uuid4().hex
                run.mkdir(parents=True)
                (run/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
                result['local_evidence_path'] = str(run/'result.json')
                return result
            finally:
                process.stdin.close()  # EOF also triggers the remote watchdog.
                if process.poll() is None:
                    # Transport cleanup after the acknowledged protocol failed;
                    # callers retain stop_confirmed=False and block new writers.
                    process.terminate()
                    try:
                        process.wait(timeout=3.)
                    except subprocess.TimeoutExpired:
                        pass


def validate_column_result(result, action):
    if not isinstance(result, dict) or result.get('completed') is not True:
        raise ValueError((result or {}).get('error') or '立柱操作未报告完成')
    if result.get('stop_confirmed') is not True or result.get('action') != action:
        raise ValueError('原立柱控制器未确认停止，或返回动作不符')
    UUID(result['boot_id'])
    for key in ('zero_feedback_m', 'final_feedback_m', 'final_height_cm'):
        value = result.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('立柱返回了无效的新鲜反馈')
    height = result['final_feedback_m'] - result['zero_feedback_m']
    target = .15 if action == 'raise15' else 0.
    if (abs(height-target) > .002 or abs(height-result['final_height_cm']/100) > .00001
            or action == 'raise15' and result.get('target_cm') != 15.):
        raise ValueError('立柱结果未到机械零位对应的绝对目标')
    return deepcopy(result)


class ColumnController:
    def __init__(self, run_action, *, on_success=None):
        self._run_action = run_action
        self._on_success = on_success or (lambda result: None)
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._busy = False
        self._stage = 'unknown'
        self._message = '尚未核验本次开机零位；升至15 cm时由原工具检查已有记录'
        self._error = self._result = self._request_id = self._action = None
        self._boot_id = self._zero_feedback_m = self._height_m = None
        self._zero_valid = self._current_boot_verified = False
        self._stop_confirmed = None

    def snapshot(self):
        with self._lock:
            available = not self._busy and self._stop_confirmed is not False
            return dict(available=True, busy=self._busy, stage=self._stage, message=self._message,
                error=self._error, request_id=self._request_id, action=self._action,
                zero_valid=self._zero_valid, current_boot_verified=self._current_boot_verified,
                boot_id=self._boot_id, zero_feedback_m=self._zero_feedback_m,
                height_m=self._height_m, target_cm=15., can_zero=available, can_raise=available,
                stop_confirmed=self._stop_confirmed, result=deepcopy(self._result))

    def observe_boot(self, boot_id):
        """Use an already received live board observation; never start a probe."""
        try:
            boot_id = str(UUID(boot_id))
        except (ValueError, TypeError, AttributeError):
            return
        with self._lock:
            if self._boot_id is not None and self._boot_id != boot_id:
                self._zero_valid = self._current_boot_verified = False
                self._height_m = None
                if not self._busy:
                    self._message = '机器人已重启，需在机械最低点重新记录零位'

    def restore_completed(self, result, live_boot_id):
        """Restore a validated same-boot result after web restart, without IO."""
        result = validate_column_result(result, 'raise15')
        with self._lock:
            if self._busy or self._cancel.is_set() or result['boot_id'] != live_boot_id:
                return False
            self._boot_id = live_boot_id
            self._zero_feedback_m = result['zero_feedback_m']
            self._height_m = result['final_height_cm']/100.
            self._zero_valid = self._current_boot_verified = True
            self._stop_confirmed = True
            self._stage, self._action = 'completed', 'raise15'
            self._result = deepcopy(result)
            self._message = '已恢复本次开机升柱结果，未重复升柱；显示最近反馈快照'
            return True

    def start_zero(self, *, confirmed_mechanical_bottom=False):
        if confirmed_mechanical_bottom is not True:
            raise ValueError('必须明确确认立柱当前已在机械最低点并保持静止')
        return self._start('zero')

    def start_raise(self):
        return self._start('raise15')

    def _start(self, action):
        with self._lock:
            if self._busy:
                same = self._action == action and not self._cancel.is_set()
                return dict(self.snapshot(), accepted=same, idempotent=same,
                            reason=None if same else '当前立柱操作尚未停止')
            if self._stop_confirmed is False:
                return dict(self.snapshot(), accepted=False, reason='原立柱停止尚未确认，禁止新控制')
            self._cancel = threading.Event()
            self._busy, self._action, self._request_id = True, action, str(uuid4())
            self._error = self._result = None
            self._stop_confirmed = None
            self._current_boot_verified = False
            self._height_m = None
            if action == 'zero':
                self._zero_valid = False
            self._stage = 'zeroing' if action == 'zero' else 'raising'
            self._message = '正在记录本次开机机械零位' if action == 'zero' else '正在定位到机械最低点上方15 cm'
            worker = threading.Thread(target=self._run, args=(action, self._cancel),
                                      name='conveyor-column', daemon=True)
            try:
                worker.start()
            except Exception as exc:
                self._busy = False
                self._stage, self._error = 'error', str(exc)
                self._message = self._error
                self._stop_confirmed = True  # No process was started.
                return dict(self.snapshot(), accepted=False)
            return dict(self.snapshot(), accepted=True, idempotent=False)

    def _run(self, action, cancel):
        try:
            result = self._run_action(action, cancel)
            with self._lock:
                self._stop_confirmed = result.get('stop_confirmed') is True
                if self._stop_confirmed is not True:
                    raise RuntimeError(result.get('error') or '未收到远端原控制器停止确认，请确认现场状态')
                if cancel.is_set() or result.get('cancelled') is True:
                    self._stage, self._message = 'stopped', '原立柱进程已停止；请确认实物停稳'
                    return
                result = validate_column_result(result, action)
            # The final board boot check can block on I/O. STOP must remain
            # responsive throughout it; the context checks cancellation again
            # under its short action lock immediately before saving evidence.
            self._on_success(result)
            with self._lock:
                if cancel.is_set():
                    self._stage, self._message = 'stopped', '原立柱进程已停止；本次结果未发布为到位'
                    return
                self._result = result
                self._boot_id, self._zero_feedback_m = result['boot_id'], result['zero_feedback_m']
                self._height_m = result['final_height_cm'] / 100.
                self._zero_valid = self._current_boot_verified = True
                self._stage = 'ready' if action == 'zero' else 'completed'
                self._message = ('本次开机机械零位已记录，可升至绝对15 cm' if action == 'zero'
                                 else '已到机械最低点上方15 cm，原控制器已停止')
        except Exception as exc:
            with self._lock:
                if self._stop_confirmed is None:
                    self._stop_confirmed = False
                if cancel.is_set() and self._stop_confirmed is True:
                    self._stage, self._message = 'stopped', '原立柱进程已停止；本次结果未发布为到位'
                else:
                    self._stage, self._error, self._message = 'error', str(exc), str(exc)
                self._current_boot_verified = False
        finally:
            with self._lock:
                self._busy = False

    def cancellation_requested(self):
        return self._cancel.is_set()

    def stop(self):
        with self._lock:
            self._cancel.set()
            if self._busy:
                self._stage, self._message = 'stopping', '已向原立柱控制器请求停止，等待远端退出确认'
            return dict(self.snapshot(), accepted=True)
