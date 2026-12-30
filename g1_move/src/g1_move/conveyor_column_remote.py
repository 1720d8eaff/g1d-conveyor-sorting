"""Remote stdin watchdog for the existing column_height/run executable.

Sent as source over an explicit SSH action; it needs no installation. EOF or
STOP requests SIGINT on exactly our original wrapper and waits for its cleanup.
This file can also run against a fake executable for offline lifecycle tests.
"""
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import time


def load_zero(directory, boot):
    record = json.loads((directory/'state/mechanical-bottom.json').read_text())
    value = record.get('feedback_m')
    if (record.get('schema_version') != 1 or record.get('reference') != 'mechanical_bottom'
            or type(value) not in (int, float) or not math.isfinite(value)):
        raise ValueError('没有有效机械零位，请在机械最低点重新记录')
    if record.get('boot_id') != boot:
        raise ValueError('机器人已重启，请在机械最低点重新记录零位')
    return record


def supervise(directory, action):
    directory = Path(directory).resolve()
    if action not in ('zero', 'raise15'):
        raise ValueError('未知立柱操作')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    result = dict(action=action, boot_id=boot, completed=False, cancelled=False,
                  stop_confirmed=True)
    process = None
    interrupted = []
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: interrupted.append(signum))
    try:
        if action == 'raise15':
            load_zero(directory, boot)  # The original tool repeats this check.
        with tempfile.TemporaryFile() as output, selectors.DefaultSelector() as selector:
            selector.register(sys.stdin, selectors.EVENT_READ)
            if selector.select(0) or interrupted:
                result['cancelled'] = True
                return result
            launched_at = time.time()
            process = subprocess.Popen([str(directory/'run'), 'zero-bottom' if action == 'zero' else '15'],
                stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            result['stop_confirmed'] = False
            if action == 'zero':
                process.stdin.write(b'BOTTOM\n'); process.stdin.flush()
            process.stdin.close()
            deadline, stop_deadline = time.monotonic()+60., None
            while process.poll() is None:
                events = selector.select(.05)
                if events:
                    # Any input or channel EOF is a cancellation, never a goal.
                    os.read(sys.stdin.fileno(), 8192)
                    selector.unregister(sys.stdin)
                    interrupted.append('stdin')
                if time.monotonic() >= deadline:
                    interrupted.append('timeout')
                if interrupted and stop_deadline is None:
                    result['cancelled'] = True
                    process.send_signal(signal.SIGINT)
                    stop_deadline = time.monotonic()+12.
                if stop_deadline is not None and time.monotonic() >= stop_deadline:
                    raise RuntimeError('原立柱控制器未按时停止，停止未确认；请立即确认现场状态')
            output.seek(0)
            log = output.read().decode('utf-8', errors='replace')
            result['returncode'] = process.returncode
            # The original wrapper reports a controller that survived cleanup.
            # Only normal exit or its handled SIGINT path is an acknowledgement.
            stopped = (process.returncode in (0, 1, 130)
                       and '停止后控制进程仍未退出' not in log
                       and '[WARN]' not in log and 'Traceback (most recent call last)' not in log)
            result['stop_confirmed'] = stopped
            if result['cancelled']:
                if not stopped:
                    result['error'] = '未收到原立柱控制器可靠的退出确认'
                return result
            if process.returncode != 0 or not stopped:
                raise RuntimeError(log[-3000:].strip() or '原立柱工具未成功完成')
            zero = load_zero(directory, boot)
            if action == 'zero':
                # Reusing a pre-existing file cannot manufacture this action's success.
                if (directory/'state/mechanical-bottom.json').stat().st_mtime < launched_at:
                    raise RuntimeError('原工具没有写入本次机械零位记录')
                result.update(zero_feedback_m=zero['feedback_m'], final_feedback_m=zero['feedback_m'],
                              final_height_cm=0., completed=True)
            else:
                paths = [line.split('记录：', 1)[1].strip() for line in log.splitlines() if line.startswith('记录：')]
                if len(paths) != 1:
                    raise RuntimeError('原工具没有返回唯一的本次结果记录')
                record_path = Path(paths[0]).resolve()/'result.json'
                if directory/'runs' not in record_path.parents or record_path.stat().st_mtime < launched_at:
                    raise RuntimeError('原工具结果路径或时间无效')
                record = json.loads(record_path.read_text())
                if record.get('boot_id') != boot or record.get('completed') is not True:
                    raise RuntimeError('原工具结果不是本次开机的成功定位')
                result.update(record, action=action, stop_confirmed=True, evidence_path=str(record_path))
        if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != boot:
            raise RuntimeError('操作期间启动标识改变')
    except Exception as exc:
        result.update(completed=False, error=str(exc))
        # No SIGKILL: an unconfirmed original controller must retain the error.
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=12.)
            except subprocess.TimeoutExpired:
                pass
            result['stop_confirmed'] = False
    return result


if __name__ == '__main__':
    print('COLUMN_RESULT ' + json.dumps(supervise(sys.argv[1], sys.argv[2]), ensure_ascii=False, allow_nan=False), flush=True)
