#!/usr/bin/env python3
"""Mechanical-bottom referenced CLI; reuses the original Unitree PD executable."""
import argparse
from collections import deque
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ZERO_FILE = HERE / 'state' / 'mechanical-bottom.json'


def target_metres(zero_m, cm, maximum_cm):
    zero_m, cm, maximum_cm = float(zero_m), float(cm), float(maximum_cm)
    if not all(math.isfinite(v) for v in (zero_m, cm, maximum_cm)):
        raise ValueError('零位、目标和范围必须是有限数字')
    if maximum_cm <= 0 or not 0 <= cm <= maximum_cm:
        raise ValueError('目标必须在 0～%g cm 范围内' % maximum_cm)
    return zero_m + cm / 100.0


def load_zero(path, boot_id):
    try:
        data = json.loads(Path(path).read_text())
        valid = (data['schema_version'] == 1 and
                 data['reference'] == 'mechanical_bottom' and
                 math.isfinite(float(data['feedback_m'])))
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError('没有有效机械零位；先降到最低，再执行 zero-bottom')
    if not valid:
        raise ValueError('零位记录无效，必须记录机械最低位置')
    if data.get('boot_id') != boot_id:
        raise ValueError('机器人已重启，反馈零点可能变化；请在机械最低位置重新记录 zero-bottom')
    data['feedback_m'] = float(data['feedback_m'])
    return data


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def controller_succeeded(returncode, output):
    # Original reference returns 0 even on errors/interruption: inspect its result.
    return (returncode == 0 and 'Target height reached:' in output
            and '[ERROR]' not in output and '[WARN]' not in output)


def run_controller(command, log_path, timeout_sec):
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError('控制超时必须是正数')
    proc = None
    chunks = []
    try:
        with open(log_path, 'wb') as log, selectors.DefaultSelector() as selector:
            # SSH disconnect/Ctrl+C goes to this wrapper; cleanup sends SIGINT to
            # the reference so it calls HeightAdjust(0), rather than killing it.
            proc = subprocess.Popen(command, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            selector.register(proc.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + timeout_sec
            while selector.get_map():
                if time.monotonic() >= deadline:
                    raise RuntimeError('立柱定位超时；本次不自动重试')
                for key, _ in selector.select(.1):
                    raw = os.read(key.fd, 8192)
                    if not raw:
                        selector.unregister(key.fileobj)
                        continue
                    log.write(raw); log.flush()
                    text = raw.decode('utf-8', errors='replace')
                    chunks.append(text)
                    print(text, end='', flush=True)
            code = proc.wait(timeout=max(.1, deadline - time.monotonic()))
        output = ''.join(chunks)
        if not controller_succeeded(code, output):
            raise RuntimeError('控制器未报告可靠到位/停止，请查看本次日志；不自动重试')
        return output
    finally:
        try:
            if proc is not None and proc.poll() is None:
                # Repeated Ctrl+C / SSH HUP must not interrupt the stop handshake.
                previous = {sig: signal.signal(sig, signal.SIG_IGN)
                            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
                try:
                    proc.send_signal(signal.SIGINT)
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    raise RuntimeError('停止后控制进程仍未退出（PID %d），请立即使用现场急停' % proc.pid)
                finally:
                    for sig, handler in previous.items():
                        signal.signal(sig, handler)
        finally:
            if proc is not None and proc.stdout is not None:
                proc.stdout.close()


class HeightReader:
    def __init__(self):
        import rclpy
        from geometry_msgs.msg import Point32
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        self.ros = rclpy
        rclpy.init()
        self.node = rclpy.create_node('predecessor_column_height_reader')
        self.samples = deque(maxlen=500)
        self.invalid = False
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.subscription = self.node.create_subscription(Point32, '/hispeed_state', self.receive, qos)

    def receive(self, message):
        value = float(message.y)
        if not math.isfinite(value):
            self.invalid = True
        else:
            self.samples.append((time.monotonic(), value))

    def stable(self, timeout=5):
        self.samples.clear(); self.invalid = False
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.ros.spin_once(self.node, timeout_sec=.05)
            if self.invalid:
                raise RuntimeError('立柱反馈不是有效数字')
            now = time.monotonic()
            window = [(t, v) for t, v in self.samples if now - t <= .7]
            if len(window) >= 5 and window[-1][0] - window[0][0] >= .5:
                values = [v for _, v in window]
                if now - window[-1][0] < .2 and max(values) - min(values) <= .001:
                    return sum(values) / len(values)
        raise RuntimeError('5秒内没有稳定的新鲜立柱反馈；请检查机器人连接和静止状态')

    def require_ai(self, interface):
        if self.node.count_publishers('/lowcmd'):
            raise RuntimeError('检测到机械臂 LowCmd 发布器；请先 DISARM 再调整立柱')
        # ROS already owns domain 0 here. The SDK supplies a different DDS config,
        # so its read-only mode query must run in a separate process.
        try:
            result = subprocess.run(
                [sys.executable, str(HERE / 'mode_probe.py'), interface],
                capture_output=True, text=True, timeout=10, check=False)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('ai 模式检查超时；未启动立柱运动') from exc
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f'ai 模式检查失败；未启动立柱运动：{detail}')

    def close(self):
        self.node.destroy_node(); self.ros.shutdown()


def main():
    parser = argparse.ArgumentParser(description='机械最低点为零位的立柱定位（单位 cm）')
    parser.add_argument('action', nargs='?', help='zero-bottom 记录最低点；status 查看；或输入目标厘米数')
    args = parser.parse_args()
    config = json.loads((HERE / 'settings.json').read_text())
    maximum = float(config['max_height_cm'])
    interface = config['network_interface']
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    command = args.action
    if command not in (None, 'zero-bottom', 'status'):
        target_metres(0, float(command), maximum)  # Reject bad input before ROS/SDK.
    with open('/tmp/g1d_column_height.lock', 'a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('另一立柱操作正在运行，请不要重复启动')
        if command == 'zero-bottom':
            print('先用遥控器将立柱降到机械最低位置并保持静止。')
            print('这一步只记录反馈，不自动下降、不寻找机械限位。')
            if input('确认已在机械最低点，输入 BOTTOM 记录（其他输入取消）：').strip() != 'BOTTOM':
                print('已取消，原零位不变'); return 0
        elif command != 'status':
            zero = load_zero(ZERO_FILE, boot)
        reader = HeightReader()
        try:
            current = reader.stable()
            if command == 'zero-bottom':
                write_json(ZERO_FILE, {'schema_version': 1, 'reference': 'mechanical_bottom',
                                      'feedback_m': current, 'boot_id': boot,
                                      'recorded_at': datetime.now().astimezone().isoformat(),
                                      'confirmation': 'operator typed BOTTOM at mechanical lower limit'})
                print('机械零位已记录：%.6f m；现在输入 15 表示从最低点上升15 cm。' % current)
                return 0
            if command == 'status':
                print('实时立柱反馈：%.6f m' % current)
                try:
                    zero = load_zero(ZERO_FILE, boot)
                    print('距机械最低点：%.2f cm' % ((current - zero['feedback_m']) * 100))
                except ValueError as exc:
                    print(str(exc))
                return 0
            print('当前距最低点 %.2f cm，允许目标 0～%g cm。' % ((current - zero['feedback_m']) * 100, maximum))
            if command is None:
                command = input('输入目标高度 cm（回车后开始定位，Ctrl+C 取消）：').strip()
            cm = float(command)
            target = target_metres(zero['feedback_m'], cm, maximum)
            # Refresh after the operator prompt, which can remain open arbitrarily long.
            current = reader.stable()
            reader.require_ai(interface)
            binary = HERE / 'bin' / 'g1d_height_feedback'
            if not binary.is_file():
                raise RuntimeError('控制程序尚未构建：请在机器人 column_height 目录执行 ./build.sh')
            run = HERE / 'runs' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            run.mkdir(parents=True)
            result = {'target_cm': cm, 'zero_feedback_m': zero['feedback_m'],
                      'target_feedback_m': target, 'start_feedback_m': current,
                      'boot_id': boot, 'completed': False}
            print('目标 %.2f cm，预计%s %.2f cm；Ctrl+C 请求停止。' %
                  (cm, '上升' if target >= current else '下降', abs(target-current)*100), flush=True)
            try:
                run_controller([str(binary), interface, '%.9f' % target], run / 'controller.log',
                               float(config['timeout_sec']))
                final = reader.stable()
                result['final_feedback_m'] = final
                result['final_height_cm'] = (final - zero['feedback_m']) * 100
                if abs(final - target) > .002:
                    raise RuntimeError('控制器退出后实测位置未保持在目标附近；本次不重试')
                result['completed'] = True
                print('\n已到位：距机械最低点 %.2f cm，控制器已发送停止并退出。' % result['final_height_cm'])
                if abs(cm - 15) > .1:
                    print('抓取场景目前按约15 cm工位配置；其他高度抓取前需同步桌面几何。')
            except BaseException as exc:
                result['error'] = type(exc).__name__ + ': ' + str(exc)
                raise
            finally:
                write_json(run / 'result.json', result)
                print('记录：' + str(run), flush=True)
        finally:
            reader.close()
    return 0


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\n操作已中断；若运动已开始，已请求控制器停止。请确认实物停稳。', file=sys.stderr)
        sys.exit(130)
    except (ValueError, RuntimeError, OSError, ImportError, subprocess.SubprocessError) as exc:
        print('错误：' + str(exc), file=sys.stderr)
        sys.exit(1)
