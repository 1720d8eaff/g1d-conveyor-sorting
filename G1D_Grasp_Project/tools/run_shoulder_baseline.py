#!/usr/bin/env python3
"""One +3 degree shoulder baseline through the existing ROS trajectory backend.

Default is read-only --check. This is a position baseline, not compensation.
The 15 s budget bounds trajectory activity after ARM; DISARM/ai recovery can
take longer. Never kill the backend to implement a timeout.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time
import uuid


SUFFIXES = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
            'wrist_roll', 'wrist_pitch', 'wrist_yaw')
LEFT_NAMES = tuple('left_' + value + '_joint' for value in SUFFIXES)
ARM_NAMES = LEFT_NAMES + tuple('right_' + value + '_joint' for value in SUFFIXES)
CONTROL_NAMES = ('torso_Joint', 'Yaw_Joint') + ARM_NAMES
CONTROL_INDICES = (12, 14) + tuple(range(15, 29))
SHOULDER = 'left_shoulder_roll_joint'
MAX_AGE = .1
ACTION_BUDGET = 15.
ARM_RESPONSE_BUDGET = 15.
SERVICE_TIMEOUT = 100.
SERIES_ACTION_BUDGET = 75.
SERIES_UPPER = math.radians(40.) + .03


def number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError('non-finite or non-numeric measurement')
    return float(value)


def validate_sample(sample, origin=None, *, series=False):
    if not 0. <= number(sample['age']) <= MAX_AGE:
        raise ValueError('raw LowState stale or invalid age')
    for name in CONTROL_NAMES:
        if name not in sample['q'] or name not in sample['dq']:
            raise ValueError('missing actual position/velocity: ' + name)
        q, dq = number(sample['q'][name]), number(sample['dq'][name])
        if abs(dq) > .15:
            raise ValueError('actual speed limit: ' + name)
        if name == SHOULDER and not -.05 <= q <= (SERIES_UPPER if series else .25):
            raise ValueError('shoulder absolute angle limit')
        if origin is not None and name != SHOULDER and abs(q - origin[name]) > .035:
            raise ValueError('non-shoulder drift limit: ' + name)


def make_plan(sample, held_command=None, increment_deg=3, target_deg=None):
    validate_sample(sample)
    current = sample['q'][SHOULDER]
    if increment_deg not in (3, 6, 9):
        raise ValueError('increment must be 3, 6 or 9 degrees')
    if not -.02 <= current <= .15:
        raise ValueError('initial shoulder must be within [-0.02, 0.15] rad')
    initial = ([sample['q'][name] for name in LEFT_NAMES] if held_command is None else
               [number(held_command[str(i)]['q']) for i in range(15, 22)])
    final = initial.copy()
    final[1] = current + math.radians(increment_deg) if target_deg is None else math.radians(number(target_deg))
    if not 0. < final[1] - current <= math.radians(9.) + 1e-12:
        raise ValueError('target must increase current measurement by at most 9 degrees')
    if final[1] > .25:
        raise ValueError('final nominal shoulder target exceeds 0.25 rad')
    return dict(joint_names=list(LEFT_NAMES), positions=[initial, final],
                duration_s=6., hold_s=3., target_q=final[1])


def make_series_plan(sample, held_command=None):
    # Preserve the default low-position entry gate even in the explicit series.
    validate_sample(sample)
    if not -.02 <= sample['q'][SHOULDER] <= .15:
        raise ValueError('series must start at low shoulder position [-0.02, 0.15] rad')
    initial = ([sample['q'][name] for name in LEFT_NAMES] if held_command is None else
               [number(held_command[str(i)]['q']) for i in range(15, 22)])
    samples = [dict(time_s=0, positions=initial.copy())]
    stages, elapsed, start = [], 0, initial[1]
    for target_deg in (30, 40):
        target = math.radians(target_deg)
        if target <= start:
            raise ValueError('fixed series must increase the held shoulder command')
        ramp = math.ceil((target - start) / .02)
        stages.append(dict(group=target_deg, target_q=target, start_s=elapsed,
                           ramp_s=ramp, hold_start_s=elapsed+ramp,
                           end_s=elapsed+ramp+5, timeout_s=ramp+10))
        for second in range(1, ramp+1):
            positions = initial.copy()
            positions[1] = start + (target-start)*second/ramp
            samples.append(dict(time_s=elapsed+second, positions=positions))
        positions = initial.copy()
        positions[1] = target
        elapsed += ramp + 5
        samples.append(dict(time_s=elapsed, positions=positions))
        start = target
    if elapsed > 60:
        raise ValueError('series exceeds the unchanged backend 60 s trajectory limit')
    return dict(joint_names=list(LEFT_NAMES), samples=samples, stages=stages,
                total_duration_s=elapsed, target_q=math.radians(40.))


def validate_tracking_error(command_q, actual_q):
    if abs(number(command_q)-number(actual_q)) > .20:
        raise ValueError('actual shoulder command tracking error exceeds 0.20 rad')


def validate_backend(payload):
    if (payload.get('state') != 'DISARMED' or payload.get('active_goal_id') != ''
            or payload.get('lowcmd_active') is not False):
        raise ValueError('backend must begin DISARMED with no active goal/writer')
    if not 0. <= number(payload['lowstate_age']) <= MAX_AGE:
        raise ValueError('backend LowState is stale')


def validate_backend_log(text):
    markers = re.findall(r'左臂有限终点反馈=(ENABLED|DISABLED)', text)
    if not markers or markers[-1] != 'DISABLED':
        raise ValueError('current backend log must confirm endpoint feedback DISABLED')


def validate_process(pid, backend_log):
    """Require a live local backend with an explicitly disabled environment."""
    proc = Path('/proc') / str(pid)
    cmdline = (proc / 'cmdline').read_bytes().replace(b'\0', b' ')
    if b'trajectory_backend' not in cmdline:
        raise ValueError('backend-pid does not identify a trajectory backend')
    environment = (proc / 'environ').read_bytes().split(b'\0')
    if b'G1D_ENABLE_BOUNDED_ENDPOINT_FEEDBACK=0' not in environment:
        raise ValueError('live backend environment must explicitly disable endpoint feedback')
    validate_backend_log(Path(backend_log).read_text(errors='replace'))


def validate_command(motor, *, series=False):
    for name in ('q', 'dq', 'tau', 'kp', 'kd'):
        number(motor[name])
    if motor['mode'] != 1 or isinstance(motor['mode'], bool):
        raise ValueError('shoulder command mode changed')
    if motor['tau'] != 0. or motor['kp'] != 40. or motor['kd'] != 1. or motor['dq'] != 0.:
        raise ValueError('baseline requires tau=0, kp=40, kd=1, dq=0')
    if not -.05 <= motor['q'] <= (SERIES_UPPER if series else .25):
        raise ValueError('shoulder command angle limit')


class RawObserver:
    """SDK-only process; no Unitree library is imported into the ROS process."""
    def __init__(self, args):
        environment = os.environ.copy()
        environment.pop('PYTHONNOUSERSITE', None)
        self.error_stream = args.output.with_suffix('.dds.stderr').open('x')
        self.process = subprocess.Popen([
            args.sdk_python, str(Path(__file__).with_name('record_shoulder_trace.py')),
            '--interface', args.interface, '--duration', '300', '--max-hz', '100',
            '--all-joints', '--defer-command', '--stream-jsonl',
            '--output', str(args.output.with_suffix('.dds.jsonl')),
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.error_stream,
            env=environment, start_new_session=True)
        os.set_blocking(self.process.stdout.fileno(), False)
        self.buffer = b''

    def read_messages(self):
        messages = []
        while True:
            try:
                chunk = os.read(self.process.stdout.fileno(), 65536)
            except BlockingIOError:
                break
            if not chunk:
                break
            self.buffer += chunk
        if len(self.buffer) > 2_000_000:
            raise RuntimeError('raw observer output backlog')
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            if line.startswith(b'{'):
                messages.append(json.loads(line))
        if self.process.poll() is not None:
            raise RuntimeError('raw SDK observer exited; inspect .dds.stderr')
        return messages

    def enable_commands(self):
        self.process.stdin.write(b'enable_commands\n')
        self.process.stdin.flush()

    def close(self):
        try:
            if self.process.poll() is None:
                self.process.stdin.write(b'stop\n')
                self.process.stdin.flush()
                try:
                    self.process.wait(timeout=3.)
                except subprocess.TimeoutExpired:
                    # Only the read-only observer we created, never the backend.
                    self.process.terminate()
                    self.process.wait(timeout=3.)
        finally:
            self.process.stdin.close()
            self.process.stdout.close()
            self.error_stream.close()


def summarize(rows, backend_status):
    errors = [row['error_rad'] for row in rows if row.get('phase') == 'hold']
    groups = {}
    for group in (30, 40):
        group_errors = [row['error_rad'] for row in rows
                        if row.get('phase') == 'hold' and row.get('group') == group]
        if group_errors:
            groups[str(group)] = dict(hold_samples=len(group_errors),
                mean_hold_error_rad=statistics.mean(group_errors),
                max_abs_hold_error_rad=max(map(abs, group_errors)))
    return dict(backend_status=backend_status, precision_pass=None,
                groups=groups,
                mean_hold_error_rad=statistics.mean(errors) if errors else None,
                max_abs_hold_error_rad=max(map(abs, errors)) if errors else None,
                hold_samples=len(errors),
                note='Measured baseline only; backend success is not precision acceptance.')


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    modes = value.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true', help='read-only preflight (default)')
    modes.add_argument('--execute', action='store_true', help='ARM, run bounded baseline, DISARM')
    value.add_argument('--backend-log', required=True)
    value.add_argument('--backend-pid', type=int, required=True)
    value.add_argument('--interface', default='eth0')
    value.add_argument('--sdk-python', default='/usr/bin/python3')
    targets = value.add_mutually_exclusive_group()
    targets.add_argument('--increment-deg', type=int, choices=(3, 6, 9), default=3)
    targets.add_argument('--target-deg', type=float, help='absolute nominal target; increase <=9 degrees, target <=0.25 rad')
    targets.add_argument('--series-30-40', action='store_true', help='fixed 30/40 degree sequence, <=0.02 rad/s, 5 s holds, then DISARM')
    value.add_argument('--output', type=Path, default=Path('/tmp') / (
        'g1d_shoulder_baseline_' + time.strftime('%Y%m%d_%H%M%S') + '.jsonl'))
    return value


def ros_run(args):
    # Import only on the board; pure validation tests need no ROS installation.
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import SetBool, Trigger
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    validate_process(args.backend_pid, args.backend_log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trace = args.output.open('x')
    rows = []
    cache = dict(raw=None, joint=None, command=None, command_anchor=None,
                 fault=None, status='', tick=None, tick_at=0.,
                 interrupted=False, goal_id='shoulder-baseline-' + uuid.uuid4().hex)
    last_record = {}
    started = time.monotonic()
    arm_future = None
    arm_requested = False
    disarmed = False
    observer = None
    final_error = None
    exit_code = 0
    series = bool(getattr(args, 'series_30_40', False))
    action_budget = SERIES_ACTION_BUDGET if series else ACTION_BUDGET

    def record(kind, **fields):
        trace.write(json.dumps(dict(kind=kind, unix=time.time(),
                                   monotonic=time.monotonic(), **fields), allow_nan=False) + '\n')
        trace.flush()

    def should_record(kind):
        now = time.monotonic()
        if now - last_record.get(kind, 0.) < .01:
            return False
        last_record[kind] = now
        return True

    def raw_callback(payload):
        try:
            if payload['mode_machine'] != 5 or payload['mode_pr'] != 0:
                raise ValueError('raw G1-D mode contract changed')
            motors = {str(i): payload['motors'][i] for i in CONTROL_INDICES}
            tick = payload['tick']
            if isinstance(tick, bool) or not isinstance(tick, int):
                raise ValueError('invalid hardware tick')
            received = number(payload['received'])
            if tick != cache['tick']:
                cache.update(tick=tick, tick_at=received)
            elif received - cache['tick_at'] > MAX_AGE:
                raise ValueError('hardware tick stopped advancing')
            q = {name: number(motors[str(i)]['q']) for name, i in zip(CONTROL_NAMES, CONTROL_INDICES)}
            dq = {name: number(motors[str(i)]['dq']) for name, i in zip(CONTROL_NAMES, CONTROL_INDICES)}
            errors = {str(i): int(motors[str(i)]['motorstate']) for i in CONTROL_INDICES}
            if any(errors.values()):
                raise ValueError('controlled motorstate is nonzero: ' + str(errors))
            cache['raw'] = dict(q=q, dq=dq, received=number(payload['received']))
            if should_record('state'):
                record('state', q=q, dq=dq, tau_est={str(i): number(motors[str(i)]['tau_est'])
                       for i in CONTROL_INDICES}, motorstate=errors,
                       source_received=payload['received'], mode_machine=payload['mode_machine'],
                       mode_pr=payload['mode_pr'])
        except Exception as exc:
            cache['fault'] = 'LowState: ' + str(exc)

    def joint_callback(msg):
        try:
            if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
                raise ValueError('invalid JointState name/position layout')
            cache['joint'] = dict(q=dict(zip(msg.name, msg.position)), received=time.monotonic())
        except Exception as exc:
            cache['fault'] = 'JointState: ' + str(exc)

    def command_callback(payload):
        try:
            if payload['mode_machine'] != 5 or payload['mode_pr'] != 0:
                raise ValueError('command G1-D mode contract changed')
            motors = {str(i): payload['motors'][i] for i in CONTROL_INDICES}
            validate_command(motors['16'], series=series)
            if any(number(motor['tau']) != 0. for motor in motors.values()):
                raise ValueError('nonzero feedforward on another controlled joint')
            anchor = cache['command_anchor']
            if anchor is None:
                cache['command_anchor'] = motors
            else:
                for index in CONTROL_INDICES:
                    if index != 16 and motors[str(index)] != anchor[str(index)]:
                        raise ValueError('non-shoulder holding command changed: ' + str(index))
            cache['command'] = dict(motors=motors, received=number(payload['received']))
            if should_record('command'):
                record('command', motors=motors, source_received=payload['received'],
                       mode_machine=payload['mode_machine'], mode_pr=payload['mode_pr'])
        except Exception as exc:
            cache['fault'] = 'LowCmd: ' + str(exc)

    def status_callback(msg):
        try:
            payload = json.loads(msg.data)
            if payload.get('goal_id') == cache['goal_id']:
                cache['status'] = payload.get('state', '')
                record('trajectory_status', payload=payload)
                if cache['status'] in ('rejected', 'aborted', 'canceled'):
                    cache['fault'] = 'trajectory status: ' + msg.data
        except Exception as exc:
            cache['fault'] = 'invalid status: ' + str(exc)

    rclpy.init(args=[])
    node = Node('g1d_shoulder_baseline_' + str(os.getpid()))
    old_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handlers[sig] = signal.signal(sig, lambda *_: cache.update(interrupted=True))
    node.create_subscription(JointState, '/joint_states', joint_callback, qos_profile_sensor_data)
    node.create_subscription(String, '/g1_d/trajectory_status', status_callback, 20)
    control = node.create_client(SetBool, '/g1_d/set_trajectory_control')
    query = node.create_client(Trigger, '/g1_d/get_trajectory_control')

    def pump():
        rclpy.spin_once(node, timeout_sec=.01)
        if observer is not None:
            try:
                for payload in observer.read_messages():
                    if payload.get('kind') == 'state':
                        raw_callback(payload)
                    elif payload.get('kind') == 'command':
                        command_callback(payload)
                    elif payload.get('kind') == 'observer_error':
                        cache['fault'] = 'raw observer: ' + str(payload)
            except Exception as exc:
                cache['fault'] = 'raw observer: ' + str(exc)

    def checked_snapshot(origin=None, require_command=False):
        if cache['interrupted']:
            raise RuntimeError('operator requested exit')
        if cache['fault']:
            raise RuntimeError(cache['fault'])
        raw, joint = cache['raw'], cache['joint']
        if raw is None or joint is None:
            raise ValueError('waiting for raw LowState and JointState')
        sample = dict(q=raw['q'], dq=raw['dq'], age=time.monotonic() - raw['received'])
        validate_sample(sample, origin, series=series)
        if not 0. <= time.monotonic() - joint['received'] <= MAX_AGE:
            raise ValueError('JointState stale')
        for name in CONTROL_NAMES:
            if name not in joint['q'] or abs(number(joint['q'][name]) - sample['q'][name]) > .02:
                raise ValueError('JointState/raw mismatch: ' + name)
        if require_command:
            cmd = cache['command']
            if cmd is None or time.monotonic() - cmd['received'] > MAX_AGE:
                raise ValueError('actual LowCmd unavailable or stale')
            if series:
                validate_tracking_error(cmd['motors']['16']['q'], sample['q'][SHOULDER])
        return sample

    def wait_response(future, timeout, *, respect_interrupt=True, monitor_origin=None):
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            pump()
            if respect_interrupt and cache['interrupted']:
                raise RuntimeError('operator requested exit while awaiting service')
            if monitor_origin is not None:
                checked_snapshot(monitor_origin)
        if not future.done():
            raise TimeoutError('service response timeout; operation may still be pending')
        result = future.result()
        if result is None:
            raise RuntimeError('empty service response')
        return result

    def read_backend():
        result = wait_response(query.call_async(Trigger.Request()), 5.)
        if not result.success:
            raise RuntimeError('backend query failed: ' + result.message)
        return json.loads(result.message)

    try:
        observer = RawObserver(args)
        record('configuration', execute=args.execute, backend_pid=args.backend_pid,
               backend_log=args.backend_log, action_budget_s=action_budget, series_30_40=series,
               service_timeout_s=SERVICE_TIMEOUT, compensation_enabled=False)
        deadline = started + 10.
        while time.monotonic() < deadline:
            pump()
            if cache['interrupted'] or cache['fault']:
                raise RuntimeError(cache['fault'] or 'operator requested exit')
            if cache['raw'] and cache['joint'] and query.service_is_ready() and control.service_is_ready():
                break
        initial = checked_snapshot()
        stable_since = time.monotonic()
        stability_deadline = stable_since + 5.
        while time.monotonic() - stable_since < .5:
            pump()
            current = checked_snapshot()
            if any(abs(value) > .03 for value in current['dq'].values()):
                stable_since = time.monotonic()
            if time.monotonic() >= stability_deadline:
                raise RuntimeError('all controlled joints must settle below 0.03 rad/s for 0.5 s')
        initial = checked_snapshot()
        plan = (make_series_plan(initial) if series else
                make_plan(initial, increment_deg=args.increment_deg, target_deg=args.target_deg))
        validate_backend(read_backend())
        if node.count_publishers('/lowcmd') != 0 or node.count_subscribers('/lowcmd') != 1:
            raise RuntimeError('pre-ARM /lowcmd graph must be exactly 0 publishers / 1 subscriber')
        if node.count_publishers('/g1_d/trajectory_backend_state') != 1:
            raise RuntimeError('exactly one trajectory backend-state publisher required')
        if node.count_subscribers('/g1_d/trajectory_command') != 1:
            raise RuntimeError('exactly one trajectory command subscriber required')
        if node.count_publishers('/joint_states') != 1 or node.count_publishers('/lowstate') != 1:
            raise RuntimeError('exactly one actual state source required')
        record('preflight', sample=initial, plan=plan)
        print('CHECK_OK ' + str(args.output), flush=True)
        if args.execute:
            validate_process(args.backend_pid, args.backend_log)
            current = checked_snapshot(initial['q'])
            if any(abs(value) > .03 for value in current['dq'].values()):
                raise RuntimeError('joints no longer stationary immediately before ARM')
            request = SetBool.Request()
            request.data = True
            arm_requested = True
            arm_future = control.call_async(request)
            result = wait_response(arm_future, ARM_RESPONSE_BUDGET, monitor_origin=initial['q'])
            record('arm_response', success=result.success, message=result.message)
            if not result.success:
                raise RuntimeError('ARM failed: ' + result.message)
            armed_at = time.monotonic()
            print('ARMED_RECORDING ' + str(args.output), flush=True)
            observer.enable_commands()
            while cache['command'] is None and time.monotonic() - armed_at < 2.:
                pump()
                checked_snapshot(initial['q'])
            actual = checked_snapshot(initial['q'], require_command=True)
            plan = (make_series_plan(initial, cache['command']['motors']) if series else
                    make_plan(initial, cache['command']['motors'], args.increment_deg, args.target_deg))
            if abs(cache['command']['motors']['16']['q'] - actual['q'][SHOULDER]) > .035:
                raise RuntimeError('ARM hold shoulder target is too far from measurement')
            trajectory = JointTrajectory()
            trajectory.header.frame_id = 'g1d:' + cache['goal_id']
            trajectory.joint_names = plan['joint_names']
            samples = (plan['samples'] if series else [dict(time_s=second, positions=[
                start + (end-start)*(second/6.) for start, end in zip(*plan['positions'])
            ]) for second in range(7)])
            for trajectory_sample in samples:
                point = JointTrajectoryPoint()
                point.positions = trajectory_sample['positions']
                point.time_from_start.sec = trajectory_sample['time_s']
                trajectory.points.append(point)
            publisher = node.create_publisher(JointTrajectory, '/g1_d/trajectory_command', 10)
            while publisher.get_subscription_count() != 1 and time.monotonic() - armed_at < 3.:
                pump()
                checked_snapshot(initial['q'], require_command=True)
            if publisher.get_subscription_count() != 1:
                raise RuntimeError('trajectory publisher discovery failed')
            motion_at = time.monotonic()
            if motion_at - armed_at > 4.:
                raise TimeoutError('ARM recording/discovery consumed the motion budget')
            record('nominal_trajectory', goal_id=cache['goal_id'], plan=plan)
            publisher.publish(trajectory)
            announced_groups = set()
            total_duration = plan['total_duration_s'] if series else 9.
            while True:
                pump()
                now = time.monotonic()
                elapsed = now - motion_at
                if now - armed_at >= action_budget:
                    raise TimeoutError('action budget exhausted; requesting DISARM')
                sample = checked_snapshot(initial['q'], require_command=True)
                if elapsed > 1. and not cache['status']:
                    raise RuntimeError('no backend trajectory acknowledgement')
                target = plan['target_q']
                phase = 'hold' if elapsed >= 6. else 'motion'
                group = None
                if series:
                    stage = next((stage for stage in plan['stages'] if elapsed < stage['end_s']), plan['stages'][-1])
                    if elapsed-stage['start_s'] > stage['timeout_s']:
                        raise TimeoutError('fixed group time budget exhausted')
                    target, group = stage['target_q'], stage['group']
                    phase = 'hold' if elapsed >= stage['hold_start_s'] else 'motion'
                    if phase == 'hold' and group not in announced_groups:
                        announced_groups.add(group)
                        print('REFERENCE_HOLD target_deg=' + str(group) + ' (measured precision not accepted)', flush=True)
                row = dict(phase=phase, group=group, elapsed_s=elapsed,
                           nominal_target_rad=target, actual_rad=sample['q'][SHOULDER],
                           error_rad=target - sample['q'][SHOULDER],
                           command_error_rad=cache['command']['motors']['16']['q'] - sample['q'][SHOULDER])
                rows.append(row)
                record('measurement', **row)
                if elapsed >= total_duration:
                    break
    except Exception as exc:
        final_error = str(exc)
        exit_code = 2
        record('trial_error', message=final_error)
        print('TRIAL_ABORTED: ' + final_error, file=sys.stderr, flush=True)
    finally:
        if arm_requested:
            # Queue DISARM immediately, even when ARM is unresolved. The backend
            # serializes IPC requests, so this request follows any late ARM.
            try:
                stop_deadline = time.monotonic() + SERVICE_TIMEOUT
                while time.monotonic() < stop_deadline:
                    sent_after_arm_done = arm_future is None or arm_future.done()
                    request = SetBool.Request()
                    request.data = False
                    result = wait_response(control.call_async(request),
                                           stop_deadline - time.monotonic(), respect_interrupt=False)
                    record('disarm_response', success=result.success, message=result.message)
                    if result.success and sent_after_arm_done:
                        query_result = wait_response(query.call_async(Trigger.Request()), 5., respect_interrupt=False)
                        if not query_result.success:
                            raise RuntimeError('DISARM response cannot be confirmed by read-only state')
                        validate_backend(json.loads(query_result.message))
                        # A not-yet-resolved ARM can still run later; do not exit.
                        if sent_after_arm_done and (arm_future is None or arm_future.done()):
                            discovery_deadline = time.monotonic() + 2.
                            while node.count_publishers('/lowcmd') != 0 and time.monotonic() < discovery_deadline:
                                pump()
                            if node.count_publishers('/lowcmd') == 0:
                                disarmed = True
                                break
                            raise RuntimeError('DISARM state reported but LowCmd publisher remains')
                    if sent_after_arm_done and not result.success and '正在进行' not in result.message:
                        break
                    retry_at = time.monotonic() + .2
                    while time.monotonic() < retry_at:
                        pump()
                if not disarmed:
                    raise RuntimeError('DISARM not explicitly confirmed; keep backend running')
                print('DISARM_CONFIRMED', flush=True)
            except Exception as exc:
                exit_code = 3
                final_error = 'RECOVERY_REQUIRED: ' + str(exc)
                record('recovery_required', message=final_error)
                print(final_error, file=sys.stderr, flush=True)
        if observer is not None:
            try:
                observer.close()
            except Exception as exc:
                record('observer_close_error', message=str(exc))
        report = summarize(rows, cache['status'])
        report.update(executed=args.execute, arm_requested=arm_requested,
                      disarm_confirmed=disarmed, error=final_error, exit_code=exit_code)
        record('summary', **report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        trace.close()
    return exit_code


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return ros_run(args)
    except Exception as exc:
        print('PREFLIGHT_FAILED: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
