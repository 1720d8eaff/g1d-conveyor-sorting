"""Explicit 5 mm TCP-height teaching through the existing held arm writer.

Construction and FK are passive. Only start('up'/'down') requests arm motion;
record/disable only persist local evidence. No hand command exists here.
"""
from copy import deepcopy
import json
import logging
import math
from pathlib import Path
import threading
import time
from uuid import uuid4
import xml.etree.ElementTree as ET

import numpy as np

from .joints import LEFT_JOINTS, WAIST_JOINTS, RIGHT_JOINTS, UPPER_JOINTS
from .model import _joint_transform
from .conveyor_taught_height import validate_profile


STREAM_JOINTS = LEFT_JOINTS+WAIST_JOINTS
LIFT_JOINTS = ['LZ_mt_Joint', 'LZ_it_Joint']


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('缺少有限实测数值')
    return float(value)


def _positions(live, config):
    height = _number(config.get('lift_reference_m'))
    source = config.get('lift_reference_source') or {}
    if not 0. <= height <= .5 or not source.get('boot_id') or source['boot_id'] != live.get('board_clock_id'):
        raise ValueError('立柱参考与当前机器人启动 boot 不匹配')
    positions = live.get('positions') or {}
    values = {name: _number(positions.get(name)) for name in UPPER_JOINTS}
    # Never consume the board's raw lift encoder zero as a model height.
    values.update(dict.fromkeys(LIFT_JOINTS, height/2.))
    return values


def read_only_link_pose(root, live, hardware_config, link):
    """Original URDF AGV->link FK using live upper body and boot-bound lift."""
    if not isinstance(link, str) or not link:
        raise ValueError('缺少目标 URDF 链节')
    values = _positions(live, hardware_config)
    urdf = (Path(root).resolve().parent/'G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime'
            '/laptop/ros_packages/g1_d_description/g1_d_ros.urdf')
    joints = {j.find('child').get('link'): j for j in ET.parse(urdf).findall('joint')}
    chain, seen, child = [], set(), link
    while child != 'AGV_link':
        if child in seen or child not in joints:
            raise ValueError('当前 URDF 缺少 AGV_link 到 '+link+' 链')
        seen.add(child)
        joint = joints[child]
        if joint.get('type') != 'fixed':
            name = joint.get('name')
            if name not in values:
                raise ValueError(link+' 链缺少实测关节：'+str(name))
            limit = joint.find('limit')
            if limit is not None and not float(limit.get('lower'))-1e-7 <= values[name] <= float(limit.get('upper'))+1e-7:
                raise ValueError(link+' 链关节超出 URDF 范围：'+name)
        chain.append(joint)
        child = joint.find('parent').get('link')
    pose = np.eye(4)
    for joint in reversed(chain):
        pose = pose@_joint_transform(joint, values.get(joint.get('name'), 0.))
    return dict(frame_id='AGV_link', link=link,
        position_m=pose[:3, 3].tolist(), rotation=pose[:3, :3].tolist(),
        measured_positions={n: values[n] for n in UPPER_JOINTS},
        lift_reference_m=float(hardware_config['lift_reference_m']), urdf_path=str(urdf))


def read_only_tcp_pose(root, live, hardware_config):
    """Original TCP-only return contract, backed by the shared read-only FK."""
    pose = read_only_link_pose(root, live, hardware_config, 'left_grasp_tcp')
    pose['tcp_link'] = pose.pop('link')
    return pose


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _arrived(pose, target, rotation):
    delta = np.asarray(rotation).T@np.asarray(pose['rotation'])
    angle = math.acos(float(np.clip((np.trace(delta)-1.)/2., -1., 1.)))
    return bool(np.linalg.norm(np.asarray(pose['position_m'])-target) < .002 and angle < .02)


def _diagnostic_value(value):
    if isinstance(value, dict):
        return {key:_diagnostic_value(item) for key,item in value.items() if key != 'stream_token'}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_diagnostic_value(item) for item in value]
    if isinstance(value, np.generic):
        return _diagnostic_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


def _execution_readiness(live, record, arm):
    issues = []
    for key, expected in (('backend_state','ARMED'), ('holding',True), ('control_released',False)):
        actual = live.get(key)
        if (actual is not expected) if isinstance(expected, bool) else (actual != expected):
            issues.append(f'{key}={live.get(key)!r}, expected={expected!r}')
    if live.get('command_writer_error'):
        issues.append('command_writer_error='+str(live['command_writer_error']))
    expected_goal = arm.session_id if arm else None
    if live.get('active_goal_id') not in (None, expected_goal):
        issues.append(f'active_goal_id={live.get("active_goal_id")!r}, expected={expected_goal!r}')
    actual_stop = (live.get('stop_status') or {}).get('request_id')
    if actual_stop != record.get('control_cycle_stop_id'):
        issues.append(f'stop_id={actual_stop!r}, expected={record.get("control_cycle_stop_id")!r}')
    if issues:
        raise RuntimeError('高度示教执行条件不满足：'+'; '.join(issues))


class HeightTeaching:
    def __init__(self, root, board, prepared_provider, *, model_factory=None, arm_factory=None,
                 pose_reader=read_only_tcp_pose, clock=time.monotonic, wait=None):
        self.root, self.board, self.prepared_provider = Path(root).resolve(), board, prepared_provider
        self._model_factory, self._arm_factory, self._pose = model_factory, arm_factory, pose_reader
        self._clock, self._wait = clock, wait or (lambda cancel, seconds: cancel.wait(seconds))
        self._lock, self._cancel = threading.RLock(), threading.Event()
        self._busy, self._arm = False, None
        self._stage, self._message, self._error = 'idle', '可上下微调后显式记录抓取高度', None
        self._action_dir = None
        self._action = self._last_live = self._before_pose = self._target_pose = None
        self._phase, self._step = 'idle', 0
        self.profile_path = self.root/'config/conveyor_taught_height.json'

    def is_busy(self):
        with self._lock:
            return self._busy

    def stop(self):
        """Cancellation only; context owns the independent global STOP request."""
        with self._lock:
            self._cancel.set()

    def _check_cancel(self):
        if self._cancel.is_set():
            raise InterruptedError('高度示教已取消')

    def _prepared(self):
        prepared = deepcopy(self.prepared_provider())
        if not isinstance(prepared, dict) or not prepared.get('run_dir'):
            raise ValueError('需要本次已完成的预动作保持')
        run = Path(prepared['run_dir'])
        record = json.loads((run/'real_first_step.json').read_text())
        if (record.get('completed') is not True or record.get('full_preaction_completed') is not True
                or record.get('holding_observation_pose') is not True
                or record.get('control_released') is not False):
            raise ValueError('预动作未确认保持')
        stop_id = record.get('control_cycle_stop_id')
        if prepared.get('stop_id', prepared.get('control_cycle_stop_id')) != stop_id:
            raise ValueError('预动作控制周期绑定改变')
        nominal = record.get('nominal_joint_positions') or {}
        if set(nominal) != set(STREAM_JOINTS):
            raise ValueError('缺少预动作九轴保持锚点')
        for value in nominal.values():
            _number(value)
        return run, record

    def _config(self):
        return json.loads((self.root/'config/hardware.json').read_text())

    def _read(self, record, config, *, arm=None, initial=None, stationary=False,
              sync_writer=True, execution=True, capture=True):
        started = self._clock()
        live = self.board.request('/state/live')
        elapsed = self._clock()-started
        if capture:
            self._last_live = deepcopy(live)
        if not isinstance(live, dict):
            raise RuntimeError('高度反馈不是对象：live_type='+type(live).__name__)
        issues = []
        for key, expected in (('mode','hardware'), ('hardware_enabled',True),
                              ('mode_machine',5), ('mode_pr',0), ('feedback_fresh',True)):
            actual = live.get(key)
            if (actual is not expected) if isinstance(expected, bool) else (actual != expected):
                issues.append(f'{key}={live.get(key)!r}, expected={expected!r}')
        if issues:
            raise RuntimeError('高度反馈无效：'+'; '.join(issues))
        age = _number(live.get('lowstate_age'))
        if elapsed < 0 or not 0 <= age or age+elapsed > .10:
            raise RuntimeError('实测反馈已过期')
        stamp = _number(live.get('feedback_received_monotonic_s'))
        if stamp <= 0:
            raise RuntimeError('缺少真实反馈采样标识')
        values = _positions(live, config)
        if execution:
            _execution_readiness(live, record, arm)
        velocity = {n:_number((live.get('velocities') or {}).get(n)) for n in UPPER_JOINTS}
        if stationary and max(abs(v) for v in velocity.values()) > .03:
            raise RuntimeError('当前关节尚未静止，不能记录高度')
        if initial is not None:
            if (live.get('board_clock_id') != initial.get('board_clock_id')
                    or live.get('backend_instance') != initial.get('backend_instance')
                    or any(abs(values[n]-initial['positions'][n]) > .008 for n in RIGHT_JOINTS+WAIST_JOINTS)):
                raise RuntimeError('高度示教期间启动标识或固定腰/右臂改变')
        if sync_writer and arm is not None and arm.active and not arm.finishing:
            arm.sync_writer_snapshot(live.get('stream'))
        return live

    def snapshot(self):
        with self._lock:
            state = dict(available=False, busy=self._busy, stage=self._stage,
                current_height_m=None, recorded_height_m=None, enabled=False,
                can_adjust=False, can_record=False, message=self._message, error=self._error)
            state['readiness_error'] = None
            arm = self._arm
        try:
            if self.profile_path.exists():
                profile = json.loads(self.profile_path.read_text())
                state['recorded_height_m'] = profile.get('height_m')
                if profile.get('enabled') is True:
                    validate_profile(profile)
                    state['enabled'] = True
            config = self._config()
            # Fresh FK remains visible during recovery; execution gates stay strict.
            live = self._read(None, config, sync_writer=False, execution=False, capture=False)
            pose = self._pose(self.root, live, config)
            state.update(available=True, current_height_m=pose['position_m'][2])
            _, record = self._prepared()
            _execution_readiness(live, record, arm)
            state['can_adjust'] = not state['busy'] and live.get('continuous_control_available') is True
            state['can_record'] = not state['busy'] and max(abs(live['velocities'][n]) for n in UPPER_JOINTS) <= .03
        except Exception as exc:
            state['readiness_error'] = str(exc)
            if state['error'] is None:
                state.update(error=str(exc), message=str(exc))
        return state

    def start(self, action):
        if action not in ('up', 'down', 'record', 'disable'):
            raise ValueError('未知高度示教操作')
        with self._lock:
            if self._busy:
                return dict(accepted=False, busy=True, stage=self._stage, message='高度示教正在执行')
            self._busy, self._arm = True, None
            self._cancel = threading.Event()
            self._stage, self._message, self._error = action, '正在处理高度示教', None
            self._action_dir = self.root/'runs/height_teaching'/uuid4().hex
            self._action, self._phase, self._step = action, 'initializing', 0
            self._last_live = self._before_pose = self._target_pose = None
            threading.Thread(target=self._run, args=(action,), daemon=True, name='height-teaching').start()
            return dict(accepted=True, busy=True, stage=action, message=self._message)

    def _run(self, action):
        arm, model, started = None, None, False
        try:
            self._check_cancel()
            if action == 'disable':
                profile = json.loads(self.profile_path.read_text()) if self.profile_path.exists() else dict(schema_version=1)
                profile['enabled'] = False
                with self._lock:
                    self._check_cancel()
                    _write_json(self.profile_path, profile)
                    self._stage, self._message = 'disabled', '已停用记录高度'
                return
            run, record = self._prepared()
            config = self._config()
            initial = self._read(record, config, stationary=True)
            before = self._pose(self.root, initial, config)
            self._before_pose = deepcopy(before)
            if action == 'record':
                self._record(run, record, config, initial)
                return
            if initial.get('continuous_control_available') is not True:
                raise RuntimeError('当前连续控制接口不可用')
            plan = json.loads((run/'moveit_preaction_plan.json').read_text())
            plan['measured_state'].update({n:config['lift_reference_m']/2. for n in LIFT_JOINTS})
            options = dict(config, conveyor_grasp_control_mode='fixed', arm_speed_rad_s=.1)
            target = np.asarray(before['position_m'])+np.array([0.,0.,.005 if action=='up' else -.005])
            rotation = np.asarray(before['rotation'])
            self._target_pose = dict(position_m=target.tolist(), rotation=rotation.tolist())
            self._phase = 'model_initialization'
            if self._model_factory is None:
                from .conveyor_dynamic_model import DynamicRobotModel
                factory = DynamicRobotModel
            else:
                factory = self._model_factory
            model = factory(self.root, plan, options)
            if self._arm_factory is None:
                from .conveyor_stream_client import ContinuousArmSession
                arm_factory = ContinuousArmSession
            else:
                arm_factory = self._arm_factory
            arm = arm_factory(self.board, speed_profile=model.speed_profile)
            with self._lock:
                self._arm = arm
            self._check_cancel()
            self._read(record, config, initial=initial, stationary=True)
            self._check_cancel()
            started = True
            self._phase = 'start_stream'
            arm.start()
            self._check_cancel()
            self._read(record, config, arm=arm, initial=initial, sync_writer=False)
            self._check_cancel()
            # First packet preserves the actual writer origin before expensive CAD.
            self._phase = 'first_setpoint'
            arm.update(dict(arm.positions))
            deadline, last_tick = self._clock()+8., self._clock()
            while self._clock() < deadline:
                self._check_cancel()
                self._step += 1
                self._phase = 'read_feedback'
                live = self._read(record, config, arm=arm, initial=initial)
                pose = self._pose(self.root, live, config)
                if _arrived(pose, target, rotation):
                    break
                tick = self._clock()
                dt = max(.005, min(.2, tick-last_tick))
                last_tick = tick
                self._phase = 'propose'
                proposal = model.propose(_positions(live, config), target, rotation,
                    np.zeros(3), dt, dict(arm.positions), captured=True)
                self._check_cancel()
                if proposal.get('blocked'):
                    raise RuntimeError('高度点动未通过模型检查：'+str(proposal.get('report')))
                # Keep the proposal's writer origin stable until submission,
                # as in the grasp runner. This GET only checks STOP/freshness;
                # the next loop synchronizes the writer before calculating.
                self._phase = 'validate_before_update'
                self._read(record, config, arm=arm, initial=initial, sync_writer=False)
                self._check_cancel()
                if self._clock() >= deadline:
                    break
                self._phase = 'update'
                arm.update(proposal['positions'])
                self._wait(self._cancel, .02)
            self._check_cancel()
            self._read(record, config, arm=arm, initial=initial)
            self._check_cancel()
            self._phase = 'finish'
            arm.finish()
            end = self._clock()+arm.finish_timeout_s
            while True:
                self._check_cancel()
                self._phase = 'finish_feedback'
                live = self._read(record, config, arm=arm, initial=initial)
                stream = live.get('stream') or {}
                if stream.get('session_id') == arm.session_id and stream.get('finished') is True and live.get('active_goal_id') is None:
                    if not arm.confirm_finished(stream):
                        raise RuntimeError('高度点动没有正常结束保持')
                    break
                if self._clock() >= end:
                    raise TimeoutError('未收到高度点动结束保持确认')
                self._wait(self._cancel, .02)
            if stream.get('joint_names') != STREAM_JOINTS or len(stream.get('positions') or []) != len(STREAM_JOINTS):
                raise RuntimeError('缺少最终九轴写入器保持回读')
            held = {n:_number(v) for n,v in zip(STREAM_JOINTS,stream['positions'])}
            after = self._pose(self.root, live, config)
            reached = _arrived(after, target, rotation)
            evidence = dict(source='height_teaching', control_cycle_stop_id=record.get('control_cycle_stop_id'),
                preaction_anchor=record['nominal_joint_positions'], stream_session_id=arm.session_id,
                held_joint_positions=held, before_pose=before, after_pose=after, target_reached=reached)
            with self._lock:
                self._check_cancel()
                self._phase = 'save_hold'
                _write_json(run/'last_height_teach_hold.json', evidence)
                self._stage = 'held' if reached else 'partial'
                self._message = '点动到位并保持' if reached else '已停止点动并保持实测位置，未达到精确目标'
        except Exception as exc:
            # Freeze the original failure before STOP can change state/reason.
            with self._lock:
                self._stage = 'cancelled' if self._cancel.is_set() else 'error'
                self._error, self._message = str(exc), str(exc)
            self._save_result(error_type=type(exc).__name__, before_cleanup=True)
            if started and arm is not None:
                cleanup = dict(action='stop_owned_stream')
                try:
                    cleanup['response'] = arm.stop()
                except Exception as stop_error:
                    cleanup['error'] = str(stop_error)
                try:
                    cleanup['live'] = self.board.request('/state/live')
                except Exception as read_error:
                    cleanup['read_error'] = str(read_error)
                self._save_evidence('cleanup.json', cleanup)
        finally:
            if self._error is None:
                self._save_result()
            if model is not None:
                try:
                    model.close()
                except Exception:
                    logging.getLogger(__name__).warning('高度示教模型资源释放失败', exc_info=True)
            with self._lock:
                self._busy, self._arm = False, None

    def _save_evidence(self, filename, payload):
        try:
            _write_json(self._action_dir/filename, _diagnostic_value(payload))
        except Exception:
            logging.getLogger(__name__).exception('高度示教诊断记录保存失败')

    def _save_result(self, **extra):
        self._save_evidence('result.json', dict(action=self._action, status=self._stage,
            error=self._error, phase=self._phase, step=self._step, timestamp=time.time(),
            before_pose=self._before_pose, target_pose=self._target_pose,
            last_live=self._last_live, **extra))

    def _record(self, run, record, config, first):
        self._phase = 'record_wait'
        self._wait(self._cancel, .12)
        self._check_cancel()
        live = self._read(record, config, initial=first, stationary=True)
        if (live['feedback_received_monotonic_s']-first['feedback_received_monotonic_s'] < .1
                or max(abs(live['positions'][n]-first['positions'][n]) for n in UPPER_JOINTS) > .003):
            raise RuntimeError('未获得连续新鲜静止反馈，不能记录高度')
        pose = self._pose(self.root, live, config)
        profile = validate_profile(dict(schema_version=1, enabled=True, frame_id='AGV_link',
            tcp_link='left_grasp_tcp', height_m=pose['position_m'][2], rotation=pose['rotation'],
            provenance=dict(source='operator_taught_height', boot_id=live['board_clock_id'],
                backend_instance=live.get('backend_instance'), lift_reference_m=config['lift_reference_m'],
                measured_joint_positions={n:live['positions'][n] for n in UPPER_JOINTS},
                timestamp=time.time(), feedback_received_monotonic_s=live['feedback_received_monotonic_s'],
                prepared_run=str(run), control_cycle_stop_id=record.get('control_cycle_stop_id'))))
        with self._lock:
            self._check_cancel()
            self._phase = 'record_commit'
            _write_json(self._action_dir/'record.json', profile)
            _write_json(self.profile_path, profile)
            self._stage, self._message = 'recorded', '已记录当前实测抓取高度与姿态'
