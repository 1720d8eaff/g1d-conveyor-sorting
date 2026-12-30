"""Two background stages through one injected hardware adapter.

The adapter owns all robot, vision and release verification. ``prepare`` and
``grasp`` block until their stage finishes; waiting for a target/inference is
reported via ``progress_callback(stage='waiting', message=...)``, not a return
or an automatic retry. Both methods must check cancel_event before each side
effect. Exceptions are retained as failures and request the same stop path.
No robot/ROS imports or physical-success inference belongs in this module.
"""
from copy import deepcopy
import threading
import time
from uuid import uuid4

from .conveyor_preaction_mode import PREACTION_LABELS, validate_preaction_mode
from .conveyor_control_mode import DEFAULT_CONTROL_MODE, validate_grasp_control_mode
from .conveyor_target_motion import normalize_motion_settings


def _reported_error(result):
    if isinstance(result, dict) and (result.get('error')
            or result.get('success') is False or result.get('accepted') is False):
        return str(result.get('error') or result.get('message') or 'adapter reported failure')
    return None


def normalize_auto_grasp_request(value):
    if not isinstance(value, dict) or set(value) != {'grasp_control_mode', 'target_motion', 'sort_after_lift'}:
        raise ValueError('自动衔接需要提供第二步的腰臂模式、速度和分拣选择')
    mode = validate_grasp_control_mode(value['grasp_control_mode'])
    if not isinstance(value['target_motion'], dict):
        raise ValueError('自动衔接需要明确的目标速度设置')
    sort = value['sort_after_lift']
    if type(sort) is not bool:
        raise ValueError('sort_after_lift 必须是布尔值')
    if sort and mode != 'coordinated':
        raise ValueError('抓后分拣需要选择腰臂协同模式')
    return dict(grasp_control_mode=mode, target_motion=normalize_motion_settings(value['target_motion']),
                sort_after_lift=sort)


def validate_taught_height_waiting(result):
    """Accept only the explicit no-motion, verified taught-height hold contract."""
    recovery = result.get('recovery') if isinstance(result, dict) else None
    if (not isinstance(result, dict) or result.get('status') != 'planning_waiting_taught_height'
            or result.get('completed') is not False or result.get('control_released') is not False
            or result.get('physical_grasp_verified') is not False
            or result.get('holding_taught_height') is not True
            or type(result.get('motion_goals_submitted')) is not int
            or result['motion_goals_submitted'] != 0 or not isinstance(recovery, dict)
            or any(recovery.get(key) is not False for key in
                   ('returned_to_preaction', 'measured_arrival', 'motion_started'))
            or any(recovery.get(key) is not True for key in
                   ('nominal_arrival', 'held_origin_verified'))):
        raise RuntimeError('规划等待未确认无运动且保持手调高度，不能重新开放第二步')


def validate_static_alignment_held(result):
    """A diagnostic hold must never be published as a completed grasp."""
    required = dict(status='static_alignment_held', completed=True, alignment_only=True,
                    hand_close_sent=False, physical_grasp_verified=False,
                    holding_observation_pose=True, control_released=False)
    if (not isinstance(result, dict)
            or any((result.get(key) is not value if isinstance(value, bool)
                    else result.get(key) != value) for key, value in required.items())
            or type(result.get('lift_command_m')) not in (int, float)
            or result['lift_command_m'] != 0.):
        reason = result.get('planning_failure_reason') if isinstance(result, dict) else None
        raise RuntimeError('静态对准未确认上方保持且没有闭手或抬升，不能报告完成'
                           + ('；规划原因：'+str(reason) if reason else ''))


def validate_sorting_return_ready(result):
    """Require the adapter's live-hold proof before publishing grasp readiness."""
    sorting = result.get('sorting') if isinstance(result, dict) else None
    recovery = sorting.get('return_to_preaction') if isinstance(sorting, dict) else None
    hold = sorting.get('preaction_hold_verified') if isinstance(sorting, dict) else None
    if (not isinstance(result, dict) or result.get('prepared_for_next_grasp') is not True
            or result.get('status') != 'completed' or result.get('completed') is not True
            or result.get('control_released') is not False
            or not isinstance(sorting, dict)
            or sorting.get('status') != 'release_command_acknowledged'
            or sorting.get('release_controller_ack') is not True
            or not isinstance(recovery, dict)
            or any(recovery.get(key) is not True for key in
                   ('returned_to_preaction', 'measured_arrival', 'nominal_arrival'))
            or not isinstance(hold, dict) or not hold.get('stream_session_id')):
        raise RuntimeError('放置后未核验原转腰预动作保持，不能开放下一轮抓取')


class HardwareWorkflow:
    COUNTDOWN_S = 2.0
    AUTO_GRASP_DELAY_S = 1.0
    _TERMINAL_STAGES = {'idle', 'prepared', 'completed', 'static_alignment_held',
                        'error', 'stopped', 'stopping', 'countdown'}

    def __init__(self, adapter, *, clock=time.monotonic, wait=None, recorder=None):
        self.adapter = adapter
        self.recorder = recorder
        self._recording_error = None
        self._clock = clock
        self._wait = wait or (lambda cancel, seconds: cancel.wait(seconds))
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._worker_running = self._stop_running = False
        self._stop_requested = False
        self._operation = self._request_id = None
        self._preaction_mode = None
        self._grasp_control_mode = None
        self._target_motion = None
        self._sort_after_lift = False
        self._auto_grasp = None
        self._stage, self._message = 'idle', '等待开始第一步预动作'
        self._error = self._stop_error = None
        self._result = self._stop_result = None
        self._countdown_deadline = None
        self._telemetry = None

    def _snapshot_locked(self):
        busy = self._worker_running or self._stop_running
        remaining = None
        if self._stage == 'countdown' and self._countdown_deadline is not None:
            remaining = max(0., self._countdown_deadline - self._clock())
        return dict(stage=self._stage, busy=busy, countdown_remaining_s=remaining,
                    message=self._message,
                    can_prepare=(not busy and self._stage in ('idle', 'stopped', 'completed', 'error', 'static_alignment_held')
                                 and self._stop_error is None),
                    can_grasp=(not busy and self._stage == 'prepared' and self._error is None
                               and not self._cancel.is_set()),
                    error=self._error, stop_error=self._stop_error,
                    recording_error=self._recording_error,
                    request_id=self._request_id, operation=self._operation,
                    preaction_mode=self._preaction_mode,
                    grasp_control_mode=self._grasp_control_mode,
                    target_motion=deepcopy(self._target_motion),
                    sort_after_lift=self._sort_after_lift,
                    auto_grasp_available=getattr(self.adapter, 'execution_mode', None) == 'predictive_topdown',
                    auto_grasp_after_preaction=self._auto_grasp is not None,
                    default_grasp_control_mode=getattr(self.adapter, 'grasp_control_mode', DEFAULT_CONTROL_MODE),
                    telemetry=deepcopy(self._telemetry),
                    result=deepcopy(self._result), stop_result=deepcopy(self._stop_result),
                    physical_grasp_verified=bool(isinstance(self._result, dict)
                        and self._result.get('physical_grasp_verified') is True))

    def snapshot(self):
        with self._lock:
            return self._snapshot_locked()

    def _record(self, method, *args):
        # Hooks only enqueue notifications. Storage and network reads belong
        # to the independent sampler, never to the control worker.
        if self.recorder is not None:
            try:
                getattr(self.recorder, method)(*args)
            except Exception as exc:
                self._recording_error = str(exc)

    def _record_finished_locked(self):
        if not self._worker_running and not self._stop_running:
            self._record('operation_finished', self._operation, self._request_id,
                         self._snapshot_locked())

    def _response(self, accepted, *, idempotent=False, reason=None):
        result = self._snapshot_locked()
        result.update(accepted=accepted, idempotent=idempotent)
        if reason:
            result['reason'] = reason
        return result

    def invalidate_prepared(self, reason):
        """Called under the context action lock after a released column action."""
        with self._lock:
            if self._worker_running or self._stop_running:
                return self._response(False, reason='当前流程尚未结束')
            if hasattr(self.adapter, 'prepared'):
                self.adapter.prepared = None
            self._result = self._telemetry = None
            self._stage, self._message = 'idle', str(reason)
            return self._response(True)

    def restore_prepared(self, record):
        """Publish an already validated live hold without calling the adapter.

        The caller validates the saved run against fresh board state with
        ``load_prepared_restore``. This operation only restores web metadata.
        """
        with self._lock:
            if self._worker_running or self._stop_running:
                return self._response(False, reason='当前流程尚未结束')
            if (not isinstance(record, dict) or record.get('restored_without_motion') is not True
                    or not record.get('run_dir')
                    or any(record.get(key) is not True for key in
                           ('completed', 'full_preaction_completed', 'holding_observation_pose'))
                    or record.get('control_released') is not False
                    or record.get('controller_state') != 'ARMED'):
                raise ValueError('恢复预动作需要只读核验通过的完整保持记录')
            mode = validate_preaction_mode(record.get('preaction_mode', 'with_waist'))
            self.adapter.prepared = deepcopy(record)
            self._cancel = threading.Event()
            self._stop_requested = False
            self._operation, self._request_id = 'prepare', str(uuid4())
            self._preaction_mode = mode
            self._grasp_control_mode = self._target_motion = None
            self._auto_grasp = None
            self._error = self._stop_error = self._stop_result = None
            self._countdown_deadline = self._telemetry = None
            self._result = deepcopy(record)
            self._stage = 'prepared'
            self._message = '已恢复当前预动作保持状态；可微调高度或开始第二步，未重放动作'
            return self._response(True)

    def start_preaction(self, preaction_mode='with_waist', *, auto_grasp=None):
        if auto_grasp is not None:
            if getattr(self.adapter, 'execution_mode', None) != 'predictive_topdown':
                raise ValueError('自动衔接仅支持 predictive_topdown 入口')
            auto_grasp = normalize_auto_grasp_request(auto_grasp)
        return self._start('prepare', preaction_mode=validate_preaction_mode(preaction_mode), auto_grasp=auto_grasp)

    def start_grasp(self, grasp_control_mode=None, target_motion=None, *, sort_after_lift=False):
        if type(sort_after_lift) is not bool:
            raise ValueError('sort_after_lift 必须是布尔值')
        mode = validate_grasp_control_mode(getattr(self.adapter, 'grasp_control_mode', DEFAULT_CONTROL_MODE)
            if grasp_control_mode is None else grasp_control_mode)
        if getattr(self.adapter, 'execution_mode', None) == 'legacy_planned' and mode != 'fixed':
            raise ValueError('历史规划入口仅支持 fixed；腰臂协同请使用连续抓取入口')
        settings = target_motion if target_motion is not None else getattr(self.adapter, 'target_motion_settings', None)
        settings = normalize_motion_settings(settings) if settings is not None else None
        return self._start('grasp', grasp_control_mode=mode, target_motion=settings, sort_after_lift=sort_after_lift)

    def start_static_alignment(self, grasp_control_mode=None, target_motion=None, *,
                               operator_static_confirmed=False):
        if operator_static_confirmed is not True:
            raise ValueError('请本次明确确认传送带已在现场手动停稳、方块静止')
        if getattr(self.adapter, 'execution_mode', None) != 'predictive_topdown':
            raise ValueError('静态对准仅支持 predictive_topdown 入口')
        settings = normalize_motion_settings(target_motion)
        if settings['mode'] != 'manual' or settings['manual_speed_cm_s'] != 0.:
            raise ValueError('静态对准需要手动速度为 0；仍需现场确认实物停稳')
        mode = validate_grasp_control_mode(getattr(self.adapter, 'grasp_control_mode', DEFAULT_CONTROL_MODE)
            if grasp_control_mode is None else grasp_control_mode)
        return self._start('static_alignment', grasp_control_mode=mode, target_motion=settings)

    def _start(self, operation, *, preaction_mode=None, grasp_control_mode=None, target_motion=None,
               sort_after_lift=False, auto_grasp=None):
        with self._lock:
            if self._worker_running or self._stop_running:
                same = self._operation == operation and not self._stop_requested
                if operation == 'prepare':
                    same = same and preaction_mode == self._preaction_mode and auto_grasp == self._auto_grasp
                else:
                    same = same and grasp_control_mode == self._grasp_control_mode
                    same = same and target_motion == self._target_motion
                    same = same and sort_after_lift == self._sort_after_lift
                return self._response(same, idempotent=same, reason=None if same else '当前流程尚未结束')
            allowed = self._snapshot_locked()['can_prepare' if operation == 'prepare' else 'can_grasp']
            if not allowed:
                return self._response(False, reason='需要先完成第一步' if operation != 'prepare'
                                      else '当前状态不能重新开始预动作')
            self._operation, self._request_id = operation, str(uuid4())
            self._sort_after_lift = sort_after_lift
            self._auto_grasp = auto_grasp
            if operation == 'prepare':
                self._preaction_mode = preaction_mode
                self._grasp_control_mode = None
                self._target_motion = None
            else:
                self._grasp_control_mode = grasp_control_mode
                self._target_motion = deepcopy(target_motion)
            self._cancel = threading.Event()
            self._stop_requested = False
            self._error = self._stop_error = self._result = self._stop_result = None
            self._telemetry = None
            self._worker_running = True
            self._stage = 'preparing' if operation == 'prepare' else 'countdown'
            self._message = ('正在执行'+PREACTION_LABELS[self._preaction_mode]
                             if operation == 'prepare' else
                             '两秒后静态对准并保持在方块上方 8 cm，不下降、闭手或抬升'
                             if operation == 'static_alignment' else '两秒后开始视觉等待与抓取')
            self._countdown_deadline = self._clock() + self.COUNTDOWN_S if operation != 'prepare' else None
            worker = threading.Thread(target=self._run, args=(operation, self._cancel, self._request_id),
                                      name='conveyor-' + operation, daemon=True)
            self._record('operation_started', operation, self._request_id)
            try:
                worker.start()
            except Exception as exc:
                self._worker_running = False
                self._stage, self._error = 'error', str(exc)
                self._message = self._error
                self._record_finished_locked()
                return self._response(False)
            return self._response(True)

    def _progress(self, cancel, request_id, update=None, **fields):
        if isinstance(update, dict):
            fields = dict(update, **fields)
        elif isinstance(update, str):
            fields.setdefault('message', update)
        with self._lock:
            if cancel.is_set() or request_id != self._request_id or not self._worker_running:
                return
            stage = fields.get('stage')
            # An adapter progress message cannot publish readiness or overwrite
            # STOP/error. Only normal method return completes the stage.
            if isinstance(stage, str) and stage and stage not in self._TERMINAL_STAGES:
                self._stage = stage
            if isinstance(fields.get('message'), str):
                self._message = fields['message']
            if isinstance(fields.get('telemetry'), dict):
                locked_color = (self._telemetry or {}).get('object_color')
                self._telemetry = deepcopy(fields['telemetry'])
                if locked_color in ('yellow', 'green'):
                    # Color is bound to this request. Per-stage metrics are
                    # replaced and a new operator-started round clears both.
                    self._telemetry['object_color'] = locked_color

    def _wait_for_second_step(self, operation, cancel):
        with self._lock:
            if cancel.is_set():
                return False
            # STOP clears the public deadline. The wait retains its own copy.
            deadline = self._countdown_deadline
        while not cancel.is_set():
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            if self._wait(cancel, min(.05, remaining)):
                return False
        with self._lock:
            if cancel.is_set():
                return False
            self._countdown_deadline = None
            self._stage, self._message = (
                ('static_alignment', '正在定位静止方块并对准上方，不下降、闭手或抬升')
                if operation == 'static_alignment' else
                ('grasping', '正在等待目标并执行抓取流程'))
            return True

    def _begin_auto_grasp(self, result, cancel, request_id):
        with self._lock:
            if cancel.is_set():
                return False
            if (not isinstance(result, dict) or not result.get('run_dir')
                    or any(result.get(key) is not True for key in
                           ('completed', 'full_preaction_completed', 'holding_observation_pose'))
                    or result.get('control_released') is not False or result.get('controller_state') != 'ARMED'
                    or result.get('preaction_mode') != self._preaction_mode):
                raise RuntimeError('预动作未确认完整到位并保持，未启动自动第二步')
            self._countdown_deadline = self._clock() + self.AUTO_GRASP_DELAY_S
            # The recorder links the two stages to one episode. No ready/idle
            # window is exposed to competing requests or hardware settings.
            self._record('operation_finished', 'prepare', request_id,
                         dict(self._snapshot_locked(), stage='prepared', result=deepcopy(result)))
            self._operation = 'grasp'
            self._grasp_control_mode = self._auto_grasp['grasp_control_mode']
            self._target_motion = deepcopy(self._auto_grasp['target_motion'])
            self._sort_after_lift = self._auto_grasp['sort_after_lift']
            self._stage, self._message = 'countdown', '预动作已到位并保持，1 秒后自动进入第二步'
            self._telemetry = None
            self._record('operation_started', 'grasp', request_id)
            return True

    def _run(self, operation, cancel, request_id):
        failed = False
        try:
            if cancel.is_set():
                return
            progress = lambda update=None, **fields: self._progress(cancel, request_id, update, **fields)
            if operation == 'prepare':
                result = self.adapter.prepare(cancel, progress, preaction_mode=self._preaction_mode,
                                              **({'auto_observe': True} if self._auto_grasp is not None else {}))
                if self._auto_grasp is not None:
                    error = _reported_error(result)
                    if error:
                        raise RuntimeError(error)
                    if not self._begin_auto_grasp(result, cancel, request_id):
                        return
                    operation = 'grasp'
            if operation != 'prepare':
                if not self._wait_for_second_step(operation, cancel) or cancel.is_set():
                    return
                kwargs = dict(grasp_control_mode=self._grasp_control_mode)
                if self._target_motion is not None:
                    kwargs['target_motion'] = deepcopy(self._target_motion)
                if operation == 'static_alignment':
                    kwargs.update(static_alignment_only=True, operator_static_confirmed=True)
                if self._sort_after_lift:
                    kwargs['sort_after_lift'] = True
                result = self.adapter.grasp(cancel, progress, **kwargs)
            error = _reported_error(result)
            if error:
                raise RuntimeError(error)
            with self._lock:
                if not cancel.is_set():
                    if operation == 'static_alignment':
                        validate_static_alignment_held(result)
                    self._result = deepcopy(result)
                    recovered = (operation == 'grasp' and isinstance(result, dict)
                        and result.get('status') == 'planning_failure_recovered')
                    taught_waiting = (operation == 'grasp' and isinstance(result, dict)
                        and result.get('status') == 'planning_waiting_taught_height')
                    sorting_ready = (operation == 'grasp' and self._sort_after_lift
                        and isinstance(result, dict) and result.get('prepared_for_next_grasp') is True)
                    if sorting_ready:
                        validate_sorting_return_ready(result)
                    if taught_waiting:
                        validate_taught_height_waiting(result)
                    if recovered:
                        recovery = result.get('recovery') or {}
                        if (result.get('completed') is not False or result.get('control_released') is not False
                                or result.get('physical_grasp_verified') is not False
                                or any(recovery.get(key) is not True for key in
                                       ('returned_to_preaction', 'measured_arrival', 'nominal_arrival'))):
                            raise RuntimeError('规划恢复结果未确认原预动作与保持状态')
                    self._stage = ('prepared' if operation == 'prepare' or recovered or taught_waiting or sorting_ready else
                                   'static_alignment_held' if operation == 'static_alignment' else 'completed')
                    observation_note = (result.get('camera_observation') or {}).get('message', '') if isinstance(result, dict) else ''
                    self._message = (PREACTION_LABELS[self._preaction_mode]+'完成，保持当前姿态；可开始第二步。'+observation_note if operation == 'prepare'
                        else ('抬升动作结束，视觉已观测到物体随手上升并保持' if isinstance(result, dict) and result.get('physical_grasp_verified') is True
                              else '抬升动作结束；尚未取得物体随手上升并保持的视觉证据，请查看实物'))
                    if operation == 'static_alignment':
                        self._message = ('已对准并保持在方块上方 8 cm；未下降、闭手或抬升。'
                                         '请目视核对；常规抓取前需重新完成第一步，STOP 可释放控制。')
                    elif self._sort_after_lift and isinstance(result, dict) and result.get('sorting'):
                        sorting = result['sorting']
                        self._message = ('已张手并回到原转腰预动作位，保持控制；可再次点击第二步。实际落区尚未判定。'
                            if sorting_ready else
                            '抬升已完成；放置路径不可用，保持闭手：'+str(sorting.get('reason', '请检查分拣规划'))
                            if sorting.get('status') == 'blocked_holding' else
                            '抓取抬升、搬运与张手动作结束；实际抓稳和落区尚未判定。')
                    elif recovered:
                        self._message = '已返回并保持预动作，可重新点击第二步。规划原因：'+str(result.get('planning_failure_reason', ''))
                    elif taught_waiting:
                        self._message = '保持手调高度，可重试第二步；本次未启动机械臂。规划原因：'+str(result.get('planning_failure_reason', ''))
        except Exception as exc:
            failed = True
            with self._lock:
                self._error = str(exc)
                self._stage, self._message = 'error', self._error
        finally:
            with self._lock:
                # Latch stop before publishing an idle worker, so a new start
                # cannot overtake this failed operation's pending cleanup.
                if failed:
                    self.stop()
                self._worker_running = False
                self._countdown_deadline = None
                if cancel.is_set():
                    self._finish_stop_locked()
                self._record_finished_locked()

    def _finish_stop_locked(self):
        if self._worker_running or self._stop_running:
            self._stage, self._message = 'stopping', '已请求取消，等待原控制器停止响应'
        elif self._error or self._stop_error:
            self._stage = 'error'
            self._message = self._error or self._stop_error
        else:
            self._stage, self._message = 'stopped', '流程已取消；控制释放结果以原控制器回读为准'

    def stop(self):
        """Return promptly; never wait for prepare/grasp or an adapter lock."""
        with self._lock:
            self._cancel.set()
            if self._stop_requested:
                return self._response(True, idempotent=True)
            self._stop_requested = True
            if self._request_id is None:
                self._request_id = str(uuid4())
            self._stop_running = True
            self._countdown_deadline = None
            self._stage, self._message = 'stopping', '已请求取消与停止'
            worker = threading.Thread(target=self._run_stop, name='conveyor-stop', daemon=True)
            try:
                worker.start()
            except Exception as exc:
                self._stop_running = False
                self._stop_error = str(exc)
                self._finish_stop_locked()
                self._record_finished_locked()
                return self._response(False)
            return self._response(True)

    def _run_stop(self):
        try:
            result = self.adapter.stop()
            with self._lock:
                self._stop_result = deepcopy(result)
                self._stop_error = _reported_error(result)
        except Exception as exc:
            with self._lock:
                self._stop_error = str(exc)
        finally:
            with self._lock:
                self._stop_running = False
                self._finish_stop_locked()
                self._record_finished_locked()
