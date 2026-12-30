"""Real observations and the explicitly installed two-step hardware workflow.

Without a workflow this stays an observation/STOP panel. A hardware action is
never sent to the simulation runtime or inferred from its approval state.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import threading
import time
from urllib.request import build_opener, ProxyHandler
from uuid import UUID

from .conveyor_preaction_mode import validate_preaction_mode
from .conveyor_target_motion import normalize_motion_settings
from .conveyor_hardware_scene import normalize_scene_settings, scene_baseline as read_scene_baseline
from .conveyor_display_parameters import read_grasp_bias_display

from .conveyor_protection import (
    LOWSTATE_MAX_AGE_S, evaluate_hardware_protection, protection_summary,
)


def _onsite_observations(value):
    """Display-only whitelist; a dimensional note is never geometry approval."""
    value = value if isinstance(value, dict) else {}
    known_source = value.get('source') == 'operator_measurement'
    def dimension(key):
        number = value.get(key)
        return (float(number) if known_source and type(number) in (int, float)
                and math.isfinite(number) and 0 <= number <= 2. else None)
    rotation = (known_source and value.get('rotation_clearance_confirmed') is True
                and value.get('confirmation_scope') == 'rotation_only')
    stationary_shoulder = (known_source
        and value.get('stationary_right_shoulder_clearance_operator_confirmed') is True
        and value.get('stationary_right_shoulder_scope') == 'current_pose_right_arm_fixed')
    supervised_arm = (known_source and value.get('arm_table_clearance_operator_confirmed') is True
        and value.get('arm_table_confirmation_scope') == 'operator_supervised_preaction_matches_animation')
    return dict(source='operator_measurement' if known_source else 'unknown',
                shoulder_gap_m=dimension('shoulder_gap_m'),
                belt_top_height_m=dimension('belt_top_height_m'),
                rotation_clearance_confirmed=rotation,
                confirmation_scope='rotation_only' if rotation else 'unconfirmed',
                stationary_right_shoulder_clearance_operator_confirmed=stationary_shoulder,
                stationary_right_shoulder_scope=('current_pose_right_arm_fixed'
                    if stationary_shoulder else 'unconfirmed'),
                arm_table_clearance_operator_confirmed=supervised_arm,
                full_path_verified=False)


def _lift_reference_source(value, reference):
    value = value if isinstance(value, dict) else {}
    kind, boot = 'unknown', None
    if reference is not None and value.get('kind') == 'column_motion_result_snapshot':
        try:
            boot = str(UUID(value.get('boot_id')))
            kind = 'column_motion_result_snapshot'
        except (ValueError, TypeError, AttributeError):
            pass
    elif reference is not None and value.get('kind') == 'operator_reference':
        kind = 'operator_reference'
    return dict(kind=kind, boot_id=boot, continuous_feedback=False, current_boot_verified=False)


class HardwareContext:
    def __init__(self, board, camera_status, camera_image, *, lift_reference_m=None,
                 lift_reference_source=None, onsite_observations=None,
                 hardware_debug_request_received=False, preaction_status=None,
                 workflow=None, inference_status=None, baseline=None, clock=time.monotonic,
                 column_runner=None, hardware_config_path=None, target_motion_settings=None,
                 motion_preview=None, scene_settings=None, scene_baseline=None):
        if lift_reference_m is not None and (type(lift_reference_m) not in (int, float)
                or not math.isfinite(lift_reference_m) or not 0 <= lift_reference_m <= .5):
            raise ValueError('立柱参考值需要为 0～0.5 m 的有限数字')
        self.board, self.camera_status, self.camera_image = board, camera_status, camera_image
        self.lift_reference_m = None if lift_reference_m is None else float(lift_reference_m)
        self.lift_reference_source = _lift_reference_source(lift_reference_source, self.lift_reference_m)
        self.onsite_observations = _onsite_observations(onsite_observations)
        # Display the user's request without creating executor step authority.
        self.hardware_debug_request_received = hardware_debug_request_received is True
        self.clock = clock
        self.preaction_status = preaction_status
        self.workflow = workflow
        self.height_teaching = None
        self.recorder = None
        self.recorder_error = None
        self.inference_status = inference_status
        self.baseline = deepcopy(baseline or dict(label='仿真基线未提供', shoulder_gap_m=None, column_raise_m=None))
        self._action_lock = threading.RLock()
        self._stop_generation = 0
        self._hardware_config_path = Path(hardware_config_path) if hardware_config_path is not None else None
        self.target_motion_settings = normalize_motion_settings(target_motion_settings)
        self.scene_baseline = deepcopy(scene_baseline or dict(
            shoulder_gap_m=.23, lateral_offset_m=0., belt_height_adjust_m=0.,
            belt_top_world_m=.822, belt_top_agv_m=.709))
        self.scene_settings = normalize_scene_settings(scene_settings or {
            key: self.scene_baseline[key] for key in
            ('shoulder_gap_m', 'lateral_offset_m', 'belt_height_adjust_m')})
        self.motion_preview = motion_preview
        self._column_restore_pending = None
        self.column = None
        if column_runner is not None:
            from .conveyor_column import ColumnController
            def run_column(action, cancel):
                try:
                    self._column_board_ready()
                    if cancel.is_set():
                        return dict(completed=False, cancelled=True, stop_confirmed=True)
                except Exception as exc:
                    # No column process has been started, so this rejection
                    # does not need a remote controller cleanup acknowledgement.
                    return dict(completed=False, error=str(exc), stop_confirmed=True)
                return column_runner(action, cancel)
            self.column = ColumnController(run_column, on_success=self._column_succeeded)
            if self._hardware_config_path is not None:
                try:
                    from .conveyor_joint_state import ConfiguredJointStateReader
                    height, source = ConfiguredJointStateReader(board, self._hardware_config_path)._reference()
                    if self.lift_reference_m == height:
                        saved = json.loads(Path(source['evidence_path']).read_text())
                        self._column_restore_pending = (source, saved)
                except (OSError, ValueError, KeyError, TypeError):
                    pass

    def _column_board_ready(self, *, require_released=True):
        started = self.clock()
        live = self.board.request('/state/live')
        age = live.get('lowstate_age')
        elapsed = self.clock()-started
        if (live.get('mode') != 'hardware' or live.get('hardware_enabled') is not True
                or live.get('feedback_fresh') is not True or type(age) not in (int, float)
                or not math.isfinite(age) or age < 0 or elapsed < 0
                or age+elapsed > LOWSTATE_MAX_AGE_S
                or (require_released and (live.get('backend_state') != 'DISARMED'
                                          or live.get('control_released') is not True))):
            raise RuntimeError('调整立柱需要新鲜真机反馈，并确认原机械臂控制器已 DISARM/释放')
        try:
            return str(UUID(live.get('board_clock_id')))
        except (ValueError, TypeError, AttributeError) as exc:
            raise RuntimeError('无法核验机器人本次开机标识') from exc

    def _column_succeeded(self, result):
        boot = self._column_board_ready()
        if boot != result['boot_id']:
            raise RuntimeError('立柱结果与当前机器人启动标识不符；未更新工位参考')
        with self._action_lock:
            if self.column.cancellation_requested():
                raise RuntimeError('STOP 已取消本次立柱结果发布')
            self._save_column_result(result, boot)

    def _save_column_result(self, result, boot):
        if self.workflow is not None:
            reply = self.workflow.invalidate_prepared('立柱零位/高度已更新，旧预动作几何已失效')
            if reply.get('accepted') is not True:
                raise RuntimeError('无法撤销旧预动作几何，未更新立柱参考')
        if result['action'] == 'zero':
            self.lift_reference_source['current_boot_verified'] = False
            return
        source = dict(kind='column_motion_result_snapshot', boot_id=boot,
                      continuous_feedback=False, current_boot_verified=True,
                      zero_confirmed_this_boot=True,
                      evidence_path=result.get('local_evidence_path') or result.get('evidence_path'))
        height = result['final_height_cm']/100.
        if self._hardware_config_path is not None:
            config = json.loads(self._hardware_config_path.read_text())
            config.update(lift_reference_m=height, lift_reference_source=source)
            temporary = self._hardware_config_path.with_suffix('.column.tmp')
            temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
            temporary.replace(self._hardware_config_path)
            adapter = getattr(self.workflow, 'adapter', None)
            if adapter is not None and hasattr(adapter, '_hardware_config'):
                adapter._hardware_config = deepcopy(config)
        self.lift_reference_m, self.lift_reference_source = height, source

    def _column_blocks_arms(self):
        if self.column is None:
            return False
        state = self.column.snapshot()
        return state['busy'] or state['stop_confirmed'] is False

    def _height_blocks_arms(self):
        return self.height_teaching is not None and self.height_teaching.is_busy()

    def grasp_height_snapshot(self):
        if self.height_teaching is None:
            return dict(available=False, busy=False, enabled=False,
                        can_adjust=False, can_record=False, message='抓取高度示教尚未接入')
        result = self.height_teaching.snapshot()
        with self._action_lock:
            workflow = self.workflow.snapshot() if self.workflow is not None else {}
            if (workflow.get('busy') or workflow.get('stage') != 'prepared'
                    or self._column_blocks_arms()):
                result.update(can_adjust=False, can_record=False)
        return result

    def grasp_height_action(self, payload):
        if (not isinstance(payload, dict) or set(payload) != {'action'}
                or payload['action'] not in ('up', 'down', 'record', 'disable')):
            raise ValueError('高度示教只接受 up/down/record/disable')
        if self.height_teaching is None:
            raise RuntimeError('抓取高度示教尚未接入')
        with self._action_lock:
            workflow = self.workflow.snapshot() if self.workflow is not None else {}
            if self._height_blocks_arms() or self._column_blocks_arms() or workflow.get('busy'):
                return dict(accepted=False, reason='当前动作执行中，请等待完成再调整高度')
            if payload['action'] != 'disable' and workflow.get('stage') != 'prepared':
                return dict(accepted=False, reason='请先完成预动作并保持，再微调或记录抓取高度')
            return self.height_teaching.start(payload['action'])

    def _start_column(self, action, **kwargs):
        if self.column is None:
            raise RuntimeError('真实立柱执行器尚未连接')
        with self._action_lock:
            if self._height_blocks_arms():
                return dict(self.column.snapshot(), accepted=False, reason='手部高度正在调整')
            if self.workflow is not None:
                workflow = self.workflow.snapshot()
                if workflow.get('busy') or workflow.get('stage') in ('prepared', 'returning_to_preaction', 'static_alignment_held'):
                    return dict(self.column.snapshot(), accepted=False,
                                reason='预动作/抓取/返回或姿态保持尚未释放，请先 STOP')
            current = self.column.snapshot()
            if not current['busy'] and current.get('stop_confirmed') is not False:
                # A new move can leave a different height even if later stopped.
                # Revoke the shared reference before the remote worker can move.
                self._column_restore_pending = None
                if self._hardware_config_path is not None:
                    config = json.loads(self._hardware_config_path.read_text())
                    if config.get('lift_reference_source'):
                        source = dict(config['lift_reference_source'])
                        source['current_boot_verified'] = False
                        config['lift_reference_source'] = source
                        temporary = self._hardware_config_path.with_suffix('.column.tmp')
                        temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
                        temporary.replace(self._hardware_config_path)
                self.lift_reference_source['current_boot_verified'] = False
            return self.column.start_zero(**kwargs) if action == 'zero' else self.column.start_raise()

    def start_column_zero(self, *, confirmed_mechanical_bottom=False):
        if confirmed_mechanical_bottom is not True:
            raise ValueError('必须明确确认当前已在机械最低点')
        return self._start_column('zero', confirmed_mechanical_bottom=True)

    def start_column_raise15(self):
        return self._start_column('raise15')

    def recording_snapshot(self):
        if self.recorder is None:
            return dict(available=False, recording=False, active=None, recent=[],
                        error=self.recorder_error or '当前服务未启用轨迹记录')
        return self.recorder.status()

    def recording_action(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('记录操作需要 JSON 对象')
        action = payload.get('action')
        fields = ({'action', 'episode_id', 'label', 'note'} if action in ('annotate', 'save')
                  else {'action', 'episode_id'} if action == 'discard' else {'action'})
        if action not in ('start', 'stop', 'annotate', 'save', 'discard') or set(payload) != fields:
            raise ValueError('暂存、保存、丢弃或标注操作的参数无效')
        if self.recorder is None:
            raise RuntimeError('当前服务未启用轨迹记录')
        if action == 'start':
            result = self.recorder.start(source='manual')
        elif action == 'stop':
            result = self.recorder.stop(reason='manual')
        elif action == 'save':
            # This explicit post-run request is the only trajectory commit.
            result = self.recorder.save(payload['episode_id'], payload['label'], payload['note'])
        elif action == 'discard':
            result = self.recorder.discard(payload['episode_id'])
        else:
            result = self.recorder.annotate(payload['episode_id'], payload['label'], payload['note'])
        # A prior capture error is a health warning, not a failure to save a
        # later annotation. Failed annotation writes raise before reaching here.
        return dict(result, accepted=result.get('accepted', True),
                    hardware_commands_sent=0)

    def recording_artifact(self, episode_id, kind):
        if self.recorder is None:
            raise ValueError('当前服务未启用轨迹记录')
        return self.recorder.artifact(episode_id, kind)

    def start_preaction(self, preaction_mode='with_waist', *, auto_grasp=None):
        preaction_mode = validate_preaction_mode(preaction_mode)
        if self.workflow is None:
            raise RuntimeError('真实预动作执行器尚未连接')
        with self._action_lock:
            stop_generation = self._stop_generation
            if self._height_blocks_arms():
                return dict(accepted=False, reason='手部高度正在调整', workflow=self.workflow.snapshot())
            if self._column_blocks_arms():
                return dict(accepted=False, reason='立柱正在操作或停止未确认', workflow=self.workflow.snapshot())
        # No network call holds the start/STOP reservation lock.
        if self.column is not None:
            # Only verify the existing height's boot identity here. The arm
            # adapter already stops its previous hold before a new preaction;
            # this request does not move the column.
            boot = self._column_board_ready(require_released=False)
        with self._action_lock:
            if stop_generation != self._stop_generation:
                return dict(accepted=False, reason='STOP 已取消尚未启动的预动作', workflow=self.workflow.snapshot())
            if self._height_blocks_arms():
                return dict(accepted=False, reason='手部高度正在调整', workflow=self.workflow.snapshot())
            if self._column_blocks_arms():
                return dict(accepted=False, reason='立柱正在操作或停止未确认', workflow=self.workflow.snapshot())
            if self.column is not None:
                if (self.lift_reference_source.get('current_boot_verified') is not True
                        or boot != self.lift_reference_source.get('boot_id')):
                    return dict(accepted=False, reason='请先核验本次开机立柱绝对15 cm工位', workflow=self.workflow.snapshot())
            kwargs = {'auto_grasp': auto_grasp} if auto_grasp is not None else {}
            return self.workflow.start_preaction(preaction_mode=preaction_mode, **kwargs)

    def set_motion_settings(self, value):
        settings = normalize_motion_settings(value)
        with self._action_lock:
            if self._height_blocks_arms() or self._column_blocks_arms() or (self.workflow is not None and self.workflow.snapshot()['busy']):
                return dict(accepted=False, reason='当前流程执行中，速度设置在本轮结束后修改')
            if self._hardware_config_path is not None:
                config = json.loads(self._hardware_config_path.read_text())
                config['conveyor_target_motion'] = settings
                temporary = self._hardware_config_path.with_suffix('.motion.tmp')
                temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
                temporary.replace(self._hardware_config_path)
            self.target_motion_settings = settings
            return dict(accepted=True, target_motion_settings=deepcopy(settings), hardware_commands_sent=0)

    def recognition_roi_settings(self):
        from .conveyor_recognition_roi import read_settings
        path = (self._hardware_config_path.with_name('conveyor_recognition_roi.json')
                if self._hardware_config_path is not None else None)
        return read_settings(path)

    def set_grasp_bias_settings(self, value):
        from .conveyor_display_parameters import normalize_grasp_bias_settings
        settings = normalize_grasp_bias_settings(value)
        with self._action_lock:
            if self._height_blocks_arms() or self._column_blocks_arms() or (self.workflow is not None and self.workflow.snapshot()['busy']):
                return dict(accepted=False, reason='当前动作已锁定偏置，请等待本轮结束后修改')
            if self._hardware_config_path is None:
                raise ValueError('抓取配置文件不可用')
            config = json.loads(self._hardware_config_path.read_text())
            config.update(conveyor_grasp_bias_frame='AGV_link',
                conveyor_grasp_base_left_offset_m=settings['base_left_m'],
                conveyor_grasp_base_forward_offset_m=settings['base_forward_m'])
            temporary = self._hardware_config_path.with_suffix('.bias.tmp')
            temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
            temporary.replace(self._hardware_config_path)
            return dict(accepted=True, grasp_bias_display=read_grasp_bias_display(self._hardware_config_path),
                        hardware_commands_sent=0, effective='next_grasp')

    def display_torso_at_frame(self, metadata):
        """Only read same-frame waist orientation for the fixed-base image axes."""
        from .conveyor_camera_pose import waist_at_frame
        from .conveyor_motion_preview import TorsoFK
        live = self.board.request('/state/live')
        if live.get('feedback_fresh') is not True:
            raise ValueError('fresh_waist_feedback_required')
        waist, evidence = waist_at_frame(live, metadata.get('board_received_monotonic_s'))
        if not hasattr(self, '_display_torso_fk'):
            self._display_torso_fk = TorsoFK(Path(__file__).resolve().parents[2])
        # Translation is unused by this orientation guide; prismatic height
        # cannot change its rotation, and no absolute column pose is claimed.
        return self._display_torso_fk(waist, 0.), evidence

    def set_recognition_roi(self, value, *, observation):
        from .conveyor_recognition_roi import normalize_settings, save_settings
        if not isinstance(value, dict) or set(value) != {'roi', 'image_size', 'camera_serial', 'source_session'}:
            raise ValueError('识别区需要矩形、当前相机、尺寸和采集会话')
        settings = normalize_settings({key: value[key] for key in ('roi', 'image_size', 'camera_serial')})
        with self._action_lock:
            if self._height_blocks_arms() or self._column_blocks_arms() or (self.workflow is not None and self.workflow.snapshot()['busy']):
                return dict(accepted=False, reason='当前流程执行中，请停止或等待结束后修改识别区')
            current = observation.snapshot()
            if (current.get('current') is not True or value['source_session'] != current.get('source_session')
                    or value['camera_serial'] != current.get('camera_serial')
                    or value['image_size'] != [current.get('width'), current.get('height')]):
                raise ValueError('相机画面已过期或来源改变，请在当前画面重新框选')
            path = (self._hardware_config_path.with_name('conveyor_recognition_roi.json')
                    if self._hardware_config_path is not None else None)
            settings = save_settings(settings, path)
            observation.reset()
            if self.motion_preview is not None:
                self.motion_preview.snapshot(self.target_motion_settings, enabled=False)
            return dict(accepted=True, recognition_roi=settings, hardware_commands_sent=0)

    def set_scene_settings(self, value):
        settings = normalize_scene_settings(value)
        with self._action_lock:
            stage = self.workflow.snapshot() if self.workflow is not None else {}
            if (self._height_blocks_arms() or self._column_blocks_arms() or stage.get('busy')
                    or stage.get('stage') in ('prepared', 'returning_to_preaction', 'completed', 'holding', 'static_alignment_held')):
                return dict(accepted=False, reason='当前预动作或抓取姿态仍在使用旧场景；请先停止，再调整模型工位')
            if self._hardware_config_path is not None:
                config = json.loads(self._hardware_config_path.read_text())
                config['conveyor_scene_settings'] = settings
                temporary = self._hardware_config_path.with_suffix('.scene.tmp')
                temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
                temporary.replace(self._hardware_config_path)
            self.scene_settings = settings
            return dict(accepted=True, scene_settings=deepcopy(settings),
                        scene_baseline=deepcopy(self.scene_baseline), hardware_commands_sent=0)

    def start_grasp(self, grasp_control_mode=None, target_motion=None, *, sort_after_lift=False):
        if self.workflow is None:
            raise RuntimeError('真实抓取执行器尚未连接')
        with self._action_lock:
            if self._height_blocks_arms():
                return dict(accepted=False, reason='手部高度正在调整', workflow=self.workflow.snapshot())
            if self._column_blocks_arms():
                return dict(accepted=False, reason='立柱正在操作或停止未确认', workflow=self.workflow.snapshot())
            settings = self.target_motion_settings if target_motion is None else normalize_motion_settings(target_motion)
            return self.workflow.start_grasp(grasp_control_mode=grasp_control_mode, target_motion=settings,
                **({'sort_after_lift': True} if sort_after_lift else {}))

    def start_static_alignment(self, grasp_control_mode=None, target_motion=None, *,
                               operator_static_confirmed=False):
        if operator_static_confirmed is not True:
            raise ValueError('请本次明确确认传送带已在现场手动停稳、方块静止')
        settings = normalize_motion_settings(target_motion)
        if settings['mode'] != 'manual' or settings['manual_speed_cm_s'] != 0.:
            raise ValueError('静态对准需要手动速度为 0；仍需现场确认实物停稳')
        if self.workflow is None:
            raise RuntimeError('真实抓取执行器尚未连接')
        with self._action_lock:
            if self._height_blocks_arms():
                return dict(accepted=False, reason='手部高度正在调整', workflow=self.workflow.snapshot())
            if self._column_blocks_arms():
                return dict(accepted=False, reason='立柱正在操作或停止未确认', workflow=self.workflow.snapshot())
            return self.workflow.start_static_alignment(grasp_control_mode=grasp_control_mode,
                target_motion=settings, operator_static_confirmed=True)

    def stop(self):
        """Stop the real owner even if camera, planning or display is unavailable."""
        with self._action_lock:
            self._stop_generation += 1
            self._column_restore_pending = None
            if self.height_teaching is not None:
                self.height_teaching.stop()
            if self.workflow is not None:
                result = dict(accepted=True, release_pending=True, control_released=None,
                              workflow=self.workflow.stop())
                if self.column is not None:
                    result['column'] = self.column.stop()
                return result
            if self.column is not None:
                self.column.stop()
        result = self.board.request('/conveyor/stop', {})
        if self.column is not None:
            result['column'] = self.column.snapshot()
        return result

    def snapshot(self):
        evidence = {}
        observed = self.onsite_observations
        known_dimensions = all(observed[key] is not None for key in ('shoulder_gap_m', 'belt_top_height_m'))
        site_note = ('已按操作者确认的左臂与桌面间隙，进行现场看护调试。'
                     if observed['arm_table_clearance_operator_confirmed'] else
                     '已记录现场尺寸；操作者仅确认旋转不碰桌，完整路径尚未核验。'
                     if known_dimensions and observed['rotation_clearance_confirmed'] else
                     '已记录现场尺寸；旋转间隙及完整路径尚未核验。' if known_dimensions else
                     '现场尺寸记录不完整；完整路径尚未核验。')
        result = dict(connected=False, feedback_fresh=False, backend_state=None,
                      control_released=None, measured_stopped=None, lowstate_age=None,
                      measured_positions={}, lift_reference_m=self.lift_reference_m,
                      lift_reference_source=deepcopy(self.lift_reference_source),
                      onsite_observations=deepcopy(observed),
                      hardware_debug_request_received=self.hardware_debug_request_received,
                      lift_measured=False, geometry_confirmed=False, motion_execution_available=False,
                      hardware_commands_sent=0, execution_allowed=False,
                      baseline=deepcopy(self.baseline),
                      blockers=[site_note,
                                '仿真预检不下发真机动作；实测起点到示教起点尚待验证。'])
        result['grasp_bias_display'] = read_grasp_bias_display(self._hardware_config_path)
        workflow_at_read = self.workflow.snapshot() if self.workflow is not None else None
        start = self.clock()
        try:
            board = self.board.request('/state/live')
            elapsed = self.clock() - start
            age = board.get('lowstate_age')
            valid = (board.get('mode') == 'hardware' and board.get('hardware_enabled') is True
                     and type(age) in (int, float) and math.isfinite(age) and age >= 0
                     and math.isfinite(elapsed) and elapsed >= 0)
            if not valid:
                raise ValueError('真机状态格式或时间无效')
            age += elapsed
            fresh = board.get('feedback_fresh') is True and age <= LOWSTATE_MAX_AGE_S
            result.update(connected=True, feedback_fresh=fresh, lowstate_age=age)
            result['waist_feedback_history_available'] = board.get('waist_feedback_history_available') is True
            result['stop_status'] = deepcopy(board.get('stop_status'))
            result['stop_available'] = board.get('conveyor_stop_available') is True
            evidence['lowstate'] = dict(source='hardware', fresh=fresh, age_s=age,
                mode_machine=board.get('mode_machine'), mode_pr=board.get('mode_pr'),
                positions=deepcopy(board.get('positions')), velocities=deepcopy(board.get('velocities')))
            if fresh:
                if self.column is not None:
                    # Startup restoration and new actions share one reservation.
                    # The board read above must remain outside this short lock.
                    with self._action_lock:
                        self.column.observe_boot(board.get('board_clock_id'))
                        pending, self._column_restore_pending = self._column_restore_pending, None
                        if pending is not None:
                            source, saved = pending
                            try:
                                from .conveyor_joint_state import ConfiguredJointStateReader
                                height, current_source = ConfiguredJointStateReader(
                                    self.board, self._hardware_config_path)._reference()
                                if (height == self.lift_reference_m and current_source == source
                                        and self.column.restore_completed(saved, board.get('board_clock_id'))):
                                    self.lift_reference_source = deepcopy(source)
                            except (OSError, ValueError, KeyError, TypeError):
                                pass  # A revoked/changed reference cannot restore startup authority.
                        source = self.lift_reference_source
                        if source.get('boot_id') != board.get('board_clock_id'):
                            source['current_boot_verified'] = False
                        result['lift_reference_source'] = deepcopy(source)
                result.update({key: board.get(key) for key in ('backend_state', 'control_released', 'measured_stopped')})
                # Lift is a display reference/saved snapshot, not continuous feedback.
                result['measured_positions'] = {key: value for key, value in board.get('positions', {}).items() if key != 'lift'}
            else:
                result['blockers'].append('真机关节反馈已过期。')
        except Exception as exc:
            result['error'] = str(exc)
            result['blockers'].append('真机反馈不可用。')
        try:
            status = self.camera_status()
            current = status.get('last_result') or {}
            freshness = current.get('freshness') or {}
            preview = status.get('preview') or dict(freshness, sample_id=current.get('sample_id'))
            age = preview.get('receive_age_s')
            available = (status.get('state') == 'running' and preview.get('current_observation_valid') is True
                         and type(age) in (int, float) and math.isfinite(age) and 0 <= age <= 1
                         and isinstance(preview.get('sample_id'), str) and bool(preview['sample_id']))
            result['camera'] = dict(available=available, status=status.get('state', 'unavailable'),
                                    frame_age_s=age, sample_id=preview.get('sample_id') if available else None,
                                    total_age_known=False)
            analysis_age = freshness.get('receive_age_s')
            analysis_fresh = (status.get('state') == 'running' and freshness.get('current_observation_valid') is True
                              and type(analysis_age) in (int, float) and math.isfinite(analysis_age) and 0 <= analysis_age <= 1)
            result['green_belt'] = (deepcopy(current.get('green_belt')) if analysis_fresh and current.get('green_belt')
                                   else dict(status='unavailable', reason='等待新鲜 RGB-D 带面检测', execution_allowed=False))
            result['green_belt'].update(source_sample_id=current.get('sample_id'), receive_age_s=analysis_age)
        except Exception as exc:
            result['camera'] = dict(available=False, status='unavailable', frame_age_s=None, error=str(exc))
            result['green_belt'] = dict(status='unavailable', execution_allowed=False)
        # Current adapters provide display observations, not verified geometry,
        # complete LowState, capture-to-now age, grasp targets or hand contact.
        # Never promote simulation approval or green segmentation into evidence.
        result['protection'] = dict(
            policy=protection_summary(),
            first_step=evaluate_hardware_protection('preparing', evidence),
            second_step=evaluate_hardware_protection('tracking', evidence),
        )
        if self.preaction_status is not None:
            try:
                record = self.preaction_status()
                result['preaction_record'] = {key: record[key] for key in (
                    'stage', 'updated_at', 'completed', 'elapsed_s', 'error', 'motion_scope', 'preaction_mode',
                    'waist_motion_requested', 'waist_motion_completed',
                    'motion_goals_submitted', 'planned_goals', 'waist_target_rad',
                    'waist_measured_rad', 'holding_observation_pose',
                    'preaction_speed_scale', 'planned_duration_s') if key in record}
                if record:
                    result['preaction_record'].setdefault('preaction_speed_scale', 1.)
            except (OSError, ValueError, TypeError):
                result['preaction_record'] = None
        if self.workflow is not None:
            hold_loss_reason = None
            if result.get('feedback_fresh'):
                saved_boot = self.lift_reference_source.get('boot_id')
                if saved_boot and board.get('board_clock_id') and saved_boot != board['board_clock_id']:
                    hold_loss_reason = '机器人已重启，原预动作保持已失效；请重新核验立柱并完成第一步'
                elif result.get('backend_state') == 'RECOVERY_REQUIRED':
                    hold_loss_reason = '点动控制已中止并保持，需点击第一步恢复控制后再微调；实测高度仍可查看'
                elif result.get('backend_state') == 'DISARMED' or result.get('control_released') is True:
                    hold_loss_reason = '原预动作保持已结束，请重新完成第一步后再抓取'
            if hold_loss_reason is not None:
                with self._action_lock:
                    current_workflow = self.workflow.snapshot()
                    if (not self._height_blocks_arms() and not current_workflow.get('busy')
                            and current_workflow.get('stage') == 'prepared'
                            and workflow_at_read.get('stage') == 'prepared'
                            and current_workflow.get('request_id') == workflow_at_read.get('request_id')):
                        # The controller has ended its trajectory updates. Keep
                        # its writer untouched; revoke only stale web authority.
                        # A read started before a new preaction cannot revoke it.
                        self.workflow.invalidate_prepared(hold_loss_reason)
            result['workflow'] = self.workflow.snapshot()
            if hold_loss_reason is not None:
                # Cleanup/new preparation can change ownership during this
                # poll. Its already known invalid hold still cannot enable
                # grasp; the next fresh poll may confirm the new owner.
                result['workflow']['can_grasp'] = False
                if result['workflow'].get('stage') == 'prepared':
                    result['workflow']['message'] = hold_loss_reason
            if not result.get('feedback_fresh'):
                # A transient read outage does not erase a recoverable hold.
                # The executor also requires fresh state before submission.
                result['workflow']['can_grasp'] = False
                if result['workflow'].get('stage') == 'prepared':
                    result['workflow']['message'] = '等待新鲜机器人反馈，暂不能开始第二步；原预动作记录保留'
            result['motion_execution_available'] = True
            adapter = getattr(self.workflow, 'adapter', None)
            if adapter is not None and hasattr(adapter, 'execution_contract'):
                result['execution_contract'] = adapter.execution_contract()
            # Execution still starts only on an explicit POST. Stale generic
            # rehearsal blockers must not masquerade as this executor's result.
            result['blockers'] = ([result['workflow']['error']]
                                  if result['workflow'].get('error') else [])
        if self.inference_status is not None:
            result['inference_status'] = self.inference_status()
        result['target_motion_settings'] = deepcopy(self.target_motion_settings)
        result['scene_settings'] = deepcopy(self.scene_settings)
        result['scene_baseline'] = deepcopy(self.scene_baseline)
        if self.motion_preview is not None:
            wf = result.get('workflow') or {}
            observing = wf.get('stage') in ('prepared', 'countdown', 'waiting', 'waiting_target',
                'waiting_vision', 'waiting_network', 'inferring', 'inference_unavailable', 'planning_grasp')
            observing = observing and self.lift_reference_source.get('current_boot_verified') is True
            observing = observing and not (wf.get('busy') and (wf.get('telemetry') or {}).get('motion_preview'))
            settings = wf.get('target_motion') if wf.get('busy') and wf.get('target_motion') else self.target_motion_settings
            result['motion_preview'] = self.motion_preview.snapshot(settings, enabled=observing)
        result['column'] = (self.column.snapshot() if self.column is not None else
                           dict(available=False, busy=False, stage='unavailable', can_zero=False,
                                can_raise=False, zero_valid=False, current_boot_verified=False,
                                target_cm=15., message='真实立柱执行器尚未连接'))
        if self.column is not None and self.workflow is not None:
            workflow = result['workflow']
            if workflow.get('busy') or workflow.get('stage') in ('prepared', 'returning_to_preaction', 'static_alignment_held'):
                result['column'].update(can_zero=False, can_raise=False)
            if self._column_blocks_arms():
                workflow.update(can_prepare=False, can_grasp=False)
            elif self.lift_reference_source.get('current_boot_verified') is not True:
                workflow.update(can_prepare=False, can_grasp=False)
                if workflow.get('stage') == 'prepared':
                    workflow['message'] = '本次开机的立柱参考尚未核验，暂不能开始第二步'
        if self._height_blocks_arms():
            if 'workflow' in result:
                result['workflow'].update(can_prepare=False, can_grasp=False)
            result['column'].update(can_zero=False, can_raise=False)
        result['recording'] = self.recording_snapshot()
        return result

    def frame(self):
        # Revalidate freshness on every image request; never show a stopped
        # stream's last frame as a live observation.
        status = self.camera_status()
        current = status.get('last_result') or {}
        preview = status.get('preview') or dict(current.get('freshness') or {}, sample_id=current.get('sample_id'))
        age = preview.get('receive_age_s')
        if (status.get('state') != 'running' or preview.get('current_observation_valid') is not True
                or type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age <= 1
                or not isinstance(preview.get('sample_id'), str) or not preview['sample_id']):
            raise ValueError('真实相机尚未开始观察，或本帧已过期')
        return self.camera_image(preview['sample_id'])


def create_hardware_context(root, *, enable_execution=False, grasp_execution_mode=None,
                            baseline_config=None, baseline_source=None, resume_prepared=None):
    """Fixed local destinations only; no request can supply a URL or credential."""
    from .hardware_control import BoardHTTPClient
    root = Path(root)
    config = json.loads((root / 'config/hardware.json').read_text())
    reference_path = (root/'runs/hardware_baseline_20261026/waist_outward_preaction'
                      /'moveit_preaction_plan.json')
    scene_reference = (read_scene_baseline(json.loads(reference_path.read_text()))
                       if reference_path.is_file() else None)
    board = BoardHTTPClient(config['forwarded_url'], root / config['token_file'])
    opener = build_opener(ProxyHandler({}))
    def get(path):
        with opener.open('http://127.0.0.1:8773' + path, timeout=1.) as response:
            return response.read(4_000_000)
    def preaction_status():
        if workflow is not None and workflow.adapter.prepared is not None:
            return deepcopy(workflow.adapter.prepared)
        run = config.get('conveyor_preaction_run_dir')
        if not run:
            return {}
        return json.loads((root / run / 'real_first_step.json').read_text())
    def inference_status():
        if workflow is not None:
            status = workflow.adapter.inference_status()
            if status.get('state') != 'cold':
                return status
        path = root/'runs/hardware_baseline_20261026/grasp_chain_diagnostic/anygrasp_license_diagnosis.json'
        try:
            record = json.loads(path.read_text())
            return dict(backend='anygrasp', last_checked_unix_s=path.stat().st_mtime,
                        reason_code=record.get('reason_code'), message=record.get('user_message'),
                        observation_only=True)
        except (OSError, ValueError):
            return dict(backend='anygrasp', message='等待本次 AnyGrasp 推理检查', observation_only=True)
    workflow = None
    column_runner = None
    if enable_execution:
        from .conveyor_hardware_adapter import RealHardwareAdapter
        from .conveyor_hardware_workflow import HardwareWorkflow
        from .conveyor_motion_preview import MotionPreview
        workflow = HardwareWorkflow(RealHardwareAdapter(root, board, execution_mode=grasp_execution_mode))
        from .conveyor_column import SSHColumnRunner
        column_runner = SSHColumnRunner(root, config['board'])
    context = HardwareContext(board, lambda: json.loads(get('/api/live/status')),
                           lambda sample: get('/api/live/preview.jpg'),
                           lift_reference_m=config.get('lift_reference_m'),
                           lift_reference_source=config.get('lift_reference_source'),
                           onsite_observations=config.get('onsite_observations'),
                           workflow=workflow,
                           target_motion_settings=config.get('conveyor_target_motion', dict(mode='manual', manual_speed_cm_s=4.)),
                           motion_preview=MotionPreview(root, board) if enable_execution else None,
                           scene_settings=config.get('conveyor_scene_settings'),
                           scene_baseline=scene_reference,
                           column_runner=column_runner, hardware_config_path=root/'config/hardware.json',
                           baseline=dict(label='本页已加载仿真基线', source=baseline_source,
                               **{key: (baseline_config or {}).get(key) for key in (
                                   'shoulder_gap_m', 'column_raise_m', 'mode', 'waist_speed_scale',
                                   'motion_speed_scale', 'belt_height_offset_m')}),
                           inference_status=inference_status,
                           preaction_status=preaction_status,
                           hardware_debug_request_received=config.get('hardware_debug_request_received'))
    if enable_execution:
        from .conveyor_height_teaching import HeightTeaching
        context.height_teaching = HeightTeaching(root, board, lambda: workflow.adapter.prepared)
    if resume_prepared is not None:
        if workflow is None:
            raise ValueError('恢复预动作需要真机工作流')
        from .conveyor_prepared_restore import load_prepared_restore
        started = time.monotonic()
        live = board.request('/state/live')
        record = load_prepared_restore(resume_prepared, live, config,
                                       round_trip_s=time.monotonic()-started)
        workflow.restore_prepared(record)
    if enable_execution:
        from .conveyor_recording import create_recorder
        try:
            context.recorder = create_recorder(root, context)
            workflow.recorder = context.recorder
        except (OSError, RuntimeError, ValueError) as exc:
            context.recorder_error = '轨迹记录未启动：'+str(exc)
    return context
