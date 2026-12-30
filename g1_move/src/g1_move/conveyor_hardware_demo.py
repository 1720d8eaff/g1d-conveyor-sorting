"""Isolated presentation backend for the production hardware workbench.

No board, SSH, camera service, serial device, model checkpoint or robot config is
loaded. All states and images are synthetic. This is a UI demo, not a physics or
hardware acceptance test. Elapsed time advances the explicitly selected action.
"""
from copy import deepcopy
import io
import threading
import time

import numpy as np
from PIL import Image, ImageDraw

from .conveyor_prediction_display import build_display_predictions, build_motion_preview
from .conveyor_target_motion import ConveyorMotionHistory, normalize_motion_settings
from .conveyor_hardware_scene import normalize_scene_settings


class DemoWorkbench:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.origin = clock()
        self.lock = threading.RLock()
        self.action = None
        self.started = self.origin
        self.stage = 'idle'
        self.height = 0.
        self.attempt = 0
        self.preaction_mode = None
        self.grasp_control_mode = 'coordinated'
        self.target_motion_settings = dict(mode='manual', manual_speed_cm_s=4.)
        self.grasp_bias_settings = dict(frame_id='AGV_link', base_left_m=.018508936054766653,
                                       base_forward_m=-.04548715328069976)
        self.scene_baseline = dict(shoulder_gap_m=.23, lateral_offset_m=0.,
                                   belt_height_adjust_m=0., belt_top_world_m=.82,
                                   belt_top_agv_m=.709)
        self.scene_settings = dict(shoulder_gap_m=.23, lateral_offset_m=0.,
                                   belt_height_adjust_m=0.)
        self.target_motion = None
        self.result = None
        self.released = True
        self.message = '离线演示已就绪。先点升柱，再选择第一步。'

    def _advance(self):
        elapsed = self.clock()-self.started
        if self.action == 'column' and elapsed >= 2:
            self.height, self.action = .15, None
            self.message = '演示立柱已到绝对 15 cm，重复点击不累加。'
        elif self.action == 'preaction':
            if elapsed >= 3:
                self.stage, self.action = 'prepared', None
                self.message = '演示预张手与预动作完成并保持，绿色带面已找到。可点第二步。'
            elif elapsed < 1:
                self.stage, self.message = 'preopening', '演示第一步先按 5 cm 方块预张手。'
            else:
                self.stage, self.message = 'executing_preaction', '演示正在执行所选预动作。'
        elif self.action == 'grasp':
            stages = [(0, 'countdown'), (2, 'confirming_target'), (3, 'inferring'),
                      (4, 'planning_grasp'), (5, 'rechecking_intercept')]
            stages += ([(6, 'returning'), (9, 'prepared')] if self.attempt % 2
                       else [(6, 'descending'), (8, 'closing'), (9, 'lifting'), (11, 'holding'), (12, 'completed')])
            self.stage = next(stage for stamp, stage in reversed(stages) if elapsed >= stamp)
            if self.stage == 'prepared':
                self.action = None
                self.result = dict(status='planning_failure_recovered', completed=False,
                                   planning_failure_reason='演示：接近阶段未找到满足约束的下一步',
                                   recovery=dict(returned_to_preaction=True), control_released=False)
                self.message = '演示：已返回预动作并保持。重新点击第二步可看闭手和抬升。'
            elif self.stage == 'completed':
                self.action = None
                self.result = dict(status='demo_completed', completed=True, physical_grasp_verified=False)
                self.message = '演示流程结束：已展示闭手、抬升 5 cm 与保持；不代表实体抓持验证。'
            elif self.stage == 'returning':
                self.message = '演示：规划未完成，保持原控制并沿已检查路径返回预动作。'
            else:
                self.message = '演示流程运行中；第二步内部连续执行，无需再次点击批准。'

    def _begin(self, action):
        self._advance()
        if self.action is not None:
            raise ValueError('演示已有操作进行中')
        self.action, self.started, self.result = action, self.clock(), None

    def start_column_raise15(self):
        with self.lock:
            if self.stage in ('prepared', 'completed'):
                raise ValueError('请先停止保持，再调整立柱')
            self._begin('column')
            self.message = '演示立柱正在升至绝对 15 cm。'
            return dict(accepted=True, column=self.snapshot()['column'])

    def start_column_zero(self, *, confirmed_mechanical_bottom=False):
        with self.lock:
            if confirmed_mechanical_bottom is not True:
                raise ValueError('需要操作者确认机械最低点')
            if self.action or not self.released:
                raise ValueError('请先停止当前操作')
            self.height = 0.
            return dict(accepted=True, column=self.snapshot()['column'])

    def start_preaction(self, preaction_mode='with_waist', *, auto_grasp=None):
        if auto_grasp is not None:
            raise ValueError('演示模式不支持自动衔接')
        with self.lock:
            self._advance()
            if abs(self.height-.15) > .002:
                raise ValueError('请先将演示立柱升至绝对 15 cm')
            if preaction_mode not in ('with_waist', 'without_waist'):
                raise ValueError('无效预动作版本')
            self._begin('preaction')
            self.preaction_mode, self.stage, self.released = preaction_mode, 'preparing', False
            self.message = '演示正在执行所选预动作。'
            return dict(accepted=True, workflow=self.snapshot()['workflow'])

    def set_motion_settings(self, value):
        settings = normalize_motion_settings(value)
        with self.lock:
            self._advance()
            if self.action is not None:
                return dict(accepted=False, reason='演示流程执行中，速度设置在本轮结束后修改')
            self.target_motion_settings = settings
            return dict(accepted=True, target_motion_settings=deepcopy(settings))

    def set_grasp_bias_settings(self, value):
        from .conveyor_display_parameters import normalize_grasp_bias_settings
        settings = normalize_grasp_bias_settings(value)
        with self.lock:
            self._advance()
            if self.action is not None:
                return dict(accepted=False, reason='演示流程执行中，请等待结束')
            self.grasp_bias_settings = settings
            return dict(accepted=True, grasp_bias_display=self.snapshot()['grasp_bias_display'], hardware_commands_sent=0)

    def start_grasp(self, grasp_control_mode=None, target_motion=None):
        settings = normalize_motion_settings(self.target_motion_settings if target_motion is None else target_motion)
        with self.lock:
            self._advance()
            if self.stage != 'prepared':
                raise ValueError('先完成预动作')
            if grasp_control_mode not in (None, 'coordinated', 'fixed'):
                raise ValueError('无效第二步模式')
            self._begin('grasp')
            self.grasp_control_mode = grasp_control_mode or 'coordinated'
            self.target_motion = settings
            self.attempt += 1
            self.stage = 'countdown'
            return dict(accepted=True, workflow=self.snapshot()['workflow'])

    def stop(self):
        with self.lock:
            self.action, self.stage, self.released = None, 'stopped', True
            self.message = '演示操作已停止；没有发送任何设备命令。'
            return dict(accepted=True, control_released=True, workflow=self.snapshot()['workflow'])

    def set_scene_settings(self, value):
        settings = normalize_scene_settings(value)
        with self.lock:
            self._advance()
            if self.action is not None or self.stage in ('prepared', 'completed', 'holding'):
                return dict(accepted=False, reason='先停止当前演示流程，再调整模型工位')
            self.scene_settings = settings
            return dict(accepted=True, scene_settings=deepcopy(settings),
                        scene_baseline=deepcopy(self.scene_baseline), hardware_commands_sent=0)

    def _visual(self):
        seq = int((self.clock()-self.origin)/2)
        now = 100.+seq*2
        center = np.array([.43, .10-.02*(seq % 12), -.35])
        history = ConveyorMotionHistory(motion_settings=self.target_motion if self.action == 'grasp'
            else self.target_motion_settings)
        for dt in np.linspace(-2, 0, 21):
            history.observe(now+dt, center+np.array([0, -.02*dt, 0]))
        sample = f'demo:{seq}'
        forecast = build_display_predictions(history, now_s=now, T_fixed_display=np.eye(4),
                                              source_seq=seq, source_sample_id=sample)
        telemetry = dict(source_session='isolated_workbench_demo', sample_id=sample, source_seq=seq,
                         frame_id='torso_link', target_position_m=center.tolist(),
                         predicted_position_m=(center+[0, -.004, 0]).tolist(),
                         tcp_position_m=(center+[.04, .02, .08]).tolist(), display_predictions=forecast)
        telemetry['motion_preview'] = build_motion_preview(history,now_s=now,T_fixed_display=np.eye(4),
            source_seq=seq,source_sample_id=sample,source_session='isolated_workbench_demo')
        manual = (self.target_motion or self.target_motion_settings)['manual_speed_cm_s']
        if self.action == 'grasp' or self.stage == 'completed':
            telemetry['predictive_confirmation'] = dict(observation_count=3, observation_span_s=.4,
                                                         reason='confirmed', ready=True)
            telemetry['intercept'] = dict(planned_center_m=(center+[0., -manual/100.*5., 0.]).tolist(),
                predicted_center_m=(center+[0., -manual/100.*5., 0.]).tolist(), arrival_board_s=now+5.,
                manual_speed_cm_s=manual, visual_speed_cm_s=2., ready=True, reason='ready')
        if self.stage == 'returning':
            telemetry['recovery'] = dict(reason='演示：局部规划未找到可行下一步')
        return telemetry, center

    def snapshot(self):
        with self.lock:
            self._advance()
            busy = self.action is not None
            telemetry, _ = self._visual()
            workflow = dict(stage=self.stage, busy=busy, message=self.message, error=None,
                            can_prepare=(not busy and abs(self.height-.15) <= .002
                                         and self.stage in ('idle', 'stopped', 'completed')),
                            can_grasp=not busy and self.stage == 'prepared', result=deepcopy(self.result),
                            preaction_mode=self.preaction_mode, grasp_control_mode=self.grasp_control_mode,
                            target_motion=deepcopy(self.target_motion),
                            default_grasp_control_mode='coordinated', telemetry=telemetry,
                            countdown_remaining_s=max(0, 2-(self.clock()-self.started)) if self.stage == 'countdown' else None)
            column = dict(available=True, busy=self.action == 'column', stage='raising' if self.action == 'column' else 'ready',
                          can_raise=not busy and self.released, can_zero=not busy and self.released,
                          zero_valid=True, current_boot_verified=True, height_m=self.height, target_cm=15,
                          message='演示立柱升高中。' if self.action == 'column' else '演示零位已记录，可升至 15 cm。', error=None)
            return dict(demo_mode=True, hardware_commands_sent=0, physical_grasp_verified=False,
                        grasp_bias_display=dict(available=True, shared_across_belt_speeds=True,
                            **self.grasp_bias_settings, legacy_xy_offsets_applied=False,
                            camera_right_m=.02, robot_left_m=.048, robot_forward_m=-.02,
                            upward_m=.02, upward_superseded=True, fixed_tcp_z_m=.815,
                            height_mode='fixed_tcp_z', source='synthetic_demo', scope='next_grasp_configuration'),
                        target_motion_settings=deepcopy(self.target_motion_settings),
                        scene_settings=deepcopy(self.scene_settings),
                        scene_baseline=deepcopy(self.scene_baseline),
                        motion_preview=telemetry['motion_preview'],
                        connected=True, feedback_fresh=True, lowstate_age=.025,
                        backend_state='DEMO HOLD' if not self.released else 'DEMO IDLE',
                        control_released=self.released, measured_stopped=not busy, workflow=workflow, column=column,
                        lift_reference_m=self.height, lift_reference_source=dict(kind='column_motion_result_snapshot'),
                        camera=dict(available=True, frame_age_s=.08, status='running'), green_belt=dict(status='detected'),
                        blockers=[], baseline=dict(label='演示几何', shoulder_gap_m=.23, column_raise_m=.15),
                        onsite_observations=dict(source='operator_measurement', shoulder_gap_m=.23, belt_top_height_m=.82,
                                                 arm_table_clearance_operator_confirmed=True),
                        measured_positions=dict(torso_Joint=-.35 if self.preaction_mode == 'with_waist' else 0.),
                        execution_contract=dict(execution_mode='predictive_topdown', grasp_mapping='taught_reference_se3',
                                                arm_speed_rad_s=.75, waist_speed_rad_s=.75),
                        inference_status=dict(message='离线演示不加载网络，不进行真实推理。'))

    def observation_snapshot(self):
        with self.lock:
            telemetry, center = self._visual()
            points = [[x, y, -.375] for x in np.linspace(.25, .62, 24) for y in np.linspace(-.35, .28, 36)]
            cluster = [(center+[x, y, z]).tolist() for x in (-.025, 0, .025)
                       for y in (-.025, 0, .025) for z in (-.025, 0, .025)]
            return dict(available=True, current=True, source='synthetic_demo', source_session=telemetry['source_session'],
                        sample_id=telemetry['sample_id'], source_seq=telemetry['source_seq'], receive_age_s=.04,
                        width=800, height=450, camera_serial='demo-camera',
                        coordinate_axes=dict(available=True, sample_id=telemetry['sample_id'], camera_serial='demo-camera',
                            projection_frame='camera_optical_frame', torso_frame='torso_link', torso_available=True,
                            base_frame='AGV_link', base_available=True,
                            rotation_camera_from_base=[[0., -1., 0.], [-.6, 0., -.8], [.8, 0., -.6]],
                            rotation_camera_from_torso=[[0., -1., 0.], [-.6, 0., -.8], [.8, 0., -.6]],
                            calibration_status='synthetic_demo', display_only=True, direction_guide=True, reason='ready'),
                        processing_ms=8, image_url='/hardware-observation.jpg?id='+telemetry['sample_id'],
                        geometry=dict(frame='torso_link', points=points, colors=[[.10, .55, .35]]*len(points),
                                      clusters=[dict(id='cube', points=cluster)]),
                        localizations=[dict(id='yellow_cube', track_id='demo-cube', center_torso_m=center.tolist())],
                        coordinate_warning='合成示意数据；不是相机实拍或定位精度证明。')

    def image(self, sample_id):
        try:
            prefix, sequence = sample_id.split(':')
            seq = int(sequence)
            if prefix != 'demo' or seq < 0:
                raise ValueError
        except (ValueError, AttributeError):
            raise ValueError('无效的演示帧号') from None
        image = Image.new('RGB', (800, 450), '#172625')
        draw = ImageDraw.Draw(image)
        draw.rectangle((35, 90, 765, 370), fill='#8c9a99')
        draw.rectangle((50, 110, 750, 350), fill='#17664d')
        for x in range(65, 750, 45):
            draw.line((x, 110, x+55, 350), fill='#20765c', width=2)
        cx = 225+(seq % 12)*24
        draw.polygon([(cx, 205), (cx+55, 194), (cx+77, 220), (cx+20, 233)], fill='#ffdb67')
        draw.polygon([(cx, 205), (cx+20, 233), (cx+20, 288), (cx, 261)], fill='#bd842d')
        draw.polygon([(cx+20, 233), (cx+77, 220), (cx+77, 275), (cx+20, 288)], fill='#e6b347')
        draw.rectangle((cx-8, 185, cx+86, 299), outline='#94f2d6', width=2)
        draw.text((24, 20), 'OFFLINE DEMO - SYNTHETIC CAMERA / NO ROBOT CONNECTION', fill='#f6dfad')
        draw.text((24, 410), f'RGB + POINT CLOUD: demo:{seq}   |   GREEN BELT / YELLOW CUBE', fill='#d2e4df')
        buffer = io.BytesIO()
        image.save(buffer, 'JPEG', quality=90)
        return buffer.getvalue()

    def frame(self):
        return self.image(self._visual()[0]['sample_id'])


class DemoObservation:
    def __init__(self, workbench):
        self.workbench = workbench

    def snapshot(self):
        return self.workbench.observation_snapshot()

    def image(self, sample_id):
        return self.workbench.image(sample_id)


class DemoRuntime:
    """Unavailable simulation endpoints cannot fall through to hardware."""
    def snapshot(self):
        return dict(demo_mode=True, status='demo', hardware_enabled=False)

    def command(self, payload):
        raise ValueError('离线工作台演示请使用 /hardware 两步流程')

    camera = command

    def frame(self):
        return None

    vision_frame = frame
    algorithm_view = snapshot
    report = snapshot
    diagnostics = snapshot

    def report_csv(self):
        return b'demo_mode,hardware_commands_sent\ntrue,0\n'
