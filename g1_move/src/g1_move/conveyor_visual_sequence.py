"""Camera-gated conveyor experiment with an independent arrival clock.

The environment owns object spawning and contact physics. Target estimates use
timestamped rendered RGB-D observations; known hand kinematics explain expected
self-occlusion for bounded continuation near the target. Ground truth remains available
in explicitly labelled diagnostics and contact-outcome evaluation, never as an
arm/waist tracking target or belt-speed feedforward.
"""
import copy
import math

import numpy as np

from .conveyor_contact_sequence import ContactConveyorSequence
from .conveyor_sequence import DT, evaluate_collision_policy
from .conveyor_sim import motion_speed_limits
from .conveyor_vision import ConveyorVision
from .conveyor_occlusion import OcclusionPredictor
from .conveyor_spawn import SpawnSampler
from .conveyor_real_preaction import fixed_belt_look_targets


VISUAL_DEFAULTS = dict(observation_side='left', arrival_delay_s=12., automatic_spawn=True,
                       occlusion_prediction_max_s=20., spawn_mode='fixed_legacy', sensor_profile='ideal',
                       cube_color='yellow')


class VisualConveyorSequence(ContactConveyorSequence):
    def __init__(self, root, config=None, *, vision_factory=None, scene_factory=None):
        self.vision = None
        self._visual_ready = False
        self._visual_config = dict(VISUAL_DEFAULTS)
        base, visual = self._split_config(config)
        self._visual_config = visual
        super().__init__(root, base, scene_factory=scene_factory)
        self.vision = (vision_factory or ConveyorVision)(self.model, self.data)
        self._park_unspawned_object()
        if hasattr(self.vision, 'set_sensor_profile'):
            self.vision.set_sensor_profile(self.config['sensor_profile'])
        self.vision.reset()

    def _split_config(self, config):
        if config is not None and not isinstance(config, dict):
            raise ValueError('Configuration must be an object')
        base = dict(config or {})
        visual = {**self._visual_config}
        for key in VISUAL_DEFAULTS:
            if key in base:
                visual[key] = base.pop(key)
        if visual['observation_side'] not in ('left', 'right', 'scan'):
            raise ValueError('observation_side must be left, right or scan')
        delay = visual['arrival_delay_s']
        if isinstance(delay, bool) or not isinstance(delay, (int, float)) or not math.isfinite(delay) or not 0 <= delay <= 120:
            raise ValueError('arrival_delay_s must be between 0 and 120 seconds')
        if not isinstance(visual['automatic_spawn'], bool):
            raise ValueError('automatic_spawn must be a boolean')
        if visual['spawn_mode'] not in SpawnSampler.MODES:
            raise ValueError('spawn_mode must be random_left or fixed_legacy')
        if visual['sensor_profile'] not in ('ideal', 'stereo_mild', 'reflection_stress'):
            raise ValueError('Unknown simulated depth sensor profile')
        if visual['cube_color'] not in ('yellow', 'green'):
            raise ValueError('cube_color must be yellow or green')
        lane = base.get('lane_offset_m', getattr(self, 'config', {}).get('lane_offset_m', 0.))
        if visual['spawn_mode'] == 'random_left' and (isinstance(lane, bool)
                or not isinstance(lane, (int, float)) or not math.isfinite(lane) or abs(lane) > .03+1e-9):
            raise ValueError('随机投放的横向中心须在 ±3 cm 内，给 ±4 cm 随机偏移和方块边缘留空间')
        horizon = visual['occlusion_prediction_max_s']
        if isinstance(horizon, bool) or not isinstance(horizon, (int, float)):
            raise ValueError('occlusion_prediction_max_s must be a number')
        OcclusionPredictor(horizon)  # Validate before mutating the live episode.
        return base, visual

    def reset(self, config=None):
        base, visual = self._split_config(config)
        previous_ready = self._visual_ready
        self._visual_ready = False
        try:
            super().reset(base)
        except Exception:
            self._visual_ready = previous_ready
            raise
        self._visual_config = visual
        self.config.update(visual)
        self._spawned = False
        self._spawn_time_s = None
        self._entry_position = self.core.cube.copy() if visual['spawn_mode'] == 'fixed_legacy' else None
        self._spawn_sampler = SpawnSampler(self.core.geometry, mode=visual['spawn_mode'],
            lateral_center_m=self.config['lane_offset_m'], legacy_direction=self.config['direction'])
        self._spawn_placement = None
        self._preparation_completed_s = None
        if visual['spawn_mode'] == 'random_left':
            self.spawn.update(entry_side='robot_left', position_world_m=None,
                              center_longitudinal_m=None, center_clearance_from_belt_end_m=None,
                              passage_duration_s=None)
        self._observation_ready = False
        self._look_targets = []
        self._look_index = 0
        self._look_target = 0.
        self._look_requested = 0.
        self._look_limited = False
        self._scan_dwell = 0.
        self._measurement = None
        self._locked_object_color = 'unknown'
        self._occlusion_predictor = OcclusionPredictor(visual['occlusion_prediction_max_s'])
        self._perception_source = 'none'
        self._visual_recovery = None
        self._camera_fault = None
        self._gate_reason = 'preparation_not_complete'
        self._tracking_duration = 60.
        self.planned_duration_s = max(90., visual['arrival_delay_s'] + 75.)
        self.max_episode_steps = int(math.ceil(self.planned_duration_s / DT))
        self.core.target = self.data.site_xpos[self.core.site].copy()
        self.spawn['visible_after'] = ('After preparation and environment timer/manual injection; position drawn only on spawn'
                                      if visual['spawn_mode'] == 'random_left' else 'Legacy independent timer/manual injection')
        self.events.clear()
        self._event_id = 0
        self._emit('info', 'visual_episode_reset',
                   '预动作后转腰观察；物体由环境投放，机器人须从相机连续确认目标后才开放第二步。')
        if self.hand_bridge is not None:
            self._park_unspawned_object()
        if self.vision is not None:
            if hasattr(self.vision, 'set_sensor_profile'):
                self.vision.set_sensor_profile(visual['sensor_profile'])
            self.vision.reset()
        self._visual_ready = True
        self._sync_visuals()
        return self.snapshot()

    def _park_unspawned_object(self):
        """Exclude the not-yet-arrived free body from the simulated workplace."""
        physics = self.hand_bridge.physics
        body = physics.model.body('cube').id
        joint = int(physics.model.body_jntadr[body])
        address = int(physics.model.jnt_qposadr[joint])
        physics.data.qpos[address:address+3] = [10., 10., -10.]
        physics.model.body_gravcomp[body] = 1.
        from .control_model import mujoco
        mujoco.mj_forward(physics.model, physics.data)
        self.hand_bridge.state = physics.snapshot()
        self.hand_bridge._feedback(self.time_s)
        self.cube_visible = False

    def spawn_object(self):
        if self._closed or self.status in ('blocked', 'finished'):
            raise ValueError('Reset the episode before injecting an object')
        if self._spawned:
            raise ValueError('This episode already has an object; reset for another arrival')
        if self.config['spawn_mode'] == 'random_left':
            if self._preparation_completed_s is None:
                raise ValueError('随机物体只能在第一步示教准备完成后投放')
            self._spawn_placement = self._spawn_sampler.sample(preparation_complete=True)
            self._entry_position = np.asarray(self._spawn_placement['position_world_m'])
            self.spawn.update(entry_side=self._spawn_placement['entry_side'],
                position_world_m=self._spawn_placement['position_world_m'],
                center_longitudinal_m=self._spawn_placement['center_longitudinal_m'])
        self._spawned = True
        self._spawn_time_s = self.time_s
        self.core.cube = self._entry_position.copy()
        # Reset the free-body world at the independent arrival event, not at
        # approval or visual detection. This also restores normal gravity.
        self._reset_contact()
        self.cube_visible = True
        self._sync_visuals()
        self._emit('info', 'environment_object_spawned',
                   '环境中已投放物体；机器人仍须从相机图像自行发现。',
                   {'environment_clock_s': self.time_s})
        return self.snapshot()

    def _sync_visuals(self):
        super()._sync_visuals()
        # Environment-only appearance. The detector reads rendered RGB-D and
        # receives no configured cube_color or simulator object identity.
        colors = {'yellow': (.95, .80, .08), 'green': (.10, .85, .10)}
        self.model.geom('conveyor_conveyor_cube').rgba[:3] = colors[
            self.config.get('cube_color', self._visual_config['cube_color'])]
        # This marker is a planner visualization, never part of sensor input.
        self.model.geom('conveyor_target').group = 3
        self.model.geom('conveyor_target').rgba[3] = 0.

    def _await_tracking_approval(self):
        # The inherited taught path finishes here. Looking is a predefined
        # search action; it does not use object existence, timing or position.
        self._preparation_completed_s = self.time_s
        self._look_targets = self._static_look_targets()
        self._look_index = 0
        self._select_look_target()
        self.stage = 'orienting'
        self._emit('info', 'observation_turn_started', '示教准备完成，按观察设置转腰看向固定带端。',
                   {'side': self.config['observation_side'], 'waist_target_rad': self._look_target})

    def _static_look_targets(self):
        c = self.core
        current = self.data.qpos.copy()
        result = []
        geometry = dict(c.geometry, belt_center_m=c.belt_center,
                        belt_long_axis_world=c.long_axis, initial_torso_position_m=c.initial_torso_origin)
        targets = fixed_belt_look_targets(geometry, observation_side=self.config['observation_side'],
            spawn_mode=self.config['spawn_mode'], public_spawn_config=self._spawn_sampler.public_config())
        for target in targets:
            requested = target['requested_yaw_rad']
            desired = float(np.clip(requested, c.waist_min, c.waist_max))
            origin = float(current[c.waist_qpos])
            safe = origin
            count = max(1, int(math.ceil(abs(desired-origin) / .01)))
            for angle in np.linspace(origin, desired, count+1)[1:]:
                self.data.qpos[c.waist_qpos] = angle
                c._forward()
                if evaluate_collision_policy(self._check_collisions(), self.baseline)['motion_blocked']:
                    # Keep the existing 2 mm mesh and proxy policy. A head
                    # camera's field of view may see beyond the safe yaw.
                    safe -= math.copysign(min(.02, abs(safe-origin)), desired-origin)
                    break
                safe = float(angle)
            result.append((safe, requested))
            self.data.qpos[:] = current
            c._forward()
        return result

    def _select_look_target(self):
        self._look_target, self._look_requested = self._look_targets[self._look_index]
        self._look_limited = abs(self._look_target-self._look_requested) > .025

    def _orient(self):
        c = self.core
        previous = self.data.qpos.copy()
        speed = motion_speed_limits(self.config)[1]
        delta = self._look_target - self.data.qpos[c.waist_qpos]
        self.data.qpos[c.waist_qpos] += float(np.clip(delta, -speed*DT, speed*DT))
        if not self._check_step(previous):
            return
        if abs(self._look_target-self.data.qpos[c.waist_qpos]) < 1e-8:
            self._observation_ready = True
            self.stage = 'watching'
            self._scan_dwell = 0.
            self._emit('info', 'observation_pose_ready', '观察姿态到位，等待相机确认目标。',
                       {'requested_yaw_rad': self._look_requested, 'safe_yaw_rad': self._look_target,
                        'limited_by_existing_collision_policy': self._look_limited})

    def _read_observation(self):
        if getattr(self, '_camera_fault', None) is not None:
            return None
        observation = self.vision.observation(self.time_s) if self.vision is not None else None
        if not observation or observation.get('valid') is False:
            return None
        try:
            position = np.array(observation['position_m'], dtype=float)
            velocity = np.array(observation['velocity_m_s'], dtype=float)
            captured = float(observation['capture_time_s'])
            available = float(observation['available_time_s'])
            if (position.shape != (3,) or velocity.shape != (3,) or
                    not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)) or
                    not math.isfinite(captured) or not math.isfinite(available) or
                    not captured <= available <= self.time_s+1e-9 or
                    not -.000001 <= self.time_s-captured <= .30+1e-9 or
                    np.linalg.norm(velocity) > 1.):
                return None
        except (KeyError, ValueError, TypeError):
            return None
        object_color = observation.get('object_color', 'unknown')
        if object_color not in ('yellow', 'green', 'unknown'):
            return None
        return {**observation, 'position_m': position.tolist(), 'velocity_m_s': velocity.tolist(),
                'object_color': object_color,
                'age_s': max(0., self.time_s-captured)}

    def _offer_approval(self):
        self.stage = self.status = 'awaiting_approval'
        self.approval = dict(required=True, pending=True, approved=False)
        self._gate_reason = 'camera_confirmed_awaiting_approval'
        self._emit('info', 'camera_confirmed',
                   '相机窗口已连续确认物体，暂停仿真。批准第二步后才跟踪抓取。',
                   {'capture_time_s': self._measurement['capture_time_s']})

    def approve_tracking(self):
        if self._closed or self.status != 'awaiting_approval' or not self.approval['pending']:
            raise ValueError('Second step requires a confirmed camera observation first')
        observation = self._read_observation()
        if observation is None or not observation.get('track_confirmed'):
            raise ValueError('The camera observation is missing or stale; resume observation first')
        self._locked_object_color = observation['object_color']
        lock_color = getattr(self.vision, 'lock_target_color', None)
        if lock_color is not None and self._locked_object_color in ('yellow', 'green'):
            lock_color(self._locked_object_color)
        self._measurement = observation
        self.approval = dict(required=True, pending=False, approved=True)
        self.status = 'running'
        self._begin_tracking()
        self._gate_reason = 'confirmed_visual_track'
        self._emit('info', 'visual_tracking_approved', '第二步已批准；目标坐标和速度仅来自相机观测。')
        return self.snapshot()

    def _tracking_observation(self):
        if self._measurement is None or not (self._measurement.get('track_confirmed')
                                              or self._measurement.get('control_valid')):
            raise RuntimeError('No admitted visual measurement or bounded prediction for motion')
        velocity = np.array(self._measurement['velocity_m_s'])
        position = np.array(self._measurement['position_m']) + velocity*self._measurement['age_s']
        return position, velocity

    def _tracking_timeout(self):
        return 60.  # Controller budget independent of hidden environment speed.

    def _alignment_relative_speed(self):
        # Before finger closure there is no tactile object-velocity sensor.
        # Use the image estimate and measured TCP motion, never free-body truth.
        return float(np.linalg.norm(np.array(self._measurement['velocity_m_s'])-self._tcp_velocity))

    def _lift_height_correction(self):
        # Keep the contact-driven grasp and proprioceptive lift reference, but
        # do not reuse the evaluator's actual cube height as control feedback.
        return 0.

    def _idle_physics(self):
        state = self.hand_bridge.step(DT, now_s=self.time_s, **self._palm_pose(), belt_velocity=self._belt_velocity())
        self._apply_physics(state)
        report = evaluate_collision_policy(self._check_collisions(), self.baseline)
        self.collision = report
        if report['motion_blocked']:
            self.status, self.terminal_reason = 'blocked', 'blocked'
            self.block_reason = 'Idle/contact hand pose violates the existing collision policy'

    def _vision_lost(self):
        self._perception_source = 'none'
        # Approval covers the whole second step. Loss of sensing suspends
        # motion, not the user's authorization; faults/reset still end it.
        if self.stage == 'vision_lost':
            return
        predictor = getattr(self, '_occlusion_predictor', None)
        self._visual_recovery = dict(started_s=self.time_s,
            anchor=copy.deepcopy(predictor.anchor) if predictor else None)
        self.approval = dict(required=True, pending=False, approved=self.approval['approved'])
        self.stage = 'vision_lost'
        self._gate_reason = 'visual_observation_missing_or_stale'
        self.gate.reset()
        if self._closing and not self._captured:
            self.hand_bridge.command(False)
            self._closing = False
        if not self._captured:
            # A previous partial closure must not bypass the fresh alignment
            # gate after reacquisition. First finish reopening the fingers.
            self._closure_guard.closing = False
            self._closure_guard.rearming = True
            self._closure_guard.elapsed_s = self._closure_guard.lost_s = 0.
        self._emit('warning', 'visual_track_lost',
                   '第二步暂缓：视觉/遮挡预测不能继续，停止跟随；同一目标重新确认后自动继续。',
                   getattr(self, '_occlusion_predictor', None).snapshot()
                   if getattr(self, '_occlusion_predictor', None) else {})

    def _recover_visual_observation(self, observation):
        recovery = self._visual_recovery
        if not recovery:
            return None
        if self.time_s-recovery['started_s'] > self.config['occlusion_prediction_max_s']:
            self.status, self.terminal_reason = 'finished', 'visual_recovery_timeout'
            self._gate_reason = 'visual_recovery_timeout'
            self.approval['approved'] = False
            return None
        if not recovery['anchor']:
            return None
        if not observation or not observation.get('track_confirmed'):
            return None
        anchor = recovery['anchor']
        dt = observation['capture_time_s']-anchor['capture_time_s']
        if dt <= 0 or observation['capture_time_s'] < recovery['started_s']:
            return None
        expected = np.asarray(anchor['position_m'])+np.asarray(anchor['velocity_m_s'])*dt
        # New real measurements may resolve the old prediction uncertainty.
        # Still restrict identity association to a bounded reachable region and
        # compatible velocity. This single-object scene has no appearance ID;
        # these gates do not establish identity among similar nearby objects.
        radius = min(.08, .02+.03*dt+.025*dt*dt)
        if (np.linalg.norm(np.asarray(observation['position_m'])-expected) > radius
                or np.linalg.norm(np.asarray(observation['velocity_m_s'])-anchor['velocity_m_s']) > .10):
            self._gate_reason = 'visual_recovery_mismatch'
            return None
        selected = self._occlusion_predictor._accept(observation)
        self._visual_recovery = None
        self.stage = 'tracking'
        self._perception_source = 'visual'
        self._gate_reason = 'confirmed_visual_track'
        self._emit('info', 'second_step_visual_recovered',
                   '同一目标已重新连续确认，沿本次第二步批准自动继续跟踪、抓取与抬升。')
        return selected

    def _occlusion_target_offset(self):
        return None

    def _select_control_observation(self, observation):
        predictor = getattr(self, '_occlusion_predictor', None)
        if self._captured and self.approval['approved']:
            self._perception_source = 'contact_feedback'
            if predictor:
                predictor._stop('contact_feedback_grasp')
            return None
        locked_color = getattr(self, '_locked_object_color', 'unknown')
        if (observation is not None and locked_color in ('yellow', 'green')
                and observation.get('object_color') != locked_color):
            if predictor:
                predictor._stop('object_color_mismatch')
            self._perception_source = 'none'
            self._gate_reason = 'object_color_mismatch'
            return None
        if predictor is None:  # Legacy injected tests/backends have no prediction contract.
            return observation if observation and observation.get('track_confirmed') else None
        if self.stage == 'vision_lost' and self.approval['approved']:
            return self._recover_visual_observation(observation)
        sensor = self.vision.snapshot(self.time_s)
        _, rotation = self.core._errors()
        previous = self._perception_source
        selected = predictor.select(observation, now_s=self.time_s,
            approved=self.approval['approved'], stage=self.stage, captured=self._captured,
            tcp_position_m=self.data.site_xpos[self.core.site], approach_height_m=self._height,
            orientation_error_deg=float(np.linalg.norm(rotation)*180/math.pi),
            evidence=sensor.get('self_occlusion'), frame_capture_time_s=sensor.get('frame_capture_time_s'),
            camera_max_age_s=sensor.get('max_age_s', .30),
            approach_offset_world=self._occlusion_target_offset())
        self._perception_source = predictor.source
        if self.approval['approved'] and previous != self._perception_source:
            if self._perception_source == 'prediction':
                self._emit('warning', 'expected_self_occlusion_prediction',
                           '接近末段手部遮挡：使用有界视觉运动预测；误差、时限或遮挡证据失效即停止。', predictor.snapshot())
            elif self._perception_source in ('visual', 'reacquired_visual') and previous == 'prediction':
                self._emit('info', 'visual_reacquired', '相机重新观测到与原轨迹匹配的物体。', predictor.snapshot())
            elif self._perception_source == 'none' and previous in ('prediction', 'reacquired_visual'):
                self._emit('warning', 'occlusion_prediction_stopped', '遮挡续接条件失效，停止目标跟随。', predictor.snapshot())
        return selected

    def step(self, dt=DT):
        if self._closed:
            raise RuntimeError('Simulation is closed')
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or abs(dt-DT) > 1e-12:
            raise ValueError('Conveyor sequence requires fixed dt=0.01 seconds')
        if self.status in ('blocked', 'finished', 'awaiting_approval'):
            return self.snapshot()
        self.status = 'running'
        # Render the world at its completed physics timestamp. Environment
        # events, camera latency and planning each have separate state.
        self._sync_visuals()
        self.core._forward()
        if self.vision is not None:
            try:
                if hasattr(self.vision, 'set_occlusion_reference'):
                    self.vision.set_occlusion_reference(self._occlusion_predictor.reference())
                self.vision.update(self.time_s)
            except Exception as exc:
                self._vision_lost()
                self.approval['approved'] = False
                self._camera_fault = f'{type(exc).__name__}: {exc}'
                self._measurement = None
                if getattr(self, '_occlusion_predictor', None):
                    self._occlusion_predictor._stop('camera_fault')
                self.status, self.terminal_reason = 'blocked', 'camera_fault'
                self.block_reason = self._camera_fault
                self._gate_reason = 'camera_fault'
                self._emit('error', 'camera_fault', '相机采集失败，已撤销批准并停止动作；重置后再试。',
                           {'error': self._camera_fault})
                return self.snapshot()
        self.ticks += 1
        self.time_s = self.ticks*DT
        if (not self._spawned and self.config['automatic_spawn']
                and (self.config['spawn_mode'] == 'fixed_legacy' or self._preparation_completed_s is not None)
                and self.time_s+1e-9 >= self.config['arrival_delay_s']):
            self.spawn_object()
        self._measurement = self._read_observation()
        confirmed = self._measurement is not None and self._measurement.get('track_confirmed') is True
        control_observation = self._select_control_observation(self._measurement)
        advanced_physics = False
        if self.status in ('blocked', 'finished'):
            pass
        elif self.stage in ('natural', 'preparing'):
            self._prepare()
        elif self.stage == 'orienting':
            self._orient()
        elif self.approval['approved']:
            if self._captured:
                self._gate_reason = 'contact_feedback_grasp'
                self._perception_source = 'contact_feedback'
                self._measurement = None
                self._active()
                advanced_physics = True
            elif control_observation is not None:
                self._measurement = control_observation
                self._gate_reason = {'prediction': 'expected_self_occlusion_prediction',
                                     'reacquired_visual': 'reacquired_visual_track'}.get(
                                         self._perception_source, 'confirmed_visual_track')
                self._active()
                advanced_physics = True
            else:
                self._measurement = None
                self._vision_lost()
        elif confirmed and self._observation_ready:
            self._offer_approval()
        else:
            self._gate_reason = 'no_confirmed_visual_observation'
            if self.stage != 'vision_lost':
                self.stage = 'watching'
            if self.stage != 'vision_lost' and self.config['observation_side'] == 'scan' and len(self._look_targets) > 1:
                self._scan_dwell += DT
                if self._scan_dwell >= 1.:
                    self._look_index = (self._look_index+1) % len(self._look_targets)
                    self._select_look_target()
                    self.stage = 'orienting'
        if not advanced_physics and self.status not in ('blocked', 'finished'):
            self._idle_physics()
        if self.ticks >= self.max_episode_steps and self.status == 'running':
            self.status, self.stage, self.terminal_reason = 'finished', 'done', 'visual_episode_timeout'
        if self.status in ('blocked', 'finished') and not self._terminal_event_emitted:
            if self.status == 'blocked':
                self._emit_collision_rejection()
            outcomes = {'lifted_contact': '已完成接触抓持与5厘米抬升',
                        'contact_lost': '抓持接触丢失，已停止抬升',
                        'contact_hold_incomplete': '未达到稳定抬升条件',
                        'visual_recovery_timeout': '重新观察超时',
                        'target_tracking_timeout': '目标跟踪超时',
                        'visual_episode_timeout': '本轮达到时限',
                        'blocked': '动作受保护条件阻断'}
            self._emit('info' if self.terminal_reason == 'lifted_contact' else 'warning',
                       'episode_ended', '本轮结束：'+outcomes.get(self.terminal_reason, str(self.terminal_reason)))
            self._terminal_event_emitted = True
        self._sync_visuals()
        state = self.snapshot()
        self.trace.append({k:state[k] for k in ('time_s', 'tracking_time_s', 'stage',
                          'position_error_m', 'orientation_error_deg', 'waist_angle_rad', 'status')})
        return state

    def snapshot(self):
        state = super().snapshot()
        if not self._visual_ready:
            return state
        measurement = self._read_observation()
        vision = self.vision.snapshot(self.time_s) if self.vision is not None else {}
        confirmed = bool(measurement and measurement.get('track_confirmed'))
        control = self._measurement
        terminal = self.status in ('blocked', 'finished')
        contact_control = self._captured and self.approval['approved'] and not terminal
        motion_allowed = bool((contact_control or (control and (control.get('track_confirmed') or control.get('control_valid'))))
                              and self.approval['approved'] and self.status == 'running')
        state['vision'] = {**vision, 'source': 'rendered_rgbd', 'detected': measurement is not None,
                           'track_confirmed': confirmed, 'observation_age_s': measurement['age_s'] if measurement else None,
                           'object_color': measurement['object_color'] if measurement else 'unknown',
                           'position_m': measurement['position_m'] if measurement else None,
                           'velocity_m_s': measurement['velocity_m_s'] if measurement else None}
        locked_color = getattr(self, '_locked_object_color', 'unknown')
        state['object_color'] = (locked_color if locked_color in ('yellow', 'green')
                                 else measurement['object_color'] if confirmed else 'unknown')
        if self._camera_fault is not None:
            state['vision'].update(status='camera_fault', error=self._camera_fault, observation=None)
        state['perception_gate'] = dict(motion_allowed=motion_allowed,
                                       reason=self.terminal_reason if terminal else self._gate_reason,
                                       source='none' if terminal else 'contact_feedback' if contact_control else self._perception_source,
                                       initial_visual_confirmation_required=True,
                                       requires_visual_confirmation=True, ground_truth_targets_allowed=False)
        if contact_control:
            state['perception_gate']['reason'] = 'contact_feedback_grasp'
        state['occlusion_prediction'] = self._occlusion_predictor.snapshot()
        if not motion_allowed:
            state['occlusion_prediction']['active'] = False
        state['environment'] = dict(spawned=self._spawned, clock_s=self.time_s, spawn_time_s=self._spawn_time_s,
                                    entry_side=self.spawn['entry_side'], automatic_spawn=self.config['automatic_spawn'],
                                    scheduled_arrival_s=self.config['arrival_delay_s'],
                                    true_cube_position_m=self.core.cube.tolist() if self._spawned else None,
                                    true_belt_velocity_m_s=self._belt_velocity().tolist(),
                                    scope='Environment/evaluation diagnostics only; not planner input')
        state['environment'].update(spawn_policy=self._spawn_sampler.public_config(),
            preparation_completed_s=self._preparation_completed_s,
            actual_spawn=copy.deepcopy(self._spawn_placement) if self._spawned else None,
            future_position_available=False)
        state['observation'] = dict(side=self.config['observation_side'], waist_target_rad=self._look_target,
                                    requested_waist_rad=self._look_requested, ready=self._observation_ready,
                                    collision_limited=self._look_limited,
                                    prior='Fixed known belt observation region, independent of sampled object position/time')
        desired_yaw = float(self.data.qpos[self.core.waist_qpos]) if contact_control else self._look_target
        if motion_allowed and control is not None and not contact_control:
            relative = np.array(control['position_m']) - self.core.initial_torso_origin
            desired_yaw = math.atan2(relative[1], relative[0])
        state['desired_waist_angle_rad'] = desired_yaw
        state['bodyfront_error_deg'] = math.degrees(desired_yaw-self.data.qpos[self.core.waist_qpos])
        state['stage_label'] = {'awaiting_approval': '相机已确认目标，等待批准抓取'}.get(self.stage, state['stage_label'])
        state['preparation'].update(method='Original taught arm preparation followed by collision-checked waist observation',
                                    target_reached=self._observation_ready,
                                    environment_independent=True, camera_mount_verified=False)
        if not motion_allowed:
            state['target_position_m'] = None
            state['position_error_m'] = None
            state['orientation_error_deg'] = None
        state['cube_position_m'] = self.core.cube.tolist() if self._spawned else None
        state['limitations'] = [
            '机器人相机是真实渲染的有限视场 RGB-D；当前识别器是已知黄色/绿色 50 mm 方块的颜色/深度几何检测，不是通用物体识别。',
            '相机挂载、内参与时延仍是仿真假设；深度扰动来自可选未标定模型，不等同真实 D435 成像。',
            '物体独立出现；相机连续确认后才开放第二步。接近末段预期手遮挡可有限预测，超时、误差过大或证据失效停止。',
            '第二步批准覆盖跟踪、闭合、抓持和抬升5厘米；失视暂缓后同轨迹重新确认可自动继续，抓持后使用接触反馈。',
            '遮挡预测误差为工程预算而非经标定置信区间；默认时间上限20秒，误差/视场/反馈条件可提前停止。',
            '抓持仍为未经真机标定的接触仿真；环境真值只用于物理推进和标明的结果评价。',
        ] + [s for s in state['limitations'] if '准备时方块隐藏' not in s]
        return state

    def vision_frame(self):
        return self.vision.frame() if self.vision is not None else None

    def algorithm_view(self):
        if self.vision is None or not hasattr(self.vision, 'algorithm_view'):
            return dict(available=False, reason='sensor_has_no_observed_cloud')
        view = self.vision.algorithm_view(self.time_s)
        view['estimate'] = None
        measurement = self._measurement
        if measurement is not None and self._perception_source in ('visual', 'prediction', 'reacquired_visual'):
            age = max(0., self.time_s-measurement['capture_time_s'])
            point = np.asarray(measurement['position_m'])+np.asarray(measurement['velocity_m_s'])*age
            view['estimate'] = dict(position_m=point.tolist(), source=self._perception_source,
                                    age_s=age, source_capture_time_s=measurement['capture_time_s'],
                                    measurement_is_current=False,
                                    source_measurement_is_fresh=self._perception_source != 'prediction',
                                    extrapolated_to_time_s=self.time_s)
        return view

    def close(self):
        if self.vision is not None:
            self.vision.close()
        super().close()
