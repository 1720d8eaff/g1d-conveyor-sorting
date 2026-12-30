"""Optional color sorting after the existing contact grasp/lift sequence.

Color comes only from the admitted RGB-D observation. Placement is an action
sequence, not a claim of grasp or drop success. The free cube remains in the
hand's dynamics world; there is no attachment, teleport or landing detector.
"""
from __future__ import annotations

import copy
import numpy as np

from .conveyor_network_sequence import NetworkConveyorSequence
from .conveyor_contact_sequence import feedback_ready
from .conveyor_sequence import DT
from .conveyor_sorting_layout import SortingContactScene, load_sorting_spec, sorting_layout
from .joints import RIGHT_JOINTS


class SortingConveyorSequence(NetworkConveyorSequence):
    def __init__(self, root, config=None, *, vision_factory=None, inference_factory=None,
                 transfer_planner=None):
        self._sorting_ready = False
        self._sorting_layout = None
        self._sorting_state = {}
        self._transfer_plan = None
        self._transfer_started_s = None
        self._release_started_s = None
        self._object_color = None
        self._transfer_right_reference = None
        self._transfer_planner = transfer_planner
        super().__init__(root, config, vision_factory=vision_factory,
                         inference_factory=inference_factory, scene_factory=SortingContactScene)
        self._sorting_ready = True
        self._reset_sorting()

    def _reset_sorting(self):
        self._sorting_layout = sorting_layout(self.core.boxes, load_sorting_spec(self.root))
        self.core.scene.sync_sorting_markers(self._sorting_layout)
        self._object_color = None
        self._transfer_right_reference = None
        self._transfer_plan = None
        self._transfer_started_s = self._release_started_s = None
        self._sorting_state = dict(enabled=True, status='waiting_for_visual_color',
            object_color=None, selected_zone=None, release_command_sent=False,
            action_completed=False, physical_grasp_verified=False,
            physical_placement_verified=False, grasp_success_detection_enabled=False,
            simulation_only=True, message='相机确认颜色后锁定本轮区域；抬升后搬运并张手。')
        self.core._forward()

    def reset(self, config=None):
        super().reset(config)
        if self._sorting_ready:
            self._reset_sorting()
        return self.snapshot()

    def approve_tracking(self):
        observation = self._read_observation() or {}
        color = observation.get('object_color')
        if color not in ('yellow', 'green'):
            raise ValueError('分拣需要相机确认黄色或绿色；未知颜色不能选择默认区域')
        super().approve_tracking()
        self._object_color = color
        zone = next(z for z in self._sorting_layout['zones'] if z['object_color'] == color)
        self._sorting_state.update(status='grasping', object_color=color,
            selected_zone=copy.deepcopy(zone), color_source='admitted_rgbd_observation',
            color_capture_time_s=observation.get('capture_time_s'))
        self._emit('info', 'sorting_color_locked', '本轮视觉颜色与放置区已锁定。',
                   {'object_color': color, 'zone_id': zone['id']})
        return self.snapshot()

    def _update_contact_lift_outcome(self, angle):
        super()._update_contact_lift_outcome(angle)
        if self.terminal_reason == 'lifted_contact':
            # Use the existing completed lift, without introducing a new grasp
            # success classifier or changing its alignment/closure thresholds.
            self.status, self.stage, self.terminal_reason = 'running', 'planning_transfer', None
            self._sorting_state.update(status='planning', message='检查完整搬运路径，保持抬升后的高度。')

    def _sorting_failure(self, reason):
        self.status, self.stage, self.terminal_reason = 'blocked', 'done', 'sorting_transfer_blocked'
        self.block_reason = str(reason)
        self._sorting_state.update(status='blocked', message=str(reason))
        self._emit('error', 'sorting_transfer_blocked', str(reason))

    def _active(self):
        if self.stage not in ('planning_transfer', 'transferring', 'releasing'):
            return super()._active()
        try:
            self._sorting_active()
        except (ValueError, RuntimeError, ConnectionError) as exc:
            self._sorting_failure(f'分拣后段停止：{type(exc).__name__}: {exc}')

    def _sorting_active(self):
        if not feedback_ready(self.hand_bridge.device.snapshot(now_s=self.time_s)):
            raise RuntimeError('手部反馈缺失、陈旧或故障')
        if self.stage == 'planning_transfer':
            zone = self._sorting_state.get('selected_zone')
            if self._object_color not in ('yellow', 'green') or not zone:
                raise ValueError('没有本轮已锁定的视觉颜色与区域')
            if self._transfer_planner is None:
                from .conveyor_sorting_motion import plan_sorting_transfer
                planner = plan_sorting_transfer
            else:
                planner = self._transfer_planner
            plan = planner(self, zone)
            self._sorting_state['plan_diagnostics'] = copy.deepcopy(plan.get('diagnostics', {}))
            if not plan.get('ok'):
                raise ValueError(plan.get('reason', '完整搬运路径不可用；保持闭手'))
            self._transfer_plan = plan
            self._transfer_right_reference = {
                name: float(self.data.qpos[self.model.joint(name).qposadr[0]]) for name in RIGHT_JOINTS}
            self._transfer_started_s = self.time_s
            self.stage = 'transferring'
            self._sorting_state.update(status='transferring', release_cube_center_m=plan['release_cube_center_m'],
                landing_assumption='no_slip_during_transport_and_zero_horizontal_release_velocity',
                message='保持原手腕姿态，搬运到对应区域上方。')
            self._emit('info', 'sorting_transfer_started', self._sorting_state['message'],
                {'object_color': self._object_color, 'duration_s': plan['times_s'][-1],
                 'release_cube_center_m': plan['release_cube_center_m']})
        if self.stage == 'transferring':
            plan = self._transfer_plan
            elapsed = self.time_s-self._transfer_started_s
            path = np.asarray(plan['joint_path'], float)
            times = np.asarray(plan['times_s'], float)
            addresses = [int(self.model.joint(name).qposadr[0]) for name in plan['joint_names']]
            candidate = np.array([np.interp(elapsed, times, path[:, i]) for i in range(path.shape[1])])
            previous = self.data.qpos.copy()
            self.data.qpos[addresses] = candidate
            self.core._forward()
            from .conveyor_sorting_motion import evaluate_sorting_collision
            collision = evaluate_sorting_collision(self._check_collisions(), self.baseline,
                model=self.model, data=self.data, right_reference=self._transfer_right_reference)
            if collision['motion_blocked']:
                self.data.qpos[:] = previous
                self.core._forward()
                raise RuntimeError('搬运执行采样未通过碰撞复核；保持闭手')
            self.collision = collision
            self.core.target = np.array(plan['tcp_goal_m'])
            self.core.target_rotation = np.array(plan['fixed_rotation'])
            if elapsed >= times[-1]:
                error = float(np.linalg.norm(self.data.site_xpos[self.core.site]-self.core.target))
                if error > .005:
                    raise RuntimeError(f'未到区域上方目标（TCP误差 {error*1000:.1f} mm）；保持闭手')
                self.hand_bridge.command(False)
                self._release_started_s = self.time_s
                self.stage = 'releasing'
                self._sorting_state.update(status='releasing', release_command_sent=True,
                    message='已到区域上方，直接张手；本阶段不做下放和落地判定。')
                self._emit('info', 'sorting_release_command', self._sorting_state['message'],
                    {'object_color': self._object_color, 'tcp_error_m': error,
                     'no_descent': True})
        state = self.hand_bridge.step(DT, now_s=self.time_s, **self._palm_pose(), belt_velocity=np.zeros(3))
        self._apply_physics(state)
        from .conveyor_sorting_motion import evaluate_sorting_collision
        self.collision = evaluate_sorting_collision(self._check_collisions(), self.baseline,
            model=self.model, data=self.data, right_reference=self._transfer_right_reference)
        if self.collision['motion_blocked']:
            raise RuntimeError('搬运/张手后的机器人几何复核未通过')
        if self.stage == 'releasing' and self.time_s-self._release_started_s >= 1.5:
            self.status, self.stage = 'finished', 'done'
            self.terminal_reason = 'sorting_action_completed_unverified'
            self._sorting_state.update(status='action_completed', action_completed=True,
                message='搬运与张手动作完成；抓取及落区成功尚未判定。')
            self._emit('info', 'sorting_action_completed', self._sorting_state['message'])

    def snapshot(self):
        state = super().snapshot()
        if not self._sorting_ready:
            return state
        state['sorting'] = copy.deepcopy(self._sorting_state)
        state['sorting']['layout'] = copy.deepcopy(self._sorting_layout)
        if self._sorting_state.get('release_command_sent'):
            state['hand_state'] = state['hand']['phase'] = 'releasing'
        state['limitations'].append('颜色由视觉锁定；分拣使用固定区域和近似持物位姿，动作完成不等于真实抓稳或落区成功。')
        return state
