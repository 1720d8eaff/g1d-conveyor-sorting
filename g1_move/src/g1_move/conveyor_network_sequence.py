"""Real network proposals driving the existing simulation-only contact loop.

Network preparation freezes the experiment before its manual second-step gate.
After approval the selected full pose follows measured target motion. The model
is never rerun synchronously inside a control step, and no hardware is enabled.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from .conveyor_visual_sequence import VisualConveyorSequence
from .conveyor_sequence import DT
from .conveyor_grasp_adapter import SimGraspAdapter, closed_fingertips_local
from .conveyor_grasp_inference import AsyncConveyorGraspInference
from .conveyor_grasp_clearance import StaticHandClearance


def split_backend(config, previous='geometric'):
    if config is not None and not isinstance(config, dict):
        raise ValueError('Configuration must be an object')
    base = dict(config or {})
    backend = base.pop('grasp_backend', previous)
    if backend not in ('geometric', 'anygrasp', 'graspnet'):
        raise ValueError('grasp_backend must be geometric, anygrasp or graspnet')
    return base, backend


class NetworkConveyorSequence(VisualConveyorSequence):
    def __init__(self, root, config=None, *, vision_factory=None, inference_factory=None,
                 scene_factory=None):
        base, self._grasp_backend = split_backend(config)
        self._network_constructed = False
        self._inference_factory = inference_factory or AsyncConveyorGraspInference
        self._network_worker = None
        self._selected_grasp = None
        self._network_state = {}
        self._network_anchor = None
        self._network_adapter = None
        self._network_clearance = None
        super().__init__(root, base, vision_factory=vision_factory, scene_factory=scene_factory)
        self._network_constructed = True
        self._reset_network()

    def reset(self, config=None):
        base, backend = split_backend(config, self._grasp_backend)
        super().reset(base)
        self._grasp_backend = backend
        self.config['grasp_backend'] = backend
        if self._network_constructed:
            self._reset_network()
        return self.snapshot()

    def _reset_network(self):
        if self._network_worker is not None:
            self._network_worker.close()
        self._network_worker = None
        self._selected_grasp = None
        self._network_anchor = None
        self._network_adapter = None
        self._network_clearance = None
        self.config['grasp_backend'] = self._grasp_backend
        enabled = self._grasp_backend != 'geometric'
        self._network_state = dict(enabled=enabled, backend=self._grasp_backend,
            status='pending' if enabled else 'disabled',
            message='等待第一步完成和仿真相机图像确认目标。' if enabled else '使用既有几何参考。',
            capture_time_s=None, inference_s=None, candidate_count=0, selected_candidate_id=None,
            simulation_only=True, hardware_enabled=False, physical_grasp_verified=False,
            preparation_freezes_simulation=True, no_geometric_fallback=True)
        if enabled:
            self._network_adapter = self._make_adapter()
            self._network_clearance = self._make_clearance()
            self._network_worker = self._inference_factory(self.root, backend=self._grasp_backend)

    def _make_clearance(self):
        physics = json.loads((self.root/'config/rh56h1_physics.json').read_text())
        return StaticHandClearance.from_scene(self.model, self.data, self.hand_model.geom_ids,
                                             self.core.site, physics)

    def _make_adapter(self):
        """Derive a virtual hand reference from its own FK/CAD, never a cube."""
        c = self.core
        saved = self.data.qpos.copy()
        endpoint = json.loads(self.root.joinpath(c.preparation['source']).read_text())['endpoint_positions_rad']
        physics = json.loads((self.root/'config/rh56h1_physics.json').read_text())
        try:
            self.data.qpos[c.arm_qpos] = endpoint
            c._forward()
            palm = self.hand_model.root_body_id
            rotation = self.data.xmat[palm].reshape(3, 3)
            tips = {key: rotation@np.asarray(value)+self.data.xpos[palm]
                    for key, value in closed_fingertips_local(physics).items()}
            return SimGraspAdapter.from_reference(
                self.data.site_xmat[c.site].reshape(3, 3), self.data.site_xpos[c.site],
                self.hand_model.grasp_center(self.data), tips)
        finally:
            self.data.qpos[:] = saved
            c._forward()

    def _offer_approval(self):
        if self._grasp_backend == 'geometric':
            return super()._offer_approval()
        if self._selected_grasp is not None:
            return super()._offer_approval()
        capture = self.vision.raw_capture() if hasattr(self.vision, 'raw_capture') else None
        if (capture is None or self._measurement is None
                or abs(capture['capture_time_s']-self._measurement['capture_time_s']) > 1e-8):
            self._network_failure('error', '缺少与目标观测同帧的原始 RGB-D，不能调用抓取网络。')
            return
        observation = {key: copy.deepcopy(self._measurement.get(key)) for key in
                       ('position_m', 'velocity_m_s', 'shape_yaw_rad', 'capture_time_s',
                        'track_confirmed', 'object_color')}
        if observation['object_color'] not in ('yellow', 'green'):
            observation['object_color'] = 'unknown'
        if hasattr(self.vision, 'sensor_metadata'):
            observation['sensor'] = self.vision.sensor_metadata()
        try:
            accepted = self._network_worker.submit(**capture, observation=observation,
                                                  frame_id=f"{capture['capture_time_s']:.9f}")
            if accepted is not True:
                raise RuntimeError('Network worker refused this capture; another job may still be running')
        except Exception as exc:
            self._network_anchor = None
            self._network_worker.close()
            self._network_failure('error', '抓取网络任务提交失败，本轮停止；重置后再试。',
                                  {'error': f'{type(exc).__name__}: {exc}'})
            return
        self._network_anchor = observation
        self.stage, self.status = 'planning_grasp', 'awaiting_grasp'
        self.approval = dict(required=True, pending=False, approved=False)
        self._gate_reason = 'network_candidate_preparation'
        self._network_state.update(status='running', capture_time_s=capture['capture_time_s'],
            object_color=observation.get('object_color', 'unknown'),
            message='真实网络生成候选并检查场景；仿真时间暂停，完成后等待批准。')
        self._emit('info', 'network_grasp_started', self._network_state['message'],
                   {'backend': self._grasp_backend, 'capture_time_s': capture['capture_time_s']})

    def _network_failure(self, status, message, details=None):
        self._network_state.update(status=status, message=message)
        if details is not None:
            self._network_state['diagnostics'] = details
        self.approval = dict(required=True, pending=False, approved=False)
        self.stage, self.status = 'done', 'blocked'
        self.terminal_reason = 'network_grasp_unavailable'
        self.block_reason = message
        self._gate_reason = 'network_grasp_unavailable'
        self._emit('error', 'network_grasp_unavailable', message, details)

    def poll_external(self):
        """Called on the simulation owner thread, including while paused."""
        if self._closed or self.status != 'awaiting_grasp' or self._network_worker is None:
            return False
        state = self._network_worker.poll()
        self._network_state['wall_elapsed_s'] = state.get('wall_elapsed_s')
        self._network_state['worker_stage'] = state.get('stage')
        if state['state'] == 'running':
            return True
        if state['state'] == 'error':
            self._network_failure('error', '抓取网络未完成，本轮停止；没有自动回退几何抓取。',
                                  {'error': state.get('error'), 'output_dir': state.get('output_dir')})
            return True
        if state['state'] != 'ready':
            return False
        try:
            result = state['result']
            if result['observation'] != self._network_anchor:
                raise ValueError('Network result belongs to another visual observation')
            pool_file = result.get('usable_parallel_jaw_rows_file')
            if pool_file:
                expected = Path(state['output_dir'])/'usable_parallel_jaw_rows.npy'
                if Path(pool_file).resolve() != expected.resolve():
                    raise ValueError('Hand candidate pool belongs to another network job')
                rows = np.load(expected, allow_pickle=False)
            else:
                # Legacy saved results only contain the already audited NMS rows.
                rows = []
                for candidate in result['candidates']:
                    pose = np.asarray(candidate['T_camera_grasp'])
                    rows.append(np.r_[candidate['score'], candidate['width_m'], candidate['height_m'],
                                      candidate['depth_m'], pose[:3, :3].ravel(), pose[:3, 3], -1.])
                rows = np.asarray(rows, dtype=float).reshape(-1, 17)
            with np.load(state['output_dir']+'/clouds/object_camera.npz', allow_pickle=False) as cloud:
                matrix = cloud['T_world_camera']
                points_world = cloud['points']@matrix[:3, :3].T+matrix[:3, 3]
            selection = self._network_adapter.select(rows, matrix, points_world, self._network_anchor['position_m'])
            self._network_state.update(inference_s=(result.get('timing') or {}).get('inference_s'),
                candidate_count=len(rows), compatible_candidate_count=len(selection['candidates']),
                display_distinct_count=result.get('distinct_count'),
                hand_selection_pool=result.get('hand_selection_pool', 'legacy_audited_nms_rows'),
                selected_candidate_index_basis='audited_pool_row_index_zero_based',
                result_file=state.get('result_file'), adapter=selection['adapter'],
                selection_rejections=selection['rejections'])
            if not selection['accepted']:
                self._network_failure('rejected', '网络已返回候选，但没有符合当前三指抓型的位姿。', selection)
                return True
            clearance = self._network_clearance.filter_candidates(selection['candidates'])
            self._network_state['static_hand_screen'] = clearance
            if not clearance['accepted']:
                self._network_failure('rejected', '符合抓型的候选均未通过整手与台面的 2 mm 静态净距预筛。')
                return True
            self._selected_grasp = clearance['selected']
            self._network_state.update(status='ready', selected_candidate_id=self._selected_grasp['candidate_id'],
                selected=copy.deepcopy(self._selected_grasp),
                message='网络候选已通过抓型及整手台面净距预筛；批准后仍逐步检查路径碰撞与抓稳。')
            super()._offer_approval()
            self._emit('info', 'network_grasp_ready', self._network_state['message'],
                       {'backend': self._grasp_backend, 'selected': self._selected_grasp})
        except Exception as exc:
            self._network_failure('error', f'抓取候选验证失败：{type(exc).__name__}: {exc}')
        return True

    def approve_tracking(self):
        if self._grasp_backend != 'geometric' and (self._network_state.get('status') != 'ready'
                                                   or self._selected_grasp is None):
            raise ValueError('A current network candidate is required before second-step approval')
        locked_color = (self._network_anchor or {}).get('object_color')
        if locked_color in ('yellow', 'green'):
            current = self._read_observation()
            if current is None or current.get('object_color') != locked_color:
                raise ValueError('The selected network grasp no longer matches the observed object color')
        super().approve_tracking()
        if self._selected_grasp is not None:
            position, velocity = self._tracking_observation()
            offset, rotation = self._grasp_motion()
            self.core.target, self.core.target_rotation = position+offset, rotation
        return self.snapshot()

    def _grasp_motion(self):
        if self._selected_grasp is None:
            raise RuntimeError('Selected network grasp is missing')
        original_yaw = self._network_anchor.get('shape_yaw_rad')
        yaw = (self._measurement or {}).get('shape_yaw_rad', original_yaw)
        delta = 0.
        if original_yaw is not None and yaw is not None:
            # Upright square rotations are observed modulo ninety degrees.
            delta = .25*math.atan2(math.sin(4*(yaw-original_yaw)), math.cos(4*(yaw-original_yaw)))
        rotation = np.array([[math.cos(delta), -math.sin(delta), 0.],
                             [math.sin(delta), math.cos(delta), 0.], [0., 0., 1.]])
        offset = rotation@np.asarray(self._selected_grasp['offset_from_observed_center_world'])
        target_rotation = rotation@np.asarray(self._selected_grasp['T_world_tcp'])[:3, :3]
        return offset, target_rotation

    def _tracking_target(self, observed_position, observed_velocity):
        if self._grasp_backend == 'geometric':
            return super()._tracking_target(observed_position, observed_velocity)
        offset, rotation = self._grasp_motion()
        return observed_position+offset, rotation, observed_velocity

    def _occlusion_target_offset(self):
        return self._grasp_motion()[0] if self._selected_grasp is not None else None

    def step(self, dt=DT):
        if self.status == 'awaiting_grasp':
            if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or abs(dt-DT) > 1e-12:
                raise ValueError('Conveyor sequence requires fixed dt=0.01 seconds')
            self.poll_external()
            return self.snapshot()
        return super().step(dt)

    def snapshot(self):
        state = super().snapshot()
        if self._network_constructed:
            state['config']['grasp_backend'] = self._grasp_backend
            state['network_grasp'] = copy.deepcopy(self._network_state)
            if self._grasp_backend != 'geometric':
                state['orientation_reference'] = {**state.get('orientation_reference', {}),
                    'world_rotation_frozen': False, 'source': 'selected_network_grasp_with_simulation_hand_adapter',
                    'hardware_T_grasp_tcp_written': False}
                if self.status == 'awaiting_grasp':
                    state['perception_gate'].update(motion_allowed=False, reason='network_candidate_preparation')
        return state

    def close(self):
        if self._network_worker is not None:
            self._network_worker.close()
        super().close()
