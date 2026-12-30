"""Original robot preparation with an H1 interface and a free-body contact grasp.

The arm remains a bounded kinematic trajectory source. The hand/cube are stepped
in their own dynamics world. No object attachment or TCP-relative cube update is
used. Manufacturer protocol is separate from uncalibrated physical parameters.
"""
import copy
import math
import numpy as np

from .control_model import mujoco
from .conveyor_sequence import ConveyorSequence, DT, evaluate_collision_policy
from .conveyor_contact_scene import ContactConveyorScene
from .rh56h1_sim_bridge import RH56H1SimBridge
from .conveyor_closure_diagnostics import make_closure_gate_sample, closure_gate_view


def feedback_ready(device):
    return (all(device.get('feedback_fresh', {}).get(g) is True
                for g in ('angle_act','force_act','status','error'))
        and device.get('feedback', {}).get('error') == [0]*6
        and len(device.get('feedback', {}).get('status', [])) == 6
        and all(code in (0,1,2,3) for code in device['feedback']['status']))


def contact_ready(physical, device, relative_speed):
    return (physical.get('contact_hold_ready') is True
        and physical.get('opposed_finger_contact') is True
        and math.isfinite(relative_speed) and relative_speed <= .02
        and feedback_ready(device))


class ClosureGuard:
    """Latch a closure through tracking noise, with bounded contact search.

    Start still requires the original strict 250 ms alignment gate. The wider
    continuation envelope is not a capture criterion or a collision exemption.
    """
    def __init__(self):
        self.closing = False
        self.lost_s = self.elapsed_s = 0.
        self.reason = None
        self.rearming = False

    def advance(self, dt, start_ready, continuation_ready, opposing_contact, *, open_ready=False):
        self.reason = None
        if self.rearming:
            if open_ready:
                self.rearming = False
            return False
        if not self.closing:
            if start_ready:
                self.closing = True
                self.elapsed_s = self.lost_s = 0.
            return self.closing
        self.elapsed_s += dt
        self.lost_s = 0. if continuation_ready or opposing_contact else self.lost_s+dt
        if not opposing_contact and (self.lost_s >= .15-1e-10 or self.elapsed_s >= 2.5-1e-10):
            self.closing = False
            self.rearming = True
            self.reason = 'alignment_lost' if self.lost_s >= .15-1e-10 else 'no_contact_timeout'
        return self.closing


def lift_reference(elapsed_s, origin, initial_velocity, *, vertical_elapsed_s=None):
    """Smoothly stop horizontal tracking in 0.5 s and lift 50 mm in 2.5 s."""
    u = float(np.clip(elapsed_s/.5, 0., 1.))
    v = np.array(initial_velocity, dtype=float).copy(); v[2] = 0.
    position = np.array(origin, dtype=float) + v*.5*(u-u**3+.5*u**4)
    velocity = v*(1.-3.*u*u+2.*u**3)
    z = float(np.clip((elapsed_s if vertical_elapsed_s is None else vertical_elapsed_s)/2.5, 0., 1.))
    position[2] += .05*(10.*z**3-15.*z**4+6.*z**5)
    velocity[2] = .05/2.5*(30.*z*z-60.*z**3+30.*z**4)
    return position, velocity


class ContactConveyorSequence(ConveyorSequence):
    def __init__(self, root, config=None, *, scene_factory=None):
        self.hand_bridge = None
        self._closing = False
        self._contact_loss_s = 0.
        self._good_distance_m = 0.
        self._closure_guard = ClosureGuard()
        self._tcp_velocity = np.zeros(3)
        self._capture_velocity = np.zeros(3)
        self._stop_elapsed = 0.
        self._control_phase = 'open'
        self._capture_object_in_palm = None
        self._grasp_relative_slip_m = 0.
        self._closure_gate_sample = None
        super().__init__(root, config, scene_factory=scene_factory or ContactConveyorScene)
        self.hand_bridge = RH56H1SimBridge(self.root)
        self._reset_contact()

    def _palm_pose(self):
        body = self.hand_model.root_body_id
        return dict(palm_position=self.data.xpos[body].copy(), palm_quaternion=self.data.xquat[body].copy())

    def _reset_contact(self):
        quat = np.empty(4); mujoco.mju_mat2Quat(quat, self._cube_rotation.ravel())
        self.hand_bridge.reset(now_s=self.time_s, **self._palm_pose(),
            cube_position=self.core.cube.copy(), cube_quaternion=quat,
            belt_geometry=copy.deepcopy(self.core.boxes), belt_velocity=self._belt_velocity())
        self._closing = False
        self._contact_loss_s = 0.
        self._relative_speed = 0.
        self._good_distance_m = 0.
        self._closure_guard = ClosureGuard()
        self._tcp_velocity = np.zeros(3)
        self._capture_velocity = np.zeros(3)
        self._stop_elapsed = 0.
        self._control_phase = 'open'
        self._capture_object_in_palm = None
        self._grasp_relative_slip_m = 0.
        self._closure_gate_sample = None

    def reset(self, config=None):
        # Base reset publishes a snapshot at t=0. Hide the old episode's
        # feedback clock until its matching physics/device reset is complete.
        previous_bridge = self.hand_bridge
        previous_gate_sample = self._closure_gate_sample
        self.hand_bridge = None
        self._closure_gate_sample = None
        try:
            result = super().reset(config)
        except Exception:
            self._closure_gate_sample = previous_gate_sample
            raise
        finally:
            self.hand_bridge = previous_bridge
        if self.hand_bridge is not None:
            self._reset_contact()
            result = self.snapshot()
        return result

    def _belt_velocity(self):
        return self.core.long_axis*self.config['direction']*self.config['belt_speed_m_s']

    def _await_tracking_approval(self):
        super()._await_tracking_approval()
        self._reset_contact()

    def _capture(self):
        self.hand_bridge.mark_captured()
        self._captured = True
        self._capture_time = self.tracking_time_s
        self._capture_cube = self.core.cube.copy()
        self._capture_tcp = self.data.site_xpos[self.core.site].copy()
        self._capture_velocity = self._tcp_velocity.copy()
        self._capture_velocity[2] = 0.
        self._capture_object_in_palm = self._object_in_actual_palm(self.hand_bridge.state)
        self._lift_target, _ = lift_reference(2.5, self._capture_tcp, self._capture_velocity)
        self.stage = 'lifting'
        self._emit('info', 'contact_grasp_established',
            '持续对向接触已建立，平滑减速并尝试抬升 5 cm。',
            {'contact_hold_s':self.hand_bridge.state['contact_hold_s'],
             'relative_speed_m_s':self._relative_speed,
             'planned_stop_displacement_m':(self._lift_target-self._capture_tcp-[0,0,.05]).tolist(),
             'horizontal_stop_duration_s':.5})

    @staticmethod
    def _object_in_actual_palm(state):
        rotation=np.empty(9)
        mujoco.mju_quat2Mat(rotation,np.array(state['palm_actual_quaternion_wxyz']))
        return rotation.reshape(3,3).T@(np.array(state['cube_position_m'])-state['palm_actual_position_m'])

    def _update_contact_lift_outcome(self, angle):
        gain = float(self.core.cube[2]-self._capture_cube[2])
        expected_xy = (self._capture_cube+self._lift_target-self._capture_tcp)[:2]
        xy_error = float(np.linalg.norm(self.core.cube[:2]-expected_xy))
        tcp_error = float(np.linalg.norm(self._lift_target-self.data.site_xpos[self.core.site]))
        if (self._lift_elapsed >= 2.5 and .049 <= gain <= .051 and xy_error <= .01
                and self._grasp_relative_slip_m <= .015 and angle <= 10. and tcp_error <= .01):
            self.stage = 'holding'
            self._hold_elapsed += DT
            if self._hold_elapsed >= .5-1e-10:
                self._lift_completed = True
                self.status,self.stage,self.terminal_reason='finished','done','lifted_contact'
        else:
            self.stage = 'lifting'
            self._hold_elapsed = 0.
        if self._lift_elapsed >= 12. and self.status != 'finished':
            self.status,self.stage,self.terminal_reason='finished','done','contact_hold_incomplete'

    def _apply_physics(self, state):
        for name, value in self.hand_bridge.physics.joint_positions().items():
            self.data.qpos[self.model.joint(name).qposadr[0]] = value
        self.core.cube = np.array(state['cube_position_m'])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.array(state['cube_quaternion_wxyz']))
        self._cube_rotation = rotation.reshape(3,3)
        self.core._forward()

    def _fail_hand(self, reason, details=None):
        self.status, self.stage, self.terminal_reason = 'blocked', 'done', 'hand_feedback_fault'
        self.block_reason = reason
        self._emit('error', 'hand_feedback_fault', reason, details)

    def _emit_collision_rejection(self):
        if self.terminal_reason != 'hand_feedback_fault':
            super()._emit_collision_rejection()

    def _active(self):
        try:
            self._contact_active()
        except (ValueError, RuntimeError, ConnectionError) as exc:
            self._fail_hand(f'手部接口/动力学停止：{type(exc).__name__}: {exc}')

    def _tracking_target(self, observed_position, observed_velocity):
        """Default geometric reference; network subclass supplies a full pose."""
        return (observed_position + [0., 0., self._height],
                self.core.target_rotation.copy(), observed_velocity)

    def _contact_active(self):
        c = self.core
        device = self.hand_bridge.device.snapshot(now_s=self.time_s)
        if not feedback_ready(device):
            self._fail_hand('手部反馈陈旧、缺失或带故障，停止推进。')
            return
        if not self._captured:
            observed_position, observed_velocity = self._tracking_observation()
            longitudinal = float((observed_position-c.belt_center-c.normal*self.config['lane_offset_m'])@c.long_axis)
            end = c.geometry['belt_dimensions_m'][1]/2.-c.geometry['cube_side_m']/2.
            travel_sign = np.sign(observed_velocity @ c.long_axis)
            if travel_sign*longitudinal > end:
                self.status, self.stage, self.terminal_reason = 'finished','done','target_lost'
                return
            if self._active_ticks*DT >= self._tracking_timeout():
                self.status, self.stage, self.terminal_reason = 'finished','done','target_tracking_timeout'
                return
        self._active_ticks += 1
        self.tracking_time_s = self._active_ticks*DT
        if not self._captured:
            c.target, c.target_rotation, feedforward = self._tracking_target(observed_position, observed_velocity)
        else:
            self._stop_elapsed += DT
            pause_lift = self.hand_bridge.state.get('grasp_control',{}).get('pause_lift_requested',False)
            if not pause_lift:
                self._lift_elapsed += DT
            # A bounded object-height feedback correction accommodates real
            # contact compliance instead of imposing a TCP/object rigid offset.
            nominal, feedforward = lift_reference(self._stop_elapsed,self._capture_tcp,self._capture_velocity,
                vertical_elapsed_s=self._lift_elapsed)
            correction = self._lift_height_correction()
            c.target = nominal + [0.,0.,correction]
            if pause_lift:
                # Stop vertical ascent on a confirmed slip request;
                # horizontal braking keeps its own clock.
                c.target[2] = self.data.site_xpos[c.site,2]
                feedforward[2] = 0.
        previous_tcp = self.data.site_xpos[c.site].copy()
        if not self._tracking_motion(feedforward):return
        self._tcp_velocity = (self.data.site_xpos[c.site]-previous_tcp)/DT
        before_cube = c.cube.copy()
        state = self.hand_bridge.step(DT, now_s=self.time_s, **self._palm_pose(), belt_velocity=self._belt_velocity())
        self._apply_physics(state)
        if self._captured:
            self._grasp_relative_slip_m=float(np.linalg.norm(self._object_in_actual_palm(state)-self._capture_object_in_palm))
        control = state.get('grasp_control',{})
        phase = control.get('phase','open')
        if phase != self._control_phase:
            labels={'fast_approach':'参与抓持的手指快速预形','slow_search':'降低手指速度，继续跟随方块搜触',
                'contact_seating':'已接触手指减速座稳，其余手指继续接近',
                'holding':'对向接触与相对速度稳定，保持闭合',
                'bounded_recovery':'检测到持续滑移，暂缓抬升并在原角度范围内调整',
                'open':'手指回到预张开目标'}
            self._emit('warning' if control.get('pause_lift_requested') else 'info',
                'h1_action_'+phase,labels.get(phase,phase),control)
            self._control_phase=phase
        self._relative_speed = float(state['relative_speed_m_s'])
        report = evaluate_collision_policy(self._check_collisions(), self.baseline)
        constraints = self.collision.get('active_motion_constraints')
        if constraints is not None:
            report['active_motion_constraints'] = constraints
        self.collision = report
        if report['motion_blocked']:
            self.status,self.terminal_reason='blocked','blocked'
            self.block_reason='Dynamic finger pose violates registered hand/world clearance'
            return
        pos,rot=c._errors()
        magnitude=float(np.linalg.norm(pos));angle=float(np.linalg.norm(rot)*180/math.pi)
        if not self._captured:
            self._metric_ticks+=1;self._error_sum_sq+=magnitude*magnitude
            self._orientation_sum_sq+=angle*angle;self._error_max=max(self._error_max,magnitude)
            self._good_ticks+=int(magnitude<=.03 and angle<=10.)
            if magnitude<=.03 and angle<=10.:
                self._good_distance_m+=float(np.linalg.norm(c.cube-before_cube))
            self._saturated_ticks+=bool(self.saturation)
            alignment_speed = self._alignment_relative_speed()
            rearming_before_check = self._closure_guard.rearming
            if self._closure_guard.rearming:
                self.gate.reset()
            else:
                self.gate.advance(DT,magnitude,angle,alignment_speed,True,hand_ready=False)
            start_ready = self.gate.gate_passed and self.gate.state in ('closing','captured_proxy')
            continuation_ready = magnitude <= .02 and angle <= 20. and alignment_speed <= .04
            open_angles=self.hand_bridge.physics.config['default_open_angles']
            open_ready=all(abs(state['angles_actual'][i]-open_angles[i])<=3 for i in (2,3,4))
            close = self._closure_guard.advance(DT,start_ready,continuation_ready,state['opposed_finger_contact'],open_ready=open_ready)
            measurement = getattr(self, '_measurement', None)
            self._closure_gate_sample = make_closure_gate_sample(
                time_s=self.time_s, position_error_m=magnitude, orientation_error_deg=angle,
                control_relative_speed_m_s=alignment_speed, gate=self.gate.snapshot(),
                start_ready=start_ready, requested_close=close, rearming=rearming_before_check,
                relative_speed_source=('visual_track_minus_tcp_velocity' if measurement is not None
                                       else 'contact_physics_relative_speed'),
                control_source=getattr(self, '_perception_source', None),
                observation_capture_time_s=(measurement or {}).get('capture_time_s'))
            if close != self._closing:
                self.hand_bridge.command(close)
                self._closing=close
                if not close:self.gate.reset()
                self._emit('info' if close else 'warning','h1_close_command' if close else 'h1_reopen_command',
                    '启动H1逐指闭合：空程接近、慢速搜触、接触保持。' if close else '持续失准或接触搜索超时，重新张开。',
                    {'command':self.hand_bridge.commands[-1], 'reason':self._closure_guard.reason})
            self._update_hand_geometry()
            device=self.hand_bridge.device.snapshot(now_s=self.time_s)
            if self._closing and contact_ready(state,device,self._relative_speed):
                self._capture_position_error,self._capture_orientation_error=magnitude,angle
                self._capture()
            else:self.stage='closing' if self._closing else 'tracking'
        else:
            stable=state['opposed_finger_contact'] and self._relative_speed<=.02 and self._grasp_relative_slip_m<=.015
            self._contact_loss_s=0. if stable else self._contact_loss_s+DT
            if self._contact_loss_s>=.15:
                self.status,self.stage,self.terminal_reason='finished','done','contact_lost'
                reasons = []
                if not state['opposed_finger_contact']:
                    reasons.append('失去对向手指接触')
                if self._relative_speed > .02:
                    reasons.append(f'手与方块相对速度 {self._relative_speed*1000:.1f} mm/s > 20 mm/s')
                if self._grasp_relative_slip_m > .015:
                    reasons.append(f'掌内累计滑移 {self._grasp_relative_slip_m*1000:.1f} mm > 15 mm')
                self._emit('warning','contact_lost',
                    '抓稳条件连续 150 ms 未满足，停止抬升；本步：'+'；'.join(reasons)+'。',
                    {'opposed_finger_contact':bool(state['opposed_finger_contact']),
                     'capture_relative_slip_m':self._grasp_relative_slip_m,
                     'relative_speed_m_s':self._relative_speed,
                     'continuous_unstable_s':self._contact_loss_s,
                     'thresholds':{'relative_speed_m_s':.02,'capture_relative_slip_m':.015,
                                   'continuous_unstable_s':.15}})
                return
            if stable and not control.get('pause_lift_requested',False):
                self._update_contact_lift_outcome(angle)
            else:
                self._hold_elapsed=0.
                self.stage='lifting'

    def _tracking_observation(self):
        """Historical oracle baseline; visual episodes override this boundary."""
        return self.core.cube.copy(), self._belt_velocity()

    def _tracking_timeout(self):
        return self._tracking_duration + 2.

    def _alignment_relative_speed(self):
        return self._relative_speed

    def _lift_height_correction(self):
        expected = self._capture_cube[2] + (self.data.site_xpos[self.core.site,2]-self._capture_tcp[2])
        return float(np.clip(expected-self.core.cube[2], -.02, .02))

    def snapshot(self):
        state=super().snapshot()
        state['capture']['closure_gate'] = closure_gate_view(
            getattr(self, '_closure_gate_sample', None), now_s=self.time_s,
            status=self.status, stage=self.stage, approved=self.approval['approved'],
            captured=self._captured, closed=self._closed)
        bridge=self.hand_bridge
        if bridge is None or bridge.state is None:return state
        p=bridge.state;device=bridge.device.snapshot(now_s=self.time_s)
        interface=bridge.snapshot(self.time_s)
        interface['active']=self.approval['approved']
        fault=self.block_reason if self.terminal_reason=='hand_feedback_fault' else None
        if fault:
            interface['feedback_fresh']=False
        phase='held' if self._captured else 'closing' if self._closing else 'reopening' if self._closure_guard.rearming else 'open'
        opening=np.array(bridge.physics.config['default_open_angles'],float)
        closing=np.array(bridge.physics.config['default_grasp_angles'],float)
        moving=np.abs(opening-closing)>1
        progress=float(np.mean(np.clip((opening[moving]-np.array(p['angles_actual'])[moving])/(opening[moving]-closing[moving]),0.,1.)))
        state.update(hand_interface=interface,hand_device=device,
            hand_physics=dict(enabled=True,model_joint_count=p['model_joint_count'],actuator_count=p['actuator_count'],
                cube_free_body=True,object_welded=False,contact_count=len(p['contacts']),
                opposing_contact=p['opposed_finger_contact'],normal_force_n=sum(x['normal_force_n'] for x in p['contacts']),
                relative_speed_m_s=p['relative_speed_m_s'],slip_detected=self._contact_loss_s>0. or self._grasp_relative_slip_m>.015,
                capture_relative_slip_m=self._grasp_relative_slip_m if self._captured else None,
                parameters_verified=False,simulation_fault=fault,details=copy.deepcopy(p)),
            hand=dict(close_fraction=progress,target_width_m=None,phase=phase,
                hold_elapsed_s=p['contact_hold_s'],ready_to_capture=not fault and contact_ready(p,device,p['relative_speed_m_s']),
                timing_source='actuator integration and contact feedback',close_duration_s=None,closed_hold_duration_s=.25),
            hand_state=phase,contact_dynamics_enabled=True,physical_grasp_verified=False)
        state['capture'].update(capture_model='free_body_contact_simulation',model='free_body_contact_simulation',
            object_attachment=False,hand_articulation_available=True,contact_hold_threshold_s=.25,
            capture_confirmation='fresh angle/force/status/error feedback and sustained opposing contact with relative speed <= 0.02 m/s')
        state['capture'].pop('closing_dwell_s',None)
        state['capture']['hand_geometry']['measurement_scope']='Geometric distance diagnostic sampled before capture; ongoing hold uses hand_physics contact feedback'
        state['capture'].update(closure_alignment_loss_s=self._closure_guard.lost_s,
            closure_cancel_delay_s=.15,closure_search_timeout_s=2.5,
            reopening_before_retry=self._closure_guard.rearming,
            capture_relative_slip_m=self._grasp_relative_slip_m if self._captured else None,
            capture_relative_slip_limit_m=.015,lift_height_tolerance_m=.001,
            planned_stop_displacement_m=(self._capture_velocity*.25).tolist(),
            horizontal_stop_duration_s=.5,
            lift_profile='horizontal_stop_0.5s_vertical_minimum_jerk_2.5s')
        if self._captured:
            expected_xy=(self._capture_cube+self._lift_target-self._capture_tcp)[:2]
            state['capture']['lateral_stop_error_m']=float(np.linalg.norm(self.core.cube[:2]-expected_xy))
        state['stage_label']={'closing':'逐指闭合与接触保持','lifting':'平滑减速并抬升 5 cm',
            'holding':'保持接触抬升结果'}.get(self.stage,state['stage_label'])
        state['summary']['tracking_distance_m']=self._good_distance_m
        state['summary']['tracking_distance_basis']='Accumulated actual free-body distance during valid tracking samples'
        state['limitations']=[
            '手与方块运行MuJoCo接触动力学，方块没有焊接/挂靠；手掌由原限速机械臂轨迹约束驱动，未模拟整机动力学。',
            'H1六通道协议依厂家手册；关节映射、摩擦、驱动参数、传感器换算待实测辨识，不能直接作为真机验证通过。',
            '官网11关节与V1.2手册12关节冲突；当前CAD拇指融合，使用10关节/6驱动的明确近似模型。',
            '反馈来自仿真，电流/温度未建模；所有硬件接口关闭。',
        ]+state['limitations'][1:]
        return state
