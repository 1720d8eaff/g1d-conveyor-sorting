#!/usr/bin/env python3
"""Continuous original-writer grasp cycle. Commands require explicit --execute.

The web second-step action supplies this flag once. Importing this file has no
device effects. Candidate/network acquisition remains in the existing adapter.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from g1_move.conveyor_dynamic_model import (RIGHT_ARM_HELD_FEEDBACK_TOLERANCE_RAD,
    RIGHT_SHOULDER_PITCH_FEEDBACK_TOLERANCE_RAD)
WAIT_STATE_TIMEOUT_S = .8
ACTIVE_STATE_TIMEOUT_S = .3
RIGHT_ARM_TRANSIENT_RECHECK_MAX_RAD = .016


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def append_event(run, event, **fields):
    # Startup diagnostics exist even before the model or arm stream is ready.
    with (Path(run)/'dynamic_events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(event=event, at_unix_s=time.time(),
            at_monotonic_s=time.monotonic(), **fields), ensure_ascii=False, allow_nan=False)+'\n')


class BoardStateReadError(RuntimeError):
    def __init__(self, error, diagnostic):
        self.diagnostic = diagnostic
        phase = '运动中' if diagnostic['motion_active'] else '启动等待阶段'
        super().__init__(f'{phase}读取机器人状态失败（{diagnostic["elapsed_s"]:.3f} 秒）：{error}')


class HeldJointDrift(RuntimeError):
    def __init__(self, joint, deviation):
        self.joint, self.deviation = joint, deviation
        super().__init__(f'抓取期间应保持的右臂或腰关节发生变化：{joint} 偏差 {deviation:.4f} rad')


class BoardStateReader:
    """Only held startup reads get more time; commands never use this path."""
    def __init__(self, waiting_board, active_board, record, *, clock=time.monotonic):
        self.waiting_board, self.active_board = waiting_board, active_board
        self.record, self.clock = record, clock

    def read(self, phase, *, motion_active=False):
        board = self.active_board if motion_active else self.waiting_board
        started = self.clock()
        diagnostic = dict(phase=phase, motion_active=motion_active,
                          endpoint='/state/live', timeout_s=board.timeout)
        try:
            result = board.request('/state/live')
        except Exception as exc:
            diagnostic['elapsed_s'] = self.clock()-started
            causes, cause = [], exc
            while cause is not None and cause not in causes:
                causes.append(cause)
                cause = cause.__cause__
            timed_out = any(isinstance(c, TimeoutError)
                            or isinstance(getattr(c, 'reason', None), TimeoutError) for c in causes)
            diagnostic.update(error_code='board_state_timeout' if timed_out else
                              'board_state_rejected' if isinstance(exc, ValueError) else 'board_state_unavailable',
                              error_type=type(exc).__name__, cause_type=type(causes[-1]).__name__)
            self.record('board_state_error', **diagnostic, error=str(exc))
            raise BoardStateReadError(str(exc), diagnostic) from exc
        # KeyboardInterrupt/SIGTERM deliberately bypass Exception: no GET retry,
        # no swallowing STOP, and no action request through the waiting client.
        elapsed = self.clock()-started
        if not motion_active or elapsed >= .15:
            self.record('board_state_read', **diagnostic, elapsed_s=elapsed,
                        backend_state=result.get('backend_state'), feedback_fresh=result.get('feedback_fresh'))
        return result


def check_live(live, record, frozen, *, session_id=None, control_mode='fixed',
               sorting_right_roll=False, ignore_sorting_right_roll_held=False):
    from g1_move.joints import RIGHT_JOINTS, WAIST_JOINTS
    from g1_move.conveyor_held_right import RIGHT_ROLL, SORTING_ROLL_LIMIT_RAD
    if (live.get('backend_state') != 'ARMED' or live.get('feedback_fresh') is not True
            or live.get('command_writer_error')
            or live.get('active_goal_id') not in (None, session_id)
            or (live.get('stop_status') or {}).get('request_id') != record.get('control_cycle_stop_id')):
        raise RuntimeError('原控制周期停止、反馈失效或被其他轨迹接管')
    positions = live['positions']
    if ignore_sorting_right_roll_held and not math.isfinite(positions[RIGHT_ROLL]):
        raise RuntimeError('分拣右肩滚转反馈不是有限关节位置')
    held_waist = WAIST_JOINTS if control_mode == 'fixed' else WAIST_JOINTS[1:]
    nominal = record.get('nominal_joint_positions', frozen)
    changed = [(n, abs(positions[n]-frozen[n])) for n in RIGHT_JOINTS
               if not (ignore_sorting_right_roll_held and n == RIGHT_ROLL)
               if abs(positions[n]-frozen[n]) > (
                   RIGHT_SHOULDER_PITCH_FEEDBACK_TOLERANCE_RAD
                   if n == 'right_shoulder_pitch_joint' else
                   SORTING_ROLL_LIMIT_RAD if sorting_right_roll and n == RIGHT_ROLL else
                   RIGHT_ARM_HELD_FEEDBACK_TOLERANCE_RAD)]
    changed += [(n, min(abs(positions[n]-frozen[n]), abs(positions[n]-nominal[n])))
                for n in held_waist if not min(frozen[n], nominal[n])-.008 <= positions[n]
                <= max(frozen[n], nominal[n])+.008]
    if changed:
        joint, deviation = max(changed, key=lambda row: row[1])
        raise HeldJointDrift(joint, deviation)
    return positions


def check_live_with_right_recheck(live, reader, phase, record, frozen, *,
                                  session_id=None, control_mode='fixed', sleep=time.sleep,
                                  right_roll_window=None, ignore_sorting_right_roll_held=False):
    """Confirm held-right-arm excursions on fresh board samples.

    No command is sent during the recheck. Only a history-stable sorting roll
    within the existing 0.016 rad transient ceiling may persist in the old
    mode. Sorting may explicitly ignore that one joint's held reference;
    other right joints, waist, STOP and stale feedback still abort.
    """
    if ignore_sorting_right_roll_held:
        right_roll_window = None

    def checked(candidate):
        if right_roll_window is not None:
            from g1_move.conveyor_held_right import RIGHT_ROLL
            deviation = right_roll_window.observe(candidate, frozen)
        positions = check_live(candidate, record, frozen, session_id=session_id,
                               control_mode=control_mode,
                               sorting_right_roll=right_roll_window is not None,
                               ignore_sorting_right_roll_held=ignore_sorting_right_roll_held)
        if (right_roll_window is not None
                and deviation > RIGHT_ARM_HELD_FEEDBACK_TOLERANCE_RAD
                and not right_roll_window.is_stable(candidate, frozen)):
            right_roll_window.confirmed = False
            raise HeldJointDrift(RIGHT_ROLL, deviation)
        return positions

    from g1_move.conveyor_held_right import RIGHT_ROLL
    try:
        positions = checked(live)
    except HeldJointDrift as first:
        from g1_move.joints import RIGHT_JOINTS
        if first.joint not in RIGHT_JOINTS or first.deviation > RIGHT_ARM_TRANSIENT_RECHECK_MAX_RAD:
            raise
        last_error = first
        stamp = live.get('sample_monotonic')
        stable_count = 0
        needs_stable_roll = (right_roll_window is not None and first.joint == RIGHT_ROLL
                             and first.deviation > RIGHT_ARM_HELD_FEEDBACK_TOLERANCE_RAD)
        for attempt in range(2):
            sleep(.02)
            candidate = reader.read(phase, motion_active=True)
            fresh = (stamp is None or (isinstance(candidate.get('sample_monotonic'), (int, float))
                     and candidate['sample_monotonic'] > stamp))
            if not fresh:
                continue
            stamp = candidate.get('sample_monotonic', stamp)
            try:
                positions = checked(candidate)
            except HeldJointDrift as exc:
                if exc.joint not in RIGHT_JOINTS or exc.deviation > RIGHT_ARM_TRANSIENT_RECHECK_MAX_RAD:
                    raise
                last_error = exc
                stable_count = 0
                continue
            if needs_stable_roll:
                stable_count += 1
                if stable_count < 2:
                    continue
                right_roll_window.confirmed = True
            return candidate, positions, dict(joint=first.joint,
                initial_deviation_rad=first.deviation, fresh_samples=attempt+1)
        raise last_error
    if (right_roll_window is None or
            abs(positions[RIGHT_ROLL]-frozen[RIGHT_ROLL]) <= RIGHT_ARM_HELD_FEEDBACK_TOLERANCE_RAD):
        return live, positions, None
    if right_roll_window.confirmed:
        return live, positions, None
    # A narrow sorting-only exception needs two additional fresh samples. The
    # original reference and absolute 0.016 rad bound stay in force throughout.
    stamp = live.get('sample_monotonic')
    for attempt in range(2):
        sleep(.02)
        candidate = reader.read(phase, motion_active=True)
        if (type(candidate.get('sample_monotonic')) not in (int, float)
                or candidate['sample_monotonic'] <= stamp):
            raise HeldJointDrift(RIGHT_ROLL, abs(positions[RIGHT_ROLL]-frozen[RIGHT_ROLL]))
        stamp = candidate['sample_monotonic']
        positions = checked(candidate)
    right_roll_window.confirmed = True
    return candidate, positions, dict(joint=RIGHT_ROLL,
        initial_deviation_rad=abs(live['positions'][RIGHT_ROLL]-frozen[RIGHT_ROLL]),
        fresh_samples=2, stable_sorting_roll=True)


def check_planned_target_observation(tracker, anchor, board_now, *, after_seq=None,
                                     wait_for_confirmation=False, diagnostic=None,
                                     max_age_s=.5, max_displacement_m=.01):
    """A fit may reject a displaced object as an outlier; inspect raw vision too."""
    import numpy as np
    observation = tracker.last_observation
    if observation is None:
        return False
    age = board_now-observation['timestamp_s']
    if age < 0. or age > max_age_s or (after_seq is not None and observation['seq'] <= after_seq):
        return False
    raw_tcp = np.asarray(observation['position_m'])+tracker.offset
    displacement = float(np.linalg.norm(raw_tcp-np.asarray(anchor)))
    if diagnostic is not None:
        diagnostic.update(frame_id='AGV_link', source_seq=observation['seq'], age_s=age,
            raw_center_m=observation['position_m'], raw_tcp_m=raw_tcp.tolist(),
            anchor_m=np.asarray(anchor).tolist(), tcp_offset_m=np.asarray(tracker.offset).tolist(),
            raw_displacement_m=displacement, T_base_torso=observation.get('T_base_torso'),
            target_camera_m=observation.get('target_camera_m'),
            pixel_bounds=observation.get('pixel_bounds'),
            accepted_by_motion_model=observation.get('accepted_by_motion_model'),
            camera_pose_evidence=observation.get('camera_pose_evidence'))
    if displacement > max_displacement_m:
        if wait_for_confirmation:
            if diagnostic is not None:
                diagnostic['reason'] = 'target_shift_from_planned_anchor'
            return False
        raise RuntimeError(f'真实视觉发现方块已移动超过 {max_displacement_m*100:g} 厘米，原路径不再适用')
    return True


def prediction_diagnostic(estimate, tracker, board_now, lead_s, model_latency_s):
    """Small, JSON-only evidence; rejected estimates need the numbers too."""
    fit = estimate.get('estimate') or {}
    observation = tracker.last_observation or {}
    stamp = observation.get('timestamp_s')
    return dict(ready=estimate.get('ready', False), reason=estimate.get('reason'),
        position_source=estimate.get('position_source'),
        fresh_observation=estimate.get('fresh_observation'),
        static_assumption=estimate.get('static_assumption', False),
        source_seq=observation.get('seq'),
        observation_age_s=None if stamp is None else board_now-stamp,
        prediction_lead_s=lead_s, model_cycle_s=model_latency_s,
        **{key: fit.get(key) for key in ('model_position_radius_99_m', 'horizon_s',
            'reliable_observations', 'observation_span_s', 'fit_rms_m')})


def alignment_snapshot(observation, offset, planned_tcp, measured_tcp, commanded_tcp, board_now):
    """Separate vision/pose drift from command tracking in the fixed AGV frame."""
    import numpy as np
    measured = np.asarray(measured_tcp, dtype=float)
    commanded = np.asarray(commanded_tcp, dtype=float)
    planned = None if planned_tcp is None else np.asarray(planned_tcp, dtype=float)
    center = None if observation is None else np.asarray(observation['position_m'], dtype=float)
    observed_tcp = None if center is None else center+np.asarray(offset, dtype=float)
    planned_delta = None if planned is None or observed_tcp is None else planned-observed_tcp
    command_delta = commanded-measured
    return dict(frame_id='AGV_link', source_seq=None if observation is None else observation['seq'],
        observation_board_receipt_s=None if observation is None else observation['timestamp_s'],
        state_board_monotonic_s=float(board_now),
        observation_age_s=None if observation is None else float(board_now-observation['timestamp_s']),
        target_camera_m=None if observation is None else observation.get('target_camera_m'),
        pixel_bounds=None if observation is None else observation.get('pixel_bounds'),
        T_base_torso_at_frame=None if observation is None else observation.get('T_base_torso'),
        camera_pose_evidence=None if observation is None else observation.get('camera_pose_evidence'),
        observed_object_center_m=None if center is None else center.tolist(),
        observed_grasp_tcp_m=None if observed_tcp is None else observed_tcp.tolist(),
        planned_grasp_tcp_m=None if planned is None else planned.tolist(),
        planned_minus_observed_m=None if planned_delta is None else planned_delta.tolist(),
        planned_observed_distance_m=None if planned_delta is None else float(np.linalg.norm(planned_delta)),
        measured_tcp_m=measured.tolist(), commanded_tcp_m=commanded.tolist(),
        command_minus_measured_m=command_delta.tolist(),
        command_tracking_distance_m=float(np.linalg.norm(command_delta)))


def joint_state_diagnostics(positions, command):
    """Copy the existing feedback and writer samples into JSON-safe telemetry."""
    return dict(measured_joint_positions={name: float(value) for name, value in positions.items()},
                writer_command_positions={name: float(value) for name, value in command.items()})


def stationary_final_estimate(estimate, reference, board_now, timeout_s):
    """Keep a stopped-belt grasp fixed through hand-induced partial visibility.

    The point is the checked plan's anchor. Its last confirming observation's
    timestamp remains unchanged; later fragments cannot extend the deadline.
    """
    import numpy as np
    age = board_now-reference['confirmed_at_s']
    ready = 0 <= age <= timeout_s
    return dict(estimate, ready=ready,
        reason=None if ready else 'stationary_final_reference_expired',
        tcp_m=np.asarray(reference['tcp_m']), center_m=np.asarray(reference['center_m']),
        velocity_m_s=np.zeros(3), age_s=age, radius_m=None, predicted=True,
        position_source='static_final_plan_anchor', fresh_observation=False,
        static_assumption=True, reference_source_seq=reference['source_seq'])


def preview_moving_candidates(model, positions, command, candidates, shift, velocity):
    """Choose a same-frame grasp with a feasible local step, without commands.

    This is a local preview, not a complete-path claim. Keep each candidate's
    coupled position/orientation; never substitute the first candidate's pose.
    """
    import numpy as np
    attempts = []
    for candidate in candidates[:8]:
        point = np.asarray(candidate['position_m']) + shift
        preview = model.propose(positions, point+[0., 0., .04],
            candidate['rotation'], velocity, .05, command)
        attempts.append(dict(candidate_id=candidate['id'], blocked=preview['blocked'],
                             reason=preview['report'].get('reason')))
        if not preview['blocked']:
            return {**candidate, 'position_m': point}, attempts
    return None, attempts


def run(args):
    import numpy as np
    from g1_move.hardware_control import BoardHTTPClient
    from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy, MovingGraspTarget, ClosureProgress
    from g1_move.conveyor_dynamic_model import DynamicRobotModel
    from g1_move.conveyor_dynamic_vision import LatestVision
    from g1_move.conveyor_real_hand import RealHandStream, DEFAULT_SOCKET, DEFAULT_HOST
    from g1_move.conveyor_stream_client import ContinuousArmSession
    from g1_move.conveyor_grasp_planner import GraspStagePlanner, JointPathFollower, mapped_candidates
    from g1_move.conveyor_frame_consistency import support_plane_scene_audit
    from g1_move.conveyor_camera_pose import camera_pose_for_frame, FramePoseUnavailable
    from g1_move.conveyor_control_mode import validate_grasp_control_mode
    from g1_move.conveyor_sim import _quat_rotation, _rotation_error
    from g1_move.conveyor_planning_recovery import (PlanningRejection, recover_planning_failure,
                                                  prepared_command_origin)
    from g1_move.conveyor_prediction_display import build_display_predictions, build_motion_preview
    from g1_move.conveyor_target_motion import normalize_motion_settings

    def record_event(event, **fields):
        append_event(args.run, event, **fields)
    record_event('run_started', phase='initializing')
    spec = importlib.util.spec_from_file_location('original_grasp_validation', ROOT/'tools/run_conveyor_real_grasp.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    target = original.target_binding(load(args.target))
    full_target = load(args.target)
    request = load(full_target['request_path'])
    object_color = request.get('object_color', request.get('color', 'yellow'))
    if object_color not in ('yellow', 'green'):
        raise ValueError('连续抓取缺少已选定的方块颜色')
    record, prepared, _ = original.load_prepared(args.prepared_run)
    cfg = load(ROOT/'config/hardware.json')
    motion_path = getattr(args, 'target_motion', None)
    motion_settings = normalize_motion_settings(load(motion_path) if motion_path else None)
    stationary_trial = motion_settings['mode'] == 'manual' and motion_settings['manual_speed_cm_s'] == 0.
    # Coarse approach tolerates a small observed shift; the final servo uses
    # the observed target, rather than demanding millimetric path anchoring.
    target_tolerance_m = .03 if stationary_trial else .01
    control_mode = validate_grasp_control_mode(getattr(args, 'control_mode', None)
        or cfg.get('conveyor_grasp_control_mode', 'coordinated'))
    cfg['conveyor_grasp_control_mode'] = control_mode
    board = BoardHTTPClient(cfg['forwarded_url'], ROOT/cfg['token_file'], timeout=ACTIVE_STATE_TIMEOUT_S)
    waiting_board = BoardHTTPClient(cfg['forwarded_url'], ROOT/cfg['token_file'], timeout=WAIT_STATE_TIMEOUT_S)
    state_reader = BoardStateReader(waiting_board, board, record_event)
    first_live = state_reader.read('initializing')
    if first_live.get('continuous_control_available') is not True:
        raise RuntimeError('原控制器尚未加载连续抓取接口；本次没有发送动作')
    if first_live.get('waist_feedback_history_available') is not True:
        raise RuntimeError('板端尚未加载同帧腰部反馈接口，无法启用新版连续抓取；本次没有发送动作')
    frozen = dict(first_live['positions'])
    check_live(first_live, record, frozen, control_mode=control_mode)
    recovery_path = Path(args.prepared_run)/'last_planning_recovery.json'
    previous_recovery = load(recovery_path) if recovery_path.exists() else None
    command_origin = prepared_command_origin(first_live, record, previous_recovery)
    if first_live.get('board_clock_id') != cfg['lift_reference_source']['boot_id']:
        raise RuntimeError('立柱高度记录与本次机器人启动不一致')
    model = DynamicRobotModel(ROOT, prepared, cfg)
    measured = model.observe(frozen)
    torso = np.asarray(measured['T_base_torso'])
    coordinate_audit = support_plane_scene_audit(request, torso, prepared.get('scene_readback', {}))
    save(args.run/'coordinate_consistency.json', coordinate_audit)
    record_event('coordinate_consistency', phase='initializing', report=coordinate_audit)
    T_base_camera = torso @ np.asarray(request['T_torso_camera'])
    initial_tcp = torso[:3, :3] @ np.asarray(target['tcp_target_torso']['position_m']) + torso[:3, 3]
    target_rotation = torso[:3, :3] @ _quat_rotation(target['tcp_target_torso']['quaternion_xyzw'])
    tracker = MovingGraspTarget(target['source_session'], request['camera_serial'], T_base_camera,
                                request['observed_object_center_camera_m'], initial_tcp,
                                moving_camera=True, motion_settings=motion_settings)
    def current_motion_preview(board_now):
        source = tracker.last_motion_observation or {}
        return build_motion_preview(tracker.history, now_s=board_now,
            T_fixed_display=source.get('T_base_torso', torso), source_seq=source.get('seq'),
            source_sample_id=source.get('sample_id'), source_session=target['source_session'])
    record_event('execution_contract', control_mode=control_mode, joint_names=model.joint_names,
        target_frame='AGV_link', camera_pose='measured_frame_waist',
        arm_speed_rad_s=model.arm_speed, waist_speed_rad_s=model.waist_speed,
        target_motion=motion_settings,
        target_tolerance_m=target_tolerance_m,
        speed_profile=model.speed_profile, grasp_mapping=full_target.get('source_mode'))
    policy = DynamicGraspPolicy()
    hand_config = load(ROOT/'config/conveyor_legacy_hand.json')['commands']
    open_angles = [0 if v is None else v for v in hand_config['PREOPEN']['six_channel_values']]
    close_angles = [0 if v is None else v for v in hand_config['CLOSE']['six_channel_values']]
    hand, vision, arm = RealHandStream(
        ssh_socket=cfg.get('conveyor_control_ssh_socket', DEFAULT_SOCKET),
        host=cfg.get('board', DEFAULT_HOST)), LatestVision(object_color=object_color), ContinuousArmSession(
        board, speed_profile=model.speed_profile)
    closure = None
    preopen_seq = None
    started = next_report = time.monotonic()
    latest_frame_seq = -1
    completed = recovered_hold = hand_close_sent = False
    lifting_mode = False
    previous_command_at = None
    model_latency_s, update_latency_s = .05, 0.
    events = []
    global_plan = None
    local_candidate = None
    motion_candidates = mapped_candidates(full_target, torso)
    approach_follower = None
    planned_frame_seq = None
    startup_proposal = None
    update_count = 0
    global_wait_started_at = None
    static_final_reference = None

    def send_update(positions):
        nonlocal update_count
        before = arm.positions.copy()
        if update_count == 0:
            record_event('arm_first_update_requested', phase=policy.stage,
                session_id=arm.session_id,
                requested_max_delta_rad=max(abs(positions[n]-before[n]) for n in before))
        reply = arm.update(positions)
        if update_count == 0:
            record_event('arm_first_update_ack', phase=policy.stage,
                session_id=arm.session_id,
                sequence=(reply or {}).get('stream', {}).get('seq'),
                writer_max_delta_rad=max(abs(arm.positions[n]-before[n]) for n in before),
                physical_motion_verified=False)
        update_count += 1
        return reply

    def current_alignment(positions, measured, board_now, plan_anchor=None):
        # The writer snapshot is synchronized from the same board-state read
        # before the next update is sent. FK is pure and sends no command.
        writer = arm.positions if arm.active else command_origin
        writer_q = {**model._resolve(positions), **writer}
        writer_tcp = model._fk(model._tcp_chain, writer_q)[:3, 3]
        return alignment_snapshot(tracker.last_observation, tracker.offset, plan_anchor,
            measured['position_m'], writer_tcp, board_now)

    def accept_vision_packet(packet, live, board_now):
        nonlocal latest_frame_seq
        if not packet:
            return 'waiting_for_vision_worker'
        metadata = packet.get('metadata') or {}
        # Identity must be checked before sequence deduplication: a restarted
        # camera may begin at a lower sequence number than the previous source.
        if (metadata.get('source_session', target['source_session']) != target['source_session']
                or metadata.get('camera_serial', request['camera_serial']) != request['camera_serial']):
            raise RuntimeError('相机身份或采集会话改变')
        if packet.get('error'):
            reason = str(packet['error'])
            if reason in ('source_frame_stale', 'waiting_for_vision_worker'):
                record_event('vision_frame_wait', phase=policy.stage if arm.active else 'waiting',
                    reason=reason, source_seq=metadata.get('seq'))
                return reason
            # A stopped worker, clock mismatch or malformed frame is not a
            # missing observation. Do not start from an older cached target.
            raise RuntimeError('实时视觉通道异常：'+reason)
        measurement = packet.get('measurement') or {}
        if measurement.get('status') == 'ready' and measurement.get('object_color') != object_color:
            raise RuntimeError('实时跟踪目标与本轮抓取颜色不一致')
        if metadata.get('seq', -1) <= latest_frame_seq:
            # The latest frame can remain a valid "no detection" observation
            # over several control ticks. Deduplication must not turn that gap
            # into permission to resume an older cached successful target.
            if (metadata.get('seq') == latest_frame_seq
                    and measurement.get('status', 'ready') != 'ready'):
                return measurement.get('reason') or 'waiting_target_observation'
            return
        age = board_now-metadata['board_received_monotonic_s']
        if age > .7:
            return 'source_frame_stale'
        if age < 0:
            return 'waiting_frame_pose'
        try:
            camera_pose, frame_torso, pose_evidence = camera_pose_for_frame(model, live,
                metadata['board_received_monotonic_s'], request['T_torso_camera'])
        except FramePoseUnavailable as exc:
            # No extrapolated camera pose. A frame beyond this feedback history
            # is picked up with a new state read on the next loop.
            record_event('frame_pose_wait', reason=str(exc), seq=metadata['seq'])
            return 'waiting_frame_pose'
        else:
            tracker.observe(packet['measurement'], metadata, T_base_camera=camera_pose,
                T_base_torso=frame_torso, pose_evidence=pose_evidence)
            latest_frame_seq = metadata['seq']
            if packet['measurement'].get('status', 'ready') != 'ready':
                return packet['measurement'].get('reason') or 'waiting_target_observation'
    labels = {'approaching': '连续跟随接近', 'descending': '跟随下降',
              'closing': '边跟随边闭手', 'lifting': '随带离开后抬升 5 厘米',
              'holding': '保持并核对抓持', 'completed': '抬升动作结束'}
    try:
        vision.start()
        hand.start()
        with (args.run/'dynamic_trace.jsonl').open('w') as trace:
            while True:
                tick = time.monotonic()
                live = state_reader.read(policy.stage if arm.active else 'waiting', motion_active=arm.active)
                state_received_at = time.monotonic()
                state_rtt_s = state_received_at-tick
                positions = check_live(live, record, frozen, session_id=arm.session_id if arm.active else None,
                                       control_mode=control_mode)
                board_now = live['sample_monotonic']
                if live.get('board_clock_id') != first_live['board_clock_id']:
                    raise RuntimeError('机器人启动会话改变')
                if arm.active:
                    arm.sync_writer_snapshot(live.get('stream'))
                packet = vision.read_latest()
                vision_gap_reason = accept_vision_packet(packet, live, board_now)
                measured = model.observe(positions)
                hand_state = hand.read_latest()
                if hand_state.get('error'):
                    raise RuntimeError('手部通道异常：'+hand_state['error'])
                if preopen_seq is None and hand_state.get('ready'):
                    preopen_seq = hand.preopen(target['object_width_m'])
                    record_event('preopen_sent', phase='waiting', command_seq=preopen_seq)
                if preopen_seq is not None:
                    ack = hand_state.get('command_acks', {}).get(preopen_seq, {})
                    if ack.get('status') in ('rejected', 'timeout', 'cancelled'):
                        raise RuntimeError('手部预形未完成：'+str(ack))
                else:
                    ack = {}
                prediction_lead_s = min(.2, model_latency_s+(state_rtt_s+update_latency_s)/2.)
                prediction_now = board_now+time.monotonic()-state_received_at
                estimate = tracker.predict(prediction_now, prediction_lead_s=prediction_lead_s,
                    allow_occlusion=(stationary_trial and arm.active) or policy.stage in ('descending', 'closing'))
                if static_final_reference is not None:
                    estimate = stationary_final_estimate(estimate, static_final_reference, prediction_now,
                        getattr(policy.config, 'occlusion_timeout_s', 20.))
                if not arm.active:
                    if (not vision_gap_reason and estimate.get('ready') and hand_state.get('ready')
                            and ack.get('status') == 'controller_ack'):
                        if (global_plan is None and local_candidate is None
                                and np.linalg.norm(estimate['velocity_m_s']) <= .003):
                            save(args.run/'dynamic_progress.json', dict(stage='planning_grasp',
                                message='正在检查多个抓取候选的接近、下降和抬升路径'))
                            candidates = mapped_candidates(full_target, torso)
                            shift = estimate['tcp_m']-initial_tcp
                            for candidate in candidates:
                                candidate['position_m'] += shift
                            planned_frame_seq = tracker.last_observation['seq']
                            record_event('whole_stage_planning_started', phase='waiting', candidate_count=len(candidates))
                            global_plan = GraspStagePlanner(model).plan(positions,
                                command_origin, candidates)
                            save(args.run/'whole_stage_plan.json', global_plan)
                            record_event('whole_stage_planning_finished', phase='waiting',
                                status=global_plan['status'], elapsed_s=global_plan['elapsed_s'])
                            if global_plan['status'] != 'planned':
                                reasons = sorted({row.get('reason', 'unknown') for row in global_plan['attempts']})
                                raise PlanningRejection('本次多分支搜索未找到完整路径（并非已证明目标不可达）：'
                                    +', '.join(reasons or [global_plan.get('reason', 'unknown')]), 'waiting')
                            tracker.offset += np.asarray(global_plan['target_position_m'])-estimate['tcp_m']
                            target_rotation = np.asarray(global_plan['target_rotation'])
                            approach_follower = JointPathFollower(global_plan, target_tolerance_m=target_tolerance_m)
                            record_event('grasp_alignment_reference', phase='waiting',
                                alignment=current_alignment(positions, measured, board_now,
                                    approach_follower.anchor))
                            # Planning consumed time. Fetch new feedback/image/hand
                            # on the next loop before making ANY arm request.
                            continue
                        preview_started = time.monotonic()
                        if approach_follower is not None:
                            if np.linalg.norm(estimate['tcp_m']-approach_follower.anchor) > target_tolerance_m:
                                raise RuntimeError(f'规划期间目标已移动超过 {target_tolerance_m*100:g} 厘米，请重新观察规划')
                            fresh_target = check_planned_target_observation(tracker,
                                approach_follower.anchor, board_now, after_seq=planned_frame_seq,
                                max_displacement_m=target_tolerance_m)
                            preview = (approach_follower.step(model, positions, command_origin,
                                .05, estimate['tcp_m']) if fresh_target else
                                dict(blocked=True, report=dict(reason='waiting_new_frame_after_planning')))
                        else:
                            # Existing moving-object local following remains distinct
                            # from the whole-stage stationary-target planning result.
                            if local_candidate is None:
                                selected, attempts = preview_moving_candidates(model, positions,
                                    command_origin, motion_candidates,
                                    estimate['tcp_m']-initial_tcp, estimate['velocity_m_s'])
                                record_event('moving_candidate_preview', phase='waiting',
                                    attempts=attempts, selected_candidate_id=(selected or {}).get('id'))
                                if selected is not None:
                                    tracker.offset += selected['position_m']-estimate['tcp_m']
                                    target_rotation = selected['rotation']
                                    local_candidate = selected
                                    # A batch can take several control periods. Pair
                                    # fresh feedback/image before starting the writer.
                                    continue
                                raise PlanningRejection('当前抓取候选没有可行的连续接近步进', 'waiting')
                            else:
                                preview = model.propose(positions, estimate['tcp_m']+[0., 0., .04],
                                    target_rotation, estimate['velocity_m_s'], .05,
                                    command_origin)
                        if not preview['blocked']:
                            # Preview can itself take a camera period. Account
                            # for that elapsed time and the measured next-step
                            # cost before starting, rather than using a 50 ms
                            # guess and failing on the first active iteration.
                            model_latency_s = time.monotonic()-preview_started
                            prediction_lead_s = min(.2, model_latency_s+(state_rtt_s+update_latency_s)/2.)
                            prediction_now = board_now+time.monotonic()-state_received_at
                            # Processing runs independently while CAD is busy.
                            # Consume its newest frame if the existing feedback
                            # history can pair it, keeping the proposal bound to
                            # the same measured pose and command used to check it.
                            packet = vision.read_latest()
                            vision_gap_reason = accept_vision_packet(packet, live, prediction_now)
                            estimate = tracker.predict(prediction_now, prediction_lead_s=prediction_lead_s)
                            hand_state = hand.read_latest()
                            record_event('startup_prediction_check', phase='waiting',
                                prediction=prediction_diagnostic(estimate, tracker, prediction_now,
                                    prediction_lead_s, model_latency_s))
                            if not vision_gap_reason and estimate.get('ready') and hand_state.get('ready'):
                                if (approach_follower is not None and
                                        np.linalg.norm(estimate['tcp_m']-approach_follower.anchor) > target_tolerance_m):
                                    raise RuntimeError(f'启动检查期间目标预测移动超过 {target_tolerance_m*100:g} 厘米，请重新观察规划')
                                if approach_follower is not None:
                                    if not check_planned_target_observation(tracker,
                                            approach_follower.anchor, prediction_now, after_seq=planned_frame_seq,
                                            max_displacement_m=target_tolerance_m):
                                        continue
                                record_event('arm_start_requested', phase='waiting')
                                arm.start()
                                previous_command_at = time.monotonic()
                                if approach_follower is not None:
                                    # start returns the original writer's actual
                                    # setpoint. Only reuse a preview tied to that
                                    # same command; otherwise hold and recompute.
                                    same_origin = all(abs(arm.positions[n]-command_origin[n]) <= 1e-6
                                                      for n in arm.positions)
                                    startup_proposal = (preview if same_origin else
                                        dict(blocked=False, positions=arm.positions.copy()))
                                    if not same_origin:
                                        record_event('startup_preview_command_changed', phase='approaching')
                                events.append(dict(stage='continuous_arm_started', at_unix_s=time.time()))
                                record_event('continuous_arm_started', phase=policy.stage,
                                             session_id=arm.session_id)
                            else:
                                preview = dict(blocked=True, report=dict(reason=vision_gap_reason or estimate.get('reason')
                                    or 'waiting_fresh_hand_after_preview'))
                    if not arm.active:
                        waiting_motion = current_motion_preview(board_now)
                        waiting = dict(stage='waiting',
                            message='保持预动作，正在建立运动估计与手部预形',
                            reason=(vision_gap_reason or (preview['report']['reason'] if estimate.get('ready')
                                    and hand_state.get('ready') and ack.get('status') == 'controller_ack'
                                    else estimate.get('reason'))), elapsed_s=tick-started,
                            state_read_s=state_rtt_s, hand_ready=hand_state.get('ready', False),
                            preopen_status=ack.get('status'), vision_error=(packet or {}).get('error'),
                            prediction=prediction_diagnostic(estimate, tracker, prediction_now,
                                prediction_lead_s, model_latency_s),
                            telemetry=dict(source_session=target['source_session'],
                                sample_id=waiting_motion['sample_id'],
                                source_seq=waiting_motion['source_seq'], frame_id='torso_link',
                                motion_preview=waiting_motion,
                                display_predictions=waiting_motion['display_predictions']))
                        if tick >= next_report:
                            save(args.run/'dynamic_progress.json', waiting)
                            trace.write(json.dumps(dict(board_monotonic_s=board_now, **waiting),
                                                   ensure_ascii=False)+'\n')
                            trace.flush()
                            next_report = tick+.2
                        if tick-started > 30. and not hand_state.get('ready'):
                            raise RuntimeError('未收到新鲜手部反馈')
                        time.sleep(.05)
                        continue
                if not hand_state.get('ready'):
                    raise RuntimeError('手部反馈过期')
                close_evidence = closure.update(hand_state) if closure is not None else {'ready': False}
                if close_evidence.get('progress'):
                    model.set_hand_closure(float(np.clip(min(close_evidence['progress']), 0., 1.)))
                observation = tracker.last_observation
                frame_torso = np.asarray((observation or {}).get('T_base_torso', torso))
                rotation_error = float(np.linalg.norm(_rotation_error(target_rotation, np.asarray(measured['rotation']))))
                path_pending = approach_follower is not None and not approach_follower.finished
                alignment = current_alignment(positions, measured, board_now,
                    approach_follower.anchor if approach_follower is not None else None)
                if path_pending or policy.stage == 'approaching':
                    # The explicit stopped-belt trial can finish its checked
                    # approach through expected hand occlusion. The predictor
                    # retains the real observation's age and expires at 20 s.
                    static_observation_available = stationary_trial and estimate.get('ready')
                    observation_max_age = getattr(policy.config, 'occlusion_timeout_s', 20.) if static_observation_available else .5
                    diagnostic = prediction_diagnostic(estimate, tracker, prediction_now,
                        prediction_lead_s, model_latency_s)
                    target_check = {}
                    fresh_target = (check_planned_target_observation(
                        tracker, approach_follower.anchor, prediction_now,
                        wait_for_confirmation=True, diagnostic=target_check,
                        max_age_s=observation_max_age, max_displacement_m=target_tolerance_m) if path_pending else
                        observation is not None and 0 <= prediction_now-observation['timestamp_s'] <= observation_max_age)
                    point = estimate.get('tcp_m')
                    if path_pending:
                        target_check['predicted_tcp_m'] = None if point is None else np.asarray(point).tolist()
                        if point is not None:
                            predicted_displacement = float(np.linalg.norm(
                                np.asarray(point)-approach_follower.anchor))
                            target_check['predicted_displacement_m'] = predicted_displacement
                            if estimate.get('ready') and predicted_displacement > target_tolerance_m:
                                fresh_target = False
                                target_check.setdefault('reason', 'predicted_target_shift_from_planned_anchor')
                    wait_event = 'global_approach_wait' if path_pending else 'local_approach_wait'
                    if (vision_gap_reason and not static_observation_available) or not fresh_target or not estimate.get('ready'):
                        wait_now = time.monotonic()
                        if global_wait_started_at is None:
                            global_wait_started_at = wait_now
                        wait_elapsed_s = wait_now-global_wait_started_at
                        if wait_elapsed_s > 2.:
                            record_event(wait_event+'_timeout', prediction=diagnostic,
                                wait_elapsed_s=wait_elapsed_s, update_count=update_count,
                                target_check=target_check)
                            raise PlanningRejection(
                                '接近阶段连续等待新鲜且可靠的目标观测超过 2 秒', 'approaching')
                        # Refresh only the held setpoint. Neither a stale image
                        # nor an uncertain prediction can advance the path or
                        # close the hand. Persistent loss returns via the same
                        # checked preaction recovery as other planning failures.
                        update_started = time.monotonic()
                        send_update(arm.positions)
                        policy.pause_approach(board_now, measured['position_m'])
                        update_latency_s = time.monotonic()-update_started
                        previous_command_at = time.monotonic()
                        waiting = dict(stage='approaching', waiting=True,
                            message='保持当前位置，等待新的目标观测稳定后继续接近',
                            reason=(vision_gap_reason or target_check.get('reason') or (estimate.get('reason') if fresh_target else
                                    'fresh_target_required_during_global_approach')),
                            wait_elapsed_s=wait_elapsed_s,
                            path_index=approach_follower.index if path_pending else None,
                            prediction=diagnostic, target_check=target_check, alignment=alignment)
                        waiting.update(joint_state_diagnostics(positions, arm.positions))
                        record_event(wait_event, **waiting)
                        save(args.run/'dynamic_progress.json', waiting)
                        trace.write(json.dumps(dict(board_monotonic_s=board_now, **waiting))+'\n')
                        trace.flush()
                        time.sleep(.02)
                        continue
                    if global_wait_started_at is not None:
                        global_wait_started_at = None
                        previous_command_at = time.monotonic()
                        startup_proposal = None
                if path_pending:
                    model_started = time.monotonic()
                    dt = max(.005, min(.2, model_started-previous_command_at+model_latency_s))
                    if startup_proposal is not None:
                        proposal, startup_proposal = startup_proposal, None
                    else:
                        proposal = approach_follower.step(model, positions, arm.positions, dt, estimate['tcp_m'])
                        model_latency_s = time.monotonic()-model_started
                    if proposal is not None:
                        if proposal['blocked']:
                            raise PlanningRejection('全局路径实测接缝不可行：'+str(proposal['report']), 'approaching')
                        update_started = time.monotonic()
                        send_update(proposal['positions'])
                        update_latency_s = time.monotonic()-update_started
                        previous_command_at = time.monotonic()
                        if tick >= next_report:
                            def path_torso(point):
                                return (frame_torso[:3, :3].T@(np.asarray(point)-frame_torso[:3, 3])).tolist()
                            path_telemetry = dict(source_session=target['source_session'],
                                sample_id=observation['sample_id'], source_seq=observation['seq'], frame_id='torso_link',
                                display_predictions=build_display_predictions(tracker.history,
                                    now_s=board_now, T_fixed_display=frame_torso,
                                    source_seq=observation['seq'], source_sample_id=observation['sample_id']),
                                control_frame_id='AGV_link', stage='approaching',
                                tcp_position_m=path_torso(measured['position_m']),
                                target_position_m=path_torso(approach_follower.anchor+[0., 0., .04]),
                                predicted_position_m=path_torso(estimate['tcp_m']),
                                selected_candidate_id=global_plan['candidate_id'],
                                waist_mode=control_mode, controlled_joint_names=model.joint_names,
                                camera_pose_evidence=observation.get('camera_pose_evidence'),
                                physical_grasp_verified=False)
                            path_telemetry['alignment'] = alignment
                            path_telemetry.update(target_position_source=estimate.get('position_source'),
                                target_observation_age_s=estimate.get('age_s'))
                            path_telemetry['motion_preview'] = current_motion_preview(board_now)
                            path_telemetry.update(joint_state_diagnostics(positions, arm.positions))
                            update = dict(stage='approaching', message='沿已检查的完整路径接近方块',
                                planner='global_path_then_visual_servo', path_index=approach_follower.index,
                                path_points=len(approach_follower.path), model_cycle_s=model_latency_s,
                                telemetry=path_telemetry)
                            save(args.run/'dynamic_progress.json', update)
                            trace.write(json.dumps(dict(board_monotonic_s=board_now, **update))+'\n')
                            trace.flush()
                            next_report = tick+.2
                        policy.pause_approach(board_now, measured['position_m'])
                        time.sleep(.005)
                        continue
                    record_event('global_approach_finished', phase='approaching')
                    if stationary_trial:
                        static_final_reference = dict(tcp_m=approach_follower.anchor.tolist(),
                            center_m=(approach_follower.anchor-tracker.offset).tolist(),
                            confirmed_at_s=observation['timestamp_s'], source_seq=observation['seq'],
                            confirming_observed_center_m=observation['position_m'])
                        record_event('static_final_target_locked', phase='approaching',
                            reference=static_final_reference)
                        estimate = stationary_final_estimate(estimate, static_final_reference, prediction_now,
                            getattr(policy.config, 'occlusion_timeout_s', 20.))
                action = policy.step(board_now, measured['position_m'], rotation_error, estimate,
                    closure_ready=close_evidence['ready'],
                    observed_center=observation['position_m'] if observation else None,
                    observed_age_s=board_now-observation['timestamp_s'] if observation else None)
                if action.get('waiting'):
                    # Keep the existing command while short occlusion prediction
                    # matures; never send stale waypoints or restart a trajectory.
                    update_started = time.monotonic()
                    send_update(arm.positions)
                    update_latency_s = time.monotonic()-update_started
                    previous_command_at = time.monotonic()
                    motion_observation = tracker.last_motion_observation
                    if motion_observation is None or board_now-motion_observation['timestamp_s'] > .5:
                        raise RuntimeError('目标预测超出误差或时间范围：'+str(action['reason']))
                else:
                    model_started = time.monotonic()
                    control_dt = max(.005, min(.2, model_started-previous_command_at+model_latency_s))
                    proposal = model.propose(positions, action['position_m'], target_rotation,
                        action['velocity_m_s'], control_dt, arm.positions,
                        captured=policy.stage in ('lifting', 'holding', 'completed'))
                    model_latency_s = time.monotonic()-model_started
                    if proposal['blocked']:
                        reason = '本次连续步进不可行：'+str(proposal['report'])
                        if not hand_close_sent and policy.stage in ('approaching', 'descending', 'closing'):
                            raise PlanningRejection(reason, 'descending' if policy.stage == 'closing' else policy.stage)
                        raise RuntimeError(reason)
                    update_started = time.monotonic()
                    send_update(proposal['positions'])
                    update_latency_s = time.monotonic()-update_started
                    previous_command_at = time.monotonic()
                    if action.get('close_now'):
                        hand_close_sent = True
                        seq = hand.close()
                        closure = ClosureProgress(hand_state, seq, open_angles, close_angles)
                        events.append(dict(stage='close_sent_while_tracking', at_unix_s=time.time()))
                        record_event('close_sent_while_tracking', phase=policy.stage, command_seq=seq)
                    if policy.stage == 'lifting' and not lifting_mode:
                        vision.set_lifting(True)
                        lifting_mode = True
                def in_torso(point):
                    return (frame_torso[:3, :3].T @ (np.asarray(point)-frame_torso[:3, 3])).tolist()
                telemetry = dict(source_session=target['source_session'],
                    sample_id=observation['sample_id'] if observation else None,
                    source_seq=observation['seq'] if observation else None, frame_id='torso_link',
                    display_predictions=build_display_predictions(tracker.history,
                        now_s=board_now, T_fixed_display=frame_torso,
                        source_seq=observation['seq'] if observation else None,
                        source_sample_id=observation['sample_id'] if observation else None),
                    control_frame_id='AGV_link',
                    predicted_position_m=in_torso(estimate['tcp_m']) if estimate.get('ready') else None,
                    target_position_m=in_torso(action['position_m']) if 'position_m' in action else None,
                    tcp_position_m=in_torso(measured['position_m']), stage=policy.stage,
                    prediction_age_s=estimate.get('age_s'), prediction_radius_m=estimate.get('radius_m'),
                    target_position_source=estimate.get('position_source'),
                    prediction_lead_s=prediction_lead_s, model_cycle_s=model_latency_s,
                    closure=close_evidence, physical_grasp_verified=action.get('physical_grasp_verified', False),
                    selected_candidate_id=(global_plan['candidate_id'] if global_plan else
                                           (local_candidate or full_target.get('selected_candidate') or {}).get('id')),
                    waist_mode=control_mode, controlled_joint_names=model.joint_names,
                    camera_pose_evidence=(observation or {}).get('camera_pose_evidence'))
                telemetry['alignment'] = alignment
                telemetry['motion_preview'] = current_motion_preview(board_now)
                telemetry.update(joint_state_diagnostics(positions, arm.positions))
                trace.write(json.dumps(dict(board_monotonic_s=board_now, **telemetry), ensure_ascii=False)+'\n')
                if tick >= next_report:
                    save(args.run/'dynamic_progress.json', dict(stage=policy.stage,
                        message=labels[policy.stage], telemetry=telemetry))
                    trace.flush()
                    next_report = tick+.2
                if policy.stage == 'completed':
                    arm.finish()
                    deadline = time.monotonic()+arm.finish_timeout_s
                    while time.monotonic() < deadline:
                        final = state_reader.read('finishing', motion_active=True)
                        state = final.get('stream') or {}
                        if state.get('session_id') == arm.session_id and state.get('finished'):
                            if not arm.confirm_finished(state):
                                raise RuntimeError('连续控制没有正常结束')
                            completed = True
                            return dict(status='completed', completed=True, motion_completed=True,
                                planning_strategy='global_approach_then_visual_servo' if global_plan else 'moving_local_servo',
                                selected_candidate_id=telemetry['selected_candidate_id'],
                                physical_grasp_verified=action['physical_grasp_verified'],
                                verification='visual_lift_and_relative_hold' if action['physical_grasp_verified'] else 'motion_completed_grasp_unverified',
                                lift_command_m=.05, holding_observation_pose=True, control_released=False,
                                events=events, mode='continuous_tracking', waist_mode=control_mode,
                                controlled_joint_names=model.joint_names)
                        time.sleep(.05)
                    raise RuntimeError('未收到连续控制结束确认')
                time.sleep(max(0., policy.config.period_s-(time.monotonic()-tick)))
    except PlanningRejection as exc:
        if hand_close_sent:
            raise RuntimeError('闭手后不能按规划失败返回预动作') from exc
        record_event('planning_failure', reason=str(exc), phase=exc.stage, motion_started=arm.active)
        def validate_recovery_live(live):
            check_live(live, record, frozen, session_id=arm.session_id if arm.active else None,
                       control_mode=control_mode)
            if live.get('board_clock_id') != first_live['board_clock_id']:
                raise RuntimeError('返回预动作期间机器人启动会话改变')
        def check_recovery_hand():
            state = hand.read_latest()
            if state.get('error') or state.get('ready') is not True:
                raise RuntimeError('返回预动作期间手部通道异常或反馈过期')
        result = recover_planning_failure(exc, arm=arm,
            read_live=lambda: state_reader.read('returning', motion_active=arm.active),
            validate_live=validate_recovery_live, record=record, model=model,
            hand_check=check_recovery_hand, report=lambda **fields: save(args.run/'dynamic_progress.json', fields),
            command_origin=command_origin)
        if result['recovery']['motion_started']:
            save(recovery_path, result['recovery'])
        record_event('planning_failure_recovered', **result['recovery'])
        recovered_hold = True
        return result
    finally:
        if not completed and not recovered_hold:
            # Arm STOP is independent of the asynchronous hand release.
            try: board.request('/conveyor/stop', {})
            except Exception: pass
            try:
                stop_seq = hand.stop()
                deadline = time.monotonic()+.5
                while time.monotonic() < deadline:
                    if hand.read_latest().get('command_acks', {}).get(stop_seq, {}).get('status') in ('published', 'controller_ack'):
                        break
                    time.sleep(.02)
            except Exception: pass
        vision.close()
        hand.close_transport()
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--prepared-run', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--control-mode', choices=('coordinated', 'fixed'), default=None)
    parser.add_argument('--target-motion', type=Path, help='This trial\'s immutable target speed selection')
    args = parser.parse_args()
    if not args.execute:
        parser.error('continuous execution requires explicit --execute from the second-step action')
    args.run.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('流程已取消')))
    try:
        result = run(args)
        save(args.run/'real_grasp_result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        result = dict(status='error', completed=False, error=str(exc), physical_grasp_verified=False)
        if isinstance(exc, BoardStateReadError):
            result['diagnostic'] = exc.diagnostic
        append_event(args.run, 'run_failed', error=str(exc),
                     diagnostic=result.get('diagnostic'), error_type=type(exc).__name__)
        save(args.run/'real_grasp_result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
