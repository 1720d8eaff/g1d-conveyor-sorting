#!/usr/bin/env python3
"""One-shot predicted intercept through the original held robot writer.

Only the web second-step supplies --execute. This module has no import-time
device effects. Entry search uses a private reference trajectory while current
vision keeps updating the target until grasp startup. After that anchor is
locked, feedback controls the approach, downward envelope, hand close and
5 cm lift. Optional precision evidence is collected from the existing vision
cache by a separate thread and analyzed only after motion ends; a visible
point-cloud centroid is not treated as the true cube center.
"""
import argparse
from collections import deque
import importlib.util
import json
from pathlib import Path
import signal
import shutil
import sys
import time
import traceback
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# The post-lock centroid recorder was not useful in the three 11:05-11:11
# physical misses. Keep it offline until its visible-centroid bias is checked;
# this also removes its synchronous camera snapshot from the control loop.
POSTLOCK_VISUAL_DIAGNOSTICS_ENABLED = False
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'tools'))
from run_conveyor_dynamic_grasp import (BoardStateReadError, BoardStateReader,
    check_live, check_live_with_right_recheck, load, save, append_event,
    WAIT_STATE_TIMEOUT_S, ACTIVE_STATE_TIMEOUT_S)
from g1_move.conveyor_real_hand import hand_feedback_fault_diagnostics


def waiting_result(reason, *, taught_hold=False):
    return dict(status='planning_waiting_taught_height' if taught_hold else 'planning_failure_recovered', completed=False,
        planning_failure_reason=str(reason), control_released=False,
        physical_grasp_verified=False, motion_goals_submitted=0,
        holding_taught_height=taught_hold,
        recovery=dict(returned_to_preaction=not taught_hold, measured_arrival=not taught_hold,
                      nominal_arrival=True, motion_started=False, held_origin_verified=taught_hold))


def planning_failure_details(plan):
    """Keep the path blocker visible if a subsequent vision retry also fails."""
    groups = {}
    for attempt in plan.get('attempts', []):
        validation = attempt.get('plan_validation') or {}
        moving = validation.get('moving_path') or validation
        report = moving.get('failed_cad_report') or {}
        failure_kind = moving.get('failure_kind')
        endpoint = attempt.get('failure') or {}
        if attempt.get('reason') == 'grasp_cad' and endpoint.get('kind') == 'cad':
            report = endpoint.get('report') or {}
            failure_kind = 'cad'
        pair = report.get('minimum_pair')
        if failure_kind != 'cad' or not pair or len(pair) != 2:
            continue
        key = tuple(sorted(pair))
        group = groups.setdefault(key, dict(blocking_pair=list(pair), blocking_attempts=0,
            minimum_distance_m=report.get('minimum_distance_m'), margin_m=report.get('margin_m')))
        group['blocking_attempts'] += 1
        distance = report.get('minimum_distance_m')
        if distance is not None:
            previous = group['minimum_distance_m']
            group['minimum_distance_m'] = distance if previous is None else min(previous, distance)
    details = dict(status=plan['status'], reason=plan.get('reason') or plan['status'],
        elapsed_s=plan.get('elapsed_s'), cad_queries=plan.get('cad_queries'),
        candidate_attempts=len(plan.get('attempts', [])), blocking_pair=None, blocking_attempts=0,
        minimum_distance_m=None, margin_m=None)
    if groups:
        details.update(max(groups.values(), key=lambda row: row['blocking_attempts']))
    message = '完整路径规划未通过：'+details['reason']
    if details['blocking_pair']:
        message += '；模型间隙不足：'+' / '.join(details['blocking_pair'])
        if details['minimum_distance_m'] is not None and details['margin_m'] is not None:
            message += f"（{details['minimum_distance_m']*1000:.2f} / 要求 {details['margin_m']*1000:.2f} mm）"
    details['message'] = message
    return details


def persist_recovery_hold(path, recovery, *, height_hold_path=None):
    """Replace the origin binding only after the new recovery is durable."""
    record = dict(recovery)
    previous = Path(height_hold_path) if height_hold_path is not None else None
    archived = None
    if previous is not None and previous.exists():
        archived = previous.with_name(previous.stem+'.superseded-'+uuid4().hex+'.json')
        record['supersedes_height_teaching'] = dict(source_path=str(previous.resolve()),
            archived_path=str(archived.resolve()), successor_stream_session_id=record.get('stream_session_id'))
    save(path, record)
    if archived is not None:
        previous.rename(archived)
    return record


def record_failed_update(board, event, error, **timing):
    """Capture the first failure before STOP cleanup can replace its reason."""
    event('grasp_update_failed', error=str(error), **timing)
    try:
        live = board.request('/state/live')
    except Exception as exc:
        event('grasp_update_failure_state', read_error=str(exc))
        return
    stream = live.get('stream') or {}
    event('grasp_update_failure_state',
        **{key: live.get(key) for key in ('backend_state', 'feedback_fresh',
            'sample_monotonic', 'active_goal_id', 'command_writer_error')},
        stream={key: stream.get(key) for key in ('session_id', 'seq', 'phase',
            'reason', 'active', 'finished', 'completed', 'backend_monotonic',
            'expires_at_monotonic', 'started_at_monotonic')})


def locked_tcp_error(measured_tcp_m, locked_target):
    """Diagnostic TCP error at one board sample; positive along means ahead."""
    measured = np.asarray(measured_tcp_m, dtype=float)
    target = np.asarray(locked_target['tcp_m'], dtype=float)
    velocity = np.asarray(locked_target['velocity_m_s'], dtype=float)
    delta = measured-target
    speed = float(np.linalg.norm(velocity[:2]))
    along = velocity[:2]/speed if speed > 1e-9 else None
    return dict(along_belt_m=float(np.dot(delta[:2], along)) if along is not None else None,
                cross_belt_m=float(np.dot(delta[:2], [-along[1], along[0]]))
                    if along is not None else None,
                vertical_m=float(delta[2]),
                belt_direction_agv_xy=along.tolist() if along is not None else None,
                reference='measured_tcp_minus_locked_tcp_at_board_sample',
                positive_along='ahead_of_object_motion')


def static_alignment_visual_check(track, locked, board_now_s):
    """Check the existing vision cache without changing the locked grasp point."""
    from g1_move.conveyor_dynamic_vision import MAX_AGE_S
    if not track.ready or not track.samples:
        raise RuntimeError('静态对准缺少当前有效方块观测，请停稳后重新开始')
    stamp, center = track.samples[-1][1:3]
    age = float(board_now_s-stamp)
    shift = np.asarray(center, dtype=float)-np.asarray(locked.center_m, dtype=float)
    if not np.isfinite(age) or not 0. <= age <= MAX_AGE_S:
        raise RuntimeError('静态对准视觉已过期，不能把旧位置当作当前方块')
    if shift.shape != (3,) or not np.isfinite(shift).all() or np.linalg.norm(shift[:2]) > .01:
        raise RuntimeError('静态对准中方块观测位移超过 1 cm，请确认停带并重新观察')
    return dict(seq=track.last_seq, source_board_s=float(stamp), observation_age_s=age,
                center_agv_m=np.asarray(center).tolist(), center_shift_agv_m=shift.tolist(),
                applied_to_target=False)


def prepare_localized_candidates(target, request, track_input, torso, candidates,
                                 config, taught_profile, *, cube_profile=None,
                                 board_clock_id=None):
    """Bind one center definition to both the network frame and its track.

    Candidates have already received the legacy bias and taught R/Z. The
    experimental cube offset is TOTAL TCP-minus-center, so its XY replacement
    must not receive that legacy bias a second time.
    """
    from g1_move.conveyor_cube_localization import (localization_mode,
        camera_center, CUBE_MODE, NETWORK_MODE, validate_profile, apply_cube_targets)
    loc_mode = localization_mode(config)
    if track_input.get('localization_mode', NETWORK_MODE) != loc_mode:
        raise ValueError('定位模式在三帧确认后发生变化，请重新开始本轮')
    if loc_mode == CUBE_MODE:
        if taught_profile is None or track_input.get('confirmation_frame_id') != 'AGV_link':
            raise ValueError('方块中心定位需要既有示教姿态和工位坐标系确认')
        if track_input.get('position_definition') != 'cube_geometric_center':
            raise ValueError('三帧轨迹不是方块几何中心，不能混用点云质心')
        for sample in track_input.get('samples', []):
            if (sample.get('position_definition') != 'cube_geometric_center'
                    or not board_clock_id
                    or (sample.get('camera_pose_evidence') or {}).get('board_clock_id') != board_clock_id):
                raise ValueError('方块轨迹的中心定义或板端时钟与当前实验不一致')
        profile = validate_profile(cube_profile, config=config,
            taught_profile=taught_profile, request=request, target=target)
    camera_point = camera_center(request, loc_mode)
    camera = np.asarray(torso) @ np.asarray(request['T_torso_camera'])
    center = camera[:3, :3] @ camera_point + camera[:3, 3]
    evidence = dict(localization_mode=loc_mode,
        position_definition='cube_geometric_center' if loc_mode == CUBE_MODE else 'visible_point_cloud_centroid',
        source_session=request['source_session'], camera_serial=request['camera_serial'], seq=request['seq'],
        center_camera_m=camera_point.tolist(), center_agv_m=center.tolist(),
        physical_calibration_verified=False)
    if loc_mode == CUBE_MODE:
        original = candidates
        localized = apply_cube_targets(candidates, center, profile)
        # Multiple network origins now describe the same fixed TCP pose. Keep
        # the first original ID/rank, not repeated IK searches of identical
        # geometry under different candidate IDs. The full comparison stays
        # in the evidence below; distinct R/Z would still remain separate.
        candidates = []
        for row in localized:
            if not any(np.allclose(row['position_m'], old['position_m'], atol=1e-10, rtol=0.)
                       and np.allclose(row['rotation'], old['rotation'], atol=1e-10, rtol=0.)
                       for old in candidates):
                candidates.append(row)
        evidence.update(profile=profile, applied_to_target=True,
            offset_agv_xy_m=profile['offset_agv_xy_m'], existing_bias_included_once=True,
            network_candidate_count=len(original), distinct_tcp_target_count=len(candidates),
            equivalent_candidates_collapsed=len(localized)-len(candidates),
            retained_candidate_ids=[row['id'] for row in candidates],
            candidates=[dict(id=row['id'], position_m=np.asarray(row['position_m']).tolist(),
                rotation=np.asarray(row['rotation']).tolist(),
                previous_network_tcp_agv_m=np.asarray(old['position_m']).tolist(),
                delta_agv_m=(np.asarray(row['position_m'])-np.asarray(old['position_m'])).tolist())
                for row, old in zip(localized, original)])
    return center, candidates, evidence


def first_confirmed_finger_motion(closure, hand_state):
    """Find the first fresh post-CLOSE feedback meeting the existing 3-unit rule."""
    ack = (hand_state.get('command_acks') or {}).get(closure.command_seq) or {}
    ack_board_s = ack.get('board_monotonic_s')
    angle = hand_state.get('angle') or {}
    feedback_board_s = angle.get('received_board_monotonic_s')
    if (ack.get('command') != 'close' or ack.get('status') not in ('published', 'controller_ack')
            or type(ack_board_s) not in (int, float) or not np.isfinite(ack_board_s)
            or type(feedback_board_s) not in (int, float) or not np.isfinite(feedback_board_s)
            or feedback_board_s <= max(closure.initial_stamp, ack_board_s)
            or angle.get('finger_ids') != [1, 2, 3, 4, 5, 6]):
        return None
    try:
        values = np.asarray(angle.get('values'), dtype=float)
    except (TypeError, ValueError):
        return None
    if values.shape != (6,) or not np.isfinite(values).all():
        return None
    if np.min(closure.initial[[2, 3]]-values[[2, 3]]) < 3.:
        return None
    return dict(close_command_ack_board_s=float(ack_board_s),
                finger_motion_feedback_board_s=float(feedback_board_s),
                close_ack_to_finger_motion_s=float(feedback_board_s-ack_board_s),
                initial_closing_finger_angles=closure.initial[[2, 3]].tolist(),
                moving_closing_finger_angles=values[[2, 3]].tolist(),
                hand_angle_unit='driver_native_register')


def write_postlock_vision_diagnostics(frames, correction, model, mount, emit,
                                      *, close_board_s=None, total_frame_count=None,
                                      close_command_returned_host_monotonic_s=None):
    """Analyze buffered RGB-D/waist snapshots after the arm writer has ended."""
    from g1_move.conveyor_online_visual import observe_latest_locked_frame
    latest = None
    for packet, live in frames:
        result = observe_latest_locked_frame(packet, live=live, model=model,
                                             mount=mount, correction=correction)
        if result.get('reason') != 'nonadvancing_frame':
            latest = result
            emit('online_visual_frame', **result, applied_to_motion=False)
    if close_board_s is not None:
        fit = correction.fit
        visual_age = (close_board_s-fit['source_board_s'] if fit is not None else None)
        candidate_phase = (float(np.clip(fit['phase_offset_m']+
            fit['speed_delta_m_s']*visual_age,
            -correction.limits.max_phase_correction_m,
            correction.limits.max_phase_correction_m))
            if visual_age is not None and 0. <= visual_age <= correction.limits.occlusion_extrapolation_s
            else None)
        emit('online_visual_close_diagnostic',
             close_precommand_board_sample_s=close_board_s,
             close_command_returned_host_monotonic_s=close_command_returned_host_monotonic_s,
             frame_count=len(frames),
             total_frame_count=(total_frame_count if total_frame_count is not None else len(frames)),
             truncated_frame_count=max(0, (total_frame_count if total_frame_count is not None else len(frames))-len(frames)),
             candidate_fit=fit,
             candidate_phase_at_precommand_sample_m=candidate_phase,
             candidate_visual_age_at_precommand_sample_s=visual_age,
             latest_frame=latest,
             applied_to_motion=False)


def write_precision_evidence(run_dir, snapshot, locked, model, mount, emit):
    """Persist bounded shadow evidence only after completion/STOP cleanup."""
    from g1_move.conveyor_precision_diagnostics import analyze_precision_shadow
    from g1_move.conveyor_precision_report import summarize_attempt
    run_dir = Path(run_dir)
    frames = snapshot['frames']
    raw_path = run_dir/'precision_shadow_frames.jsonl'
    with raw_path.open('w') as stream:
        for packet, live in frames:
            stream.write(json.dumps(dict(packet=packet, live=live), ensure_ascii=False,
                                    allow_nan=False)+'\n')
    events = [json.loads(line) for line in (run_dir/'dynamic_events.jsonl').read_text().splitlines()
              if line.strip()]
    report = analyze_precision_shadow(frames, stats=snapshot['stats'], locked=locked,
        events=events, model=model, mount=mount)
    save(run_dir/'precision_shadow_report.json', report)
    emit('precision_shadow_recorded', paired_frames=len(frames),
         observation_covers_close=report['observation_covers_close'],
         last_observation_age_at_close_s=report['last_observation_age_at_close_s'],
         geometry_anchor_available=report['geometry_anchor_available'],
         sampler=snapshot['stats'], applied_to_motion=False,
         report_path=str((run_dir/'precision_shadow_report.json').resolve()))
    save(run_dir/'precision_attempt_report.json', summarize_attempt(run_dir))


def run(args):
    from g1_move.hardware_control import BoardHTTPClient
    from g1_move.conveyor_camera_pose import camera_pose_for_frame, FramePoseUnavailable
    from g1_move.conveyor_control_mode import validate_grasp_control_mode
    from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy, ClosureProgress
    from g1_move.conveyor_dynamic_model import DynamicRobotModel
    from g1_move.conveyor_dynamic_vision import LatestVision, MAX_AGE_S as VISION_MAX_AGE_S
    from g1_move.conveyor_online_visual import LockedVisualCorrection
    from g1_move.conveyor_precision_shadow import PrecisionShadowSampler
    from g1_move.conveyor_grasp_planner import GraspStagePlanner, JointPathFollower, mapped_candidates
    from g1_move.conveyor_planning_recovery import (PlanningRejection, recover_planning_failure,
        wait_for_preaction_hand_feedback)
    from g1_move.conveyor_predictive_grasp import (ThreeFrameTrack, LockedTrajectory, GraspControlPeriod,
        apply_configured_grasp_bias,
        path_duration_s, start_decision, predictive_grasp_config,
        load_taught_height_profile, load_height_teach_hold, predictive_command_origin)
    from g1_move.conveyor_taught_height import apply_taught_height
    from g1_move.conveyor_static_alignment import StaticAlignmentHold, validate_static_alignment_request
    from g1_move.conveyor_tracking_profile import (predictive_execution_config,
        resolve_tracking_limits, tracking_motion_scale)
    from g1_move.conveyor_real_hand import RealHandStream, DEFAULT_SOCKET, DEFAULT_HOST
    from g1_move.conveyor_sim import _rotation_error
    from g1_move.conveyor_stream_client import ContinuousArmSession
    from g1_move.conveyor_target_motion import normalize_motion_settings
    from g1_move.conveyor_intercept_timing import moving_handoff_estimate
    from g1_move.conveyor_moving_reachability import check_moving_reachability
    from g1_move.conveyor_entry_wait import wait_for_entry
    from g1_move.conveyor_entry_process import EntryWindowProcess
    from g1_move.conveyor_entry_frame import resolve_confirmation_torso
    from g1_move.conveyor_cube_localization import (localization_mode, camera_center,
        CUBE_MODE, LocalizationUnavailable)
    from g1_move.conveyor_ambiguity_recovery import (AmbiguityRecoveryAnchor,
        PrestartTargetAmbiguity, RetryBudget)

    height_fields = dict(taught_grasp_height_m=None, height_mode='原策略')
    def event(name, **fields):
        append_event(args.run, name, **fields)
    def progress(stage, message, **fields):
        speed_scale = height_fields.get('grasp_speed_scale', 1.)
        if speed_scale > 1. and stage in ('approaching', 'descending', 'lifting'):
            message += f'（第二步机械臂 {speed_scale:g}×）'
        fields['telemetry'] = {**height_fields, **fields.get('telemetry', {})}
        save(args.run/'dynamic_progress.json', dict(stage=stage, message=message, **fields))

    spec = importlib.util.spec_from_file_location('original_grasp_validation',
                                                   ROOT/'tools/run_conveyor_real_grasp.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    full_target = load(args.target)
    original.target_binding(full_target)
    request = load(full_target['request_path'])
    # Discovery may choose either color, but continuous observation belongs
    # to that one selected target. Legacy yellow-only requests lack the field.
    object_color = request.get('object_color', request.get('color', 'yellow'))
    if object_color not in ('yellow', 'green'):
        raise ValueError('本轮抓取缺少已确定的黄色或绿色目标')
    height_fields['object_color'] = object_color
    record, prepared, _ = original.load_prepared(args.prepared_run)
    sort_after_lift = bool(getattr(args, 'sort_after_lift', False))
    if sort_after_lift:
        from g1_move.conveyor_sorting_hardware import validate_hardware_sorting_layout
        # This check happens before the board/hand sessions are even created.
        # A second validation is made after lift and along the place path.
        validate_hardware_sorting_layout(ROOT, prepared)
        if request.get('object_color') not in ('yellow', 'green'):
            raise ValueError('抓后分拣需要已锁定的黄色或绿色目标')
        if full_target.get('object_color') != request['object_color']:
            raise ValueError('本次目标颜色与抓取请求颜色不一致，请重新确认目标')
        if args.control_mode != 'coordinated' or getattr(args, 'static_alignment_only', False):
            raise ValueError('抓后分拣需要八自由度 coordinated 抓取且不能仅做静态对准')
    cfg = predictive_execution_config(load(ROOT/'config/hardware.json'))
    loc_mode = localization_mode(cfg)
    requested_loc_mode = getattr(args, 'localization_mode', None)
    if requested_loc_mode is not None and requested_loc_mode != loc_mode:
        raise ValueError('网页确认与执行器的定位模式不一致，请重新开始')
    height_fields.update(localization_mode=loc_mode,
        localization_experimental=loc_mode == CUBE_MODE)
    effective_limits = resolve_tracking_limits(cfg)
    motion_speed_scale = tracking_motion_scale(effective_limits['speed_profile'])
    height_fields.update(grasp_speed_scale=motion_speed_scale,
                         tracking_speed_profile=effective_limits['speed_profile'],
                         arm_speed_rad_s=effective_limits['arm_speed_rad_s'],
                         waist_speed_rad_s=effective_limits['waist_speed_rad_s'])
    event('grasp_speed_configured', **height_fields)
    taught_profile = load_taught_height_profile(ROOT/'config/conveyor_taught_height.json')
    taught_height = taught_profile is not None
    if taught_height:
        height_fields.update(taught_grasp_height_m=taught_profile['height_m'],
                             height_mode='固定 Z 目标与手姿，按 X/Y 对齐闭合',
                             approach_direction='vertical_xy_then_z', approach_angle_deg=90.,
                             approach_angle_semantics='vertical_tcp_path_not_physical_finger_axis',
                             orientation_mode='saved_taught_rotation')
    motion = normalize_motion_settings(load(args.target_motion))
    static_alignment_only = validate_static_alignment_request(
        enabled=getattr(args, 'static_alignment_only', False),
        operator_static_confirmed=getattr(args, 'operator_static_confirmed', False),
        motion=motion, taught_height=taught_height)
    if static_alignment_only:
        height_fields.update(static_alignment_only=True, operator_static_confirmed=True,
            height_mode='静态高位对准保持；不下降、不闭手、不抓后抬升')
    if motion['mode'] != 'manual':
        raise ValueError('预测抓取必须提供网页手填基准速度和方向')
    moving_intercept = motion['manual_speed_cm_s'] > 0.
    entry_mode = moving_intercept and cfg.get('conveyor_wait_for_reachable_entry', True)
    watch_motion_started = False
    mode = validate_grasp_control_mode(args.control_mode)
    cfg['conveyor_grasp_control_mode'] = mode
    board = BoardHTTPClient(cfg['forwarded_url'], ROOT/cfg['token_file'], timeout=ACTIVE_STATE_TIMEOUT_S)
    waiting_board = BoardHTTPClient(cfg['forwarded_url'], ROOT/cfg['token_file'], timeout=WAIT_STATE_TIMEOUT_S)
    state_reader = BoardStateReader(waiting_board, board, event)
    first_live = state_reader.read('initializing')
    if (first_live.get('continuous_control_available') is not True
            or first_live.get('waist_feedback_history_available') is not True):
        raise RuntimeError('板端连续控制或同帧腰部反馈接口尚不可用')
    frozen = dict(first_live['positions'])
    check_live(first_live, record, frozen, control_mode=mode)
    recovery_path = Path(args.prepared_run)/'last_planning_recovery.json'
    height_hold_path = Path(args.prepared_run)/'last_height_teach_hold.json'
    height_hold = load_height_teach_hold(height_hold_path)
    previous_recovery = load(recovery_path) if recovery_path.exists() and height_hold is None else None
    command_origin = predictive_command_origin(first_live, record,
        height_hold=height_hold, recovery=previous_recovery)
    if height_hold is not None:
        save(args.run/'height_teaching_command_origin.json', dict(
            source_path=str(height_hold_path.resolve()), sidecar=height_hold,
            verified_joint_positions=command_origin))
    def wait_without_motion(reason):
        if ambiguity_recovered:
            raise RuntimeError('同目标恢复后完整规划未通过：'+str(reason))
        if watch_motion_started:
            raise PlanningRejection(str(reason), 'waiting')
        result = waiting_result(reason, taught_hold=height_hold is not None)
        if height_hold is not None:
            progress('planning_grasp', '本次未启动机械臂，继续保持手调高度。'+str(reason))
        return {**result, **height_fields}
    if first_live.get('board_clock_id') != cfg['lift_reference_source']['boot_id']:
        raise RuntimeError('立柱高度记录与本次机器人启动不一致')
    model = DynamicRobotModel(ROOT, prepared, cfg)
    measured = model.observe(frozen)
    track_input = load(args.track)
    torso = resolve_confirmation_torso(track_input, request,
        np.asarray(measured['T_base_torso']), moving=moving_intercept or loc_mode == CUBE_MODE)
    candidates = mapped_candidates(full_target, torso)
    if not candidates or any(row.get('tilt_deg', 0.) > 25.+1e-8
                             for row in full_target.get('planning_candidates', [])):
        raise ValueError('缺少不超过 25 度的同帧抓姿')
    candidates, bias = apply_configured_grasp_bias(candidates, torso, request['T_torso_camera'], cfg)
    robot_left_bias = np.asarray(bias['left_offset_agv_m'])
    robot_forward_bias = np.asarray(bias['forward_offset_agv_m'])
    height_fields.update(bias_frame=bias['frame_id'], base_left_offset_m=bias['base_left_m'],
                         base_forward_offset_m=bias['base_forward_m'])
    event('grasp_bias_applied', **bias,
          upward_m=cfg.get('conveyor_grasp_upward_offset_m', 0.))
    height_fields.update(robot_left_offset_m=(bias['base_left_m'] if bias['frame_id'] == 'AGV_link'
                                             else bias['legacy_robot_left_m']),
                         robot_left_offset_agv_m=robot_left_bias.tolist())
    event('robot_left_grasp_bias_applied', **height_fields)
    height_fields.update(robot_forward_offset_m=(bias['base_forward_m'] if bias['frame_id'] == 'AGV_link'
                                                else bias['legacy_robot_forward_m']),
                         robot_forward_offset_agv_m=robot_forward_bias.tolist())
    event('robot_forward_grasp_bias_applied', **height_fields)
    if taught_height:
        transform = (full_target.get('mapping') or {}).get('T_grasp_tcp_derived')
        candidates = apply_taught_height(candidates, taught_profile, transform)
        evidence = dict(profile=taught_profile, T_grasp_tcp_derived=transform,
            applied_after_configured_bias=True, grasp_bias=bias, upward_bias_superseded=True,
            robot_left_offset_agv_m=robot_left_bias.tolist(),
            robot_forward_offset_agv_m=robot_forward_bias.tolist(),
            candidates=[dict(id=row['id'], position_m=row['position_m'].tolist(),
                             rotation=row['rotation'].tolist()) for row in candidates])
        save(args.run/'taught_grasp_height_applied.json', evidence)
        event('taught_grasp_height_applied', **height_fields,
              evidence_path=str((args.run/'taught_grasp_height_applied.json').resolve()))
    reference_center, candidates, localization_evidence = prepare_localized_candidates(
        full_target, request, track_input, torso, candidates, cfg, taught_profile,
        cube_profile=load(ROOT/'config/conveyor_cube_localization.json') if loc_mode == CUBE_MODE else None,
        board_clock_id=first_live['board_clock_id'])
    save(args.run/'grasp_localization_applied.json', localization_evidence)
    height_fields.update(localization_position_definition=localization_evidence['position_definition'],
        localization_offset_agv_xy_m=localization_evidence.get('offset_agv_xy_m'),
        localization_physical_calibration_verified=False)
    event('grasp_localization_selected', **height_fields,
        source_seq=request['seq'], center_agv_m=reference_center.tolist())
    if (track_input['source_session'] != request['source_session']
            or track_input['camera_serial'] != request['camera_serial']
            or track_input['manual_speed_cm_s'] != motion['manual_speed_cm_s']
            or track_input.get('manual_direction') != motion.get('manual_direction')):
        raise ValueError('三帧轨迹与本轮网络输入不一致')
    track = ThreeFrameTrack(track_input['source_session'], track_input['camera_serial'],
                            motion['manual_speed_cm_s'], horizontal_only=taught_height,
                            manual_direction=motion.get('manual_direction'),
                            collect_speed_history=cfg.get('conveyor_predictive_visual_speed_correction', False))
    for row in track_input['samples']:
        p = (np.asarray(row['center_agv_m']) if track_input.get('confirmation_frame_id') == 'AGV_link'
             else torso[:3, :3]@np.asarray(row['center_torso_m'])+torso[:3, 3])
        if not track.observe(row['source_session'], row['camera_serial'], row['seq'],
                             row['board_received_monotonic_s'], p):
            raise ValueError('三帧轨迹有重复、跨会话或无效目标')
    if not track.ready:
        raise ValueError('同一方块尚未获得三次连续、跨越至少 0.35 秒的有效定位')
    event('target_confirmed', confirmation=track.snapshot(), candidate_count=len(candidates),
          network_inference_once=True)

    if static_alignment_only and loc_mode != CUBE_MODE:
        # A diagnostic stays detached from candidates, reference_center and
        # the visible-centroid track. It must never silently become a grasp.
        try:
            from g1_move.conveyor_cube_anchor_session import confirmed_cube_anchor_preview
            anchor_preview = confirmed_cube_anchor_preview(full_target, request, track_input,
                candidates=candidates, T_agv_torso=torso)
            save(args.run/'cube_anchor_preview.json', anchor_preview)
        except Exception as exc:
            anchor_preview = dict(status='unavailable', reason='preview_diagnostic_error',
                diagnostic_error=f'{type(exc).__name__}: {exc}',
                applied_to_motion=False, execution_allowed=False,
                physical_calibration_verified=False)
        comparison = next(iter(anchor_preview.get('comparisons', [])), {})
        delta = comparison.get('preview_minus_active_tcp_agv_m')
        height_fields['cube_anchor_preview'] = dict(
            status=anchor_preview['status'], reason=anchor_preview.get('reason'),
            source_seq=request['seq'], scope='initial_frame_first_candidate',
            candidate_id=comparison.get('candidate_id'),
            preview_minus_active_xy_m=delta[:2] if delta is not None else None,
            applied_to_motion=False, execution_allowed=False,
            physical_calibration_verified=False)
        event('cube_anchor_preview_recorded', **height_fields['cube_anchor_preview'])

    hand_cfg = load(ROOT/'config/conveyor_legacy_hand.json')['commands']
    open_angles = [0 if v is None else v for v in hand_cfg['PREOPEN']['six_channel_values']]
    close_angles = [0 if v is None else v for v in hand_cfg['CLOSE']['six_channel_values']]
    hand = RealHandStream(ssh_socket=cfg.get('conveyor_control_ssh_socket', DEFAULT_SOCKET),
                          host=cfg.get('board', DEFAULT_HOST))
    vision = LatestVision(ambiguity_evidence_dir=args.run/'ambiguity_frames',
                          object_color=object_color)
    event('tracking_target_color_locked', object_color=object_color,
          source='selected_grasp_request', applies_to='continuous_observation')
    arm = ContinuousArmSession(board, speed_profile=model.speed_profile)
    policy = DynamicGraspPolicy(predictive_grasp_config(taught_height=taught_height,
        speed_scale=motion_speed_scale, moving_target=moving_intercept,
        overhead_height_m=cfg.get('conveyor_predictive_overhead_height_m', .05)))
    static_alignment = StaticAlignmentHold(policy.config) if static_alignment_only else None
    travel_height_m = max(policy.config.pregrasp_height_m+.04,
                         policy.config.overhead_alignment_height_m or 0.)
    height_fields.update(moving_follow_required_s=policy.config.moving_follow_s,
                         overhead_alignment_height_m=policy.config.overhead_alignment_height_m,
                         travel_height_m=travel_height_m)
    event('horizontal_approach_height_configured', travel_height_m=travel_height_m,
          overhead_alignment_height_m=policy.config.overhead_alignment_height_m,
          final_grasp_height_unchanged=True)
    event('moving_follow_configured', required_s=policy.config.moving_follow_s,
          timing='elapsed_high_follow_before_descent',
          target_source='locked_selected_speed_trajectory',
          coarse_handoff_eta_unchanged=True)
    event('moving_descent_tracking_configured',
          catchup_gain_s_inv=policy.config.moving_descent_catchup_gain_s_inv,
          catchup_max_m_s=policy.config.moving_descent_catchup_max_m_s,
          close_along_tolerance_m=policy.config.moving_close_along_tolerance_m,
          close_relative_speed_ratio=policy.config.moving_close_relative_speed_ratio,
          close_alignment_s=policy.config.moving_close_alignment_s,
          capture_lead_s=policy.config.moving_capture_lead_s,
          capture_lead_max_m=policy.config.moving_capture_lead_max_m,
          capture_ramp_s=policy.config.moving_capture_ramp_s,
          descent_xy_tolerance_m=policy.config.moving_descent_xy_tolerance_m,
          descent_cross_tolerance_m=policy.config.moving_descent_cross_tolerance_m,
          capture_timeout_s=policy.config.moving_capture_timeout_s,
          applied_only_to_moving_taught_grasp=bool(taught_height and moving_intercept))
    latest_vision_seq = track.last_seq
    preopen_seq = None
    hand_gate_status = {}
    hand_close_sent = False
    completed = recovered = motion_started = False
    closure = None
    sort_capture = None
    close_motion_evidence = None
    lift_diagnostic_logged = False
    plan = None
    intercept = None
    online_visual = None
    postlock_visual_frames = deque(maxlen=128)
    postlock_visual_frame_total = 0
    postlock_close_board_s = None
    postlock_close_command_returned_host_monotonic_s = None
    precision_shadow = None
    precision_lock = None
    # An older web process cannot share its counter. Keep recovery disabled
    # until the updated adapter explicitly supplies the per-request count.
    ambiguity_enabled = getattr(args, 'planning_retries_used', None) is not None
    ambiguity_budget = RetryBudget(used=args.planning_retries_used if ambiguity_enabled else 0)
    args._planning_retry_count = ambiguity_budget.used
    recovery_anchor = None
    recovering_ambiguity = False
    ambiguity_recovered = False
    ambiguity_timing_prior = None

    def read_state(stage, *, active=False):
        live = state_reader.read(stage, motion_active=active)
        if active:
            live, positions, recheck = check_live_with_right_recheck(live, state_reader,
                stage, record, frozen, session_id=arm.session_id, control_mode=mode)
            if recheck is not None:
                event('held_right_joint_transient_recovered', **recheck)
        else:
            positions = check_live(live, record, frozen, control_mode=mode)
        if live.get('board_clock_id') != first_live['board_clock_id']:
            raise RuntimeError('机器人启动会话改变')
        if active and arm.active and not arm.finishing:
            stream = live.get('stream') or {}
            try:
                arm.sync_writer_snapshot(stream)
            except RuntimeError:
                event('writer_phase_exit', phase=stream.get('phase'), reason=stream.get('reason'),
                      active=stream.get('active'), finished=stream.get('finished'),
                      elapsed_s=live['sample_monotonic']-stream['started_at_monotonic']
                          if isinstance(stream.get('started_at_monotonic'), (int, float)) else None)
                raise
        return live, positions

    def accept_latest_vision(live):
        nonlocal latest_vision_seq
        packet = vision.read_latest()
        if not packet:
            return
        meta = packet.get('metadata') or {}
        # Sequence numbers are meaningful only within one camera session.
        # A restart often resets them, including on a stale error packet.
        if (meta or not packet.get('error')) and (
                meta.get('source_session') != track.session
                or meta.get('camera_serial') != track.camera_serial):
            track.invalidate('camera_identity_changed')
            raise RuntimeError('相机采集会话改变，不能沿用本块方块的 AnyGrasp')
        if packet.get('error'):
            if packet['error'] not in ('source_frame_stale', 'waiting_for_vision_worker'):
                raise RuntimeError('规划前视觉异常：'+str(packet['error']))
            return
        seq = meta.get('seq')
        if type(seq) is not int or seq <= latest_vision_seq:
            return
        timestamp = meta['board_received_monotonic_s']
        age = live['sample_monotonic']-timestamp
        if age < 0. or age > VISION_MAX_AGE_S:
            return
        measurement = packet.get('measurement') or {}
        if any(measurement.get(key, meta[key]) != meta[key]
               for key in ('source_session', 'camera_serial', 'seq')):
            raise RuntimeError('目标定位与相机帧标识不一致')
        if measurement.get('sample_id', f'{track.session}:{seq}') != f'{track.session}:{seq}':
            raise RuntimeError('目标定位与相机帧号不一致')
        expected_color = request.get('object_color', request.get('color', 'yellow'))
        if (measurement.get('status') == 'ready'
                and measurement.get('object_color') != expected_color):
            track.invalidate('target_color_changed')
            latest_vision_seq = seq
            event('planning_target_color_rejected', seq=seq,
                  expected_color=expected_color, observed_color=measurement.get('object_color'))
            raise RuntimeError('目标颜色与本轮已锁定方块不一致')
        if measurement.get('status') != 'ready':
            missing_reason = measurement.get('reason') or 'target_not_visible_before_start'
            ambiguity_evidence = None
            if (ambiguity_enabled and measurement.get('reason_code') == 'multiple_supported_objects'
                    and not arm.active and (recovering_ambiguity
                        or track.snapshot().get('speed_selection') is not None
                        or recovery_anchor is not None)):
                try:
                    ambiguity_evidence = vision.request_ambiguity_evidence(packet)
                except Exception as exc:
                    ambiguity_evidence = dict(status='unavailable', reason=str(exc), diagnostic_only=True)
            event('planning_vision_unavailable', seq=seq, status=measurement.get('status'),
                  reason=missing_reason, observation_age_s=age,
                  previous_target_seq=track.last_seq,
                  speed_source=track.speed_source,
                  speed_selection_invalidated=track.speed_selection_invalidated,
                  reason_code=measurement.get('reason_code'),
                  supported_object_count=measurement.get('supported_object_count'),
                  ambiguity_evidence=ambiguity_evidence)
            # Only the completed observation hold may wait. This function also
            # runs inside the active waist writer and must never sleep there.
            if (ambiguity_enabled and measurement.get('reason_code') == 'multiple_supported_objects'
                    and not recovering_ambiguity and not arm.active and not hand_close_sent
                    and (track.snapshot().get('speed_selection') is not None
                         or recovery_anchor is not None)):
                anchor = recovery_anchor or AmbiguityRecoveryAnchor.from_track(track,
                    first_live['board_clock_id'], seq, request.get('recognition_roi'),
                    request['object_width_m'])
                track.invalidate(missing_reason)
                latest_vision_seq = seq
                raise PrestartTargetAmbiguity(anchor)
            track.invalidate(missing_reason)
            latest_vision_seq = seq
            if track.snapshot().get('speed_selection_invalidated'):
                raise RuntimeError('速度校正后的同一目标定位已失效，本轮计划不能继续使用')
            if track.reason == 'object_association_changed':
                raise RuntimeError('目标关联已改变，不能沿用本块方块的 AnyGrasp')
            return
        try:
            camera_pose, _, _ = camera_pose_for_frame(model, live, timestamp,
                                                      request['T_torso_camera'])
        except FramePoseUnavailable:
            return
        try:
            camera_point = (camera_center(measurement, loc_mode, identity=meta)
                if loc_mode == CUBE_MODE else np.asarray(measurement['target_camera_m']))
        except LocalizationUnavailable as exc:
            shadow = (measurement.get('region_observation') or {}).get('cube_geometry_shadow')
            if isinstance(shadow, dict) and (type(shadow.get('seq')) is not int or any(
                    shadow.get(key) != meta[key] for key in ('source_session', 'camera_serial', 'seq'))):
                event('cube_geometry_shadow_rejected', seq=seq, reason='frame_identity_mismatch')
                shadow = None
            # A same-frame cube fit may fail for one reflective depth image.
            # Retain the last *measured* target briefly before arm launch, but
            # never substitute the visible centroid or authorize motion from
            # that missing frame. The later launch gate still requires a newer
            # fresh, valid cube center and checks the complete existing path.
            geometry_gap_s = (timestamp-track.samples[-1][1] if track.samples else None)
            if (exc.reason == 'geometry_unavailable' and not arm.active and not hand_close_sent
                    and shadow is not None and geometry_gap_s is not None
                    and 0. <= geometry_gap_s <= 8.):
                latest_vision_seq = seq
                event('planning_vision_unavailable', seq=seq, reason=exc.reason,
                    localization_mode=loc_mode, fallback_to_visible_centroid=False,
                    observation_age_s=age, speed_selection_invalidated=False,
                    cube_geometry_shadow=shadow, temporary_geometry_gap=True,
                    time_since_valid_geometry_s=geometry_gap_s,
                    launch_requires_new_valid_cube_frame=True)
                return
            track.invalidate(exc.reason)
            latest_vision_seq = seq
            speed_invalidated = track.snapshot().get('speed_selection_invalidated')
            event('planning_vision_unavailable', seq=seq, reason=exc.reason,
                localization_mode=loc_mode, fallback_to_visible_centroid=False,
                observation_age_s=age, speed_selection_invalidated=speed_invalidated,
                cube_geometry_shadow=shadow if isinstance(shadow, dict) else None)
            if speed_invalidated:
                # The old velocity/path must stay invalid. Only an idle,
                # pre-CLOSE geometry dropout may use the existing bounded
                # recovery and fresh-observation retry, never resume this plan.
                if exc.reason == 'geometry_unavailable' and not arm.active and not hand_close_sent:
                    event('prestart_geometry_plan_discarded', seq=seq, reason=exc.reason,
                        old_plan_discarded=True, speed_selection_invalidated=True)
                    raise PlanningRejection('启动前方块几何暂缺，已丢弃旧速度和路径，需重新观察规划',
                                            'waiting') from exc
                raise RuntimeError('方块中心定位失效，不能沿用旧轨迹继续规划') from exc
            return
        center = camera_pose[:3, :3]@camera_point+camera_pose[:3, 3]
        if recovery_anchor is not None:
            association = recovery_anchor.validate_observation(meta, center,
                live['sample_monotonic'], live.get('board_clock_id'),
                measurement.get('recognition_roi'), measurement.get('width_m'))
            event('ambiguity_same_target_checked', **association)
        if not track.observe(track.session, track.camera_serial, seq, timestamp, center):
            return
        if track.snapshot().get('speed_selection_invalidated'):
            raise RuntimeError('速度校正后的目标关联已改变，本轮计划不能继续使用')
        if track.reason == 'object_association_changed':
            raise RuntimeError('目标关联已改变，不能沿用本块方块的 AnyGrasp')
        latest_vision_seq = seq
        shadow = (measurement.get('region_observation') or {}).get('cube_geometry_shadow')
        if isinstance(shadow, dict) and (type(shadow.get('seq')) is not int or any(
                shadow.get(key) != meta[key] for key in ('source_session', 'camera_serial', 'seq'))):
            event('cube_geometry_shadow_rejected', seq=seq, reason='frame_identity_mismatch')
            shadow = None
        shadow_evidence = (dict(cube_geometry_shadow=shadow, T_agv_camera=camera_pose.tolist())
                           if isinstance(shadow, dict) else {})
        event('planning_vision_update', seq=seq, center_agv_m=center.tolist(),
              localization_mode=loc_mode, position_definition=localization_evidence['position_definition'],
              source_board_s=timestamp, observation_age_s=age,
              manual_speed_cm_s=motion['manual_speed_cm_s'], manual_direction=motion.get('manual_direction'),
              visual_speed_cm_s=track.visual_speed_cm_s, **shadow_evidence)

    def recover_ambiguous_target(exc):
        nonlocal track, recovery_anchor, recovering_ambiguity, ambiguity_recovered
        if arm.active or hand_close_sent:
            raise RuntimeError('仅允许在观察保持且正式抓取尚未启动时恢复目标')
        recovery_anchor = exc.anchor
        # The old track/selected speed is invalid. Its immutable anchor is used
        # only to reject a different object, never as an execution prediction.
        track = ThreeFrameTrack(track.session, track.camera_serial,
            motion['manual_speed_cm_s'], horizontal_only=taught_height,
            manual_direction=motion.get('manual_direction'),
            collect_speed_history=cfg.get('conveyor_predictive_visual_speed_correction', False))
        event('ambiguity_recovery_started', anchor=recovery_anchor.snapshot(),
              planning_retry_count=ambiguity_budget.used,
              planning_retry_limit=ambiguity_budget.limit, old_plan_discarded=True)
        recovering_ambiguity = True
        try:
            while True:
                used = ambiguity_budget.claim()
                args._planning_retry_count = used
                progress('confirming_target',
                    f'出现多个候选，保持当前姿态；0.5 秒后复核同一方块（重试 {used}/10）',
                    telemetry=dict(planning_retry_count=used, planning_retry_limit=10,
                        planning_retry_delay_s=ambiguity_budget.delay_s,
                        target_recovery_reason='multiple_supported_objects'))
                event('ambiguity_retry_wait', planning_retry_count=used,
                      delay_s=ambiguity_budget.delay_s)
                deadline = time.monotonic()+ambiguity_budget.delay_s
                while time.monotonic() < deadline:
                    read_state('ambiguity_hold')  # Retain STOP/boot/fresh feedback gates.
                    if not hand_preopen_ready():
                        raise RuntimeError('目标复核期间预张手或手部反馈失效')
                    time.sleep(min(.04, max(0., deadline-time.monotonic())))
                live, _ = read_state('ambiguity_reobserving')
                accept_latest_vision(live)
                if (track.ready and 0. <= live['sample_monotonic']-track.samples[-1][1] <= VISION_MAX_AGE_S
                        and hand_preopen_ready()):
                    ambiguity_recovered = True
                    event('ambiguity_target_reconfirmed', confirmation=track.snapshot(),
                          planning_retry_count=used, full_replan_required=True)
                    return
        finally:
            recovering_ambiguity = False

    def select_prediction_speed(now, *, plan_attempt=1):
        nonlocal pending_speed_hint
        # A checked plan keeps its velocity. Only a NEW complete plan may
        # select again, falling back to the manual baseline after a data gap.
        selection = (track.refresh_prediction_speed_for_replan(now, gap_evidence=pending_speed_hint) if plan_attempt > 1
                     else track.freeze_prediction_speed(now))
        pending_speed_hint = None
        selection = dict(selection, planning_attempt=plan_attempt)
        save(args.run/'prediction_speed_selection.json', selection)
        save(args.run/f'prediction_speed_selection_{plan_attempt}.json', selection)
        event('prediction_speed_selected', **selection)

    def read_entry_state(stage, *, active=False):
        live, positions = read_state(stage, active=active)
        # The entry worker owns its search reference only. Adopt current
        # image positions using their measured frame-time waist transform.
        accept_latest_vision(live)
        return live, positions

    def hand_preopen_ready():
        nonlocal preopen_seq
        state = hand.read_latest()
        if state.get('error'):
            raise RuntimeError('手部通道异常：'+str(state['error']))
        if preopen_seq is None and state.get('ready'):
            preopen_seq = hand.preopen(.05)
            event('preopen_resent', command_seq=preopen_seq, object_width_m=.05)
        ack = state.get('command_acks', {}).get(preopen_seq, {}) if preopen_seq is not None else {}
        hand_gate_status.update(hand_feedback_ready=state.get('ready') is True,
                                preopen_ack_status=ack.get('status'),
                                preopen_command_seq=preopen_seq)
        if ack.get('status') in ('rejected', 'timeout', 'cancelled'):
            raise RuntimeError('第二步预张手未完成：'+str(ack))
        return state.get('ready') is True and ack.get('status') == 'controller_ack'

    def confirmation_status(live, hand_ready):
        return dict(track_ready=track.ready, track_reason=track.reason,
                    latest_seq=track.last_seq, observation_count=len(track.samples),
                    observation_age_s=(live['sample_monotonic']-track.samples[-1][1]
                                       if track.samples else None),
                    hand_preopen_ready=hand_ready, **hand_gate_status)

    def confirmed_state(*, require_hand=True, prior_failure=None):
        # Each confirmation gets its own window; earlier planning is not a
        # wait for fresh vision or hand feedback.
        began = time.monotonic()
        event('target_confirmation_started', require_hand=require_hand,
              prior_planning_failure=prior_failure)
        while True:
            live, positions = read_state('confirming_target')
            accept_latest_vision(live)
            hand_ready = hand_preopen_ready()
            now = live['sample_monotonic']
            age = now-track.samples[-1][1] if track.samples else None
            elapsed = time.monotonic()-began
            message = f'等待同一方块三帧确认与预张手反馈（{elapsed:.1f} / 15 秒）'
            if prior_failure is not None:
                message = prior_failure['message']+'；'+message
            message += '；视觉：'+track.reason+'；预张手：'+('已就绪' if hand_ready else '等待反馈')
            progress('confirming_target', message,
                     telemetry=dict(predictive_confirmation=track.snapshot(),
                                    confirmation_status=confirmation_status(live, hand_ready),
                                    confirmation_elapsed_s=elapsed,
                                    prior_planning_failure=prior_failure))
            if (track.ready and age is not None and 0 <= age <= VISION_MAX_AGE_S
                    and (hand_ready or not require_hand)):
                event('target_confirmation_finished', elapsed_s=elapsed, require_hand=require_hand,
                      **confirmation_status(live, hand_ready))
                return live, positions
            if time.monotonic()-began > 15.:
                event('target_confirmation_timeout', elapsed_s=time.monotonic()-began,
                      prior_planning_failure=prior_failure,
                      **confirmation_status(live, hand_ready))
                return None
            time.sleep(.04)

    def rechecked_state(*, minimum_seq, timeout_s=2.):
        # Native planning may delay the latest-only reader. Give it a short,
        # independent refresh window instead of rejecting its first old slot.
        # Every poll still checks STOP/current control and frame identity.
        began = time.monotonic()
        while True:
            live, positions = read_state('rechecking_intercept')
            accept_latest_vision(live)
            hand_ready = hand_preopen_ready()
            status = confirmation_status(live, hand_ready)
            age = status['observation_age_s']
            newer = track.last_seq > minimum_seq
            fresh = age is not None and 0. <= age <= VISION_MAX_AGE_S
            if track.ready and newer and fresh and hand_ready:
                event('intercept_observation_refreshed', waited_s=time.monotonic()-began,
                      minimum_seq=minimum_seq, **status)
                return live, positions, status
            if time.monotonic()-began >= timeout_s:
                reason = (track.reason if not track.ready else
                          'latest_location_stale' if not fresh else
                          'waiting_for_new_target_location' if not newer else
                          'preopen_feedback_not_ready')
                # Diagnostic snapshot only: a packet arriving between this
                # read and the decision above was not used to authorize motion.
                worker_packet = vision.read_latest() or {}
                worker_metadata = worker_packet.get('metadata') or {}
                status.update(ready=False, reason=reason)
                event('intercept_observation_timeout', waited_s=time.monotonic()-began,
                      minimum_seq=minimum_seq,
                      vision_diagnostic_sampled_after_timeout=True,
                      vision_worker_error=worker_packet.get('error'),
                      vision_worker_seq=worker_metadata.get('seq'), **status)
                return None, None, status
            time.sleep(.04)

    def scheduled_intercept_state(*, planned_center, planned_arrival_s, approach_s,
                                  minimum_seq, live, positions, intercept):
        """Wait only for an early checked retry; every poll retains live gates."""
        from g1_move.conveyor_predictive_grasp import (early_intercept_delay_s,
                                                       early_intercept_window_entry_s,
                                                       early_intercept_window_exit_s)
        observed_delay = early_intercept_delay_s(
            intercept, track.velocity_m_s, horizontal_only=taught_height)
        if observed_delay <= 0.:
            return live, positions, intercept
        earliest_entry = early_intercept_window_entry_s(
            intercept, track.velocity_m_s, horizontal_only=taught_height)
        if earliest_entry > 12.:
            event('intercept_launch_wait_skipped', reason='entry_window_exceeds_wait_budget',
                  earliest_entry_s=earliest_entry, max_wait_s=12.)
            return live, positions, intercept
        # The nominal arrival is a forecast, not the end of the 1 cm window.
        # A fresh observation can still place the target early after that time.
        # Schedule waiting for at most 12 s, retaining the original start and
        # freshness gates. An in-flight bounded read may finish after that
        # budget; it must never approve a late launch.
        nominal_remaining = planned_arrival_s-approach_s-live['sample_monotonic']
        # A confirmed target may still be within the same 1 cm gate after
        # center alignment. Budget those remaining milliseconds for the
        # existing three-frame reconfirmation, not a wider position gate.
        window_exit = early_intercept_window_exit_s(
            intercept, track.velocity_m_s, horizontal_only=taught_height)
        remaining = min(12., max(0., nominal_remaining, window_exit))
        began = time.monotonic()
        deadline = began+remaining
        vision_grace_used = False
        event('intercept_launch_wait_started', max_wait_s=remaining,
              predicted_window_exit_s=window_exit, center_alignment_s=observed_delay,
              start_position_tolerance_m=.01,
              planned_arrival_board_s=planned_arrival_s, approach_duration_s=approach_s)
        while (not intercept['ready'] and time.monotonic() < deadline
               and early_intercept_delay_s(intercept, track.velocity_m_s,
                                            horizontal_only=taught_height) > 0.):
            progress('rechecking_intercept', '完整路径已通过，等待方块进入本次启动窗口',
                     telemetry=dict(intercept=intercept,
                         launch_wait_remaining_s=max(0., deadline-time.monotonic())))
            time.sleep(min(.04, max(0., deadline-time.monotonic())))
            live, positions, refreshed = rechecked_state(minimum_seq=minimum_seq,
                timeout_s=min(2., max(0., deadline-time.monotonic())))
            if live is None:
                # A short loss of new RGB-D packets must not discard a checked
                # path while its original launch window is still open. At the
                # edge, allow one bounded refresh only; stale vision never
                # authorizes motion. The launch deadline remains at most 12 s;
                # an in-flight read that returns later is rejected below.
                if refreshed['reason'] == 'latest_location_stale' and track.ready:
                    if time.monotonic() < deadline:
                        event('intercept_launch_vision_gap',
                              remaining_s=deadline-time.monotonic(),
                              latest_seq=track.last_seq)
                        continue
                    extension_s = min(1., max(0., began+12.-deadline))
                    if not vision_grace_used and deadline+extension_s > time.monotonic():
                        deadline += extension_s
                        vision_grace_used = True
                        event('intercept_launch_vision_grace', extension_s=extension_s,
                              latest_seq=track.last_seq,
                              last_observation_age_s=refreshed.get('observation_age_s'))
                        continue
                event('intercept_launch_wait_finished', waited_s=time.monotonic()-began,
                      ready=False, reason=refreshed['reason'])
                return None, None, refreshed
            if time.monotonic() > deadline:
                timeout = dict(ready=False, reason='intercept_launch_wait_budget_exhausted',
                    waited_s=time.monotonic()-began, max_wait_s=remaining,
                    confirmation=refreshed)
                event('intercept_launch_wait_timeout', **timeout)
                return None, None, timeout
            now = live['sample_monotonic']
            intercept = start_decision(track, now_s=now, arrival_s=now+approach_s,
                planned_center_m=planned_center, horizontal_only=taught_height)
        event('intercept_launch_wait_finished', waited_s=time.monotonic()-began,
              ready=intercept['ready'], reason=intercept['reason'],
              error_m=intercept.get('error_m'))
        return live, positions, intercept

    try:
        vision.start()
        hand.start()
        while True:
            try:
                # Moving mode needs a path-based timing seed. A checked entry can
                # supply that estimate; otherwise first solve at the current location
                # rather than pushing a reachable cube ahead by an arbitrary 14 s.
                from g1_move.conveyor_predictive_grasp import entry_intercept_timing_prior
                planning_guess_s, approach_guess_s = (0., 0.) if moving_intercept else (4., 10.)
                has_timing_prior = False
                needs_geometry_seed = moving_intercept
                timing = None
                moving_path = None
                last_planning_failure = None
                pending_retry_schedule = None
                pending_preferred_plan = None
                pending_speed_hint = None
                speed_drift_replans = 0
                timing_recovery_used = False
                if ambiguity_timing_prior is not None:
                    # Durations are an initial guess only. The absolute target,
                    # speed, entire path and launch gate are recomputed below.
                    planning_guess_s, approach_guess_s = ambiguity_timing_prior
                    has_timing_prior = True
                    needs_geometry_seed = False
                    event('ambiguity_duration_prior', planning_guess_s=planning_guess_s,
                          approach_guess_s=approach_guess_s,
                          source='discarded_plan_duration_prior_only', execution_allowed=False)
                for attempt in range(4 if moving_intercept else 3):
                    retry_schedule, pending_retry_schedule = pending_retry_schedule, None
                    preferred_plan, pending_preferred_plan = pending_preferred_plan, None
                    entry_plan = None
                    # Only the pure entry search can overlap hand initialization.
                    # wait_for_entry defers writer START until the PREOPEN ACK; the
                    # later intercept and motion gates still require both channels.
                    confirmed = confirmed_state(require_hand=not (entry_mode and attempt == 0 and not ambiguity_recovered),
                                                prior_failure=last_planning_failure)
                    if confirmed is None:
                        reason = '三帧位置、手部反馈或新鲜目标在规划窗口内未同时具备；视觉：'+track.reason
                        if last_planning_failure is not None:
                            reason = last_planning_failure['message']+'；重新确认失败：'+reason
                        return wait_without_motion(reason)
                    live, positions = confirmed
                    now = live['sample_monotonic']
                    if entry_mode and attempt == 0 and not ambiguity_recovered:
                        entry_origin = now
                        entry_center = track.predict(now).copy()
                        entry_velocity = track.velocity_m_s.copy()
                        entry_candidates = [{**row, 'position_m': np.asarray(row['position_m'])
                            +np.r_[entry_center[:2]-reference_center[:2],
                                   0. if taught_height else entry_center[2]-reference_center[2]]}
                            for row in candidates]
                        search_positions, search_command = dict(positions), dict(command_origin)
                        event('entry_search_reference', source_observation=track.snapshot(),
                            origin_board_s=entry_origin, center_agv_m=entry_center.tolist(),
                            velocity_agv_m_s=entry_velocity.tolist(), visual_updates_adopted=True,
                            execution_trajectory_locked=False)
                        finder_options = dict(trajectory_origin_s=entry_origin,
                            trajectory_center_m=entry_center.tolist(), velocity_m_s=entry_velocity.tolist(),
                            prioritize_midpoints=True, interior_anchor_search=True,
                            anticipate_intercept=moving_intercept,
                            planner_options=dict(pregrasp_height_m=policy.config.pregrasp_height_m,
                                travel_height_m=travel_height_m,
                                feedback_approach=taught_height, min_wrist_margin_rad=.05,
                                waist_branch_fallback=True))
                        # Preserve actual entry feedback instead of the earlier
                        # preaction endpoint for an accurate offline search replay.
                        save(args.run/'entry_search_input.json', dict(
                            positions=search_positions, command_positions=search_command,
                            prepared=prepared, cfg=cfg,
                            candidates=[{**row, 'position_m': np.asarray(row['position_m']).tolist(),
                                'rotation': np.asarray(row['rotation']).tolist()} for row in entry_candidates],
                            source_observation=track.snapshot(), execution_allowed=False,
                            **finder_options))
                        def search_factory():
                            # Native model/CAD work can starve another Python thread
                            # for seconds. Give the planner a separate process; it
                            # never receives a board/hand client or writer ownership.
                            finder = EntryWindowProcess(ROOT, prepared, cfg,
                                search_positions, search_command, entry_candidates,
                                finder_options=finder_options)
                            return finder, finder
                        def watch_started():
                            nonlocal motion_started, watch_motion_started
                            motion_started = watch_motion_started = True
                        entry_result = wait_for_entry(arm=arm, model=model, read_state=read_entry_state,
                            search_factory=search_factory, center_m=entry_center, velocity_m_s=entry_velocity,
                            origin_s=entry_origin, held_arm_positions=command_origin,
                            hand_ready=hand_preopen_ready, progress=progress, on_started=watch_started,
                            diagnostic=event, wait_for_hand=True,
                            anticipate_intercept=moving_intercept,
                            follow_waist=mode == 'coordinated')
                        live, positions = entry_result['live'], entry_result['positions']
                        command_origin = entry_result['command_origin']
                        save(args.run/'reachable_entry.json', {k: v for k, v in entry_result.items()
                                                               if k not in ('live', 'positions')})
                        event('reachable_entry_arrived', entry_board_s=entry_result['entry']['entry_board_s'],
                            actual_board_s=live['sample_monotonic'], new_command_origin=command_origin,
                            arrival_semantics='intercept_planning_start' if moving_intercept else 'object_entry',
                            object_entry_remaining_s=max(0., entry_result['entry']['entry_board_s']-live['sample_monotonic']))
                        if watch_motion_started:
                            arm = ContinuousArmSession(board, speed_profile=model.speed_profile)
                        confirmed = confirmed_state()
                        if confirmed is None:
                            return wait_without_motion('入区后未取得新鲜的同一方块定位，保留本轮抓姿等待重试')
                        live, positions = confirmed
                        now = live['sample_monotonic']
                        observed_entry = track.predict(now)
                        search_entry = entry_center+entry_velocity*(now-entry_origin)
                        event('entry_reference_rechecked', latest_seq=track.last_seq,
                            observation_age_s=now-track.samples[-1][1],
                            current_center_agv_m=observed_entry.tolist(),
                            search_center_agv_m=search_entry.tolist(),
                            correction_agv_m=(observed_entry-search_entry).tolist(),
                            full_current_path_required=True)
                        select_prediction_speed(now, plan_attempt=attempt+1)
                        prior = entry_intercept_timing_prior(entry_result['entry'],
                            speed_profile=model.speed_profile,
                            full_validation_reserve_s=cfg.get('conveyor_intercept_validation_reserve_s', 0.))
                        if prior is not None:
                            planning_guess_s = prior['planning_guess_s']
                            approach_guess_s = prior['approach_guess_s']
                            has_timing_prior = True
                            needs_geometry_seed = False
                            # The old entry contributes only an IK starting guess;
                            # all current-state and future-path checks run below.
                            candidate_plan = entry_result['entry'].get('plan')
                            if isinstance(candidate_plan, dict) and candidate_plan.get('status') == 'planned':
                                entry_plan = candidate_plan
                        event('entry_intercept_timing_prior', used=has_timing_prior,
                              **(prior or {'reason': 'unavailable_use_current_location_seed'}))
                        if has_timing_prior:
                            from g1_move.conveyor_intercept_guess import current_start_intercept_guess
                            current_shift = track.predict(now)-reference_center
                            if taught_height:
                                current_shift[2] = 0.
                            timing_candidates = [{**row, 'position_m': np.asarray(row['position_m'])
                                +current_shift} for row in candidates]
                            guess = current_start_intercept_guess(model, positions, command_origin,
                                timing_candidates, track.velocity_m_s,
                                planning_guess_s=planning_guess_s, approach_guess_s=approach_guess_s,
                                seed_plan=entry_plan,
                                candidate_id=prior['candidate_id'], planner_options=dict(
                                    pregrasp_height_m=policy.config.pregrasp_height_m,
                                    travel_height_m=travel_height_m,
                                    feedback_approach=taught_height))
                            # Even an unavailable probe consumes time. Its path is
                            # never reused; the complete search below is unchanged.
                            now += guess['elapsed_s']
                            if guess['status'] == 'estimated':
                                approach_guess_s = guess['approach_guess_s']
                            event('current_start_intercept_timing_guess', **guess)
                    else:
                        select_prediction_speed(now, plan_attempt=attempt+1)
                    # An entry timing prior replaces only the throwaway geometry seed.
                    # Every future attempt still starts from live positions/command
                    # and checks the complete path, moving suffix and current ETA.
                    geometry_seed_only = needs_geometry_seed
                    planned_arrival = now+planning_guess_s+approach_guess_s
                    planned_center = track.predict(planned_arrival)
                    shift = planned_center-reference_center
                    if taught_height:
                        shift[2] = 0.
                    shifted = [{**row, 'position_m': np.asarray(row['position_m'])+shift}
                               for row in candidates]
                    progress('planning_grasp', ('检查原候选完整路径；本次只执行高位对准段'
                             if static_alignment_only else '按本轮选定速度预测到达时刻，并检查接近、下降、闭手和抬升完整路径'),
                             telemetry=dict(intercept=dict(planned_center_m=planned_center.tolist(),
                                 arrival_board_s=planned_arrival, manual_speed_cm_s=motion['manual_speed_cm_s'],
                                 effective_speed_cm_s=track.snapshot()['effective_speed_cm_s'],
                                 speed_source=track.snapshot()['speed_source'],
                                 visual_speed_cm_s=track.visual_speed_cm_s), planning_attempt=attempt+1))
                    event('planning_started', attempt=attempt+1, arrival_board_s=planned_arrival,
                          planned_center_m=planned_center.tolist(), latest_seq=track.last_seq,
                          observation_age_s=now-track.samples[-1][1])
                    planning_reference_seq = track.last_seq
                    save(args.run/f'planning_input_{attempt+1}.json', dict(
                        localization_mode=loc_mode,
                        position_definition=localization_evidence['position_definition'],
                        positions=dict(positions), command_origin=dict(command_origin),
                        candidates=[{**row, 'position_m': np.asarray(row['position_m']).tolist(),
                                     'rotation': np.asarray(row['rotation']).tolist()} for row in shifted],
                        source_observation=track.snapshot(), board_now_s=now,
                        planned_arrival_board_s=planned_arrival,
                        velocity_m_s=track.velocity_m_s.tolist(),
                        prediction_speed_selection=track.snapshot()['speed_selection'],
                        control_mode=mode, tracking_speed_profile=model.speed_profile,
                        pregrasp_height_m=policy.config.pregrasp_height_m,
                        travel_height_m=travel_height_m,
                        feedback_approach=taught_height, geometry_seed_only=geometry_seed_only,
                        waist_branch_fallback=True,
                        preferred_seed_source=(f'whole_stage_plan_{attempt}.json'
                                               if preferred_plan is not None else
                                               'reachable_entry.json:entry.plan' if entry_plan is not None else None),
                        execution_allowed=False))
                    planning_started = time.monotonic()
                    def validate_future_plan(candidate_plan, *, budget_s):
                        validation_started = time.monotonic()
                        handoff = moving_handoff_estimate(candidate_plan, speed_profile=model.speed_profile,
                            joint_speed_caps=model.speed_caps, joint_lower=model.lower, joint_upper=model.upper)
                        if handoff['status'] != 'estimated':
                            return dict(status='search_failed', reason='future_handoff_timing_unavailable',
                                        handoff_timing=handoff)
                        remaining = max(0., budget_s-(time.monotonic()-validation_started))
                        if remaining <= 0.:
                            return dict(status='search_budget', reason='future_path_budget', handoff_timing=handoff)
                        suffix = check_moving_reachability(model, candidate_plan, track.velocity_m_s,
                            budget_s=min(6., remaining), estimated_closure_delay_s=9.5*3./motion_speed_scale,
                            estimated_high_follow_s=policy.config.moving_follow_s,
                            lift_duration_s=policy.config.lift_duration_s)
                        suffix['closure_timing_source'] = 'two_static_3x_runs_20261102_scaled_estimate'
                        return dict(status=suffix['status'], reason=suffix.get('reason'),
                                    moving_path=suffix, handoff_timing=handoff)
                    plan = GraspStagePlanner(model, budget_s=12., min_wrist_margin_rad=.05,
                        pregrasp_height_m=policy.config.pregrasp_height_m,
                        travel_height_m=travel_height_m,
                        feedback_approach=taught_height, waist_branch_fallback=True).plan(
                        positions, command_origin, shifted,
                        plan_validator=validate_future_plan if moving_intercept and not geometry_seed_only else None,
                        **({'preferred_plan': preferred_plan} if preferred_plan is not None else
                           {'entry_plan': entry_plan} if entry_plan is not None else {}))
                    save(args.run/f'whole_stage_plan_{attempt+1}.json', plan)
                    details = (planning_failure_details(plan) if plan['status'] != 'planned' else
                               dict(status=plan['status'], elapsed_s=plan.get('elapsed_s'),
                                    cad_queries=plan.get('cad_queries'), candidate_id=plan.get('candidate_id')))
                    event('planning_finished', attempt=attempt+1, **details)
                    if plan['status'] != 'planned':
                        last_planning_failure = details
                        if has_timing_prior and attempt == 0 and plan['status'] != 'blocked_start':
                            # The old entry pose only supplied a guess. If that
                            # future point fails, spend the remaining existing
                            # attempts on a fresh current-point seed, then a future
                            # path. Do not repeat entry watching or reuse its path.
                            event('entry_intercept_timing_prior_discarded',
                                  reason=plan.get('reason') or plan['status'],
                                  fallback='latest_location_geometry_seed')
                            has_timing_prior = False
                            needs_geometry_seed = True
                            planning_guess_s, approach_guess_s = 0., 0.
                            continue
                        return wait_without_motion(last_planning_failure['message'])
                    last_planning_failure = None
                    if moving_intercept:
                        validation = plan.get('plan_validation')
                        if not geometry_seed_only:
                            if not isinstance(validation, dict) or validation.get('status') != 'checked':
                                return wait_without_motion('完整路径缺少当前候选的未来抓取验证')
                            timing = validation['handoff_timing']
                            moving_path = validation['moving_path']
                            save(args.run/f'moving_path_{attempt+1}.json', moving_path)
                        else:
                            timing = moving_handoff_estimate(plan, speed_profile=model.speed_profile,
                                joint_speed_caps=model.speed_caps, joint_lower=model.lower, joint_upper=model.upper)
                        if timing['status'] != 'estimated':
                            return wait_without_motion('接近路径耗时无法估计：'+timing['status'])
                        # This anchor is the coarse-to-Cartesian handoff, not CLOSE.
                        # After handoff the immutable trajectory continues translating
                        # through descent/closure, so a close-time anchor would overshoot
                        # the cube and then command an unnecessary backward correction.
                        approach_guess_s = timing['estimated_handoff_s']
                        save(args.run/f'intercept_timing_{attempt+1}.json', timing)
                    else:
                        feedback_approach_s = (max(0., plan['travel_height_over_grasp_tcp_m']
                            -plan['pregrasp_height_over_grasp_tcp_m'])/policy.config.descent_speed_m_s
                            if plan.get('feedback_approach') else 0.)
                        approach_guess_s = (1.4*path_duration_s(plan['approach_joint_path'], model.speed_caps)
                                            +feedback_approach_s+.8)
                    planning_guess_s = max(.2, time.monotonic()-planning_started)
                    if approach_guess_s > 48.:
                        return wait_without_motion('接近路径预计耗时过长，传送带目标赶不上')
                    live, positions, refreshed = rechecked_state(minimum_seq=planning_reference_seq)
                    if live is None:
                        save(args.run/'intercept.json', refreshed)
                        return wait_without_motion('启动前复核未通过：'+refreshed['reason'])
                    now = live['sample_monotonic']
                    arrival = now+approach_guess_s
                    intercept = start_decision(track, now_s=now, arrival_s=arrival,
                        planned_center_m=planned_center, horizontal_only=taught_height)
                    # Any checked moving plan can finish before its predicted entry
                    # window, including a speed-correction replan whose handoff ETA
                    # shortened. Waiting for the *same* path to enter the unchanged
                    # 1 cm gate is cheaper than throwing it away for another plan.
                    if (retry_schedule is not None or entry_plan is not None
                            or moving_intercept and not geometry_seed_only) and not intercept['ready']:
                        live, positions, intercept = scheduled_intercept_state(
                            planned_center=planned_center, planned_arrival_s=planned_arrival,
                            approach_s=approach_guess_s, minimum_seq=planning_reference_seq,
                            live=live, positions=positions, intercept=intercept)
                        if live is None:
                            save(args.run/'intercept.json', intercept)
                            return wait_without_motion('启动窗口等待未通过：'+intercept['reason'])
                        now = live['sample_monotonic']
                    if moving_intercept and intercept['ready'] and not geometry_seed_only:
                        nominal_close_horizon_s = (moving_path or {}).get(
                            'estimated_closure_delay_s', approach_guess_s+1.5)
                        # The checked path predicts an early handoff, not CLOSE. In
                        # the recorded moving runs the lock-to-CLOSE interval was
                        # usually 15–22 s. Use that horizon to decide whether the
                        # original plan needs its one permitted full speed replan.
                        # After a speed replan keep the established shorter check:
                        # otherwise small endpoint noise could reject a previously
                        # workable second plan with no remaining replan budget.
                        close_horizon_s = (max(17., nominal_close_horizon_s)
                                           if not speed_drift_replans else nominal_close_horizon_s)
                        drift = track.launch_speed_drift(now, close_horizon_s)
                        event('launch_speed_drift_rechecked', attempt=attempt+1,
                              nominal_closure_horizon_s=nominal_close_horizon_s,
                              evaluated_closure_horizon_s=close_horizon_s, **drift)
                        if drift.get('launch_allowed') is False:
                            return wait_without_motion('启动前视觉速度与手填速度明显冲突，尚无足够多帧证据安全改速；请重新观察方块速度')
                        if drift['replan_needed']:
                            if speed_drift_replans or attempt >= 3:
                                return wait_without_motion('启动前速度复核未通过：同一方块的新帧仍显示速度漂移，未启动机械臂')
                            speed_drift_replans += 1
                            pending_speed_hint = drift
                            # Reuse only the old solution as an IK seed. The next
                            # attempt still rebuilds and validates every path stage.
                            pending_preferred_plan = plan
                            planning_guess_s = max(.2, planning_guess_s)
                            event('launch_speed_drift_replan', next_attempt=attempt+2,
                                old_speed_cm_s=drift['selected_speed_cm_s'],
                                observed_speed_cm_s=drift['observed_speed_cm_s'],
                                projected_close_drift_m=drift['projected_close_drift_m'])
                            progress('planning_grasp', '方块实际速度与旧规划不同，正在刷新速度并重新检查完整抓取路径',
                                telemetry=dict(speed_drift_replan=drift, planning_attempt=attempt+2))
                            continue
                    intercept.update(planned_tcp_agv_m=plan['target_position_m'],
                                     candidate_id=plan['candidate_id'], approach_duration_s=approach_guess_s,
                                     manual_speed_cm_s=motion['manual_speed_cm_s'],
                                     effective_speed_cm_s=track.snapshot()['effective_speed_cm_s'],
                                     speed_source=track.snapshot()['speed_source'],
                                     manual_direction=motion.get('manual_direction'),
                                     direction_source=track.snapshot()['direction_source'],
                                     arrival_semantics='coarse_handoff_then_locked_follow' if moving_intercept else 'legacy_static',
                                     handoff_timing=timing,
                                     moving_path=moving_path,
                                     prediction_mode='latest_visual_until_arm_start',
                                     latest_seq=track.last_seq,
                                     visual_speed_cm_s=track.visual_speed_cm_s)
                    save(args.run/'intercept.json', intercept)
                    progress('rechecking_intercept', '用最新观测复核方块能否到达未来抓点',
                             telemetry=dict(intercept=intercept, predictive_confirmation=track.snapshot()))
                    event('intercept_rechecked', **intercept)
                    if geometry_seed_only:
                        # The seed path only supplies a measured-shape timing estimate.
                        # Always check a future location before starting the writer.
                        needs_geometry_seed = False
                        continue
                    if intercept['ready']:
                        break
                    if intercept['reason'] not in ('future_target_mismatch', 'object_passed_planned_grasp'):
                        return wait_without_motion('启动前复核未通过：'+intercept['reason'])
                    if moving_intercept and taught_height and not timing_recovery_used:
                        from g1_move.conveyor_predictive_grasp import intercept_retry_schedule
                        pending_retry_schedule = intercept_retry_schedule(intercept,
                            planned_arrival_s=planned_arrival, planning_elapsed_s=planning_guess_s)
                        if pending_retry_schedule is not None:
                            timing_recovery_used = True
                            # Retain only a numerical starting guess. The planner
                            # reruns every stage against the new target and state.
                            pending_preferred_plan = plan
                            planning_guess_s = pending_retry_schedule['planning_guess_s']
                            event('intercept_retry_scheduled', next_attempt=attempt+2,
                                  **pending_retry_schedule)
                else:
                    return wait_without_motion('规划耗时后目标已越过未来抓点，保持当前姿态等待下一次')

                break
            except PrestartTargetAmbiguity as exc:
                if arm.active or hand_close_sent:
                    raise
                # Preserve the rejected plan as evidence, and never pass its
                # path, numerical seed, selected speed or absolute ETA into the retry.
                archive = args.run/'discarded_plans'/f'recovery_{ambiguity_budget.used:02d}'
                archive.mkdir(parents=True, exist_ok=False)
                for pattern in ('whole_stage_plan_*.json', 'planning_input_*.json',
                                'moving_path_*.json', 'intercept_timing_*.json',
                                'prediction_speed_selection*.json', 'intercept.json'):
                    for source in args.run.glob(pattern):
                        shutil.copy2(source, archive/source.name)
                event('ambiguity_plan_discarded', evidence_path=str(archive),
                      formal_grasp_started=False)
                durations = (planning_guess_s, approach_guess_s)
                ambiguity_timing_prior = (durations if moving_intercept
                    and isinstance(plan, dict) and plan.get('status') == 'planned'
                    and all(type(v) in (int, float) and np.isfinite(v) and 0. < v <= 48.
                            for v in durations) else None)
                plan = intercept = None
                recover_ambiguous_target(exc)

        # Both modes freeze only the final, fresh startup observation. The
        # entry search reference never replaces this execution trajectory.
        selected = next(row for row in candidates if row['id'] == plan['candidate_id'])
        locked = LockedTrajectory(track, np.asarray(selected['position_m'])-reference_center,
            fixed_tcp_z_m=taught_profile['height_m'] if taught_height else None)
        cube_phase = None
        if moving_intercept and taught_height and loc_mode == CUBE_MODE:
            from g1_move.conveyor_cube_phase import CubePhaseAlignment
            cube_phase = CubePhaseAlignment(locked, object_color=object_color, session=track.session,
                camera_serial=track.camera_serial, board_clock_id=first_live['board_clock_id'],
                locked_seq=track.last_seq)
        # Capture evidence without reading vision or fitting geometry in the
        # real-time writer. This never replaces the checked target trajectory.
        if moving_intercept and cfg.get('conveyor_precision_shadow_diagnostics', True) is True:
            precision_lock = dict(source_session=track.session, camera_serial=track.camera_serial,
                latest_seq=track.last_seq, source_board_s=locked.origin_s,
                center_agv_m=locked.center_m.tolist(), velocity_agv_m_s=locked.velocity_m_s.tolist(),
                tcp_offset_m=locked.tcp_offset_m.tolist(), selected_candidate_id=selected['id'],
                localization_mode=loc_mode, center_definition=localization_evidence['position_definition'],
                board_clock_id=first_live['board_clock_id'])
            try:
                precision_shadow = PrecisionShadowSampler(vision, track.session, track.camera_serial,
                    first_live['board_clock_id'], track.last_seq, localization_mode=loc_mode).start()
                precision_shadow.publish_live(live)
            except Exception as exc:
                precision_shadow = None
                event('precision_shadow_unavailable', error=str(exc), applied_to_motion=False)
        # Keep the post-lock recorder independent of the optional high
        # Cartesian approach correction.
        online_visual = (LockedVisualCorrection(
            session=track.session, camera_serial=track.camera_serial,
            locked_center_agv_m=locked.center_m,
            locked_velocity_agv_m_s=locked.velocity_m_s,
            locked_source_board_s=locked.origin_s, locked_seq=track.last_seq,
            localization_mode=loc_mode)
            if POSTLOCK_VISUAL_DIAGNOSTICS_ENABLED and moving_intercept and taught_height else None)
        online_visual_packet_key = None
        postlock_pending_frame = None
        # Keep actual finger feedback separate from COMMAND_SENT. A nominal
        # gripper width is not a measured RH56H1 fingertip opening.
        preopen_state = hand.read_latest()
        save(args.run/'preopen_feedback.json', dict(
            command_seq=preopen_seq,
            command_ack=preopen_state.get('command_acks', {}).get(preopen_seq),
            angle=preopen_state.get('angle'),
            expected_six_channel_values=hand_cfg['PREOPEN']['six_channel_values'],
            angle_unit='0.1_degree',
            nominal_preopen_width_m=hand_cfg['PREOPEN']['target_width_m'],
            object_width_m=.05, physical_opening_verified=False))
        event('trajectory_locked', intercept=intercept, latest_seq=track.last_seq,
              localization_mode=loc_mode, position_definition=localization_evidence['position_definition'],
              source_board_s=track.samples[-1][1], observation_age_s=now-track.samples[-1][1],
              center_agv_m=locked.center_m.tolist(), velocity_agv_m_s=locked.velocity_m_s.tolist(),
              postlock_visual_mode='cube_high_phase_once' if cube_phase is not None else
                  ('diagnostic_only_cube_geometric_center' if loc_mode == CUBE_MODE
                                   else 'diagnostic_only_visible_centroid')
                  if online_visual is not None else 'locked_trajectory_only',
              precision_shadow_mode='asynchronous_recording_only' if precision_shadow is not None else 'off',
              cube_high_phase_check_enabled=cube_phase is not None,
              no_visual_gate_after_arm_start=not static_alignment_only)
        if static_alignment_only:
            if plan.get('feedback_approach') is not True:
                raise RuntimeError('静态对准需要已检查的高位交接路径')
            handoff = np.asarray(plan.get('feedback_handoff_position_m'), dtype=float)
            expected_high = np.asarray(locked.estimate(now)['tcp_m'])+np.array([0., 0., travel_height_m])
            if (handoff.shape != (3,) or not np.isfinite(handoff).all()
                    or abs(handoff[2]-expected_high[2]) > 1e-6):
                raise RuntimeError('静态对准路径未交接到指定高位')
            static_alignment_visual_check(track, locked, now)
            event('static_alignment_started', operator_static_confirmed=True,
                  hold_height_above_grasp_m=travel_height_m, hand_close_allowed=False,
                  descent_allowed=False, lift_allowed=False, candidate_target_unchanged=True)
        start = arm.start()
        motion_started = True
        # Satisfy the board writer's first 0.5 s update window before any
        # potentially expensive FK/CAD work in the control loop.
        arm.update(start)
        last_command = dict(start)
        follower = JointPathFollower(plan, target_tolerance_m=.02,
            overhead_handoff_margin_m=.01 if taught_height else None)
        policy.pause_approach(live['sample_monotonic'], model.observe(positions)['position_m'])
        control_period = GraspControlPeriod()
        next_report = 0.
        last_reported_stage = None
        last_overhead_phase = None
        static_previous_pose = None
        static_visual_evidence = None
        while True:
            tick = time.monotonic()
            live, positions = read_state(policy.stage, active=True)
            board_now = live['sample_monotonic']
            if precision_shadow is not None:
                precision_shadow.publish_live(live)
            # The board expires a stream after at most 0.5 s without an
            # update. A valid state read can consume most of that window;
            # refresh the last accepted target before FK/CAD computation.
            # Reissuing the target preserves the commanded path, unlike
            # sending the current rate-limited writer position as a hold.
            expiry = (live.get('stream') or {}).get('expires_at_monotonic')
            if (type(expiry) in (int, float) and np.isfinite(expiry)
                    and expiry-board_now <= .35):
                try:
                    arm.update(last_command)
                except Exception as exc:
                    record_failed_update(board, event, exc, stage=policy.stage,
                        update_role='lease_refresh', board_sample_s=board_now,
                        remaining_lease_s=expiry-board_now)
                    raise
                event('stream_lease_refreshed', stage=policy.stage,
                      remaining_lease_s=expiry-board_now)
            # Advance once per state sample, including the path-to-feedback
            # handoff. Do not reset at command completion: that drops CAD and
            # send time while the frozen conveyor trajectory keeps advancing.
            dt = control_period.advance(board_now)
            measured = model.observe(positions)
            if static_alignment_only:
                accept_latest_vision(live)
                static_visual_evidence = static_alignment_visual_check(track, locked, board_now)
            hand_state = hand.read_latest()
            if hand_state.get('ready') is not True:
                hand_fault = hand_feedback_fault_diagnostics(hand_state)
                hand_fault.update(stage=policy.stage, board_sample_s=board_now)
                event('hand_feedback_lost', **hand_fault)
                save(args.run/'hand_feedback_failure.json', hand_fault)
                raise RuntimeError('抓取中灵巧手反馈失效：'+hand_fault['reason'])
            close_evidence = closure.update(hand_state) if closure is not None else {'ready': False}
            if close_evidence.get('progress'):
                model.set_hand_closure(float(np.clip(min(close_evidence['progress']), 0., 1.)))
            proposal_started_at = time.monotonic()
            close_now = False
            locked_target = locked.estimate(board_now)
            tracking_target = locked_target
            if cube_phase is not None:
                if (cube_phase.decision is None and follower.finished and policy.stage == 'approaching'
                        and last_overhead_phase in ('raising', 'aligning_xy', 'following_target')
                        and measured['position_m'][2]-locked_target['tcp_m'][2] >= .06):
                    decision = cube_phase.consider(vision.read_latest(), live, model, request['T_torso_camera'])
                    if decision is not None:
                        event('cube_high_phase_selected', board_sample_s=board_now,
                              height_over_grasp_m=float(measured['position_m'][2]-locked_target['tcp_m'][2]),
                              **decision)
                tracking_target = cube_phase.corrected_target(locked_target)
            cube_phase_m = cube_phase.applied_m if cube_phase is not None else 0.
            if not follower.finished:
                moving_handoff_target = tracking_target['tcp_m']
                proposal = follower.step(model, positions, arm.positions, dt, follower.anchor,
                    moving_handoff_target_m=moving_handoff_target,
                    measured_handoff_pose=measured)
                policy.pause_approach(board_now, measured['position_m'])
                stage = 'approaching'
                if proposal is None:
                    if plan.get('feedback_approach'):
                        policy.begin_feedback_approach(board_now, measured['position_m'],
                                                       tracking_target['tcp_m'])
                    event('cartesian_feedback_started',
                          handoff_reason=follower.handoff_reason,
                          board_sample_s=board_now,
                          measured_tcp_agv_m=measured['position_m'].tolist(),
                          moving_target_tcp_agv_m=np.asarray(moving_handoff_target).tolist(),
                          handoff_xy_error_m=float(np.linalg.norm(
                              (measured['position_m']-moving_handoff_target)[:2])),
                          handoff_height_error_m=float(measured['position_m'][2]-
                              plan['feedback_handoff_position_m'][2])
                              if plan.get('feedback_handoff_position_m') else None,
                          handoff_rotation_error_rad=float(np.linalg.norm(_rotation_error(
                              np.asarray(plan['target_rotation']), np.asarray(measured['rotation'])))),
                          measured_rotation_agv=np.asarray(measured['rotation']).tolist(),
                          hand_angle_feedback=hand_state.get('angle'),
                          planned_handoff_tcp_agv_m=plan.get('feedback_handoff_position_m'),
                          pregrasp_tcp_agv_m=plan.get('pregrasp_target_position_m'),
                          measured_positions_rad=positions,
                          commanded_positions_rad=arm.positions,
                          feedback_height_transition_m=max(0., policy.height-policy.config.pregrasp_height_m),
                          moving_follow_required_s=policy.config.moving_follow_s,
                          feedback_approach=plan.get('feedback_approach', False))
                    continue
            else:
                target = tracking_target
                rotation_error = float(np.linalg.norm(_rotation_error(
                    np.asarray(plan['target_rotation']), np.asarray(measured['rotation']))))
                if static_alignment_only:
                    measured_velocity = (np.zeros(3) if static_previous_pose is None else
                        (np.asarray(measured['position_m'])-static_previous_pose[1])/
                        (board_now-static_previous_pose[0]))
                    alignment_dt = control_period.elapsed_s if control_period.elapsed_s is not None else dt
                    action = static_alignment.update(alignment_dt, measured['position_m'], measured_velocity,
                                                     target, rotation_error)
                    static_previous_pose = (board_now, np.asarray(measured['position_m']).copy())
                    policy.stage = action['stage']
                    policy.height = policy.config.overhead_alignment_height_m
                else:
                    action = policy.step(board_now, measured['position_m'], rotation_error, target,
                                         closure_ready=close_evidence['ready'])
                stage = policy.stage
                close_now = action.get('close_now', False)
                proposal = model.propose(positions, action['position_m'],
                    np.asarray(plan['target_rotation']), action['velocity_m_s'], dt, arm.positions,
                    # The watch phase has already turned the waist toward the
                    # object. During hand approach the TCP task must take
                    # priority; forced face-target nullspace motion made the
                    # elbow/wrist reverse while recovering height and XY.
                    captured=stage in ('closing', 'lifting', 'holding', 'completed'))
            if not follower.finished:
                close_now = False
            if static_alignment_only and (close_now or stage in ('descending', 'closing', 'lifting', 'completed')):
                raise RuntimeError('静态核对拒绝下降、闭手或抓后抬升指令')
            proposal_elapsed_s = time.monotonic()-proposal_started_at
            if proposal['blocked']:
                reason = '锁定轨迹局部关节步不可行：'+str(proposal['report'])
                if hand_close_sent or stage in ('lifting', 'holding', 'completed'):
                    raise RuntimeError(reason)
                raise PlanningRejection(reason, 'descending' if stage == 'closing' else stage)
            command_started_at = time.monotonic()
            try:
                arm.update(proposal['positions'])
            except Exception as exc:
                record_failed_update(board, event, exc, stage=stage,
                    board_sample_s=board_now, board_sample_interval_s=control_period.elapsed_s,
                    control_period_s=dt, proposal_elapsed_s=proposal_elapsed_s,
                    command_elapsed_s=time.monotonic()-command_started_at,
                    seam_samples=proposal.get('report', {}).get('seam_samples'))
                raise
            last_command = dict(proposal['positions'])
            command_elapsed_s = time.monotonic()-command_started_at
            if close_now:
                if sort_after_lift:
                    # Freeze the object offset at the CLOSE command. A moving
                    # belt trajectory must not keep advecting an assumed held
                    # cube through the subsequent lift and waist turn.
                    sort_capture = dict(
                        tcp_pose=dict(position_m=measured['position_m'].tolist(),
                                      rotation=measured['rotation'].tolist()),
                        cube_center_agv_m=np.asarray(tracking_target['center_m']).tolist(),
                        color=request['object_color'],
                        board_sample_s=board_now,
                        physical_grasp_verified=False)
                hand_close_sent = True
                close_command_invoked_host_monotonic_s = time.monotonic()
                sequence = hand.close()
                postlock_close_board_s = board_now
                postlock_close_command_returned_host_monotonic_s = time.monotonic()
                closure = ClosureProgress(hand_state, sequence, open_angles, close_angles)
                event('close_sent', command_seq=sequence,
                      close_precommand_board_sample_s=postlock_close_board_s,
                      close_command_invoked_host_monotonic_s=close_command_invoked_host_monotonic_s,
                      close_command_returned_host_monotonic_s=postlock_close_command_returned_host_monotonic_s,
                      measured_tcp_agv_m=measured['position_m'].tolist(),
                      commanded_tcp_agv_m=action['position_m'].tolist(),
                      planned_grasp_tcp_agv_m=target['tcp_m'].tolist(),
                      locked_tcp_agv_m=locked_target['tcp_m'].tolist(),
                      locked_tcp_error=locked_tcp_error(measured['position_m'], locked_target),
                      measured_positions_rad=positions,
                      commanded_positions_rad=proposal['positions'],
                      close_height_reference='planned_terminal' if policy.config.hold_planned_height_during_close else 'measured_enclosure',
                      descent_reference_speed_m_s=policy.config.descent_speed_m_s,
                      alignment_dwell_s=(policy.config.moving_close_alignment_s
                          if policy.config.moving_close_alignment_s is not None
                          else policy.config.alignment_s),
                      close_height_m=policy.config.close_height_m,
                      close_vertical_tolerance_m=policy.config.close_vertical_tolerance_m,
                      max_close_height_above_target_m=policy.config.max_close_height_above_target_m,
                      descent_reference_lead_m=policy.config.descent_reference_lead_m,
                      alignment_dimensions=action.get('alignment_dimensions'),
                      measured_height_over_grasp_m=float(measured['position_m'][2]-target['tcp_m'][2]),
                      hand_angle_feedback=hand_state.get('angle'),
                      position_tolerance_m=policy.config.close_position_tolerance_m,
                      moving_along_error_m=action.get('moving_along_error_m'),
                      moving_capture_lead_m=action.get('moving_capture_lead_m'),
                      moving_capture_along_error_m=action.get('moving_capture_along_error_m'),
                      moving_capture_cross_error_m=action.get('moving_capture_cross_error_m'),
                      close_block_reason=action.get('close_block_reason'),
                      moving_close_relative_speed_m_s=action.get('moving_close_relative_speed_m_s'),
                      moving_close_alignment_elapsed_s=action.get('moving_close_alignment_elapsed_s'),
                      moving_descent_catchup_m_s=action.get('moving_descent_catchup_m_s'),
                      cube_phase_advance_m=cube_phase_m,
                      online_visual_applied_to_motion=bool(cube_phase_m))
            if closure is not None and close_motion_evidence is None:
                motion_evidence = first_confirmed_finger_motion(closure, hand_state)
                if motion_evidence is not None:
                    close_motion_evidence = motion_evidence
                    event('close_first_finger_motion', command_seq=closure.command_seq,
                          board_sample_s=board_now,
                          close_precommand_board_sample_s=postlock_close_board_s,
                          close_precommand_to_finger_motion_s=(
                              motion_evidence['finger_motion_feedback_board_s']-postlock_close_board_s),
                          measured_tcp_agv_m=measured['position_m'].tolist(),
                          locked_tcp_agv_m=locked_target['tcp_m'].tolist(),
                          locked_tcp_error=locked_tcp_error(measured['position_m'], locked_target),
                          cube_phase_advance_m=cube_phase_m,
                          **motion_evidence)
            if stage == 'lifting' and not lift_diagnostic_logged:
                ack = ((hand_state.get('command_acks') or {}).get(closure.command_seq) or {}
                       if closure is not None else {})
                close_ack_board_s = ack.get('board_monotonic_s')
                if type(close_ack_board_s) not in (int, float) or not np.isfinite(close_ack_board_s):
                    close_ack_board_s = None
                event('close_lift_started', board_sample_s=board_now,
                      board_time_semantics='latest_board_state_sample_before_lift_command',
                      close_precommand_board_sample_s=postlock_close_board_s,
                      close_command_ack_board_s=close_ack_board_s,
                      close_ack_to_lift_s=(board_now-close_ack_board_s
                          if close_ack_board_s is not None and board_now >= close_ack_board_s else None),
                      finger_motion_feedback_board_s=(close_motion_evidence or {}).get(
                          'finger_motion_feedback_board_s'),
                      finger_motion_to_lift_s=(board_now-close_motion_evidence['finger_motion_feedback_board_s']
                          if close_motion_evidence is not None and
                          board_now >= close_motion_evidence['finger_motion_feedback_board_s'] else None),
                      measured_tcp_agv_m=measured['position_m'].tolist(),
                      locked_tcp_agv_m=locked_target['tcp_m'].tolist(),
                      locked_tcp_error=locked_tcp_error(measured['position_m'], locked_target),
                      cube_phase_advance_m=cube_phase_m,
                      measured_positions_rad=positions,
                      commanded_positions_rad=proposal['positions'],
                      physical_grasp_verified=False)
                lift_diagnostic_logged = True
            if online_visual is not None and postlock_pending_frame is not None:
                pending_packet, pending_key = postlock_pending_frame
                pending_stamp = (pending_packet.get('metadata') or {}).get('board_received_monotonic_s')
                if (type(pending_stamp) in (int, float) and np.isfinite(pending_stamp)
                        and pending_stamp <= board_now
                        and (not hand_close_sent or pending_stamp <= postlock_close_board_s)):
                    postlock_visual_frames.append((pending_packet, live))
                    postlock_visual_frame_total += 1
                    online_visual_packet_key = pending_key
                    postlock_pending_frame = None
                elif hand_close_sent:
                    postlock_pending_frame = None
            if online_visual is not None and not hand_close_sent:
                # Buffer only the latest small packet and this board sample.
                # Camera FK, fitting and diagnostic file IO run after the
                # writer has finished or been stopped.
                packet = vision.read_latest()
                metadata = (packet or {}).get('metadata') or {}
                measurement = (packet or {}).get('measurement') or {}
                packet_key = (metadata.get('source_session'), metadata.get('camera_serial'),
                    metadata.get('seq'), (packet or {}).get('error'), measurement.get('status'))
                if (packet_key != online_visual_packet_key and
                        (postlock_pending_frame is None or packet_key != postlock_pending_frame[1])):
                    # A frame newer than this board sample may become valid
                    # with the next board state. Hold its packet rather than
                    # marking the sequence consumed or dropping a latest-only
                    # observation between control ticks.
                    stamp = metadata.get('board_received_monotonic_s')
                    retry_on_new_board_sample = (type(stamp) in (int, float)
                        and np.isfinite(stamp) and stamp > board_now)
                    if retry_on_new_board_sample:
                        postlock_pending_frame = (packet, packet_key)
                    else:
                        online_visual_packet_key = packet_key
                        postlock_visual_frames.append((packet, live))
                        postlock_visual_frame_total += 1
            overhead_phase = action.get('overhead_alignment_phase') if follower.finished else None
            if overhead_phase != last_overhead_phase:
                event('overhead_alignment_changed', phase=overhead_phase or 'descent_enabled',
                      board_sample_s=board_now,
                      measured_tcp_agv_m=measured['position_m'].tolist(),
                      measured_rotation_agv=np.asarray(measured['rotation']).tolist(),
                      measured_positions_rad=positions,
                      commanded_positions_rad=arm.positions,
                      hand_angle_feedback=hand_state.get('angle'),
                      predicted_object_center_agv_m=target['center_m'].tolist(),
                      alignment_height_over_grasp_m=policy.config.overhead_alignment_height_m,
                      target_tcp_agv_m=action['position_m'].tolist(),
                      moving_follow_complete=action.get('moving_follow_complete'),
                      moving_follow_elapsed_s=action.get('moving_follow_elapsed_s'),
                      moving_follow_required_s=policy.config.moving_follow_s)
                last_overhead_phase = overhead_phase
            if stage != last_reported_stage:
                event('grasp_stage_changed', stage=stage,
                      measured_tcp_agv_m=measured['position_m'].tolist(),
                      remaining_descent_m=policy.height)
                last_reported_stage = stage
            if tick >= next_report:
                # Retain measured wrist pose through BOTH the coarse path and
                # Cartesian descent. The old close-only joint samples could
                # not resolve an intermediate tilt. Reuse existing feedback;
                # this is diagnostic FK, not physical finger-axis calibration.
                event('hand_pose_sample', stage=stage, board_sample_s=board_now,
                      approach_phase=('joint_path' if not follower.finished
                                      else overhead_phase or stage),
                      measured_tcp_agv_m=measured['position_m'].tolist(),
                      measured_rotation_agv=np.asarray(measured['rotation']).tolist(),
                      target_rotation_agv=np.asarray(plan['target_rotation']).tolist(),
                      rotation_error_rad=float(np.linalg.norm(_rotation_error(
                          np.asarray(plan['target_rotation']), np.asarray(measured['rotation'])))),
                      hand_angle_feedback=hand_state.get('angle'),
                      orientation_reference='measured_joint_URDF_FK_vs_saved_taught_rotation',
                      physical_finger_axis_verified=False)
                if follower.finished:
                    # The UI progress file is overwritten, so retain a small
                    # historical sample for diagnosing measured pursuit lag.
                    # Reuse this tick's feedback; never add a board read here.
                    event('tracking_sample', stage=stage, board_sample_s=board_now,
                          control_period_s=dt, proposal_elapsed_s=proposal_elapsed_s,
                          command_elapsed_s=command_elapsed_s,
                          measured_tcp_agv_m=measured['position_m'].tolist(),
                          locked_tcp_agv_m=locked_target['tcp_m'].tolist(),
                          predicted_tcp_agv_m=target['tcp_m'].tolist(),
                          commanded_tcp_agv_m=action['position_m'].tolist(),
                          measured_positions_rad=positions if stage == 'closing' else None,
                          commanded_positions_rad=proposal['positions'] if stage == 'closing' else None,
                          hand_angle_feedback=hand_state.get('angle') if stage == 'closing' else None,
                          locked_tcp_error=(locked_tcp_error(measured['position_m'], locked_target)
                              if stage == 'closing' else None),
                          moving_along_error_m=action.get('moving_along_error_m'),
                          moving_capture_lead_m=action.get('moving_capture_lead_m'),
                          moving_capture_along_error_m=action.get('moving_capture_along_error_m'),
                          moving_capture_cross_error_m=action.get('moving_capture_cross_error_m'),
                          close_block_reason=action.get('close_block_reason'),
                          moving_close_relative_speed_m_s=action.get('moving_close_relative_speed_m_s'),
                          moving_close_alignment_elapsed_s=action.get('moving_close_alignment_elapsed_s'),
                          moving_descent_catchup_m_s=action.get('moving_descent_catchup_m_s'),
                          cube_phase_advance_m=cube_phase_m, online_visual_applied_to_motion=bool(cube_phase_m),
                          online_visual_packets_buffered=len(postlock_visual_frames),
                          close_sent=hand_close_sent)
                torso_now = np.asarray(measured['T_base_torso'])
                to_torso = lambda p: (torso_now[:3, :3].T@(
                    np.asarray(p)-torso_now[:3, 3])).tolist()
                # The coarse path runs before the first policy action exists.
                # Keep feedback-only reads inside its actual control branch;
                # dictionary values are evaluated even when not selected.
                if not follower.finished:
                    approach_message = '沿完整路径从上方接近'
                else:
                    approach_message = {'raising': '保持当前 X/Y，先恢复方块上方高度',
                        'aligning_xy': ('随动计时已完成，对齐方块 X/Y 后下降'
                                        if action.get('moving_follow_complete') else
                                        '保持高位，主动追上移动方块' if policy.config.moving_follow_s
                                        else '保持高位，对齐方块 X/Y 后再垂直下降'),
                        'following_target': ('高位随动计时 '
                            f'{action.get("moving_follow_elapsed_s", 0.):.1f}'
                            f' / {policy.config.moving_follow_s:g} 秒，随后下降抓取')}.get(
                        overhead_phase, '先在方块上方对齐 X/Y，再垂直下降')
                progress(stage, {'approaching': approach_message,
                    'static_aligning': '保持示教手姿，抬高并对齐本轮抓点上方',
                    'static_alignment_settling': '已到高位，正在核对位置与静止反馈',
                    'static_alignment_ready': '高位对准完成，正在确认原控制器保持；不会闭手',
                    'static_alignment_waiting': '等待当前静止方块观测；不会下降或闭手',
                    'descending': ('保持高度，继续随带对齐 X/Y' if stage == 'descending' and action.get('vertical_descent_paused')
                                   else '沿竖直方向下降，保持示教手姿') if taught_height else '水平随带，提前 1 cm 闭合',
                    'closing': '保持最终高度目标，闭手并等待角度反馈' if taught_height else '停止下压，闭手并等待角度反馈',
                    'lifting': '抬升 5 cm', 'holding': '抬升完成后保持',
                    'completed': '动作完成'}.get(stage, stage), telemetry=dict(
                    intercept=intercept, target_position_m=to_torso(tracking_target['tcp_m']),
                    tcp_position_m=to_torso(measured['position_m']), frame_id='torso_link',
                    target_position_source=tracking_target['position_source'],
                    cube_phase_advance_m=cube_phase_m, online_visual_applied_to_motion=bool(cube_phase_m),
                    online_visual_packets_buffered=len(postlock_visual_frames),
                    selected_candidate_id=plan['candidate_id'],
                    # Sampled diagnostics only: no additional hardware reads
                    # and no changes to the command or closure decisions.
                    recording=dict(board_clock_id=live.get('board_clock_id'),
                        board_sample_monotonic_s=board_now,
                        board_sample_interval_s=control_period.elapsed_s,
                        control_period_s=dt,
                        feedback_correction_period_s=proposal.get('report', {}).get('feedback_correction_period_s'),
                        proposal_elapsed_s=proposal_elapsed_s,
                        command_elapsed_s=command_elapsed_s,
                        host_monotonic_s=time.monotonic(),
                        telemetry_interval_s=.2, frame_id='AGV_link',
                        measured_positions_rad=positions,
                        commanded_positions_rad=proposal['positions'],
                        measured_tcp_position_m=np.asarray(measured['position_m']).tolist(),
                        target_position_m=(np.asarray(action['position_m']).tolist()
                            if follower.finished else None),
                        moving_follow_elapsed_s=action.get('moving_follow_elapsed_s') if follower.finished else None,
                        moving_follow_complete=action.get('moving_follow_complete') if follower.finished else None,
                        target_rotation=np.asarray(plan['target_rotation']).tolist(),
                        hand_angle=hand_state.get('angle'), hand_force=hand_state.get('force'),
                        hand_ready=hand_state.get('ready'), close_sent=hand_close_sent,
                        hand_feedback_units='driver-native angle/force; not radians or newtons'),
                    close_height_m=policy.config.close_height_m,
                    close_vertical_error_m=action.get('close_vertical_error_m') if stage != 'approaching' else None,
                    alignment_dimensions=action.get('alignment_dimensions') if stage != 'approaching' else None,
                    alignment_position_error_m=action.get('alignment_position_error_m') if stage != 'approaching' else None,
                    alignment_relative_speed_m_s=action.get('alignment_relative_speed_m_s') if stage != 'approaching' else None,
                    remaining_descent_m=policy.height,
                    descent_reference_lag_m=action.get('descent_reference_lag_m') if follower.finished else None,
                    overhead_alignment_phase=overhead_phase,
                    moving_follow_active=action.get('moving_follow_active', False) if follower.finished else False,
                    moving_follow_elapsed_s=action.get('moving_follow_elapsed_s') if follower.finished else None,
                    moving_follow_relative_speed_m_s=action.get('moving_follow_relative_speed_m_s') if follower.finished else None,
                    moving_follow_speed_matched=action.get('moving_follow_speed_matched') if follower.finished else None,
                    moving_follow_complete=action.get('moving_follow_complete', False) if follower.finished else False,
                    moving_along_error_m=action.get('moving_along_error_m') if follower.finished else None,
                    moving_capture_lead_m=action.get('moving_capture_lead_m') if follower.finished else None,
                    moving_capture_along_error_m=action.get('moving_capture_along_error_m') if follower.finished else None,
                    moving_capture_cross_error_m=action.get('moving_capture_cross_error_m') if follower.finished else None,
                    close_block_reason=action.get('close_block_reason') if follower.finished else None,
                    moving_close_relative_speed_m_s=action.get('moving_close_relative_speed_m_s') if follower.finished else None,
                    moving_close_alignment_elapsed_s=action.get('moving_close_alignment_elapsed_s') if follower.finished else None,
                    moving_descent_catchup_m_s=action.get('moving_descent_catchup_m_s') if follower.finished else None,
                    position_error_m=action.get('position_error_m') if stage != 'approaching' else None,
                    relative_speed_m_s=action.get('relative_speed_m_s') if stage != 'approaching' else None,
                    rotation_error_rad=rotation_error if stage != 'approaching' else None,
                    closure=close_evidence, physical_grasp_verified=False,
                    **(dict(static_alignment=dict(hold_ready=action.get('hold_ready', False),
                        stable_elapsed_s=action.get('stable_elapsed_s', 0.),
                        target_tcp_agv_m=np.asarray(action['position_m']).tolist(),
                        visual_check=static_visual_evidence, hand_close_allowed=False))
                       if static_alignment_only and follower.finished else {})))
                next_report = tick+.2
            if follower.finished and (policy.stage == 'completed'
                    or static_alignment_only and action.get('hold_ready') is True):
                arm.finish()
                deadline = time.monotonic()+arm.finish_timeout_s
                while time.monotonic() < deadline:
                    final = state_reader.read('finishing', motion_active=True)
                    state = final.get('stream') or {}
                    if static_alignment_only:
                        accept_latest_vision(final)
                    if state.get('session_id') == arm.session_id and state.get('finished'):
                        finish_confirmed = arm.confirm_finished(state)
                        if static_alignment_only:
                            if finish_confirmed is not True:
                                raise RuntimeError('静态对准控制器未确认正常完成保持')
                            final_positions = check_live(final, record, frozen,
                                session_id=arm.session_id, control_mode=mode)
                            static_visual_evidence = static_alignment_visual_check(
                                track, locked, final['sample_monotonic'])
                            final_pose = model.observe(final_positions)
                            residual = np.asarray(final_pose['position_m'])-np.asarray(action['position_m'])
                            final_rotation_error = float(np.linalg.norm(_rotation_error(
                                np.asarray(plan['target_rotation']), np.asarray(final_pose['rotation']))))
                            if (np.linalg.norm(residual[:2]) > .005 or abs(residual[2]) > .005
                                    or final_rotation_error > policy.config.orientation_tolerance_rad):
                                raise RuntimeError('静态高位保持的最终反馈离开核对范围')
                            result = dict(status='static_alignment_held', completed=True,
                                mode='predictive_topdown', alignment_only=True,
                                hand_close_sent=False, lift_command_m=0.,
                                selected_candidate_id=plan['candidate_id'],
                                holding_observation_pose=True, control_released=False,
                                physical_grasp_verified=False, physical_alignment_verified=False,
                                verification='model_tcp_high_hold_only_operator_alignment_unconfirmed',
                                alignment_target_tcp_agv_m=np.asarray(action['position_m']).tolist(),
                                measured_tcp_agv_m=np.asarray(final_pose['position_m']).tolist(),
                                residual_agv_m=residual.tolist(), rotation_error_rad=final_rotation_error,
                                visual_check=static_visual_evidence, intercept=intercept, **height_fields)
                            save(args.run/'static_alignment_hold.json', result)
                            event('static_alignment_held', **result)
                            completed = True
                            return result
                        sorting = None
                        if sort_after_lift:
                            if finish_confirmed is not True or sort_capture is None:
                                raise RuntimeError('抬升结束未确认，不能接抓后分拣')
                            from g1_move.conveyor_dynamic_model import STREAM_JOINTS
                            if (state.get('joint_names') != STREAM_JOINTS
                                    or not isinstance(state.get('positions'), list)
                                    or len(state['positions']) != len(STREAM_JOINTS)
                                    or not np.isfinite(state['positions']).all()):
                                raise RuntimeError('抬升结束缺少可信的九关节写入器起点')
                            sort_writer_origin = dict(zip(STREAM_JOINTS, state['positions']))
                            from g1_move.conveyor_sorting_hardware import execute_sort_after_lift
                            from g1_move.conveyor_held_right import SortingRightRollWindow
                            right_roll_window = SortingRightRollWindow()
                            progress('sorting_plan', '已完成抬升，开始计算持物放置路径',
                                     sorting_zone=sort_capture['color'])
                            sorting = execute_sort_after_lift(root=ROOT, prepared=prepared,
                                config=cfg, color=sort_capture['color'],
                                close_tcp_pose=sort_capture['tcp_pose'],
                                close_cube_center_agv_m=sort_capture['cube_center_agv_m'],
                                board=board, state_reader=state_reader, record=record,
                                frozen=frozen, first_live=first_live, hand=hand,
                                last_command=sort_writer_origin, event=event, progress=progress,
                                right_roll_window=right_roll_window)
                            if sorting['status'] == 'release_command_acknowledged':
                                from g1_move.conveyor_sorting_return import hold_then_return_after_release
                                try:
                                    returned = hold_then_return_after_release(sorting=sorting,
                                        config=cfg, board=board, state_reader=state_reader,
                                        record=record, frozen=frozen, first_live=first_live,
                                        model=model, hand=hand, event=event, progress=progress,
                                        right_roll_window=right_roll_window)
                                except Exception as exc:
                                    event('sorting_return_failed', error=str(exc),
                                          release_controller_ack=True, object_landed_verified=False)
                                    raise
                                sorting['return_to_preaction'] = persist_recovery_hold(
                                    recovery_path, returned, height_hold_path=height_hold_path)
                        completed = True
                        return dict(status=('sorting_blocked_holding'
                                            if sorting is not None and sorting['status'] == 'blocked_holding'
                                            else 'completed'), completed=True,
                            mode='predictive_topdown', planning_strategy='future_intercept_full_path_then_locked_topdown',
                            selected_candidate_id=plan['candidate_id'], lift_command_m=.05,
                            holding_observation_pose=True, control_released=False,
                            physical_grasp_verified=False,
                            verification='motion_completed_grasp_unverified', intercept=intercept,
                            **(dict(cube_high_phase=dict(object_color=object_color,
                                advance_m=cube_phase.applied_m, evidence=cube_phase.decision))
                               if cube_phase is not None else {}),
                            **(dict(sorting=sorting) if sorting is not None else {}), **height_fields)
                    time.sleep(.05)
                raise RuntimeError('连续控制结束回读超时')
            time.sleep(max(0., .05-(time.monotonic()-tick)))
    except PlanningRejection as exc:
        event('planning_rejected', reason=str(exc), stage=exc.stage,
              watch_motion_started=watch_motion_started, arm_active=arm.active)
        if hand_close_sent:
            raise RuntimeError('闭手后规划失败，需要现场检查') from exc
        if not motion_started:
            return wait_without_motion(exc)
        try:
            if watch_motion_started and not arm.active:
                # Observation already ended. Wait for a genuinely fresh hand
                # frame while still holding, before allocating a return writer.
                # Never wait with an active writer or after CLOSE, nor relax
                # the hand client's original feedback freshness limit.
                feedback = wait_for_preaction_hand_feedback(hand.read_latest,
                    lambda: read_state('waiting_recovery_hand', active=False))
                event('preaction_recovery_hand_feedback', **feedback)
                if not feedback['ready']:
                    raise RuntimeError('返回预动作前手部反馈未恢复：'+feedback['status'])
                read_state('starting_recovery', active=False)
                # The observation stream finished in a new waist pose. Use a
                # fresh writer, not the single-use finished observation owner.
                arm = ContinuousArmSession(board, speed_profile=model.speed_profile)
                arm.update(arm.start())
            def validate_recovery_live(live):
                check_live(live, record, frozen, session_id=arm.session_id if arm.active else None,
                           control_mode=mode)
                if live.get('board_clock_id') != first_live['board_clock_id']:
                    raise RuntimeError('机器人启动会话改变')
            def check_recovery_hand():
                feedback = hand.read_latest()
                if feedback.get('ready') is not True:
                    event('preaction_recovery_hand_unavailable',
                        angle_age_s=(feedback.get('angle') or {}).get('age_s'),
                        force_age_s=(feedback.get('force') or {}).get('age_s'),
                        feedback_errors=feedback.get('feedback_errors'),
                        transport_ready=feedback.get('transport_ready'), error=feedback.get('error'))
                    raise RuntimeError('返回预动作期间手部反馈不可用')
            result = recover_planning_failure(exc, arm=arm,
                read_live=lambda: state_reader.read('returning', motion_active=arm.active),
                validate_live=validate_recovery_live, record=record, model=model,
                hand_check=check_recovery_hand,
                report=progress,
                command_origin=command_origin)
        except Exception as recovery_exc:
            # Preserve both causes: a secondary recovery failure must not hide
            # the original reason the grasp was rejected.
            event('planning_recovery_failed', reason=str(exc), stage=exc.stage,
                  recovery_error=str(recovery_exc))
            raise RuntimeError(f'抓取规划未通过：{exc}；返回预动作失败：{recovery_exc}') from recovery_exc
        if result['recovery']['motion_started']:
            result['recovery'] = persist_recovery_hold(recovery_path, result['recovery'],
                height_hold_path=height_hold_path)
            if result['recovery'].get('supersedes_height_teaching'):
                event('height_teaching_origin_superseded_by_recovery',
                      **result['recovery']['supersedes_height_teaching'])
        recovered = True
        return result
    except BaseException:
        try:
            stop_seq = hand.stop()
            deadline = time.monotonic()+.5
            while time.monotonic() < deadline:
                if hand.read_latest().get('command_acks', {}).get(stop_seq, {}).get('status') in ('published', 'controller_ack'):
                    break
                time.sleep(.02)
        except Exception:
            pass
        raise
    finally:
        if motion_started and not completed and not recovered:
            try: board.request('/conveyor/stop', {})
            except Exception: pass
            try: hand.stop()
            except Exception: pass
        cleanup_error = None
        primary_error_active = sys.exc_info()[0] is not None
        precision_snapshot = None
        if precision_shadow is not None:
            try:
                precision_snapshot = precision_shadow.finish(timeout_s=.2)
            except Exception as exc:
                # Optional evidence can never turn a completed action into a
                # failure or suppress the original control/STOP exception.
                try: event('precision_shadow_cleanup_error', error=str(exc), applied_to_motion=False)
                except Exception: pass
        for cleanup_name, cleanup_action in (('vision', vision.close),
                                             ('hand_transport', hand.close_transport)):
            try:
                cleanup_action()
            except Exception as exc:
                if cleanup_error is None:
                    cleanup_error = exc
                try:
                    event('grasp_cleanup_error', resource=cleanup_name, error=str(exc))
                except Exception:
                    pass
        if online_visual is not None:
            try:
                write_postlock_vision_diagnostics(postlock_visual_frames,
                    online_visual, model, request['T_torso_camera'], event,
                    close_board_s=postlock_close_board_s,
                    total_frame_count=postlock_visual_frame_total,
                    close_command_returned_host_monotonic_s=postlock_close_command_returned_host_monotonic_s)
            except Exception as exc:
                # Optional after-motion analysis cannot replace a grasp or
                # recovery outcome with a diagnostic failure.
                try:
                    event('online_visual_diagnostic_error', error=str(exc),
                          buffered_frame_count=len(postlock_visual_frames),
                          applied_to_motion=False)
                except Exception:
                    pass
        if precision_snapshot is not None:
            try:
                write_precision_evidence(args.run, precision_snapshot, precision_lock,
                    model, request['T_torso_camera'], event)
            except Exception as exc:
                try: event('precision_shadow_analysis_error', error=str(exc), applied_to_motion=False)
                except Exception: pass
        try:
            model.close()
        except Exception as exc:
            if cleanup_error is None:
                cleanup_error = exc
            try:
                event('grasp_cleanup_error', resource='model', error=str(exc))
            except Exception:
                pass
        if cleanup_error is not None and not primary_error_active:
            raise cleanup_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--prepared-run', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--track', type=Path, required=True)
    parser.add_argument('--target-motion', type=Path, required=True)
    parser.add_argument('--control-mode', choices=('coordinated', 'fixed'), required=True)
    parser.add_argument('--localization-mode', choices=('network_candidate', 'cube_center_fixed_offset'))
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--planning-retries-used', type=int, default=None)
    parser.add_argument('--static-alignment-only', action='store_true')
    parser.add_argument('--sort-after-lift', action='store_true',
                        help='after confirmed lift, move nominal held cube to registered color zone and RELEASE')
    parser.add_argument('--operator-static-confirmed', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('only the explicit web second-step may execute this grasp')
    args.run.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('流程已取消')))
    try:
        result = run(args)
        result['planning_retry_count'] = getattr(args, '_planning_retry_count', args.planning_retries_used)
        save(args.run/'real_grasp_result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        result = dict(status='error', completed=False, error=str(exc), physical_grasp_verified=False,
                      planning_retry_count=getattr(args, '_planning_retry_count', args.planning_retries_used))
        if isinstance(exc, BoardStateReadError):
            result['diagnostic'] = exc.diagnostic
        append_event(args.run, 'run_failed', error=str(exc), error_type=type(exc).__name__,
                     traceback=traceback.format_exc())
        save(args.run/'real_grasp_result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
