"""Hold an acknowledged placement, then return the open hand to preaction.

This is called only after normal placement RELEASE, never from error cleanup.
The original board owns the hold; no new commands are sent during the dwell.
"""
import math
import time

from .conveyor_planning_recovery import (return_to_preaction,
    sorting_preaction_arrival_errors, stream_positions)
from .conveyor_stream_client import ContinuousArmSession


DEFAULT_RELEASE_HOLD_S = 2.
SORTING_RETURN_TIMEOUT_S = 30.


def hold_then_return_after_release(*, sorting, config, board, state_reader,
                                   record, frozen, first_live, model, hand,
                                   event, progress, clock=time.monotonic,
                                   sleep=time.sleep, right_roll_window=None):
    hold_s = config.get('conveyor_sorting_release_hold_s', DEFAULT_RELEASE_HOLD_S)
    if type(hold_s) not in (int, float) or not math.isfinite(hold_s) or not 0. <= hold_s <= 60.:
        raise ValueError('放置后保持时间需要是 0–60 秒的有限数值')
    hold = sorting.get('release_arm_hold') or {}
    if (sorting.get('status') != 'release_command_acknowledged'
            or sorting.get('release_controller_ack') is not True
            or not hold.get('stream_session_id')
            or not isinstance(hold.get('held_joint_positions'), dict)):
        raise ValueError('只有正常到位张手并确认机械臂保持后，才能开始回程')
    sorting_preaction_arrival_errors(record.get('final_joint_positions'), record)
    release_seq = sorting['release_seq']
    arm = None

    def check_hand():
        feedback = hand.read_latest()
        if (feedback.get('ready') is not True
                or feedback.get('command_acks', {}).get(release_seq, {}).get('status') != 'controller_ack'):
            raise RuntimeError('放置后保持或回程期间手部反馈/张手确认不可用')

    def read():
        from run_conveyor_dynamic_grasp import check_live_with_right_recheck
        phase = 'sorting_return' if arm is not None else 'sorting_release_hold'
        live = state_reader.read(phase, motion_active=True)
        live, _, recheck = check_live_with_right_recheck(live, state_reader, phase,
            record, frozen, session_id=arm.session_id if arm is not None else None,
            control_mode='coordinated', right_roll_window=right_roll_window,
            ignore_sorting_right_roll_held=True)
        if live.get('board_clock_id') != first_live.get('board_clock_id'):
            raise RuntimeError('放置后保持或回程期间机器人启动会话改变')
        if recheck is not None:
            event('sorting_return_held_right_joint_transient_recovered', **recheck)
        check_hand()
        if arm is None:
            stream = live.get('stream') or {}
            if (stream.get('session_id') != hold['stream_session_id']
                    or stream.get('active') is not False
                    or stream.get('finished') is not True or stream.get('completed') is not True):
                raise RuntimeError('放置后的保持控制已改变，不能自动回程')
            actual = stream_positions(stream)
            if any(abs(actual[n]-hold['held_joint_positions'].get(n, math.inf)) > .003 for n in actual):
                raise RuntimeError('放置后的名义保持点发生变化，不能自动回程')
        return live

    started = clock()
    read()
    event('sorting_release_hold_started', hold_s=float(hold_s),
          control_released=False, automatic_return=True)
    progress('sorting_release_hold', f'已张手，保持放置姿态 {hold_s:g} 秒后返回预抓取位',
             hold_s=float(hold_s))
    while clock()-started < hold_s:
        sleep(max(0., min(.05, hold_s-(clock()-started))))
        read()
    # RELEASE ends the command session but keeps feedback streaming. Use the
    # normal empty-hand model, not the sorting model's nominal carried cube.
    model.set_hand_closure(0.)
    model.ignore_sorting_right_roll_held = True
    if right_roll_window is not None:
        from .conveyor_held_right import SORTING_ROLL_LIMIT_RAD
        model.sorting_right_roll_tolerance_rad = SORTING_ROLL_LIMIT_RAD
    read()
    arm = ContinuousArmSession(board, speed_profile=model.speed_profile)
    origin = arm.start()
    if any(abs(origin[n]-hold['held_joint_positions'].get(n, math.inf)) > .003 for n in origin):
        raise RuntimeError('放置回程写入器起点偏离释放后的保持指令')
    read()  # An explicit STOP during writer creation wins before any update.
    arm.update(origin)
    event('sorting_return_started', hold_s=float(hold_s),
          stream_session_id=arm.session_id, target='original_preaction', hand_command='RELEASE',
          timeout_s=SORTING_RETURN_TIMEOUT_S)

    def report(**update):
        telemetry = update.get('telemetry', {})
        progress('sorting_return', update['message'], **telemetry)
        return_progress = telemetry.get('return_to_preaction') or {}
        if return_progress.get('status') == 'returning' and 'waypoint_index' in return_progress:
            event('sorting_return_progress', **return_progress)

    result = return_to_preaction(arm=arm, read_live=read,
        validate_live=lambda live: None, record=record, model=model,
        hand_check=check_hand, report=report, timeout_s=SORTING_RETURN_TIMEOUT_S,
        sorting_arrival=True, clock=clock, sleep=sleep)
    event('sorting_return_completed', hold_s=float(hold_s), **result)
    progress('sorting_return_completed', '张手后保持已完成，现已返回预抓取位并保持，等待下一轮',
             return_to_preaction=result)
    return result
