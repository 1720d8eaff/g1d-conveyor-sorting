"""Wait for a predicted reachable entry while an independent writer faces it.

Only the explicit second-step executor calls this function. Production search
owns a spawned process and private model; the small thread here only waits for
its result. Native model work in another Python thread can still stall this
command loop. The recorded trajectory is frozen, not made 'fresh'.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from threading import Event
import math
import time

import numpy as np

from .conveyor_planning_recovery import PlanningRejection, stream_positions


def _entry_failure_diagnostics(search):
    """Explain exhausted searches without treating a bounded miss as unreachable."""
    counts = Counter()
    right_column_seen = False
    for probe in search.get('probe_history', ()):
        counts.update(probe.get('reason_counts') or {})
        pair = (probe.get('last_failure') or {}).get('minimum_pair') or ()
        if ('right_rh56h1_collision_link' in pair
                and ('LZ_mt_Link' in pair or 'LZ_it_Link' in pair)):
            right_column_seen = True
    parts = []
    if counts['ik_search_failed']:
        parts.append(f"IK 未收敛 {counts['ik_search_failed']} 个分支")
    if counts['grasp_cad']:
        parts.append(f"抓取位姿 CAD 拒绝 {counts['grasp_cad']} 个分支")
    if right_column_seen:
        parts.append('其中观察到右手与立柱模型的碰撞判定')
    return '；'.join(parts)


def wait_for_entry(*, arm, model, read_state, search_factory, center_m, velocity_m_s,
                   origin_s, held_arm_positions, hand_ready, progress, on_started,
                   follow_waist=True, timeout_s=45., clock=time.monotonic, sleep=time.sleep,
                   diagnostic=None, search_budget_s=12., wait_for_hand=False,
                   anticipate_intercept=False):
    if (isinstance(search_budget_s, bool) or not math.isfinite(search_budget_s)
            or not 0. < search_budget_s <= 60.):
        raise ValueError('Entry search budget must be finite and in (0, 60] seconds')
    center = np.asarray(center_m, dtype=float).copy()
    velocity = np.asarray(velocity_m_s, dtype=float).copy()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='entry-search')
    search = None
    search_model = None
    future = None
    started = clock()
    last_tick = started
    next_report = 0.
    entry = None
    last_search = dict(status='searching')
    search_clock_anchor = None
    search_cancelled = Event()
    next_refinement_at = 0.
    watch_started = False
    hand_seen_ready = False

    def planning_deadline(candidate):
        stamp = candidate['entry_board_s']
        if anticipate_intercept:
            estimates = (candidate.get('estimated_handoff_s'), candidate.get('planning_lead_s'))
            if all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and math.isfinite(value) and value > 0. for value in estimates):
                deadline = stamp-estimates[0]-estimates[1]
                if math.isfinite(deadline):
                    return deadline
        return stamp

    def advance(now_s, sampled_at, budget_s, refine=False):
        nonlocal search, search_model
        if search is None:
            search, search_model = search_factory()
        if search_cancelled.is_set():
            # STOP can arrive before factory returns its newly spawned proxy.
            # Do not begin a planning slice after cancellation; the cleanup
            # queued by finally will now run immediately after this return.
            return dict(status='cancelled')
        # Model construction and executor queueing consume real conveyor time.
        # Advance the board-clock anchor instead of treating that old sample
        # as the current time when the independent search finally starts.
        # This is model work in a separate process. A complete IK/path solve
        # needs a usable deadline; the watch command loop keeps running and
        # STOP terminates the proxy independently of this search budget.
        return search.advance(now_s+max(0., clock()-sampled_at), budget_s=budget_s,
                              **({'refine': True} if refine else {}))

    def cleanup():
        if search_model is not None:
            search_model.close()

    try:
        if follow_waist and not wait_for_hand:
            # Include an uncertain START receipt in the caller's STOP cleanup.
            on_started()
            initial = arm.start()
            watch_started = True
            held_arm_positions = {**held_arm_positions, **initial}
            arm.update(initial)
        while True:
            tick = clock()
            if tick-started > timeout_s:
                raise PlanningRejection('等待窗口内没有找到可用的入区时机；保持原速度设置', 'waiting')
            live, positions = read_state('waiting_entry', active=watch_started)
            ready = hand_ready()
            if not ready and (not wait_for_hand or hand_seen_ready):
                raise RuntimeError('等待入区时灵巧手反馈失效')
            if not ready and tick-started > 15.:
                raise RuntimeError('入区规划期间预张手反馈未就绪')
            hand_became_ready = ready and not hand_seen_ready
            hand_seen_ready = hand_seen_ready or ready
            if ready and follow_waist and not watch_started:
                # Pure model search may run while the ROS hand bridge starts.
                # Motor ownership still waits for the same PREOPEN ACK. Mark
                # an uncertain START before issuing it, as in the serial path.
                on_started()
                initial = arm.start()
                watch_started = True
                held_arm_positions = {**held_arm_positions, **initial}
                arm.update(initial)
                live, positions = read_state('waiting_entry', active=True)
                if diagnostic is not None:
                    diagnostic('entry_hand_ready', waited_s=clock()-started,
                               pure_search_started=future is not None)
            sampled_at = clock()
            now = live['sample_monotonic']
            if search_clock_anchor is None:
                # One board/host mapping for the whole search prevents changes
                # in GET receipt delay from moving its estimated clock back.
                # Fresh live reads still validate the board session each tick.
                search_clock_anchor = (now, sampled_at)
            predicted = center+velocity*(now-origin_s)
            heading = None
            if watch_started:
                proposal_started = clock()
                # read_state has synchronized arm.positions to the latest
                # writer endpoint. A slow read/CAD cycle must not become a
                # larger next yaw step: that expands the checked seam and
                # makes the next cycle still slower. Keep at most one nominal
                # 20 Hz step instead of catching up missed time in one request.
                proposal = model.propose_watch_heading(positions, predicted, velocity,
                    max(.005, min(.05, tick-last_tick)), arm.positions,
                    held_arm_positions=held_arm_positions)
                proposal_elapsed = clock()-proposal_started
                if diagnostic is not None and proposal_elapsed > .15:
                    diagnostic('entry_watch_slow_calculation', elapsed_s=proposal_elapsed,
                               board_sample_s=now, command_timeout_s=.5)
                if proposal.get('blocked'):
                    raise PlanningRejection('面向方块的转腰路径未找到：'+str(proposal.get('report')), 'waiting')
                arm.update(proposal['positions'])
                heading = proposal.get('report')
            last_tick = tick
            # Expiry refers to the future target, even when planning must
            # begin earlier. Hand initialization cannot keep an expired target.
            if entry is not None and entry['entry_board_s'] <= now:
                if ready and not (wait_for_hand and hand_became_ready
                                  and entry['entry_board_s'] < now-1e-9):
                    break
                # An early computed entry cannot outlive hand initialization.
                # Ask the search for a new future window, never start late
                # merely because a now-expired anchor was once reachable.
                entry = None
            # A refinement never postpones fresh intercept planning. The
            # saved entry plan supplies timing only, not an executable path.
            if entry is not None and ready and planning_deadline(entry) <= now:
                break
            if future is not None and future.done():
                last_search = future.result()
                future = None
                next_refinement_at = clock()+.2
                if diagnostic is not None:
                    # Persist this before a terminal rejection: recovery can
                    # overwrite the live progress file and hide the cause.
                    diagnostic('entry_search_slice', **{
                        k: v for k, v in last_search.items() if k != 'plan'})
                if last_search['status'] == 'entry_found':
                    if (last_search['entry_board_s'] >= now-1e-9 and
                            (entry is None or last_search['entry_board_s'] <= entry['entry_board_s'])):
                        entry = last_search
                elif last_search['status'] == 'search_exhausted':
                    if entry is not None:
                        # No earlier sample was confirmed; retain the already
                        # checked future anchor instead of rejecting it.
                        last_search['refinement_possible'] = False
                    else:
                        checked = last_search.get('probes', 0)
                        unfinished = last_search.get('pending_budget_count', 0)
                        detail = _entry_failure_diagnostics(last_search)
                        raise PlanningRejection(
                            f'本次预测窗口内未及时确认抓取入口（检查 {checked} 次，'
                            f'计算预算未完成 {unfinished} 次）；'
                            + (detail+'；' if detail else '')
                            + '不代表方块不可达', 'waiting')
                elif last_search['status'] == 'blocked_start':
                    raise PlanningRejection('预测轨迹内未找到可抓取入口：'
                                            +str(last_search.get('reason', last_search['status'])), 'waiting')
            if future is None and entry is None:
                future = worker.submit(advance, *search_clock_anchor, search_budget_s)
            elif (future is None and entry is not None
                    and last_search.get('refinement_possible') is True
                    and clock() >= next_refinement_at):
                # Keep a small handoff margin, and never wait for this slice
                # when fresh planning is due. The process is cancellable.
                refine_budget = min(search_budget_s, planning_deadline(entry)-now-.1)
                if refine_budget >= last_search.get('refinement_min_budget_s', .5):
                    future = worker.submit(advance, *search_clock_anchor,
                                           refine_budget, True)
            deadline = None if entry is None else planning_deadline(entry)
            remaining = None if entry is None else max(0., deadline-now)
            intercept_due = entry is not None and deadline < entry['entry_board_s']
            if tick >= next_report:
                window = {k: v for k, v in (entry or last_search).items() if k != 'plan'}
                window.update(remaining_s=remaining, predicted_center_m=predicted.tolist(),
                    prediction_origin_board_s=origin_s, prediction_mode='recorded_constant_velocity',
                    velocity_m_s=velocity.tolist(), facing=heading,
                    waist_following=watch_started, hand_initializing=not ready,
                    frame_id='AGV_link')
                if intercept_due:
                    window.update(intercept_planning_board_s=deadline,
                                  entry_remaining_s=max(0., entry['entry_board_s']-now))
                message = ('正在并行计算可抓入口和准备预张手反馈' if not ready else
                    '正在检查沿传送方向的未来可抓入口' if remaining is None else
                    f'等待开始当前姿态拦截规划，约 {remaining:.1f} 秒' if intercept_due else
                    f'等待方块进入可抓范围，约 {remaining:.1f} 秒')
                progress('waiting_entry', message,
                    telemetry=dict(entry_window=window))
                next_report = tick+.2
            if entry is not None and remaining <= 0. and ready:
                break
            sleep(max(0., .05-(clock()-tick)))
        search_cancelled.set()
        deadline = planning_deadline(entry)
        intercept_due = deadline < entry['entry_board_s']
        if intercept_due and diagnostic is not None:
            diagnostic('entry_intercept_planning_due', entry_board_s=entry['entry_board_s'],
                intercept_planning_board_s=deadline, board_now_s=now,
                estimated_handoff_s=entry['estimated_handoff_s'],
                planning_lead_s=entry['planning_lead_s'],
                requires_intercept_replan=True, execution_allowed=False)
        if watch_started:
            # Brake into an acknowledged hold, then a fresh owner can plan
            # from the actual writer endpoint. Do not reuse prepared nominal.
            progress('entry_heading_settling',
                     ('已到拦截规划时刻，转腰保持后从实际姿态规划抓取' if intercept_due else
                      '已到预计入区时刻，转腰保持后从实际姿态规划抓取'),
                     telemetry=dict(entry_window={**{k: v for k, v in entry.items() if k != 'plan'},
                         'remaining_s': 0., 'waist_following': True, 'facing': heading,
                         **(dict(intercept_planning_board_s=deadline,
                                 entry_remaining_s=max(0., entry['entry_board_s']-now))
                            if intercept_due else {})}))
            arm.finish()
            # Finish the active writer before terminate/join can consume its
            # short command lease. The child owns no actuator connections.
            if getattr(search_model, 'close_while_advancing', False):
                cleanup()
            deadline = clock()+arm.finish_timeout_s
            while True:
                live, positions = read_state('entry_heading_settling', active=True)
                stream = live.get('stream') or {}
                if (stream.get('session_id') == arm.session_id and stream.get('finished')
                        and live.get('active_goal_id') is None):
                    if not arm.confirm_finished(stream):
                        raise RuntimeError('转腰等待控制流未正常结束')
                    command_origin = stream_positions(stream)
                    break
                if clock() > deadline:
                    raise RuntimeError('转腰等待结束保持回读超时')
                sleep(.02)
        else:
            if getattr(search_model, 'close_while_advancing', False):
                cleanup()
            command_origin = dict(held_arm_positions)
        return dict(entry=entry, live=live, positions=positions, command_origin=command_origin,
                    elapsed_s=clock()-started)
    finally:
        search_cancelled.set()
        # Process proxies can abort a running slice without sharing model
        # memory. Do this now, rather than queueing CLOSE behind a blocked
        # pipe read; plain in-thread test models retain ordered cleanup.
        try:
            if getattr(search_model, 'close_while_advancing', False):
                cleanup()
            else:
                worker.submit(cleanup)
        finally:
            worker.shutdown(wait=False, cancel_futures=False)
