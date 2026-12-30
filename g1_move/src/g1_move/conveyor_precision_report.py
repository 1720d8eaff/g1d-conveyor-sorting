"""Read-only comparison of saved conveyor attempts and explicit field outcomes.

This module uses only the Python standard library. It never imports control,
camera, hand, or transport modules. Predicted-target errors and completed motion
are deliberately kept separate from user-reported physical grasp outcomes.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path


OUTCOMES = {'success', 'failure', 'unknown'}
ERROR_REFERENCE = 'measured_tcp_minus_locked_predicted_tcp_not_actual_object'
OFFSET_REFERENCE = 'planned_tcp_minus_predicted_visible_centroid_not_contact_center'


def _number(value):
    return (float(value) if type(value) in (int, float) and math.isfinite(value)
            else None)


def _vector(value, length=3):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    values = [_number(item) for item in value]
    return values if all(item is not None for item in values) else None


def _difference(later, earlier):
    later, earlier = _number(later), _number(earlier)
    return later-earlier if later is not None and earlier is not None and later >= earlier else None


def _percentiles(values, *, scale=1.):
    values = sorted(number*scale for value in values
                    if (number := _number(value)) is not None and number >= 0.)
    if not values:
        return {'count': 0, 'p50': None, 'p95': None, 'max': None}
    def quantile(q):
        index = (len(values)-1)*q
        low = int(index)
        high = min(low+1, len(values)-1)
        return values[low]+(values[high]-values[low])*(index-low)
    return {'count': len(values), 'p50': quantile(.5), 'p95': quantile(.95), 'max': values[-1]}


def _read_json(path, warnings):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(value, dict):
            return value
        warnings.append(f'{path.name}: expected JSON object')
    except (OSError, ValueError) as exc:
        warnings.append(f'{path.name}: {type(exc).__name__}')
    return {}


def _read_events(path, warnings):
    rows = []
    try:
        with path.open(encoding='utf-8') as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict) or not isinstance(value.get('event'), str):
                        raise ValueError('not an event object')
                    rows.append({**value, '_line': line_no})
                except ValueError:
                    warnings.append(f'{path.name}:{line_no}: invalid event line')
    except (OSError, UnicodeError) as exc:
        warnings.append(f'{path.name}: {type(exc).__name__}')
    return rows


def _stamp(event):
    event = event or {}
    return {'event': event.get('event'), 'line': event.get('_line'),
            'host_monotonic_s': _number(event.get('at_monotonic_s')),
            'unix_s': _number(event.get('at_unix_s')),
            'board_sample_s': _number(event.get('board_sample_s'))}


def _tcp_error(event, velocity):
    event = event or {}
    measured = _vector(event.get('measured_tcp_agv_m'))
    predicted = next((value for key in ('locked_tcp_agv_m', 'predicted_tcp_agv_m',
                                       'planned_grasp_tcp_agv_m')
                      if (value := _vector(event.get(key))) is not None), None)
    logged = event.get('locked_tcp_error')
    result = {'reference': ERROR_REFERENCE, 'actual_object_measured': False,
              'positive_along': 'ahead_in_locked_belt_motion_direction',
              'measured_tcp_agv_m': measured, 'locked_predicted_tcp_agv_m': predicted,
              'delta_agv_mm': None, 'along_mm': None, 'cross_mm': None, 'vertical_mm': None}
    if measured is not None and predicted is not None:
        delta = [a-b for a, b in zip(measured, predicted)]
        result.update(delta_agv_mm=[v*1000. for v in delta], vertical_mm=delta[2]*1000.)
        speed = math.hypot(*velocity[:2]) if velocity is not None else 0.
        if speed > 1e-9:
            x, y = velocity[0]/speed, velocity[1]/speed
            result.update(along_mm=(delta[0]*x+delta[1]*y)*1000.,
                          cross_mm=(-delta[0]*y+delta[1]*x)*1000.)
    if isinstance(logged, dict) and logged.get('reference') == 'measured_tcp_minus_locked_tcp_at_board_sample':
        for source, target in (('along_belt_m', 'along_mm'), ('cross_belt_m', 'cross_mm'),
                               ('vertical_m', 'vertical_mm')):
            value = _number(logged.get(source))
            if value is not None:
                result[target] = value*1000.
    return result


def _candidate_offset(lock, motion_dir, warnings):
    intercept = lock.get('intercept') if isinstance(lock.get('intercept'), dict) else {}
    identifier = intercept.get('candidate_id')
    tcp = _vector(intercept.get('planned_tcp_agv_m'))
    center = _vector(intercept.get('planned_center_m'))
    source = 'trajectory_locked.intercept_at_planned_arrival'
    if tcp is None or center is None:
        # Replay only saved inputs: never read today's calibration or bias.
        inputs = sorted(motion_dir.glob('planning_input_*.json'),
                        key=lambda path: int(path.stem.rsplit('_', 1)[1])
                        if path.stem.rsplit('_', 1)[1].isdigit() else -1, reverse=True)
        for path in inputs:
            data = _read_json(path, warnings)
            observation = data.get('source_observation') or {}
            rows = data.get('candidates') or []
            candidate = next((row for row in rows if isinstance(row, dict)
                              and identifier is not None and row.get('id') == identifier), None)
            position = _vector((candidate or {}).get('position_m'))
            latest = _vector(observation.get('latest_center_m'))
            velocity = _vector(data.get('velocity_m_s'))
            elapsed = _difference(data.get('planned_arrival_board_s'), observation.get('latest_timestamp_s'))
            if position is not None and latest is not None and velocity is not None and elapsed is not None:
                tcp, center = position, [p+v*elapsed for p, v in zip(latest, velocity)]
                source = path.name+':same_saved_arrival_prediction'
                break
    return {'candidate_id': identifier, 'reference': OFFSET_REFERENCE,
            'source': source if tcp is not None and center is not None else None,
            'offset_agv_mm': ([1000.*(p-c) for p, c in zip(tcp, center)]
                              if tcp is not None and center is not None else None),
            'includes_tool_mapping_and_configured_bias': True,
            'actual_object_or_contact_center_measured': False}


def _precision_evidence(events, motion_dir, close, lock, warnings):
    """Read the small analysis report, never precision_shadow_frames.jsonl.

    The event remains useful when optional analysis persistence failed. Missing
    fields are unknown, not zero frames or proven absence of visual coverage.
    A report for another CLOSE is never attached to this attempt.
    """
    recorded = [row for row in events if row['event'] == 'precision_shadow_recorded'
                and row['_line'] > close.get('_line', -1)]
    event = recorded[-1] if recorded else {}
    report_path = motion_dir/'precision_shadow_report.json'
    report = {}
    if report_path.is_file():
        try:
            if report_path.stat().st_size <= 8*1024*1024:
                report = _read_json(report_path, warnings)
            else:
                warnings.append('precision_shadow_report.json: optional report exceeds 8 MiB; not read')
        except OSError as exc:
            warnings.append(f'precision_shadow_report.json: {type(exc).__name__}')
    report_close = _number(report.get('close_precommand_board_sample_s'))
    attempt_close = _number(close.get('close_precommand_board_sample_s'))
    if report and close and (report_close is None or attempt_close is None
                            or abs(report_close-attempt_close) > 1e-6):
        warnings.append('precision_shadow_report.json: CLOSE sample identity unavailable or mismatched')
        report = {}
    sampler = report.get('sampler', event.get('sampler'))
    sampler = sampler if isinstance(sampler, dict) else {}
    def field(name):
        return report[name] if name in report else event.get(name)
    def boolean(value):
        return value if type(value) is bool else None
    def count(value):
        return value if type(value) is int and value >= 0 else None
    paired = count(event.get('paired_frames'))
    if paired is None:
        paired = count(sampler.get('buffered_frame_count'))
    if paired is None and isinstance(report.get('observations'), list):
        paired = len(report['observations'])
    stats = {name: count(sampler.get(name)) for name in (
        'captured_frame_count', 'buffered_frame_count', 'overwritten_frame_count',
        'rejected_frame_count', 'poll_count', 'duplicate_poll_count',
        'future_frame_wait_poll_count', 'missing_live_poll_count')}
    reasons = sampler.get('reasons')
    stats.update(worker_still_running=boolean(sampler.get('worker_still_running')),
                 finish_join_timeout_s=_number(sampler.get('finish_join_timeout_s')),
                 finish_join_error=(sampler.get('finish_join_error')
                     if isinstance(sampler.get('finish_join_error'), str) else None),
                 last_error=(sampler.get('last_error') if isinstance(sampler.get('last_error'), str) else None),
                 reasons=({str(key): value for key, value in reasons.items() if count(value) is not None}
                          if isinstance(reasons, dict) else None))
    age = _number(field('last_observation_age_at_close_s'))
    return {'precision_shadow_mode': lock.get('precision_shadow_mode'),
            'precision_shadow_recorded_events': len(recorded),
            'precision_shadow_summary_source': ('report_and_event' if report and event else
                'report_only' if report else 'event_only' if event else None),
            'precision_shadow_report_path': str(report_path) if report else None,
            'paired_frames': paired,
            'observation_covers_close': boolean(field('observation_covers_close')),
            'last_observation_age_at_close_s': age if age is not None and age >= 0. else None,
            'geometry_anchor_available': boolean(field('geometry_anchor_available')),
            'precision_shadow_sampler': stats,
            'precision_shadow_time_reference': 'board_sample_before_CLOSE_not_finger_contact',
            'precision_shadow_raw_frames_read': False}


def _summarize_segment(run_dir, event_path, events, segment, warnings):
    closes = [row for row in events if row['event'] == 'close_sent']
    close = closes[0] if closes else {}
    close_line = close.get('_line', float('inf'))
    locks = [row for row in events if row['event'] == 'trajectory_locked' and row['_line'] <= close_line]
    lock = locks[-1] if locks else {}
    lock_line = lock.get('_line', float('inf'))
    following = [row for row in events if close and row['_line'] > close_line]
    finger = next((row for row in following if row['event'] == 'close_first_finger_motion'), {})
    lift = next((row for row in following if row['event'] == 'close_lift_started'), {})
    lift_source = 'close_lift_started' if lift else None
    if not lift:
        lift = next((row for row in following if row['event'] == 'grasp_stage_changed'
                     and row.get('stage') == 'lifting'), {})
        lift_source = 'stage_change_not_exact_command_or_contact_time' if lift else None
    lift_sample = next((row for row in following if row['event'] == 'tracking_sample'
                        and row.get('stage') == 'lifting'), {})
    velocity = _vector(lock.get('velocity_agv_m_s'))
    intercept = lock.get('intercept') if isinstance(lock.get('intercept'), dict) else {}
    speed = math.hypot(*velocity[:2])*100. if velocity is not None else _number(intercept.get('effective_speed_cm_s'))
    planning_vision = [row for row in events if row['event'] == 'planning_vision_update']
    shadow_vision = [row for row in events if row['event'] == 'online_visual_frame']
    before_close = [row for row in planning_vision if row['_line'] <= close_line]
    last_board = max((value for row in before_close+[lock]
                      if (value := _number(row.get('source_board_s'))) is not None), default=None)
    tracking = [row for row in events if row['event'] == 'tracking_sample']
    last_stage = next((row.get('stage') for row in reversed(events)
                       if row.get('stage') is not None), None)
    relative = str(event_path.parent.relative_to(run_dir))
    attempt_id = relative if segment is None else f'{relative}#close_{segment}'
    period_fields = ('control_period_s', 'board_sample_interval_s', 'proposal_elapsed_s', 'command_elapsed_s')
    costs = {field: _percentiles([row.get(field) for row in tracking], scale=1000.) for field in period_fields}
    costs['active_board_state_read_s'] = _percentiles([row.get('elapsed_s') for row in events
        if row['event'] == 'board_state_read' and row.get('motion_active') is True], scale=1000.)
    geometry = [row.get('cube_geometry_shadow') for row in planning_vision
                if isinstance(row.get('cube_geometry_shadow'), dict)]
    report = {
        'run': run_dir.name, 'run_dir': str(run_dir), 'attempt_id': attempt_id,
        'event_file': str(event_path), 'event_count': len(events), 'warnings': list(warnings),
        'close_command_sent': bool(close), 'execution_last_stage': last_stage,
        'execution_completed': any(row.get('stage') == 'completed' for row in events),
        'physical_outcome': 'unknown', 'outcome_source': 'not_annotated', 'run_outcome_annotation': None,
        'independent_physical_measurement_available': False,
        'locked_trajectory': {'speed_cm_s': speed, 'velocity_agv_m_s': velocity,
            'speed_source': intercept.get('speed_source'), 'anchor_center_agv_m': _vector(lock.get('center_agv_m')),
            'anchor_source_board_s': _number(lock.get('source_board_s')),
            'anchor_observation_age_at_lock_s': _number(lock.get('observation_age_s')),
            'anchor_position_definition': 'visible_point_cloud_centroid_not_verified_geometric_center'},
        'timing': {'lock': _stamp(lock), 'close': {**_stamp(close),
                'precommand_board_sample_s': _number(close.get('close_precommand_board_sample_s')),
                'command_returned_host_monotonic_s': _number(close.get('close_command_returned_host_monotonic_s'))},
            'first_finger_motion': {**_stamp(finger),
                'feedback_board_s': _number(finger.get('finger_motion_feedback_board_s')),
                'ack_to_motion_s': _number(finger.get('close_ack_to_finger_motion_s'))},
            'lift_started': {**_stamp(lift), 'source': lift_source},
            'lock_to_close_host_s': _difference(close.get('at_monotonic_s'), lock.get('at_monotonic_s')),
            'close_to_lift_host_s': _difference(lift.get('at_monotonic_s'), close.get('at_monotonic_s')),
            'last_planning_observation_to_close_board_s': _difference(
                close.get('close_precommand_board_sample_s'), last_board),
            'close_precommand_to_finger_motion_board_s': _difference(
                finger.get('finger_motion_feedback_board_s'), close.get('close_precommand_board_sample_s')),
            'time_semantics': 'host event durations and board sample durations are separate; no exposure or contact time claimed'},
        'tcp_relative_to_prediction': {'at_close': _tcp_error(close, velocity),
            'at_first_finger_motion': _tcp_error(finger, velocity),
            'at_lift_or_first_lifting_sample': _tcp_error(lift if lift.get('locked_tcp_agv_m') else lift_sample, velocity)},
        'candidate': _candidate_offset(lock, event_path.parent, warnings),
        'control_timing_ms': costs,
        'control_timing_semantics': 'logged samples only, not every control cycle; control_period_s may be clamped',
        'vision': {'planning_update_events': len(planning_vision),
            'planning_updates_after_lock': sum(row['_line'] > lock_line for row in planning_vision),
            'last_planning_source_board_s': last_board,
            'postlock_mode': lock.get('postlock_visual_mode'),
            'legacy_online_visual_events': len(shadow_vision),
            'postlock_shadow_events': len(shadow_vision),
            'postlock_shadow_events_semantics': 'legacy_online_visual_frame_events_only_not_new_sampler_frames',
            'postlock_shadow_status_counts': dict(Counter(str(row.get('status', 'unknown')) for row in shadow_vision)),
            'geometry_shadow_events': len(geometry),
            'geometry_shadow_available': sum(row.get('status') == 'available' for row in geometry),
            'visual_motion_update_explicitly_logged': any(row.get('online_visual_applied_to_motion') is True for row in events),
            **_precision_evidence(events, event_path.parent, close, lock, warnings)},
    }
    report['warnings'] = list(warnings)
    if not close:
        report['warnings'].append('No close_sent event; stage/completion does not imply a CLOSE command or physical grasp.')
    return report


def summarize_attempt(run_dir):
    """Return one row per saved observation, or per explicit CLOSE when repeated.

    A run directory, a motion directory, or its JSONL file may be passed. Earlier
    no-CLOSE observations remain visible instead of silently attributing a later
    physical outcome to the first planning input.
    """
    selected = Path(run_dir).expanduser().resolve()
    if not selected.exists():
        raise ValueError(f'Run path does not exist: {selected}')
    if selected.is_file():
        paths, root = [selected], selected.parent
    else:
        root = selected
        paths = sorted(selected.rglob('dynamic_events.jsonl'))
    rows = []
    for path in paths:
        warnings = []
        events = _read_events(path, warnings)
        closes = [index for index, row in enumerate(events) if row['event'] == 'close_sent']
        if len(closes) <= 1:
            rows.append(_summarize_segment(root, path, events, None, warnings))
            continue
        # Multiple explicit closes cannot inherit one run-level physical label.
        # Split before the next trajectory lock where possible; otherwise keep
        # the common lock/vision prefix but never mix another close/lift event.
        for number, close_index in enumerate(closes, 1):
            next_close = closes[number] if number < len(closes) else len(events)
            later_locks = [index for index in range(close_index+1, next_close)
                           if events[index]['event'] == 'trajectory_locked']
            end = later_locks[-1] if later_locks else next_close
            prior_close = closes[number-2] if number > 1 else -1
            prior_locks = [index for index in range(prior_close+1, close_index)
                           if events[index]['event'] == 'trajectory_locked']
            if number > 1 and not prior_locks:
                # A repeated close without another lock has no separable
                # approach phase. Retain reference evidence only; a previous
                # completion/lift must not become this close's execution result.
                references = [row for row in events[:close_index]
                              if row['event'] in ('trajectory_locked', 'planning_vision_update')]
                segment = references+events[close_index:end]
            else:
                start = prior_locks[-1] if number > 1 else 0
                segment = events[start:end]
            rows.append(_summarize_segment(root, path, segment, number,
                        warnings+['Multiple CLOSE events in one file; explicit per-attempt outcome required.']))
    return rows


def _annotation(value):
    if value is None:
        return None
    annotation = {'outcome': value} if isinstance(value, str) else value
    if not isinstance(annotation, dict) or annotation.get('outcome') not in OUTCOMES:
        raise ValueError('Outcomes must be success, failure, unknown, or an object containing outcome.')
    for key in ('attempt_id', 'note'):
        if key in annotation and not isinstance(annotation[key], str):
            raise ValueError(f'Outcome {key} must be text.')
    return {key: annotation[key] for key in ('outcome', 'attempt_id', 'note') if key in annotation}


def compare_runs(paths, outcomes=None):
    """Combine runs with explicit annotations keyed by run basename/full path.

    Use ``run/attempt_id`` keys, or ``{outcome, attempt_id}``, to disambiguate
    repeated CLOSE commands. Run-level labels bind only to a unique CLOSE row.
    No outcome is inferred from completed control, lift, hand ACK, or TCP error.
    """
    outcomes = outcomes or {}
    if not isinstance(outcomes, dict):
        raise ValueError('Outcomes must be a JSON object keyed by run or run/attempt_id.')
    normalized = {str(key): _annotation(value) for key, value in outcomes.items()}
    attempts, runs = [], []
    for path in paths:
        root = Path(path).expanduser().resolve()
        rows = summarize_attempt(root)
        run_label = normalized.get(str(root), normalized.get(root.name))
        closing = [row for row in rows if row['close_command_sent']]
        for row in rows:
            row['run_outcome_annotation'] = run_label
            explicit = normalized.get(f'{root}/{row["attempt_id"]}',
                                      normalized.get(f'{root.name}/{row["attempt_id"]}'))
            label = explicit
            if label is None and run_label is not None:
                wanted = run_label.get('attempt_id')
                if (wanted == row['attempt_id'] or wanted is None and len(closing) == 1
                        and row['close_command_sent']):
                    label = run_label
            if label is not None and row['close_command_sent']:
                row.update(physical_outcome=label['outcome'], outcome_source='explicit_user_annotation',
                           outcome_note=label.get('note'))
            elif label is not None:
                row['warnings'].append('Physical outcome annotation not bound: no explicit CLOSE in this attempt.')
            elif run_label is not None and len(closing) > 1:
                row['warnings'].append('Run outcome retained but not assigned: multiple CLOSE attempts.')
        runs.append({'run': root.name, 'run_dir': str(root), 'attempt_count': len(rows),
                     'close_attempt_count': len(closing), 'run_outcome_annotation': run_label})
        attempts.extend(rows)
    return {'schema_version': 1, 'read_only': True, 'hardware_commands_sent': 0,
            'physical_outcomes_inferred_from_execution': False,
            'limitations': ['TCP errors are relative to a locked prediction, not the actual cube.',
                'Candidate offsets include TCP mapping and configured bias; they are not contact-center errors.',
                'Physical success/failure comes only from supplied user annotations.',
                'Recorded CLOSE/finger/lift timestamps do not independently measure contact time.'],
            'runs': runs, 'attempts': attempts}


def format_text(report):
    """Compact Chinese table; missing evidence is displayed as 未记录."""
    labels = {'success': '用户确认成功', 'failure': '用户确认失败', 'unknown': '未知'}
    def number(value, places=2):
        return f'{value:.{places}f}' if _number(value) is not None else '未记录'
    lines = ['离线抓取精度对照：只读历史记录；预测误差不等于实体方块误差。']
    for row in report['attempts']:
        error = row['tcp_relative_to_prediction']['at_close']
        vision = row['vision']
        coverage = {True: '有', False: '无', None: '未知'}[vision.get('observation_covers_close')]
        lines.append(f'{row["run"]} / {row["attempt_id"]} | '
            f'CLOSE={"已发出" if row["close_command_sent"] else "未记录"} | '
            f'{labels[row["physical_outcome"]]} | '
            f'锁速={number(row["locked_trajectory"]["speed_cm_s"], 3)} cm/s | '
            f'锁至闭手={number(row["timing"]["lock_to_close_host_s"])} s | '
            f'闭手时相对预测沿带误差={number(error["along_mm"])} mm | '
            f'候选={row["candidate"]["candidate_id"]} | '
            f'末次有效观测距闭手={number(vision.get("last_observation_age_at_close_s"))} s | '
            f'闭手前视觉覆盖={coverage}')
    lines.append('沿带误差正值表示领先预测目标；无闭手/多次闭手子轮不会自动继承整轮成功标签。')
    return '\n'.join(lines)
