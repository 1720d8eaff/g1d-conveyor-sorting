"""Bounded, file-only deployment report reader.

A saved report is historical evidence. This module never connects to hardware,
changes configuration, or authenticates a report's claimed measurement source.
"""
from __future__ import annotations

import json
import math
import os
import re
import stat
import time
from datetime import datetime, timezone
from pathlib import Path

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_FILES = 160
MAX_TOTAL_BYTES = 16 * 1024 * 1024
MAX_ENTRIES = 6000
MAX_DIRECTORIES = 160
MAX_DEPTH = 6
_SKIP_DIRS = {'.git', '.venv', '.venv-dynamics', '__pycache__', 'models', 'src',
              'tests', 'tools', 'config', 'node_modules', 'site-packages'}
_REPORT_NAME = re.compile(r'(report|summary|acceptance|result|terminal|fault|precision|'
                          r'task|monitor|execution|arrival|blocked|readiness|benchmark|'
                          r'validation|command_review|release_confirmation|shoulder[^/]*analysis|upper_left_roll[^/]*analysis|snapshot_preflight|field_snapshot|stage|deployment_console/actions/)', re.I)


def _dict(value):
    return value if isinstance(value, dict) else {}


def _text(value):
    return value[:2000] if isinstance(value, str) else ''


def _strings(value):
    return [_text(x) for x in value[:60] if isinstance(x, str) and x] if isinstance(value, list) else []


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None



def _json_safe(value, depth=0):
    if depth > 5:
        return None
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value[:2000]
    if type(value) in (int, float):
        return _number(value)
    if isinstance(value, list):
        return [_json_safe(item, depth + 1) for item in value[:60]]
    if isinstance(value, dict):
        return {str(key)[:120]: _json_safe(item, depth + 1)
                for key, item in list(value.items())[:60]}
    return None


def _open_report(root, relative):
    # Open each directory relative to its already-open parent. A concurrent
    # rename/symlink replacement cannot redirect a later component outside runs.
    parts = Path(relative).parts
    if not parts or parts[0] != 'runs' or any(x in ('..', '.') for x in parts):
        raise ValueError('report must be below runs')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root, flags)
    try:
        for part in parts[:-1]:
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
    finally:
        os.close(directory)


def _get(data, path):
    for part in path.split('.'):
        data = _dict(data).get(part)
    return data


def _first_text(*values):
    return next((_text(x) for x in values if _text(x)), '')


def _first_number(data, paths):
    for path in paths:
        value = _number(_get(data, path))
        if value is not None:
            return value, path
    return None, None


def _constraints(data, code):
    rows = []

    def add(name, actual, limit, unit, relation, source):
        actual, limit = _number(actual), _number(limit)
        if actual is None or limit is None:
            assessment = '报告缺少实际值或阈值，不能判断是否冲突；触发保护不代表阈值不合理。'
            delta = None
        else:
            delta = actual - limit
            violated = actual > limit if relation == '<=' else actual < limit
            assessment = ('记录值超出约束' if violated else '记录值满足此项约束') + '；这不代表约束必然合理或不合理，需结合采样周期和物理证据复核。'
        rows.append(dict(name=name, actual=actual, limit=limit, unit=unit,
                         relation=relation, delta=delta, source=source, assessment=assessment))

    def pair(name, actual_paths, limit_paths, unit, relation='<=', force=False):
        actual, ap = _first_number(data, actual_paths)
        limit, lp = _first_number(data, limit_paths)
        if force or actual is not None or limit is not None:
            add(name, actual, limit, unit, relation, ', '.join(x for x in (ap, lp) if x) or '报告未记录数值')

    pair('update_interval', ['precision_experiment.actual_update_interval_s',
         'precision_experiment.update_interval_s', 'actual_update_interval_s',
         'update_interval_s', 'timing.actual_update_interval_s', 'timing.max_update_interval_s'],
         ['precision_experiment.max_update_interval_s', 'precision_profile.max_dt_s',
          'limits.max_update_interval_s', 'max_update_interval_s', 'policy.max_update_interval_s'],
         's', force=code == 'update_timeout')
    pair('entry_duration', ['precision_experiment.entry.evidence.window.duration_s',
         'entry.evidence.window.duration_s', 'entry.window.duration_s'],
         ['precision_experiment.entry.required_duration_s', 'precision_profile.required_entry_history_s',
          'entry.required_duration_s'], 's', '>=', force=code == 'entry_not_ready')
    pair('entry_samples', ['precision_experiment.entry.evidence.window.sample_count',
         'control_summary.entry_qualified_samples', 'entry_qualified_samples'],
         ['precision_experiment.entry.required_sample_count', 'entry.required_sample_count'], 'samples', '>=')
    pair('tracking_error', ['arrival.max_error_rad', 'last_fault.error_rad', 'max_tracking_error_observed_rad'],
         ['precision_profile.max_tracking_error_rad', 'limits.max_tracking_error_rad',
          'config.arrival_tolerance_rad', 'arrival.tolerance_rad'], 'rad', force=code == 'arrival_unverified')
    pair('raw_speed', ['last_fault.speed_rad_s', 'actual_speed_rad_s', 'max_speed_rad_s'],
         ['precision_profile.raw_speed_limit_rad_s', 'limits.raw_speed_limit_rad_s',
          'speed_limit_rad_s'], 'rad/s', force=code == 'speed_limit')
    pair('stop_confirmation', ['stop_elapsed_s', 'elapsed_since_cancel_s'],
         ['policy.stop_timeout_s', 'stop_timeout_s'], 's', force=code == 'stop_unconfirmed')
    joints = _dict(_get(data, 'precision_experiment.entry.evidence.joints'))
    budget = _number(_get(data, 'precision_experiment.entry.evidence.q_span_budget_rad'))
    for name, joint in list(joints.items())[:16]:
        joint = _dict(joint)
        if 'raw_dq_peak_abs_rad_s' in joint or 'raw_speed_limit_rad_s' in joint:
            add('entry_speed:' + str(name), joint.get('raw_dq_peak_abs_rad_s'),
                joint.get('raw_speed_limit_rad_s'), 'rad/s', '<=',
                'precision_experiment.entry.evidence.joints.' + str(name))
        if 'q_span_rad' in joint:
            add('entry_position_span:' + str(name), joint.get('q_span_rad'), budget,
                'rad', '<=', 'precision_experiment.entry.evidence.joints.' + str(name))
    width, wp = _first_number(data, ['object_width_m', 'trial.object_width_m', 'candidate.width_m'])
    bounds = _get(data, 'object_width_range_m') or _get(data, 'profile.object_width_range_m')
    if isinstance(bounds, list) and len(bounds) == 2:
        add('minimum_width', width, bounds[0], 'm', '>=', wp or 'object_width_range_m')
        add('maximum_width', width, bounds[1], 'm', '<=', wp or 'object_width_range_m')
    elif code == 'width_range':
        add('width_range', width, None, 'm', '<=', wp or '报告未记录适用范围')
    return rows


# The code describes the observed rejection; possible causes remain hypotheses.
_DIAGNOSES = [
    (('stop_confirmation_timeout', 'stop evidence', '取消后未', 'cancel_rejected'), 'stop_unconfirmed',
     '停止证据未确认', '取消请求、关联计划终态或独立停稳反馈可能缺失。', '核对同一 plan_id 的取消、终态和停稳记录；现场确认后再处理控制释放。'),
    (('update interval', 'update_timeout', 'max_dt', '更新超时'), 'update_timeout',
     '补偿更新间隔触发上限', '计算、锁等待、调度或传输均可能增加间隔；也需核对阈值与实际采样周期是否相容，单凭超时不能定位根因。',
     '保留失败前后分段计时、实际更新间隔及当轮限值；离线对照后再审阅实验，不自动放宽保护。'),
    (('arrival', '到位', 'tracking error', '跟踪误差'), 'arrival_unverified',
     '实测到位未通过', '位置误差、速度或持续时间可能不满足条件；命令完成不能代替到位。', '对齐 q_cmd、q、dq、力矩与到位阈值，核对控制精度和测量条件。'),
    (('speed limit', 'raw_speed', '速度超', '速度上限'), 'speed_limit',
     '速度证据触发约束', '真实运动、速度信号或阈值与采样条件不匹配均需排查；不能直接认定传感器噪声。', '比较原始 q/dq、采样间隔和外部运动观察，保留原保护再判断适用性。'),
    (('tcp_missing', 'tcp_unverified', 'missing tcp'), 'tcp_missing',
     'TCP 标定证据缺失', '当前候选模型、手侧或手型尚未绑定已核验 TCP。', '按对应手侧和抓取坐标系采集 TCP 训练及独立留出样本，审阅误差与适用范围。'),
    (('camera_unverified', 'camera calibration', 'extrinsics'), 'camera_unverified',
     '相机外参未核验', '继承外参或来源不一致可能使候选坐标失真。', '核对相机序列号、实物安装、坐标系和外参证据。'),
    (('registered_payload_missing', 'payload identity', 'payload'), 'payload_unregistered',
     '载荷登记或阶段绑定缺失', '质量、COM、惯性或空手/持物版本可能缺失或不一致。', '登记实测载荷并核对任务阶段、TCP 附着关系和 load_revision。'),
    (('placement_pose_missing', 'placement region'), 'placement_unregistered',
     '放置区域尚未登记', '放置目标、桌面坐标或物体参考点缺少测量。', '测量并登记放置位姿、桌面方向与物体参考坐标。'),
    (('width', 'aperture', '开度'), 'width_range',
     '手型开度范围未满足', '模型开度语义或实测手型范围可能不匹配。', '核对实际物体宽度、预张开量、通道语义及已测适用范围，不能直接扩大指令。'),
    (('grasp not', 'grasp_verified', 'close ack', '抓稳'), 'grasp_unverified',
     '抓持未得到独立确认', '闭手指令确认、接触观察和持续抓持是不同证据。', '查看触觉或外部观察与手指反馈，记录失败接触；未确认前不继续搬运。'),
    (('release and settling', 'settling require', '落稳'), 'release_unverified',
     '释放或落稳未确认', '张开指令可能已确认，但物体释放与落稳观察缺失。', '核对外部释放及落稳观察，不用驱动 ACK 代替实物结论。'),
    (('replan_required', 'scene_changed', 'scene monitor', 'state/load changed', 'state_or_load_changed'), 'scene_changed',
     '场景或状态变化使旧计划失效', '物体、外参、关节状态或载荷可能在计划后变化。', '先核实停止证据，再采集新观测并重新规划；不自动恢复旧动作。'),
    (('observation_stale', 'observation_missing', 'feedback', 'stale', '反馈'), 'feedback_unavailable',
     '反馈或观测证据不可用', '观测缺失、过期、时钟或来源绑定不一致可能触发拒绝。', '核对采集时间、接收时间、序号及来源，保留丢帧/延迟证据。'),
    (('collision', 'planner', 'planning', '碰撞'), 'trajectory_blocked',
     '轨迹规划或碰撞检查未通过', '起点、终点、模型、场景或运动约束可能不满足。', '查看完整规划检查与碰撞位置，核验现场模型和目标，不跳过检查。'),
    (('entry', 'bounded hold', '准入', 'waiting for'), 'entry_not_ready',
     '实验准入条件尚未满足', '连续窗口、样本数、指令不变或原始反馈条件可能不足。', '逐轴查看窗口时长、位置跨度、速度峰值与当轮阈值，先解释失败再审阅条件。'),
]


def _diagnosis(error, status, observed):
    lowered = error.lower()
    for needles, code, title, cause, action in _DIAGNOSES:
        if any(needle in lowered for needle in needles):
            return dict(title=title, code=code, observed=observed,
                        possible_causes=[cause], next_actions=[action])
    if status in ('failed', 'blocked'):
        return dict(title='失败原因尚未定位', code='unclassified_failure', observed=observed,
                    possible_causes=['现有记录不足以确定具体原因。'],
                    next_actions=['保留原始错误和前后阶段记录，核对相关配置与现场证据；不要自动重试。'])
    return dict(title='已保存的结果记录', code='recorded_pass' if status == 'passed' else 'recorded_state',
                observed=observed, possible_causes=[],
                next_actions=['结合证据来源和适用范围审阅；历史记录不表示当前在线、停稳或控制释放。'])



_STAGE_IDS = {'software', 'hardware_identity', 'safety_stop', 'feedback_precision',
              'hand_camera_calibration', 'scene_payload_registration', 'empty_trajectory',
              'single_grasp', 'sorting', 'robustness'}


def _snapshot_commands(data):
    """Preserve copyable command text; never truncate into a different command."""
    values = data.get('commands')
    commands = []
    for item in values[:12] if isinstance(values, list) else []:
        if not isinstance(item, dict):
            continue
        command = item.get('command')
        if not isinstance(command, str):
            continue
        row = _json_safe(item)
        # General display sanitization truncates strings at 2000 characters.
        # A suggested multi-line selector can legitimately exceed that size.
        if len(command) <= 32768:
            row['command'] = command
        else:
            row.update(command=None, ready=False, note='命令超过展示上限，未提供截断版本；请查看原始报告。')
        commands.append(row)
    return commands


def _normalize_snapshot_preflight(data, source_path):
    fields = _json_safe({key: data.get(key) for key in (
        'input_valid', 'input_kind', 'quality', 'capture', 'identity', 'calibration',
        'hand_profile', 'dependencies', 'issues', 'paths', 'evidence_limit')})
    fields['input_valid'] = data.get('input_valid') if type(data.get('input_valid')) is bool else None
    diagnosis = _json_safe(_dict(data.get('diagnosis')))
    observed = _strings(diagnosis.get('observed'))
    observed.append('这是对保存观测的离线预检；报告状态不代表实时场景、当前设备状态或部署验收通过。')
    diagnosis.update(observed=observed)
    diagnosis.setdefault('title', '保存观测的离线预检')
    diagnosis.setdefault('code', 'recorded_snapshot_preflight')
    diagnosis.setdefault('possible_causes', [])
    diagnosis.setdefault('next_actions', [])
    diagnosis.setdefault('constraints', [])
    status = 'blocked' if fields['input_valid'] is not True or data.get('status') == 'blocked' else 'recorded'
    metrics = {**fields, 'original_status': _text(data.get('status')) or None,
               'fresh_capture_verified': False, 'inference_executed_by_reader': False}
    return dict(**fields, kind='field_snapshot_preflight',
        id=str(source_path), timestamp=_text(data.get('created_at')) or None,
        title='保存观测的实拍文件预检', stage_id='scene_payload_registration', status=status,
        provenance='offline', error=diagnosis.get('title') if status == 'blocked' else None,
        diagnosis=diagnosis, commands=_snapshot_commands(data),
        observation_source_path=_text(data.get('observation_source_path') or data.get('source_path')) or None,
        source_path=str(source_path), metrics=metrics, execution_allowed=False,
        current_hardware_state=False, deployment_pass=False, fresh_capture_verified=False,
        physical_grasp_verified=False, hardware_commands_sent=0)


def _normalize_action(data, source_path):
    result = _dict(data.get('result'))
    nested = None
    if result.get('kind') == 'field_snapshot_preflight':
        nested = _normalize_snapshot_preflight(result, data.get('input_path') or source_path)
    elif isinstance(result.get('diagnosis'), dict) and _text(result.get('stage_id')) in _STAGE_IDS:
        nested = _json_safe(result)
    elif result.get('kind') != 'deployment_action':
        nested = normalize_report(result, data.get('input_path') or source_path)
    nested = nested or {}
    provenance = 'synthetic' if (nested.get('provenance') == 'synthetic' or result.get('provenance') == 'synthetic') else 'offline'
    error = _first_text(nested.get('error'), data.get('error'), result.get('error'))
    raw_status = nested.get('status') or data.get('status')
    status = raw_status if raw_status in ('passed', 'failed', 'blocked', 'in_progress', 'recorded') else (
        'failed' if error else 'passed' if raw_status in ('completed_offline', 'completed_simulated', 'completed') else 'recorded')
    if (data.get('action_id') == 'evidence_template' and result.get('kind') == 'onsite_step_evidence'
            and result.get('outcome') == 'pending' and not error):
        status = 'recorded'
    observed = _strings(_dict(nested.get('diagnosis')).get('observed'))
    observed.append('本条为离线工具操作；解释旧硬件记录不构成一次新的硬件实验，也不更新现场通过状态。')
    diagnosis = _diagnosis(error, status, observed)
    existing = _dict(nested.get('diagnosis'))
    if existing.get('code'):
        for key in ('title', 'code', 'possible_causes', 'next_actions'):
            if key in existing:
                diagnosis[key] = existing[key]
    diagnosis['constraints'] = existing.get('constraints') or _constraints(result, diagnosis['code'])
    stage = data.get('stage_id') if _text(data.get('stage_id')) in _STAGE_IDS else nested.get('stage_id', 'software')
    action = _text(data.get('action_id')) or 'local_tool'
    snapshot_fields = ({key: nested[key] for key in ('kind', 'commands', 'input_valid', 'quality', 'capture',
                       'identity', 'calibration', 'hand_profile', 'dependencies', 'issues', 'paths',
                       'observation_source_path') if key in nested}
                       if nested.get('kind') == 'field_snapshot_preflight' else {})
    return dict(**snapshot_fields, id=str(source_path) + '#' + action, timestamp=_text(data.get('created_at')) or None,
                title='离线工具：' + action, stage_id=stage, status=status, provenance=provenance,
                error=error or None, diagnosis=diagnosis, source_path=str(source_path),
                metrics={**_dict(nested.get('metrics')), 'action_id': action,
                         'input_path': _text(data.get('input_path')) or None,
                         'input_provenance': nested.get('provenance')},
                execution_allowed=False, current_hardware_state=False)


def _normalize_shoulder_analysis(data, source_path):
    """Display archived analysis without treating its filters as robot limits."""
    counts = _dict(data.get('record_counts'))
    pairing = _dict(data.get('strict_pairing'))
    quality = _dict(data.get('held_pose_quality'))
    window = _dict(data.get('constant_command_window'))
    holds_value = data.get('stationary_holds')
    holds = holds_value if isinstance(holds_value, list) else []

    def count(value):
        return value if type(value) is int and value >= 0 else None

    command_count = count(counts.get('command', 0)) if isinstance(data.get('record_counts'), dict) else None
    feedback_count = count(counts.get('state', 0)) if isinstance(data.get('record_counts'), dict) else None
    paired_count = count(pairing.get('accepted'))
    valid_holds = (isinstance(holds_value, list) and all(isinstance(item, dict) and
        all(_number(item.get(key)) is not None and item[key] >= 0 for key in
            ('duration_s', 'peak_abs_dq_rad_s', 'max_command_pair_age_s', 'position_span_rad', 'command_span_rad'))
        for item in holds))
    observed = []
    for label, value in (('命令记录数', command_count), ('反馈记录数', feedback_count), ('有效命令/反馈配对数', paired_count)):
        observed.append(f'{label}：{value if value is not None else "未记录或格式无效"}。')
    rejected = _dict(pairing.get('rejected'))
    if rejected:
        observed.append('配对拒绝原因（原始字段）：' + '; '.join(
            f'{str(key)[:120]}={count(value) if count(value) is not None else "未知"}'
            for key, value in list(rejected.items())[:20]))
    if data.get('capture_end_marker_seen') is not True:
        observed.append('未确认采集结束标记；需核对原始日志是否完整。')
    if not valid_holds:
        observed.append('稳定保持记录缺失或字段不完整，不能判定保持数据质量。')
    else:
        observed.append(f'报告列出的合格稳定保持窗口数：{len(holds)}；这是离线诊断筛选结果。')
    if window:
        observed.append('恒定目标窗口统计可用；整个窗口的持续时间不等于连续稳定保持时长。')
        exceed = count(window.get('raw_velocity_threshold_exceeded_samples'))
        if exceed is not None:
            observed.append(f'恒定目标窗口内，原始速度超过分析筛选门槛的样本数：{exceed}。')
    conclusion = _text(data.get('conclusion'))
    if conclusion:
        observed.append('原始分析结论：' + conclusion)
    observed.extend([
        '以下门槛仅用于离线诊断数据筛选，不是硬件保护限值；不能据此自动放宽机器人保护。',
        '报告来自保存的日志；接收时间配对不等于硬件时钟同步或指令发布者身份核验。',
        '合格保持窗口不证明精度问题已修复、实物停稳或控制已释放，也不触发部署自动验收。',
    ])
    if command_count == 0 or feedback_count == 0 or paired_count == 0:
        code, title, status = 'command_state_pairs_missing', '有效命令与反馈配对不足', 'blocked'
        error = '记录缺少命令、反馈或有效配对；不能用这份分析判断承重跟踪。'
    elif any(value is None for value in (command_count, feedback_count, paired_count)) or not valid_holds:
        code, title, status = 'capture_data_incomplete', '采集分析字段不完整', 'blocked'
        error = '命令/反馈计数、配对或保持字段缺失，结论待确认。'
    elif data.get('capture_end_marker_seen') is not True:
        code, title, status = 'capture_data_incomplete', '采集完整性尚未确认', 'blocked'
        error = '报告没有确认采集结束标记。'
    elif not holds:
        code, title, status = 'held_pose_unqualified', '稳定保持数据未满足分析条件', 'blocked'
        error = '报告未找到合格稳定保持窗口；可检查恒定目标统计，但不能据此作静态支撑结论。'
    else:
        code, title, status = 'shoulder_analysis_available', '肩部跟踪分析可供审阅', 'recorded'
        error = None
    constraints = []
    constraint_names = {
        'constant_window_command_pair_age': '恒定目标窗口：命令与反馈最大配对间隔',
        'constant_window_peak_speed': '恒定目标窗口：原始速度峰值',
        'constant_window_position_span': '恒定目标窗口：实际位置跨度',
        'constant_window_command_span': '恒定目标窗口：目标位置跨度',
    }

    def add(name, actual, limit, unit, relation, source):
        actual, limit = _number(actual), _number(limit)
        if actual is None or limit is None:
            delta, assessment = None, '记录缺少数值，判定未知。'
        else:
            delta = actual - limit
            meets = actual <= limit if relation == '<=' else actual >= limit
            assessment = '记录值满足此项分析门槛。' if meets else '记录值不满足此项分析门槛。'
        constraints.append(dict(id=name, name=constraint_names[name], actual=actual, limit=limit, unit=unit,
            relation=relation, delta=delta, source=source,
            scope='offline_diagnostic_threshold',
            assessment=assessment + '这是离线诊断筛选条件，不是硬件保护限值；单项满足不代表稳定保持或真机验收通过。'))

    # Null actuals stay unknown. Never infer missing maxima from a percentile.
    add('constant_window_command_pair_age', window.get('max_command_pair_age_s'), pairing.get('max_age_s'), 's', '<=',
        'constant_command_window.max_command_pair_age_s / strict_pairing.max_age_s')
    quantiles = _dict(window.get('raw_abs_velocity_quantiles_rad_s'))
    add('constant_window_peak_speed', quantiles.get('1.0'), quality.get('max_abs_dq_rad_s'), 'rad/s', '<=',
        'constant_command_window.raw_abs_velocity_quantiles_rad_s[1.0] / held_pose_quality.max_abs_dq_rad_s')
    for label, actual_key, limit_key in (
            ('position_span', 'position_span_deg', 'max_position_span_rad'),
            ('command_span', 'target_span_deg', 'max_command_span_rad')):
        limit = _number(quality.get(limit_key))
        add('constant_window_' + label, window.get(actual_key), math.degrees(limit) if limit is not None else None,
            'deg', '<=', 'constant_command_window.' + actual_key + ' / held_pose_quality.' + limit_key + ' (rad→deg)')
    for index, hold in enumerate(holds[:8]):
        hold = _dict(hold)
        for label, actual_key, limit, limit_path, unit, relation in (
                ('duration', 'duration_s', quality.get('min_duration_s'), 'held_pose_quality.min_duration_s', 's', '>='),
                ('speed', 'peak_abs_dq_rad_s', quality.get('max_abs_dq_rad_s'), 'held_pose_quality.max_abs_dq_rad_s', 'rad/s', '<='),
                ('position_span', 'position_span_rad', quality.get('max_position_span_rad'), 'held_pose_quality.max_position_span_rad', 'rad', '<='),
                ('command_span', 'command_span_rad', quality.get('max_command_span_rad'), 'held_pose_quality.max_command_span_rad', 'rad', '<='),
                ('pair_age', 'max_command_pair_age_s', pairing.get('max_age_s'), 'strict_pairing.max_age_s', 's', '<=')):
            identifier = f'hold_{index}_{label}'
            field_name = {'duration': '持续时间', 'speed': '原始速度峰值', 'position_span': '实际位置跨度',
                          'command_span': '目标位置跨度', 'pair_age': '命令与反馈最大配对间隔'}[label]
            constraint_names[identifier] = f'稳定保持窗口 {index + 1}：{field_name}'
            add(identifier, hold.get(actual_key), limit, unit, relation,
                f'stationary_holds[{index}].{actual_key} / {limit_path}')
    metadata = data.get('source_metadata')
    metadata = metadata if isinstance(metadata, list) else []
    capture_timestamp = next((_text(item.get('created_at_utc')) for item in metadata
                              if isinstance(item, dict) and item.get('kind') == 'capture_metadata'
                              and _text(item.get('created_at_utc'))), None)
    metrics = {key: data.get(key) for key in (
        'trace', 'capture_end_marker_seen', 'partial_line_ignored', 'record_counts', 'strict_pairing',
        'held_pose_quality', 'stationary_holds', 'constant_command_window', 'active_shoulder_range_deg',
        'active_target_range_deg', 'nonzero_motor_flags', 'conclusion', 'limitations')}
    metrics.update(command_count=command_count, feedback_count=feedback_count, paired_count=paired_count,
                   stationary_hold_count=len(holds) if valid_holds else None,
                   physical_stop_verified=False, hardware_precision_verified=False)
    return dict(id=str(source_path), timestamp=capture_timestamp,
        timestamp_source='source_metadata.capture_metadata.created_at_utc' if capture_timestamp else 'unavailable',
        title='保存日志的肩部跟踪分析', stage_id='feedback_precision', status=status, provenance='offline',
        error=error, diagnosis=dict(title=title, code=code, observed=observed, possible_causes=[],
            next_actions=['核对原始日志与同一试次的视频、配置；首先确认命令、反馈和配对数据有效。',
                          '按报告列出的筛选项解释数据质量，保留原始门槛；需要补采时由现场人员明确安排。'],
            constraints=constraints), source_path=str(source_path), metrics=_json_safe(metrics),
        execution_allowed=False, current_hardware_state=False, deployment_pass=False)


def _normalize_scene_geometry(data, source_path):
    blockers = _strings(data.get('blockers'))
    registration = _dict(data.get('registration'))
    diagnostics = _dict(data.get('diagnostics'))
    observability = _dict(registration.get('observability'))
    planes = _number(diagnostics.get('eligible_support_planes'))
    clusters = _number(diagnostics.get('detected_object_count'))
    observed = ['原始阻断：' + blocker for blocker in blockers]
    if planes is not None:
        observed.append(f'报告得到 {planes:g} 个候选承载平面；候选平面尚未完成目标桌面身份确认。')
    if clusters is not None:
        observed.append(f'报告分割出 {clusters:g} 个观测点簇；点簇数量不等于已确认的可抓物体数量。')
    ambiguous = 'support_plane_selection_ambiguous' in blockers
    if ambiguous:
        observed.append('存在多个符合当前筛选条件的候选承载面，目标承载面的选择有歧义。')
    if registration.get('status') == 'local_plane_fit_only' or registration.get('full_pose_observed') is False:
        observed.append('当前仅有局部平面拟合，不能据此完整恢复桌子的空间位姿和范围。')
    unobserved = [label for key, label in (
        ('in_plane_translation', '面内平移'), ('yaw', '航向'), ('complete_footprint', '完整桌面边界'))
        if observability.get(key) is False]
    if unobserved:
        observed.append('尚未从该观测确定：' + '、'.join(unobserved) + '。')
    observed.append('这是保存 RGB-D 的离线几何结果，不证明当前场景、完整桌体碰撞模型或现场部署通过。')
    title = ('目标承载面选择有歧义' if ambiguous else
             '桌面配准信息尚不完整' if 'table_registration_incomplete' in blockers else
             '离线场景仍有阻断条件' if blockers else '离线场景几何可供审阅')
    fields = _json_safe({key: data.get(key) for key in (
        'support_plane', 'registration', 'diagnostics', 'observation', 'calibration', 'objects')})
    metrics = {**fields, 'blockers': blockers, 'observability': _json_safe(observability),
               'eligible_support_planes': planes, 'detected_cluster_count': clusters,
               'full_pose_observed': registration.get('full_pose_observed')}
    return dict(kind='offline_scene_geometry_report', id=str(source_path),
        timestamp=_text(data.get('created_at')) or None, title='Open3D 离线场景与桌面配准',
        stage_id='scene_payload_registration', status='blocked' if blockers else 'recorded',
        provenance='offline', source_path=str(source_path),
        observation_source_path=_text(data.get('source')) or None,
        blockers=blockers, observability=_json_safe(observability), metrics=_json_safe(metrics),
        error='; '.join(blockers) or None,
        diagnosis=dict(title=title,
            code='support_plane_selection_ambiguous' if ambiguous else 'table_registration_incomplete' if
                 'table_registration_incomplete' in blockers else 'offline_scene_blocked' if blockers else 'offline_scene_recorded',
            observed=observed, possible_causes=[], constraints=[],
            next_actions=['先核验继承相机外参是否适用于当前安装和坐标关系。',
                          '明确选择目标桌面，必要时缩小图像 ROI 后重新做同一观测的场景处理；不要任取候选承载面。',
                          '补充可见桌面边界或可追溯参考点，核验面内平移、航向和完整范围；保持未观测部分为未知。',
                          '保留原始点云、候选平面和筛选设置；不要仅为消除阻断而放宽阈值。']),
        execution_allowed=False, current_hardware_state=False, deployment_pass=False)


def normalize_report(data, source_path):
    """Return one display record for a known report shape, or ``None``.

    Unknown timestamps remain null. Provenance is a classification of the file,
    not authentication of a real instrument or current robot state.
    """
    if not isinstance(data, dict):
        return None
    if data.get('kind') == 'deployment_action':
        return _normalize_action(data, source_path)
    if data.get('schema') == 'g1_move_manual_shoulder_analysis/v1':
        return _normalize_shoulder_analysis(data, source_path)
    if data.get('kind') == 'field_snapshot_preflight':
        return _normalize_snapshot_preflight(data, source_path)
    if (data.get('provenance') == 'offline_geometry' and data.get('frame') == 'torso_link'
            and all(isinstance(data.get(key), dict) for key in ('support_plane', 'registration', 'diagnostics'))):
        return _normalize_scene_geometry(data, source_path)
    outer = data
    if isinstance(data.get('result'), dict) and data.get('artifact_kind'):
        data = data['result']
    attempt = _dict(data.get('attempt'))
    experiment = _dict(data.get('precision_experiment'))
    candidate = _dict(experiment.get('candidate'))
    arrival = _dict(data.get('arrival'))
    fault = _dict(data.get('last_fault'))
    metrics = {}
    blockers = _strings(data.get('blockers'))
    reasons = _strings(data.get('reasons'))
    error = ''
    stage, title, status = '', '', 'recorded'
    provenance = 'offline'
    kind = _text(data.get('kind')).lower()
    declared = _first_text(data.get('provenance'), attempt.get('provenance')).lower()
    if 'synthetic' in declared or 'synthetic' in kind:
        provenance = 'synthetic'
    elif declared in ('hardware', 'live', 'measured', 'recorded_measurement'):
        provenance = 'historical_hardware'

    if data.get('schema') == 'upper_control_wallclock_benchmark/v1':
        stage, title, provenance = 'feedback_precision', '隔离控制循环时序基准', 'offline'
        status = 'passed' if data.get('passed') is True else 'failed'
        error = _first_text(_get(data, 'terminal.precision_experiment.candidate.fault'),
                            _get(data, 'terminal.precision_experiment.reason'), data.get('reason'))
        for key in ('ready_to_track', 'begin_to_ready_s', 'wall_s', 'robot_commands_sent'):
            metrics[key] = data.get(key)
    elif experiment:
        stage, title = 'feedback_precision', '承重与精度实验记录'
        provenance = 'synthetic' if provenance == 'synthetic' else 'historical_hardware'
        phase = _text(experiment.get('phase'))
        error = _first_text(candidate.get('fault'), experiment.get('reason'),
                            _get(experiment, 'entry.reason'), fault.get('reason'), data.get('reason'))
        if phase in ('faulted', 'failed', 'cancelled', 'aborted'):
            status = 'failed'
        elif not experiment.get('run_id') and not experiment.get('compensation_updates'):
            status = 'blocked'; error = _first_text(_get(experiment, 'entry.reason'), 'entry not qualified')
        elif phase in ('completed', 'succeeded'):
            status = 'passed'
        else:
            status = 'in_progress'
        metrics.update({k: experiment.get(k) for k in ('phase', 'commits', 'hold_sync_commits', 'compensation_updates')})
    elif attempt and ('terminal_state' in attempt or 'attempt_id' in attempt):
        stage, title = 'single_grasp', '抓取与放置任务'
        terminal = attempt.get('terminal_state')
        status = 'passed' if terminal == 'completed' else 'failed' if terminal in ('failed', 'aborted') else 'in_progress'
        error = _first_text(attempt.get('error'), data.get('error'))
        events = attempt.get('events') if isinstance(attempt.get('events'), list) else []
        metrics['last_stage'] = next((_dict(x).get('stage') for x in reversed(events) if _dict(x).get('stage')), None)
        for key in ('grasp_verified', 'released', 'settled', 'duration_s', 'measurement_status'):
            metrics[key] = attempt.get(key)
    elif 'terminal_state' in data and 'attempt_id' in data:
        return normalize_report(dict(attempt=data, provenance=data.get('provenance')), source_path)
    elif 'ready_for_replay' in data:
        stage, title = 'hand_camera_calibration', '候选与任务准入检查'
        status = 'blocked' if data.get('ready_for_replay') is not True else 'passed'
        error = '; '.join(blockers)
        metrics['hardware_ready'] = data.get('hardware_ready')
        metrics['hardware_blockers'] = _strings(data.get('hardware_blockers'))
    elif 'manifest_id' in data and any(k in data for k in ('integrity_pass', 'hardware_pass', 'performance_pass')):
        stage, title = 'sorting', '分拣验收报告'
        status = 'passed' if data.get('performance_pass') is True else 'failed'
        error = '; '.join(_strings(data.get('issues')) + _strings(data.get('waist_issues')))
        if status == 'failed' and not error:
            error = 'benchmark requirements not met; specific cause not recorded'
        if data.get('replay_pass') is True:
            provenance = 'synthetic'
        elif data.get('precision_hardware_pass') is True:
            provenance = 'historical_hardware'
        for key in ('integrity_pass', 'coverage_complete', 'measurements_complete', 'performance_pass',
                    'hardware_pass', 'precision_hardware_pass', 'stage_pass', 'attempt_count', 'retry_count', 'failed_attempt_count'):
            metrics[key] = data.get(key)
        metrics['success_rate'] = _dict(data.get('overall')).get('success_rate')
    elif ('evidence_level' in data and 'plan_id' in data) or ('reasons' in data and 'physical_stop_verified' in data):
        stage, title = 'safety_stop', '场景监控与停止证据'
        value = data.get('status')
        status = 'passed' if value == 'completed_simulated' else 'failed' if value == 'failure_latched' else 'blocked'
        # Stop timeout is more specific than the scene change that initiated it.
        if 'stop_confirmation_timeout' in reasons:
            reasons = ['stop_confirmation_timeout'] + [x for x in reasons if x != 'stop_confirmation_timeout']
        error = '; '.join(reasons) or _text(value)
        metrics['recorded_monitor_status'] = value
    elif 'goal_id' in data and ('arrival_verified' in data or 'board_success' in data):
        stage, title = 'feedback_precision', '轨迹完成与实测到位'
        provenance = 'synthetic' if provenance == 'synthetic' else 'historical_hardware'
        status = 'passed' if data.get('arrival_verified') is True else 'blocked' if data.get('state') == 'precheck_only' else 'failed'
        error = _first_text(arrival.get('reason'), data.get('error'), data.get('state'))
        metrics.update(board_success=data.get('board_success'), arrival_verified=data.get('arrival_verified'),
                       max_error_rad=arrival.get('max_error_rad'), stable_sec=arrival.get('stable_sec'))
    elif kind == 'synthetic_precision_envelope':
        stage, title = 'feedback_precision', '离线精度包络实验'
        runs = data.get('runs') if isinstance(data.get('runs'), list) else []
        failures = [x for x in runs if _dict(x).get('fault') or _dict(x).get('status') in ('faulted', 'failed')]
        status = 'failed' if failures else 'passed'
        error = '; '.join(_text(_dict(x).get('fault')) for x in failures[:6])
        metrics.update(run_count=len(runs), faulted_count=len(failures), hardware_precision_verified=False)
    elif 'all_cli_checks_passed' in data or ('semantic_checks_passed' in data and 'execution_allowed' in data):
        stage, title = 'software', '离线软件验收'
        status = 'passed' if data.get('all_cli_checks_passed') is True and data.get('semantic_checks_passed', True) is True else 'failed'
        error = _text(data.get('error'))
        metrics['physical_grasp_verified'] = data.get('physical_grasp_verified')
    elif fault and ('trigger_sample' in data or 'backend_state' in data):
        stage, title, status = 'feedback_precision', '控制故障记录', 'failed'
        provenance = 'historical_hardware'
        error = _first_text(_get(data, 'trigger_sample.precision_experiment.candidate.fault'),
                            _get(data, 'trigger_sample.precision_experiment.reason'), fault.get('reason'))
    elif 'control_summary' in data and 'entry_qualified_samples' in _dict(data['control_summary']):
        stage, title, provenance = 'feedback_precision', '历史准入诊断', 'historical_hardware'
        metrics['entry_qualified_samples'] = data['control_summary']['entry_qualified_samples']
        status = 'blocked' if metrics['entry_qualified_samples'] == 0 else 'recorded'
        error = 'entry qualification not observed' if status == 'blocked' else ''
    elif data.get('kind') in ('tcp_calibration', 'hand_profile_calibration') or ('candidate' in data and 'training' in data and 'holdout' in data):
        stage, title = 'hand_camera_calibration', '离线标定候选'
        status = 'blocked' if blockers else 'recorded'
        error = '; '.join(blockers)
    elif data.get('plan_id') and 'checks' in data:
        stage, title = 'empty_trajectory', '轨迹规划检查'
        checks = _dict(data.get('checks'))
        status = 'passed' if checks.get('passed') is True else 'failed'
        error = _first_text(data.get('error'), checks.get('error'), '; '.join(_strings(checks.get('issues'))))
    else:
        return None

    # Isolated harnesses reuse board state shapes and even copied real fixtures.
    # Explicit offline context always wins over a hardware-shaped dictionary.
    context = ' '.join((_text(data.get('scope')), _text(data.get('evidence_level')), str(source_path))).lower()
    isolated = (declared in ('offline', 'replay', 'recorded') or
                data.get('hardware_execution') is False or data.get('dds_initialized') is False or
                any(word in context for word in ('isolated', 'fixture', 'smoke', 'offline_', 'replay', 'upper_loop_timing')))
    if isolated and provenance != 'synthetic':
        provenance = 'offline'
    observed = []
    if error:
        observed.append(error)
    observed.extend(x for x in blockers if x not in observed)
    boundary = {'synthetic': '合成/模拟结果，不证明真实抓持、停稳或硬件精度。',
                'offline': '离线文件检查，不证明真机部署完成。',
                'historical_hardware': '历史硬件相关记录；不证明当前在线、停稳或控制已释放，来源声明尚需核验。'}[provenance]
    observed.append(boundary)
    diagnosis = _diagnosis(error, status, observed)
    diagnosis['constraints'] = _constraints(data, diagnosis['code'])
    if diagnosis['code'] in ('payload_unregistered', 'placement_unregistered') and stage == 'hand_camera_calibration':
        stage = 'scene_payload_registration'
    timestamp = _first_text(outer.get('created_at'), data.get('created_at'), data.get('created_at_utc'),
                            data.get('timestamp'), data.get('finished_at'), data.get('started_at'),
                            attempt.get('finished_at_utc'), attempt.get('started_at_utc')) or None
    identifier = _first_text(experiment.get('run_id'), attempt.get('attempt_id'), data.get('run_id'),
                             data.get('goal_id'), data.get('plan_id'), data.get('manifest_id'))
    return dict(id=str(source_path) + ('#' + identifier if identifier else ''), timestamp=timestamp,
                title=title, stage_id=stage, status=status, provenance=provenance,
                error=error or None, diagnosis=diagnosis, source_path=str(source_path), metrics=_json_safe(metrics),
                execution_allowed=False, current_hardware_state=False)


def scan_reports(root, limit=60):
    """Inspect bounded recent JSON/JSONL reports under root/runs only.

    Tree enumeration, file count, aggregate bytes, per-file size and JSONL rows
    are all bounded. Symbolic links are rejected even when their target is local.
    """
    root = Path(root).resolve()
    runs = root / 'runs'
    experiments, errors, candidates = [], [], []

    def error(path, code, message):
        if len(errors) < 80:
            errors.append(dict(source_path=str(path), code=code, message=message))

    if runs.is_symlink():
        error('runs', 'symlink_rejected', 'runs 不能是符号链接。')
        return dict(experiments=[], scan_errors=errors)
    if not runs.is_dir():
        return dict(experiments=[], scan_errors=[])
    try:
        limit = max(0, min(int(limit), MAX_FILES))
    except (TypeError, ValueError, OverflowError):
        limit = 60
    directories, visited, entries = [(runs, 0)], 0, 0
    deadline = time.monotonic() + 1.0
    truncated = False
    while directories and visited < MAX_DIRECTORIES and entries < MAX_ENTRIES:
        directory, depth = directories.pop(0)
        visited += 1
        try:
            with os.scandir(directory) as listing:
                for item in listing:
                    entries += 1
                    path = Path(item.path)
                    relative = str(path.relative_to(root))
                    if entries >= MAX_ENTRIES or time.monotonic() > deadline:
                        truncated = True
                        break
                    if item.is_symlink():
                        error(relative, 'symlink_rejected', '跳过符号链接，避免读取证据目录以外的文件。')
                        continue
                    if item.is_dir(follow_symlinks=False):
                        if depth < MAX_DEPTH and item.name not in _SKIP_DIRS and 'backup' not in item.name.lower():
                            directories.append((path, depth + 1))
                    elif item.is_file(follow_symlinks=False) and path.suffix.lower() in ('.json', '.jsonl') and _REPORT_NAME.search(relative):
                        info = item.stat(follow_symlinks=False)
                        candidates.append((info.st_mtime, relative, path, info.st_size))
            if truncated:
                break
        except OSError as exc:
            error(str(directory.relative_to(root)), 'directory_unreadable', str(exc))
    if directories or truncated:
        error('runs', 'scan_limit', '目录扫描达到数量或时间预算，只显示已扫描的近期记录。')
    candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
    if len(candidates) > MAX_FILES:
        error('runs', 'scan_limit', f'匹配报告超过 {MAX_FILES} 个，本次只读取最近的有限文件。')
    # Keep room for existing experiment evidence when many new offline button
    # actions are written. Reading a historic filename is not proof of hardware.
    actions = [row for row in candidates if row[1].startswith('runs/deployment_console/actions/')]
    reports = [row for row in candidates if not row[1].startswith('runs/deployment_console/actions/')]
    historic = [row for row in reports if re.search(r'upper_gravity.*(?:terminal|board_fault)|execution-|release_confirmation', row[1])][:16]
    selected, seen = [], set()
    for row in historic + reports[:120] + actions[:40] + reports + actions:
        if row[1] not in seen:
            seen.add(row[1]); selected.append(row)
        if len(selected) >= MAX_FILES:
            break
    total_bytes = 0
    for modified, relative, path, size in selected:
        if size > MAX_FILE_BYTES:
            error(relative, 'file_too_large', '文件超过 2 MiB，本次跳过；请查看原始报告。')
            continue
        if total_bytes + size > MAX_TOTAL_BYTES:
            error(relative, 'scan_limit', '本次读取达到总字节预算。')
            break
        # Recheck every parent immediately before opening; O_NOFOLLOW also
        # protects the final path if it was replaced after enumeration.
        try:
            if any(p.is_symlink() for p in [path, *path.parents] if p != root and root in p.parents):
                error(relative, 'symlink_rejected', '读取前发现符号链接，已拒绝。')
                continue
            if not path.resolve().is_relative_to(runs):
                error(relative, 'path_outside_runs', '证据路径超出 runs。')
                continue
            fd = _open_report(root, relative)
            with os.fdopen(fd, 'rb') as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
                    error(relative, 'file_too_large', '文件类型或大小变化，已跳过。')
                    continue
                raw = handle.read(MAX_FILE_BYTES + 1)
            total_bytes += len(raw)
            if len(raw) > MAX_FILE_BYTES:
                error(relative, 'file_too_large', '文件读取期间增长，已跳过。')
                continue
            content = raw.decode('utf-8')
            if path.suffix.lower() == '.jsonl':
                result = None
                lines = content.splitlines()
                for index, line in enumerate(lines[-2048:], max(1, len(lines) - 2048 + 1)):
                    if not line.strip():
                        continue
                    try:
                        current = normalize_report(json.loads(line), relative)
                        if current is not None:
                            result = current
                    except (ValueError, RecursionError) as exc:
                        error(relative, 'invalid_jsonl_line', f'第 {index} 行无法解析：{exc}')
                if len(lines) > 2048:
                    error(relative, 'scan_limit', 'JSONL 超过 2048 行，仅解析最后 2048 行；早期历史未完整扫描。')
            else:
                result = normalize_report(json.loads(content), relative)
            if result is not None:
                result['file_modified_at'] = datetime.fromtimestamp(modified, timezone.utc).isoformat()
                if result['timestamp'] is None:
                    result['timestamp_source'] = 'unavailable'
                experiments.append(result)
        except (ValueError, UnicodeError, RecursionError) as exc:
            error(relative, 'invalid_json', f'报告无法解析：{exc}')
        except OSError as exc:
            error(relative, 'file_unreadable', str(exc))
    experiments.sort(key=lambda row: (row['file_modified_at'], row['source_path']), reverse=True)
    displayed = experiments[:limit]
    historical = [row for row in experiments if row['provenance'] == 'historical_hardware' and row['status'] in ('failed', 'blocked')]
    # Keep a small, explicitly historical sample visible without hiding recency.
    for row in historical[:min(8, max(1, limit // 4))] if limit else []:
        if row not in displayed:
            replace = next((index for index in range(len(displayed) - 1, -1, -1)
                            if displayed[index]['provenance'] != 'historical_hardware'), None)
            if replace is not None:
                displayed[replace] = row
    displayed.sort(key=lambda row: (row['file_modified_at'], row['source_path']), reverse=True)
    return dict(experiments=displayed, scan_errors=errors)
