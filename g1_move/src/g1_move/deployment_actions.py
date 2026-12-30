"""Small, explicit offline tools for deployment tutorial modules.

No subprocess, robot client, active-config mutation or automatic retry lives here.
Threshold comparison changes a saved candidate only, never a protection setting.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from uuid import uuid4

from .core import number, utc_now


def _operation(identifier, label, description, default_input=None, parameters=None):
    return {'id': identifier, 'label': label, 'description': description,
            'accepts_input': default_input is not None, 'input_label': '记录或样本文件（可导入 JSON）',
            'default_input': default_input, 'parameters': parameters or []}


TOOLS = {
    'inspect_snapshot': {**_operation('inspect_snapshot', '检查 D435 实拍快照',
        '读取已采集的彩色图、深度图和元数据，检查输入与标定缺项，并生成后续离线命令。', ''),
        'input_kind': 'snapshot_directory', 'input_required': True,
        'input_label': '项目 runs 内的实拍目录', 'input_placeholder': 'runs/field_20261024/trial_001/rgbd/实际快照目录'},
    'module_check': _operation('module_check', '检查该步骤条件', '重新读取配置和证据，列出当前缺项。'),
    'evidence_template': _operation('evidence_template', '生成现场记录模板', '根据本次机器人、工位和该步骤检查项生成待填写模板。'),
    'inspect_constraints': _operation('inspect_constraints', '检查约束之间的关系', '对照当前设置，找出可确认的矛盾与仍缺少的测量。'),
    'compare_constraint': _operation('compare_constraint', '试算候选阈值', '默认使用合成教学样例，可导入实验诊断；只比较该条数值判定，不会改变活动保护。',
        'config/examples/deployment/constraint_observation.json', [
            {'id': 'constraint_index', 'label': '约束序号（从 0 开始）', 'type': 'number', 'default': 0, 'min': 0, 'step': 1},
            {'id': 'candidate_limit', 'label': '候选阈值（单位与原约束相同）', 'type': 'number', 'default': .07, 'min': .000001, 'step': 'any', 'required': True}]),
    'task_replay': _operation('task_replay', '运行完整分拣演练', '执行现有 SortingTask 的纯文件模拟流程；成功不计作现场通过。',
        'config/examples/grasp_task/success.json'),
    'monitor_replay': _operation('monitor_replay', '演练场景变化与停稳', '检查变化、取消、独立停稳和重观测记录，不发送取消或运动指令。',
        'config/examples/scene_monitor/02_change_stop_reobserve.input.json'),
    'fit_tcp': _operation('fit_tcp', '拟合 TCP 并检查留出误差', '示例为合成数据；现场使用独立采集的训练与留出样本。',
        'config/examples/grasp_calibration/tcp_samples_synthetic.json'),
    'fit_hand': _operation('fit_hand', '拟合手型开度与角度', '检查 RH56H1 指令域、限位和适用范围，输出未启用候选。',
        'config/examples/grasp_calibration/hand_profile_samples_synthetic.json'),
    'check_hand': _operation('check_hand', '检查手部碰撞与接触区域', '使用显式 TCP 配准与保守几何，不把静态 CAD 当关节仿真。',
        'config/examples/grasp_calibration/geometry_collision_synthetic.json'),
    'diagnose_report': _operation('diagnose_report', '解释实验记录', '显示原始失败、具体约束、可能原因和下一步。历史记录不会冒充实时状态。',
        'runs/upper_gravity_b771861c_terminal.json'),
}

STAGE_TOOLS = {
    'software': ['task_replay', 'inspect_constraints'],
    'hardware_identity': ['diagnose_report'],
    'safety_stop': ['monitor_replay', 'diagnose_report'],
    'feedback_precision': ['diagnose_report', 'inspect_constraints', 'compare_constraint'],
    'hand_camera_calibration': ['inspect_snapshot', 'fit_tcp', 'fit_hand', 'check_hand', 'inspect_constraints'],
    'scene_payload_registration': ['inspect_snapshot', 'diagnose_report', 'check_hand', 'monitor_replay'],
    'empty_trajectory': ['check_hand', 'inspect_constraints', 'diagnose_report'],
    'single_grasp': ['task_replay', 'check_hand'],
    'sorting': ['task_replay', 'diagnose_report'],
    'robustness': ['monitor_replay', 'task_replay', 'diagnose_report'],
}

WORKBENCHES = {
    'planning': {'id': 'open_planning', 'label': '打开轨迹规划工作台', 'url': 'http://127.0.0.1:8765/',
                 'description': '先在终端启动 ./g1-move view；用于规划和回放。执行需在原入口单独审阅。'},
    'simulation': {'id': 'open_simulation', 'label': '打开模型仿真控制台', 'url': 'http://127.0.0.1:8767/',
                   'description': '先启动 ./g1-move control；检查动作方向与操作流程。'},
    'hardware': {'id': 'open_hardware', 'label': '打开真机控制台', 'url': 'http://127.0.0.1:8768/',
                 'description': '现场连接并单独启动 ./g1-move control --hardware 后使用；需在原控制台确认接管。'},
    'precision': {'id': 'open_precision', 'label': '打开分拣精度工作台', 'url': 'http://127.0.0.1:8765/precision',
                  'description': '先启动 ./g1-move view；查看精度与分拣验收。'},
}
STAGE_WORKBENCHES = {
    'software': ['planning', 'simulation'], 'hardware_identity': ['hardware'],
    'safety_stop': ['hardware'], 'feedback_precision': ['hardware', 'precision'],
    'empty_trajectory': ['planning', 'simulation'], 'single_grasp': ['planning'],
    'sorting': ['planning', 'precision'], 'robustness': ['precision'],
}


def stage_operations(stage_id):
    if stage_id not in STAGE_TOOLS:
        return []
    keys = ['module_check', *STAGE_TOOLS[stage_id]]
    if stage_id != 'software': keys.append('evidence_template')
    operations = [copy.deepcopy(TOOLS[key]) for key in keys] + [
        copy.deepcopy(WORKBENCHES[key]) for key in STAGE_WORKBENCHES.get(stage_id, [])]
    if stage_id == 'scene_payload_registration':
        for operation in operations:
            if operation['id'] == 'diagnose_report':
                operation.update(default_input='', input_required=True,
                    input_placeholder='runs/…/prepared/scene_report.json')
    return operations


def _compare(actual, limit, relation):
    return {'<=': lambda: actual <= limit, '>=': lambda: actual >= limit,
            '<': lambda: actual < limit, '>': lambda: actual > limit}[relation]()


def inspect_constraints(root, tracker=None):
    root = Path(root)
    if tracker is None:
        from .deployment import DeploymentTracker
        tracker = DeploymentTracker(root)
    execution = tracker.read_artifact('config/execution.json')['content']
    precision = tracker.read_artifact('config/precision.json')['content']
    hand = tracker.read_artifact('config/grasp_hand_profiles.json')['content']['profiles']['legacy_two_finger']
    rows = []

    def add(identifier, label, actual, limit, unit, source, consequence):
        actual, limit = number(actual), number(limit)
        passed = actual <= limit
        rows.append({'id': identifier, 'name': label, 'actual': actual, 'limit': limit,
                     'unit': unit, 'relation': '<=', 'delta': actual-limit, 'passed': passed,
                     'source': source, 'assessment': '数值关系一致；仍需实测验证' if passed else consequence})

    add('poll_state_age', '轮询周期与状态有效期', execution['poll_sec'], execution['max_state_age_sec'], 's',
        'config/execution.json: poll_sec / max_state_age_sec', '轮询周期超过状态有效期，正常轮询也可能持续超龄。')
    add('arrival_window', '到位稳定窗口与等待时长', execution['arrival_stable_sec'], execution['arrival_timeout_sec'], 's',
        'config/execution.json: arrival_stable_sec / arrival_timeout_sec', '稳定窗口长于总等待时长，无法在期限内完成确认。')
    add('cancel_poll', '轮询周期与停止确认时限', execution['poll_sec'], execution['cancel_timeout_sec'], 's',
        'config/execution.json: poll_sec / cancel_timeout_sec', '一次轮询周期已超过停止确认时限，需要检查调度与确认机制。')
    add('measurement_position', '外部测量误差预算与放置容差', precision['external_position_limit_m'], precision['position_limit_m'], 'm',
        'config/precision.json: external_position_limit_m / position_limit_m', '测量误差预算大于放置容差，难以区分测量误差与真实偏差。')
    add('hand_preopen_range', '声明的物体宽度上限与固定预张开', hand['object_width_range_m'][1], hand['preopen_width_m'], 'm',
        'config/grasp_hand_profiles.json: object_width_range_m[1] / preopen_width_m', '范围上端超过固定预张开，当前手型不能覆盖整个声明范围。')
    failures = [r for r in rows if not r['passed']]
    return {'schema_version': 1, 'kind': 'constraint_review', 'status': 'needs_review' if failures else 'checked',
            'provenance': 'configuration_analysis', 'execution_allowed': False, 'deployment_pass': False,
            'active_configuration_modified': False,
            'diagnosis': {'title': '存在需要复核的约束关系' if failures else '已检查的数值关系未发现矛盾',
                'code': 'configuration_relationships', 'constraints': rows,
                'observed': [r['assessment'] for r in failures],
                'possible_causes': ['设置覆盖范围与实际操作方式不一致；尚不能据此判断其他保护阈值过严。'] if failures else [],
                'next_actions': ['对手型缩小声明的适用范围，或重新采样并标定预张开；不要直接增大保护限值。',
                                 '结合实际采样周期、延迟、噪声和负载复核；没有实测数据的阈值合理性仍未知。']}}


def compare_constraint(report, parameters):
    if not isinstance(report, dict) or not isinstance(parameters, dict):
        raise ValueError('实验记录和候选参数必须是 JSON 对象')
    limit = number(parameters.get('candidate_limit'), 'candidate_limit')
    if limit <= 0: raise ValueError('候选阈值必须为有限正数')
    index = parameters.get('constraint_index', 0)
    if isinstance(index, bool) or not isinstance(index, (float, int)) or int(index) != index or index < 0:
        raise ValueError('约束序号必须是非负整数')
    source_description = report.get('description') or report.get('title') or report.get('input_path')
    provenance = report.get('provenance', 'unknown')
    if isinstance(report.get('result'), dict):
        report = report['result']
        provenance = report.get('provenance', provenance)
        source_description = report.get('description') or report.get('title') or source_description
    diagnosis = report.get('diagnosis')
    if not isinstance(diagnosis, dict):
        from .deployment_evidence import normalize_report
        diagnosed = normalize_report(report, 'imported_constraint_record')
        diagnosis = (diagnosed or {}).get('diagnosis', {})
        provenance = (diagnosed or {}).get('provenance', provenance)
    rows = diagnosis.get('constraints', [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError('约束必须是由 JSON 对象组成的列表')
    if int(index) >= len(rows): raise ValueError('记录中没有对应约束；请先选择含实际值和阈值的诊断记录')
    row = copy.deepcopy(rows[int(index)])
    relation = row.get('relation')
    if relation not in {'<=', '>=', '<', '>'}: raise ValueError('该约束尚不支持单阈值试算')
    known = row.get('actual') is not None and row.get('limit') is not None
    actual = number(row['actual']) if known else None
    original = number(row['limit']) if known else None
    return {'schema_version': 1, 'kind': 'constraint_candidate_comparison',
            'provenance': provenance, 'source_description': source_description or '来源未标明，请核对原始记录',
            'status': 'compared' if known else 'insufficient_evidence', 'original': row,
            'candidate_limit': limit, 'unit': row.get('unit'),
            'original_passes': _compare(actual, original, relation) if known else None,
            'candidate_passes': _compare(actual, limit, relation) if known else None,
            'candidate_delta': actual-limit if known else None,
            'deployment_pass': False, 'execution_allowed': False, 'active_configuration_modified': False,
            'original_experiment_unchanged': True,
            'diagnosis': {'title': '仅比较这一条数值条件，不代表方案安全或实验通过',
                'code': 'candidate_only', 'constraints': [row],
                'observed': ['原实验与原阈值保留；候选只写入新的试算结果。'],
                'possible_causes': ['触发保护可能来自真实异常、观测噪声、调度延迟或阈值不适配，需要结合原始记录区分。'],
                'next_actions': ['先核对单位与阈值来源，再使用完整时序、其他保护条件及物理能力复核。',
                                 '不得仅为了让此数值通过而放宽保护或验收标准。']}}


def save_console_artifact(root, section, filename, value):
    root = Path(root).resolve()
    directory = root/'runs/deployment_console'/section
    if not directory.resolve().is_relative_to(root/'runs'):
        raise ValueError('向导输出目录越界')
    # Keep the saved object readable under the same limit as imported evidence.
    serialized = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(serialized) > 2_097_152:
        raise ValueError('保存结果超过 2 MB，请拆分样本或使用摘要记录')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/(uuid4().hex+'-'+Path(filename).name)
    # The generated filename is new: do not replace or follow a pre-existing path.
    with path.open('xb') as stream:
        stream.write(serialized)
    return str(path.relative_to(root))


def _snapshot_directory(root, source):
    """Restrict the web tool to small, ordinary RGB-D files under project runs."""
    import stat
    from PIL import Image
    root = Path(root).resolve()
    if not isinstance(source, str) or not source.strip():
        raise ValueError('请填写已采集的实拍目录；本工具不会开启相机')
    path = Path(source)
    if not path.is_absolute(): path = root/path
    if '..' in path.parts or not path.is_relative_to(root/'runs'):
        raise ValueError('网页仅检查项目 runs 内的实拍目录；其他目录请使用离线命令行工具')
    for item in [path, *path.parents]:
        if item == root: break
        if item.is_symlink(): raise ValueError('实拍目录不允许符号链接')
    if not path.is_dir(): raise ValueError('实拍目录不存在，请选择包含 metadata.json、color.png、depth_raw.png 的目录')
    for name, limit in [('metadata.json', 1_048_576), ('color.png', 33_554_432), ('depth_raw.png', 33_554_432)]:
        file = path/name
        info = file.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError(f'{name} 必须为大小受限的普通文件，不接受符号链接')
        if name.endswith('.png'):
            with Image.open(file) as picture:
                if picture.format != 'PNG' or picture.width*picture.height > 4_194_304:
                    raise ValueError(f'{name} 必须为不超过 4 百万像素的 PNG')
    return path


def execute_action(root, tracker, payload):
    action, stage = payload.get('action_id'), payload.get('stage_id')
    if action not in TOOLS or action not in {op['id'] for op in stage_operations(stage)}:
        raise ValueError('本模块不支持此操作')
    operation = TOOLS[action]
    source = payload.get('input_path') or operation.get('default_input')
    try:
        data = tracker.read_artifact(source)['content'] if operation['accepts_input'] and action != 'inspect_snapshot' else None
        if data is not None and not isinstance(data, dict): raise ValueError('工具输入必须是 JSON 对象')
        if action == 'module_check':
            current = next(item for item in tracker.snapshot()['stages'] if item['id'] == stage)
            result = {'status': current['status'], 'stage': current, 'execution_allowed': False}
        elif action == 'inspect_snapshot':
            from .field_preflight import inspect_snapshot
            result = inspect_snapshot(root, _snapshot_directory(root, source))
        elif action == 'inspect_constraints': result = inspect_constraints(root, tracker)
        elif action == 'compare_constraint': result = compare_constraint(data, payload.get('parameters') or {})
        elif action == 'task_replay':
            from .grasp_task import run_task_replay
            result = run_task_replay(data)
        elif action == 'monitor_replay':
            from .grasp_monitor import run_monitor_replay
            result = run_monitor_replay(data)
        elif action in {'fit_tcp', 'fit_hand'}:
            from .grasp_calibration import fit_tcp_calibration, fit_hand_profile
            result = (fit_tcp_calibration if action == 'fit_tcp' else fit_hand_profile)(data)
        elif action == 'check_hand':
            from .grasp_geometry import check_hand_geometry
            result = check_hand_geometry(data)
        elif action == 'diagnose_report':
            from .deployment_evidence import normalize_report
            result = normalize_report(data, source) or {'status': 'unknown', 'error': '暂未识别此报告格式，请查看原始记录；原因尚未定位。', 'execution_allowed': False}
        elif action == 'evidence_template':
            snapshot = tracker.snapshot(); session = snapshot.get('session')
            if not session: raise ValueError('请先登记本次现场会话，再生成与机器人/工位绑定的模板')
            current = next(item for item in snapshot['stages'] if item['id'] == stage)
            result = {'schema_version': 1, 'kind': 'onsite_step_evidence', 'stage_id': stage,
                      'session_id': session['id'], 'robot_id': session['robot_id'], 'station_id': session['station_id'],
                      'provenance': 'unverified', 'outcome': 'pending', 'operator': '', 'observed_at': None,
                      'checks': {row['id']: False for row in current['criteria']}, 'measurements': {},
                      'note': '待现场填写；不能把模板或离线演练当作已完成的实测。', 'execution_allowed': False}
        status = result.get('status', 'completed_offline')
        if result.get('collision_free_for_proxy') is False: status = 'blocked'
        error = result.get('error') or (result.get('attempt') or {}).get('error')
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        status, error = 'failed', str(exc)
        result = {'status': status, 'error': error, 'error_type': type(exc).__name__, 'execution_allowed': False}
    record = {'schema_version': 1, 'kind': 'deployment_action', 'created_at': utc_now(),
              'action_id': action, 'stage_id': stage, 'status': status, 'provenance': 'offline',
              'input_path': source, 'parameters': payload.get('parameters', {}), 'result': result,
              'error': error, 'execution_allowed': False, 'hardware_commands_sent': 0}
    path = save_console_artifact(root, 'actions', action+'.json', record)
    return {**record, 'artifact_path': path}
