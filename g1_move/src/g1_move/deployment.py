"""Local deployment guidance and operator attestations; never sends hardware commands."""
from __future__ import annotations

import copy
import json
import os
import stat
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
CONFIG_PATHS = tuple('config/' + name + '.json' for name in (
    'hardware', 'execution', 'model', 'station', 'grasp_calibration',
    'graspgenx_calibration', 'grasp_hand_geometry', 'grasp_hand_profiles', 'hand_mount',
    'scene', 'sorting_catalog', 'precision', 'teleop', 'planner', 'perception_scene',
))


# Whole-file entries retain small original contents; dotted fields scope a gate
# so completing TCP registration does not erase an earlier stop experiment.
STAGE_CONFIG_FIELDS = {
    'hardware_identity': {
        'hardware': ('board', 'board_project', 'forwarded_url', 'token_file',
                     'robot_id', 'interfaces', 'axis_mapping', 'hand_devices'),
        'grasp_calibration': ('camera_serial',),
        'model': ('joint_names', 'measured_required_joints', 'observed_fixed_joint_names'),
        'grasp_hand_profiles': ('channel_order', 'angle_unit'),
    },
    'safety_stop': {
        'hardware': ('automatic_arm', 'automatic_motion_retry'),
        'execution': ('automatic_arm', 'automatic_retry', 'cancel_timeout_sec',
                      'max_state_age_sec', 'max_control_age_sec'),
        'teleop': None,
    },
    'feedback_precision': {
        'model': ('model_verified', 'joint_names', 'joint_limits', 'velocity_limits',
                  'fixed_joint_defaults', 'dynamics'),
        'execution': None,
    },
    'hand_camera_calibration': {
        'grasp_calibration': None, 'graspgenx_calibration': None,
        'hand_mount': None, 'grasp_hand_geometry': None, 'grasp_hand_profiles': None,
        'model': ('tcp_verified', 'collision_verified', 'tcp', 'tool_link', 'geometry_revision'),
    },
    'scene_payload_registration': {
        'station': None, 'scene': None, 'sorting_catalog': None,
        'model': ('station_verified', 'fixed_joint_defaults'),
    },
    'empty_trajectory': {'model': None, 'execution': None, 'planner': None},
    'single_grasp': {'grasp_hand_profiles': None, 'precision': None},
    'sorting': {'precision': None, 'sorting_catalog': None, 'perception_scene': None},
    'robustness': {'hardware': ('lift_interface_verified',), 'precision': None},
}


def _stage(stage_id, title, dependencies, description, next_action, criteria):
    return dict(id=stage_id, title=title, phase='offline' if stage_id == 'software' else 'onsite',
                dependencies=dependencies, description=description, next_action=next_action,
                criteria=[{'id': key, 'label': label} for key, label in criteria])


STAGES = (
    _stage('software', '第 1 步 · 离线软件基线', [],
           '先确认 CLI、任务回放、场景变化处理和标定流程的离线验收。合成成功不代表实物抓取成功。',
           '运行离线集成验收并查看 acceptance.json 的 CLI、语义和回归结果。', []),
    _stage('hardware_identity', '第 2 步 · 机器人与接口核验', ['software'],
           '逐一登记机器人、工位、上半身轴、升降、左右 RH56H1 手和 D435。先读反馈，确认实物与配置一致。',
           '填写现场会话；逐项比对实物编号、上半身关节映射、升降接口、左右手通道和 D435 序列号，再保存证据。',
           [('upper_axes', '已逐轴核对双臂、腰部的名称、单位、方向和反馈来源'),
            ('lift_interface', '已确认原生升降接口、绝对高度基准和当前禁用状态，不把示意高度当实测'),
            ('both_hands', '已核对左右 RH56H1 的设备、RS485 通道、指令域和读回'),
            ('camera_identity', '已核对 D435 序列号、RGB-D 配对和相机安装位置')]),
    _stage('safety_stop', '第 3 步 · 停止与控制释放', ['hardware_identity'],
           '分别验收停止命令、实测停稳、保持和控制权释放；退出网页或采集程序不代表停稳。',
           '在独立批准的受控实验中检查停止、断连、DISARM 和控制释放，并记录反馈时间与实际状态。',
           [('physical_stop', '已用新鲜反馈确认停止后的实际速度与停稳状态'),
            ('release', '已分别验证保持、DISARM 和控制权释放，保留状态证据'),
            ('disconnect', '已验证失联和看门狗行为；不会自动恢复或自动重试'),
            ('operator_boundary', '已明确现场停止负责人、人员距离与实验终止条件')]),
    _stage('feedback_precision', '第 4 步 · 反馈与跟踪精度', ['safety_stop'],
           '同步保存命令与反馈，检查双臂和腰部跟踪、到位与稳定性；准备好进程不等于实时控制实验通过。',
           '先完成模型与后端策略核验，再做已批准的有界实验；记录命令/反馈时间线、误差、速度及到位判据。',
           [('synchronized_trace', '已采集同一实验中同步的命令、关节反馈及来源时间'),
            ('upper_tracking', '已检查双臂与腰部目标/实际偏差、稳定窗口和安全阈值'),
            ('arrival', '已用反馈验证到位和停稳，未把命令发送成功当成到位'),
            ('compensation_policy', '已核实本次后端补偿策略与所有权，未通过放宽限制掩盖偏差')]),
    _stage('hand_camera_calibration', '第 5 步 · 手与相机标定', ['safety_stop'],
           '登记当前安装的相机外参、GraspNet 到 RH56H1 的 TCP、手型与碰撞包络。历史 AnyGrasp 偏移不能直接替代。',
           '完成实物外参/TCP/安装变换和手型接触标定，复核活动配置的 verified 字段，再登记标定证据。',
           [('camera_extrinsic', '已验证当前 D435 的外参与独立保留点误差'),
            ('grasp_tcp', '已验证抓取坐标系到当前 RH56H1 TCP 的变换和单位'),
            ('hand_contact', '已验证左右手通道、开合范围、接触、保持与释放，未把闭合 ACK 当抓稳'),
            ('hand_collision', '已核对当前安装方向、手掌和运动手指的碰撞包络')]),
    _stage('scene_payload_registration', '第 6 步 · 场景、物体与载荷', ['hardware_identity'],
           '把桌面、工位、物体尺寸、质量、参考点和放置区域登记成实测配置；示例和占位值不能作为现场依据。',
           '测量并登记工位、升降高度、桌面、物体与载荷、放置区域及腰姿态；更新配置后复核受影响步骤，可继续当前会话。',
           [('station_scene', '已实测工位、升降绝对高度、两桌面和障碍物，并核对坐标系'),
            ('object_geometry', '已测物体尺寸、参考点、对称性和适用手型范围'),
            ('payload', '已登记物体质量、质心/载荷条件及允许范围'),
            ('placement', '已测放置区域、目标姿态和所用腰部姿态')]),
    _stage('empty_trajectory', '第 7 步 · 空手轨迹',
           ['feedback_precision', 'hand_camera_calibration', 'scene_payload_registration'],
           '先检查完整接近、搬运和回退路径，再在独立批准后做低速空手实测；规划成功与实测到位分开验收。',
           '查看轨迹、碰撞与限位结果；确认起点和固定关节，再记录有界空手实验的全程反馈及停止结果。',
           [('trajectory_review', '已复核接近/搬运/放置/回退轨迹的碰撞、限位和速度'),
            ('start_state', '已确认实测起点、固定关节与当前场景一致'),
            ('empty_execution', '已完成批准的低速空手轨迹并测得终点与停稳'),
            ('stop_release', '实验后已分别记录物理停止与控制释放状态')]),
    _stage('single_grasp', '第 8 步 · 单物抓持', ['empty_trajectory'],
           '先用已测尺寸的单个物体验证接近、闭合、接触和保持。视觉/触觉等独立证据必须证明实物抓住。',
           '登记一次获批的单物抓持，保存接触、举起保持、滑移观察和释放结果；失败后重新检查现场，不自动重试。',
           [('contact', '已用独立观察确认手与目标接触，闭合 ACK 仅作指令记录'),
            ('hold', '已记录实际举起、保持时间与滑移情况'),
            ('release', '已验证可控释放并确认物体和机器人最终状态')]),
    _stage('sorting', '第 9 步 · 搬运与放置闭环', ['single_grasp'],
           '验收观察、规划、抓持、搬运、放置、松手和稳定这一完整链路，并区分执行结束与物体真正放准。',
           '保存完整任务的各阶段结果、物体参考点误差、姿态误差、松手及稳定证据。',
           [('task_chain', '观察、规划、接近、抓持、搬运、放置与回退的结果都有记录'),
            ('placement_accuracy', '已独立测量物体参考点与姿态误差并满足当前精度阈值'),
            ('settled', '已确认松手后物体稳定，任务完成和控制释放分别记录')]),
    _stage('robustness', '第 10 步 · 多物体与重复验收', ['sorting'],
           '覆盖不同合适尺寸的物体、腰部/升降工况、场景变化和重复运行。只汇总真实试次，不把回放次数计入成功率。',
           '先确认升降原生接口已核验；按预先登记的试次矩阵测多物体、移动场景与异常停止，并汇总真实成功率。',
           [('trial_matrix', '已记录多物体、腰部/升降姿态及重复试次矩阵与全部失败'),
            ('scene_change', '已验证物体/场景变化时停止、重观察和重新规划的边界'),
            ('success_rate', '已用真实试次和独立物体测量统计成功率与精度'),
            ('final_release', '最终现场状态、物体状态和控制释放均已人工复核')]),
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _text(value, name, limit=2000):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f'{name} 不能为空，且不得超过 {limit} 字符')
    return value.strip()


def _time(value):
    if not isinstance(value, str):
        raise ValueError('observed_at 必须是带时区的 ISO 日期时间')
    try:
        result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise ValueError('observed_at 必须是带时区的 ISO 日期时间') from exc
    if result.tzinfo is None:
        raise ValueError('observed_at 必须包含时区')
    return result.astimezone(timezone.utc)


def _get(data, dotted):
    for part in dotted.split('.'):
        if not isinstance(data, dict):
            return None
        data = data.get(part)
    return data


class DeploymentTracker:
    """Persist session-scoped attestations, with fail-closed config/evidence gates."""

    def __init__(self, root, state_path=None):
        self.root = Path(root).resolve()
        folder = self.root / 'runs' / 'deployment_console'
        chosen = Path(state_path) if state_path is not None else folder / 'state.json'
        if not chosen.is_absolute():
            chosen = self.root / chosen
        self.state_path = chosen
        try:
            chosen.resolve().relative_to(folder)
        except ValueError as exc:
            raise ValueError('状态文件只能写入 runs/deployment_console') from exc
        if chosen.suffix != '.json':
            raise ValueError('状态文件必须是 JSON')
        self._lock = threading.RLock()

    def _relative_path(self, path):
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError('报告路径不能为空')
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        try:
            relative = candidate.relative_to(self.root)
        except ValueError as exc:
            raise ValueError('报告路径不能越出项目') from exc
        if '..' in relative.parts or len(relative.parts) < 2 or relative.parts[0] not in {'config', 'runs'}:
            raise ValueError('只允许读取项目 config/runs 内的报告')
        if candidate.suffix not in {'.json', '.jsonl'}:
            raise ValueError('只允许读取 JSON/JSONL 报告')
        # Reject every symlink, including internal ones: no path can be retargeted.
        current = self.root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError('报告路径不能包含符号链接')
        return candidate, relative.as_posix()

    def _read_raw(self, path):
        candidate, relative = self._relative_path(path)
        descriptors = []
        try:
            # Walk with directory descriptors so a symlink swap cannot escape.
            directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            descriptors.append(directory)
            parts = Path(relative).parts
            for part in parts[:-1]:
                directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                descriptors.append(directory)
            before = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError('报告必须是普通文件')
            descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            descriptors.append(descriptor)
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('报告必须是普通文件')
            if info.st_size > MAX_ARTIFACT_BYTES:
                raise ValueError('报告超过 2MB 大小限制')
            with os.fdopen(os.dup(descriptor), 'rb') as stream:
                raw = stream.read(MAX_ARTIFACT_BYTES + 1)
        except OSError as exc:
            raise ValueError(f'无法读取 {relative}: {exc.strerror}') from exc
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)
        if len(raw) > MAX_ARTIFACT_BYTES:
            raise ValueError('报告超过 2MB 大小限制')
        return relative, raw

    @staticmethod
    def _parse(relative, raw):
        try:
            text = raw.decode('utf-8')
            def reject_constant(value):
                raise ValueError(f'非法数值 {value}')
            def parse(value):
                return json.loads(value, parse_constant=reject_constant)
            content = ([parse(line) for line in text.splitlines() if line.strip()]
                       if Path(relative).suffix == '.jsonl' else parse(text))
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise ValueError(f'{relative} 不是有效 JSON/JSONL: {exc}') from exc
        return text, content

    def _read(self, path):
        relative, raw = self._read_raw(path)
        text, content = self._parse(relative, raw)
        return relative, text, content

    def read_artifact(self, path):
        relative, _, content = self._read(path)
        return {'path': relative, 'content': content, 'execution_allowed': False}

    def _configs(self):
        configs, snapshot = {}, {}
        for path in CONFIG_PATHS:
            original = None
            try:
                _, raw = self._read_raw(path)
                original = raw.decode('utf-8', errors='backslashreplace')
                text, data = self._parse(path, raw)
                if not isinstance(data, dict):
                    raise ValueError('配置必须是 JSON 对象')
                configs[path] = data
                snapshot[path] = {'status': 'valid', 'content': text}
            except ValueError as exc:
                status = 'missing' if not (self.root / path).exists() else 'invalid'
                snapshot[path] = {'status': status, 'error': str(exc)}
                if original is not None:
                    snapshot[path]['content'] = original
        return configs, snapshot

    def _load(self):
        if not self.state_path.exists():
            return {'schema_version': 1, 'session': None, 'sessions': [], 'records': []}
        _, _, state = self._read(self.state_path)
        if (not isinstance(state, dict) or state.get('schema_version') != 1
                or not isinstance(state.get('sessions'), list) or not isinstance(state.get('records'), list)):
            raise ValueError('部署状态文件无效；保留文件并人工检查，未覆盖历史')
        return state

    def _save(self, state):
        self._relative_path(self.state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        # Keep the state readable under the same bounded artifact policy.
        if len(raw.encode('utf-8')) > MAX_ARTIFACT_BYTES:
            raise ValueError('部署历史达到 2MB，请先归档；未覆盖历史')
        temp = self.state_path.with_name('.state-' + uuid.uuid4().hex + '.tmp')
        try:
            with temp.open('x', encoding='utf-8') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            temp.replace(self.state_path)
        finally:
            if temp.exists():
                temp.unlink()

    def start_session(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('会话请求必须是对象')
        session = {'id': str(uuid.uuid4()), 'robot_id': _text(payload.get('robot_id'), 'robot_id', 200),
                   'station_id': _text(payload.get('station_id'), 'station_id', 200),
                   'note': _text(payload.get('note'), 'note'), 'started_at': _now()}
        with self._lock:
            state = self._load()
            _, configs = self._configs()
            session['configuration_snapshot'] = configs
            state['session'] = session
            state['sessions'].append(copy.deepcopy(session))
            self._save(state)
            return self.snapshot()

    @staticmethod
    def _check(check_id, label, passed, detail, path=None, required=True, status=None):
        return {'id': check_id, 'label': label, 'passed': passed,
                'status': status or ('passed' if passed is True else 'missing' if passed is None else 'blocked'),
                'detail': detail, 'source_path': path, 'required': required}

    def _configuration_checks(self, stage_id, configs, snapshots):
        checks = []
        def field(name, dotted, expected=True):
            path = 'config/' + name + '.json'
            meta = snapshots[path]
            value = _get(configs.get(path), dotted)
            matched = (value is expected) if isinstance(expected, bool) else value == expected
            state = meta['status']
            checks.append(self._check(name + '.' + dotted, dotted, matched if state == 'valid' else None,
                (f'{dotted} = {value!r}；要求 {expected!r}' if state == 'valid' else meta['error']),
                path, status='missing' if state == 'missing' else 'blocked' if state == 'invalid' else None))
        def predicate(name, key, label, predicate_fn):
            path = 'config/' + name + '.json'
            meta = snapshots[path]
            try:
                passed = bool(predicate_fn(configs[path])) if meta['status'] == 'valid' else None
            except (ValueError, TypeError, KeyError, AttributeError):
                passed = False
            checks.append(self._check(key, label, passed,
                label + ('：已登记' if passed else '：尚未有效登记') if meta['status'] == 'valid' else meta['error'],
                path, status='missing' if meta['status'] == 'missing' else 'blocked' if meta['status'] == 'invalid' else None))
        def transform_valid(value):
            from .perception_io import validate_transform
            validate_transform(value)
            return True
        if stage_id == 'hardware_identity':
            predicate('hardware', 'board_identity', '板端身份配置', lambda d: isinstance(d.get('board'), str) and bool(d['board'].strip()))
            predicate('grasp_calibration', 'camera_serial', '相机序列号', lambda d: isinstance(d.get('camera_serial'), str) and bool(d['camera_serial'].strip()))
            value = configs.get('config/hardware.json', {}).get('lift_enabled')
            checks.append(self._check('lift_available', '升降接口当前状态', value is True,
                'lift_enabled=false 或缺失；仅展示当前接口状态，后续第 10 步需独立接口核验' if value is not True else '升降启用配置存在；仍需独立接口核验',
                'config/hardware.json', required=False))
        elif stage_id == 'safety_stop':
            for name, key in [('hardware','automatic_arm'), ('hardware','automatic_motion_retry'),
                              ('execution','automatic_arm'), ('execution','automatic_retry')]:
                field(name, key, False)
        elif stage_id == 'feedback_precision':
            field('model', 'model_verified')
            field('execution', 'backend_policy.verified')
            field('execution', 'backend_policy.endpoint_setpoint_compensation_enabled', False)
        elif stage_id == 'hand_camera_calibration':
            for name, key in [('model','tcp_verified'), ('model','collision_verified'),
                              ('hand_mount','physical_calibration_verified'), ('grasp_hand_geometry','verified')]:
                field(name, key)
            field('grasp_calibration', 'camera_status', 'verified')
            field('grasp_calibration', 'tcp_status', 'verified')
            for key in ('T_torso_camera','T_grasp_tcp'):
                predicate('grasp_calibration', key, key + ' 已登记为 4×4 变换',
                          lambda d, key=key: transform_valid(d.get(key)))
        elif stage_id == 'scene_payload_registration':
            from .sorting import validate_catalog
            path = 'config/sorting_catalog.json'
            report = validate_catalog(configs.get(path), require_verified=True)
            checks.append(self._check('catalog_contract', '物体与载荷目录完整性', report['valid'] and report['live_ready'],
                '目录的质量、质心、惯量、参考点、区域和腰姿态校验通过' if report['valid'] and report['live_ready']
                else '目录未通过：' + '；'.join(report['issues']), path))
            field('model', 'station_verified')
            field('station', 'station_verified')
            field('scene', 'onsite_verified')
            for key, label in [('objects','物体尺寸和参考点'), ('regions','放置区域'), ('waist_postures','腰部姿态')]:
                predicate('sorting_catalog', key, label + ' 已实测验证',
                    lambda d, key=key: isinstance(d.get(key), list) and bool(d[key])
                    and all(isinstance(x,dict) and x.get('verified') is True
                        and (key != 'objects' or x.get('geometry_measured') is True) for x in d[key]))
            predicate('sorting_catalog', 'payloads', '每个物体绑定已验证载荷',
                lambda d: isinstance(d.get('objects'), list) and bool(d['objects'])
                and isinstance(d.get('payloads'),dict) and all(isinstance(x,dict)
                    and isinstance(d['payloads'].get(x.get('payload_id')),dict)
                    and d['payloads'][x['payload_id']].get('verified') is True for x in d['objects']))
            predicate('sorting_catalog', 'stations', '目录工位已验证',
                lambda d: isinstance(d.get('stations'),dict) and bool(d['stations'])
                and all(isinstance(x,dict) and x.get('verified') is True for x in d['stations'].values()))
        elif stage_id == 'empty_trajectory':
            field('model', 'collision_verified')
        elif stage_id == 'robustness':
            field('hardware', 'lift_interface_verified')
        return checks

    def _software_checks(self):
        artifacts, errors = [], []
        for candidate in sorted((self.root / 'runs').glob('prehardware*/integration/acceptance.json'), reverse=True):
            path = candidate.relative_to(self.root).as_posix()
            try:
                _, _, data = self._read(path)
                passed = (isinstance(data, dict) and data.get('all_cli_checks_passed') is True
                          and data.get('semantic_checks_passed') is True
                          and data.get('execution_allowed') is False
                          and type(data.get('hardware_commands_sent')) is int and data['hardware_commands_sent'] == 0
                          and isinstance(data.get('cases'),list) and bool(data['cases'])
                          and all(isinstance(x,dict) and x.get('passed') is True for x in data['cases'])
                          and isinstance(data.get('regression'),dict) and bool(data['regression'])
                          and all(isinstance(x,dict) and type(x.get('exit_code')) is int and x['exit_code']==0 for x in data['regression'].values()))
                artifacts.append({'label': '离线集成验收', 'path': path, 'scope': '离线 CLI 与合成回放；不证明现场通过',
                                  'source_path': path, 'provenance': 'offline', 'status': 'passed' if passed else 'failed'})
                # The latest named acceptance is authoritative; an old success cannot hide a failed rerun.
                return [self._check('offline_acceptance', '离线 CLI、语义和回归验收', passed,
                            '报告中的离线检查全部通过' if passed else '离线验收字段缺失或存在失败，请查看原报告',path)], artifacts, errors
            except ValueError as exc:
                errors.append({'source_path':path,'code':'invalid_acceptance','message':str(exc)})
                return [self._check('offline_acceptance','离线验收报告',False,str(exc),path)], artifacts, errors
        return [self._check('offline_acceptance','离线集成验收报告',None,
                    '缺少 runs/prehardware*/integration/acceptance.json')], artifacts, errors

    @staticmethod
    def _changed(session, config_snapshot):
        return [] if not session else [path for path in CONFIG_PATHS
            if session.get('configuration_snapshot', {}).get(path) != config_snapshot.get(path)]

    @staticmethod
    def _stage_configs(stage_id, configs, config_snapshot):
        selected = {}
        for name, fields in STAGE_CONFIG_FIELDS.get(stage_id, {}).items():
            path = 'config/' + name + '.json'
            meta = config_snapshot[path]
            if fields is None or meta['status'] != 'valid':
                selected[path] = copy.deepcopy(meta)
            else:
                selected[path] = {'status':'valid', 'fields':{
                    key:copy.deepcopy(_get(configs[path], key)) for key in fields}}
        return selected

    def _invalidate_record(self, record, current_config):
        reasons = list(record.get('invalidation_reasons', []))
        previous = record.get('configuration_snapshot')
        if previous is None:
            reasons.append('旧记录缺少该步骤配置快照，请重新验收')
        elif previous != current_config:
            paths = sorted(path for path in set(previous) | set(current_config)
                           if previous.get(path) != current_config.get(path))
            reasons.append('该步骤相关配置变化：' + '、'.join(paths))
        try:
            _, _, evidence = self._read(record['source_path'])
            if evidence != record.get('evidence_snapshot'):
                reasons.append('现场证据文件内容发生变化，请提交新的实测记录')
        except ValueError:
            reasons.append('现场证据文件缺失或不可读取，请提交新的实测记录')
        reasons = list(dict.fromkeys(reasons))
        changed = reasons != record.get('invalidation_reasons', [])
        if reasons:
            record['invalidation_reasons'] = reasons
            record.setdefault('invalidated_at', _now())
        return reasons, changed

    @staticmethod
    def _dependency_record_ids(stage_id, state, session):
        dependencies = next(stage['dependencies'] for stage in STAGES if stage['id'] == stage_id)
        latest = {row['stage_id']:row['id'] for row in state['records']
                  if session and row['session_id'] == session['id']}
        return {dependency:latest.get(dependency) for dependency in dependencies}

    @staticmethod
    def _evidence_cutoff(stage_id, state, session):
        """Bind new observations to prerequisites and prior accepted observations.

        Use invalidations known before this submission. Detecting a replacement
        artifact during snapshot() is not the physical time of its observation.
        """
        dependencies = next(stage['dependencies'] for stage in STAGES if stage['id'] == stage_id)
        floor = _time(session['started_at'])
        for row in state['records']:
            if row['session_id'] != session['id'] or row['status'] != 'passed':
                continue
            if row['stage_id'] == stage_id or row['stage_id'] in dependencies:
                floor = max(floor, _time(row['timestamp']))
            if row['stage_id'] == stage_id and row.get('invalidated_at'):
                floor = max(floor, _time(row['invalidated_at']))
        return floor

    def snapshot(self):
        from .deployment_evidence import scan_reports
        with self._lock:
            state = self._load()
            configs, config_snapshot = self._configs()
            session = state['session']
            changed = self._changed(session, config_snapshot)
            public_session = None
            if session:
                public_session = {key:value for key,value in session.items() if key != 'configuration_snapshot'}
                public_session.update(configuration_changed=bool(changed), changed_paths=changed)
            result, by_id = [], {}
            state_changed = False
            affected = []
            offline_checks, offline_evidence, errors = self._software_checks()
            for template in STAGES:
                item = copy.deepcopy(template)
                stage_id = item['id']
                records = [r for r in state['records'] if r['stage_id'] == stage_id]
                current = [r for r in records if session and r['session_id'] == session['id']]
                latest = current[-1] if current else None
                invalidation_reasons = []
                if latest and latest['status'] == 'passed':
                    invalidation_reasons, dirty = self._invalidate_record(
                        latest, self._stage_configs(stage_id, configs, config_snapshot))
                    dependencies_current = all(by_id[d]['status']=='complete' for d in item['dependencies'])
                    if (dependencies_current and latest.get('dependency_record_ids') !=
                            self._dependency_record_ids(stage_id, state, session)):
                        reason = '前置步骤已重新验收，需要重新确认该步骤'
                        if reason not in invalidation_reasons:
                            invalidation_reasons.append(reason)
                            latest['invalidation_reasons'] = invalidation_reasons
                            latest.setdefault('invalidated_at', _now())
                            dirty = True
                    state_changed = state_changed or dirty
                    if invalidation_reasons:
                        affected.append(stage_id)
                item['checks'] = offline_checks if stage_id == 'software' else self._configuration_checks(stage_id, configs, config_snapshot)
                blockers = [f'前置步骤未完成：{by_id[d]["title"]}' for d in item['dependencies'] if by_id[d]['status'] != 'complete']
                blockers.extend(f'配置/报告检查未通过：{c["label"]}；{c["detail"]}' for c in item['checks'] if c['required'] and c['passed'] is not True)
                item['evidence'] = copy.deepcopy(offline_evidence) if stage_id == 'software' else [
                    {'label':c['label'],'path':c['source_path'],'scope':'当前活动配置，仅作为验收门槛',
                     'source_path':c['source_path'],'provenance':'configuration','status':c['status'],'note':c['detail']}
                    for c in item['checks'] if c['source_path']]
                item['evidence'].extend({'label':r['title'],'path':r.get('source_path'),
                    'source_path':r.get('source_path'),'scope':'现场人工确认，未自动验证物理状态',
                    'provenance':'operator_attested','status':r['status'],'timestamp':r['timestamp'],
                    'note':r['note'],'session_id':r['session_id'],
                    'stale':not session or r['session_id']!=session['id'] or bool(r.get('invalidation_reasons'))} for r in records)
                if stage_id == 'software':
                    status = 'complete' if not blockers else 'blocked'
                else:
                    if not session:
                        blockers.append('尚未开始现场会话，请登记机器人与工位')
                    blockers.extend('旧记录已失效：' + reason for reason in invalidation_reasons)
                    stale = bool(records) and (bool(invalidation_reasons) or not current)
                    if stale:
                        status = 'stale'
                    elif latest and latest['status'] in {'failed','in_progress'}:
                        status = latest['status']
                    elif latest and latest['status'] == 'passed' and not blockers:
                        status = 'complete'
                    elif blockers:
                        status = 'blocked'
                    else:
                        status = 'ready'
                item.update(status=status, blockers=blockers)
                result.append(item)
                by_id[stage_id] = item
            if state_changed:
                self._save(state)
            if public_session:
                public_session['affected_stage_ids'] = affected
                public_session['configuration_changed'] = bool(changed) or bool(affected)
            scan = scan_reports(self.root, limit=60)
            experiments = list(scan['experiments']) + copy.deepcopy(state['records'])
            experiments.sort(key=lambda e: str(e.get('timestamp') or ''), reverse=True)
            counts = {name:sum(x['status']==name for x in result) for name in ('complete','failed','blocked')}
            next_stage = next((x for x in result if x['status'] in {'ready','failed','in_progress','stale'}), None)
            if next_stage is None:
                next_stage = next((x for x in result if x['status'] != 'complete'), None)
            complete = counts['complete'] == len(result)
            summary = {'total':len(result), **counts, 'remaining':len(result)-counts['complete'],
                       'workflow_complete':complete, 'next_step_id':next_stage['id'] if next_stage else None,
                       'headline':'部署验收记录已齐全；硬件执行仍需独立授权' if complete else
                           f'已完成 {counts["complete"]}/{len(result)} 步；' + ('请先登记现场会话' if not session else next_stage['title'])}
            return {'schema_version':1, 'project_name':self.root.name, 'generated_at':_now(),
                    'session':public_session,'summary':summary,'stages':result,'experiments':experiments,
                    'scan_errors':errors + scan['scan_errors'],'execution_allowed':False}

    def record(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('记录必须是对象')
        try:
            json.dumps(payload, allow_nan=False)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ValueError('记录必须只包含有效、有限的 JSON 数据') from exc
        stage_id, outcome = payload.get('stage_id'), payload.get('result')
        if not isinstance(stage_id, str) or stage_id not in {s['id'] for s in STAGES[1:]}:
            raise ValueError('未知现场 stage_id；离线步骤由验收报告计算')
        if not isinstance(outcome, str) or outcome not in {'passed','failed','in_progress'}:
            raise ValueError('result 必须是 passed/failed/in_progress')
        operator = _text(payload.get('operator'), 'operator', 200)
        note = _text(payload.get('note'), 'note')
        request_id = payload.get('request_id')
        if request_id is not None:
            request_id = _text(request_id, 'request_id', 200)
        with self._lock:
            state = self._load()
            if request_id:
                for row in state['records']:
                    if row.get('request_id') == request_id:
                        if row['submitted_payload'] != payload:
                            raise ValueError('request_id 已用于不同内容的记录')
                        return self.snapshot()
            session = state['session']
            if not session or payload.get('session_id') != session['id']:
                raise ValueError('记录必须属于当前现场会话 session_id')
            evidence_cutoff = self._evidence_cutoff(stage_id, state, session)
            snap = self.snapshot()
            item = next(s for s in snap['stages'] if s['id']==stage_id)
            artifact_path = payload.get('artifact_path')
            evidence = None
            if outcome == 'passed':
                blockers = [b for b in item['blockers'] if not b.startswith('旧记录已失效：')]
                if blockers:
                    raise ValueError('；'.join(blockers))
                criteria = payload.get('criteria')
                keys = {c['id'] for c in item['criteria']}
                if not isinstance(criteria,dict) or set(criteria)!=keys or any(value is not True for value in criteria.values()):
                    raise ValueError('criteria 必须包含全部检查项且每项为布尔 true')
                artifact = self.read_artifact(artifact_path)
                artifact_path, evidence = artifact['path'], artifact['content']
                expected = {'schema_version':1,'kind':'onsite_step_evidence','stage_id':stage_id,
                            'session_id':session['id'],'robot_id':session['robot_id'],
                            'station_id':session['station_id'],'provenance':'hardware',
                            'outcome':'passed','operator':operator}
                if not isinstance(evidence,dict) or any(evidence.get(key)!=value for key,value in expected.items()) or type(evidence.get('schema_version')) is not int:
                    raise ValueError('现场证据 schema、阶段、会话、实物、操作员或来源/结果不匹配')
                checks = evidence.get('checks')
                if not isinstance(checks,dict) or set(checks)!=keys or any(value is not True for value in checks.values()):
                    raise ValueError('现场证据 checks 必须匹配该步骤全部检查项且为布尔 true')
                observed = _time(evidence.get('observed_at'))
                if observed < evidence_cutoff or observed > datetime.now(timezone.utc):
                    raise ValueError('现场证据 observed_at 早于当前会话、前置验收或该步骤上次确认/已知失效时间，或处于未来；请重新采集现场证据')
            elif artifact_path:
                artifact_path = self.read_artifact(artifact_path)['path']
            row = {'id':str(uuid.uuid4()),'timestamp':_now(),'title':item['title'] + ' · 现场记录',
                   'stage_id':stage_id,'status':outcome,'provenance':'operator_attested',
                   'error':note if outcome=='failed' else None,
                   'diagnosis':{'title':'操作员登记；物理状态未自动确认','code':'operator_attested',
                                'observed':[note], 'possible_causes':[],
                                'next_actions':['复核原始现场证据与当前实际状态；不会自动重试'] if outcome=='failed' else []},
                   'source_path':artifact_path or None,'note':note,'operator':operator,
                   'session_id':session['id'],'criteria':payload.get('criteria',{}),
                   'execution_allowed':False,'current_hardware_state':False,
                   'request_id':request_id,'submitted_payload':copy.deepcopy(payload),
                   'evidence_snapshot':evidence}
            configs, config_snapshot = self._configs()
            row['configuration_snapshot'] = self._stage_configs(stage_id, configs, config_snapshot)
            # snapshot() may have persisted invalidation of previous records.
            state = self._load()
            row['dependency_record_ids'] = self._dependency_record_ids(stage_id, state, state['session'])
            state['records'].append(row)
            self._save(state)
            return self.snapshot()
