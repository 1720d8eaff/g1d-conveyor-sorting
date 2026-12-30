"""Prepare and inspect cube/TCP registration records offline; never approve or move."""
import ast
import copy
import datetime as dt
from pathlib import Path
import re
import shlex

import numpy as np

from .adaptive import decode_adaptive_packet, load_adaptive_settings
from .core import candidates, digest, file_digest, finite, qmatrix, read_json
from .calibration_review import write


LEFT_JOINTS = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
               'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint']


def prepare(root, output, color):
    root, output = Path(root).resolve(), Path(output).resolve()
    config, cal, settings_hash = load_adaptive_settings(root)
    if color not in config['colors']:
        raise ValueError('unsupported target color')
    blocked = []
    if cal.get('verified') is not True or cal['camera_to_torso_status'] != 'verified':
        blocked.append('camera_and_scene_calibration_not_approved')
    kit = {'schema': 'g1d_cube_tcp_field_kit_v1', 'color': color, 'settings_sha256': settings_hash,
           'calibration_id': cal['calibration_id'], 'blockers': blocked,
           'execution_allowed': False, 'template_created': False,
           'scope': 'cube contact template; NOT GraspNet-origin-to-TCP calibration',
           'required_evidence': ['approved_camera_table_bundle', 'fresh_stationary_cube_observation',
                                 'operator_verified_effective_contact_pose', 'stable_joint_state_and_FK',
                                 'robot_model_fingerprint', 'separate_template_review'],
           'capture_window_s': 300,
           'commands_must_be_reprepared_if_settings_change': True}
    output.mkdir(parents=True, exist_ok=False)
    write(output/'preparation.json', kit)
    q = shlex.quote
    cli = q(str(root/'g1d-cube'))
    template = output/'cube_tcp_left.json'
    commands = [
        '# 现场参考命令，不是自动执行脚本。当前 blocker 见 preparation.json。',
        '# 先部署已审核的相机/桌面配置包到两机，并重新生成本准备包。',
        '# 在已加载 ROS Humble 与 g1_ws 的笔记本终端操作。',
        f'{cli} preview-scene --color {q(color)}',
        f'{cli} observe --color {q(color)}',
        '# 将下面路径替换为上一步实际 RUN_DIR/observation.json。',
        '# 操作者完成受控接触示教、方块未动且关节稳定后，在观察后 5 分钟内采集。',
        '# register 只读状态/FK，不负责移动手臂或闭手。',
        f'{cli} register --color {q(color)} --observation /REPLACE_WITH_CURRENT_RUN/observation.json '
        f'--output {q(str(template))} --confirm-cube-unmoved --note "现场确认有效接触姿态，方块未移动"',
        f'python3 {q(str(root/"tools/cube_tcp_review.py"))} inspect --template {q(str(template))} '
        f'--output-dir {q(str(output/"inspection"))}',
        '# inspector 只检查数据，不批准模板。核对报告与真实接触后另行 approve-template。',
        '# 无 ARM、Execute、CLOSE 或机械臂运动命令。',
    ]
    (output/'FIELD_STEPS.txt').write_text('\n'.join(commands)+'\n')
    return kit


def inspect(root, template_path, observation_path=None, robot_model_sha256=None):
    config, cal, settings_hash = load_adaptive_settings(root)
    stability_source = Path(__file__).resolve().parents[1]/'laptop/pipeline/execute_left_taught_then_anygrasp.py'
    tree = ast.parse(stability_source.read_text())
    stability_limit = next(float(ast.literal_eval(n.value)) for n in tree.body
                           if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'STABILITY_RANGE_RAD' for t in n.targets))
    template_path = Path(template_path).resolve()
    t = read_json(template_path)
    blocks, checks = [], {}

    def check(name, fn):
        try:
            value = fn()
            if value is False:
                raise ValueError(name)
            checks[name] = {'passed': True}
            return value
        except (ValueError, TypeError, KeyError, OSError, StopIteration) as exc:
            checks[name] = {'passed': False, 'reason': str(exc)}
            blocks.append(name)
            return None

    check('calibration_approved', lambda: cal.get('verified') is True and cal['camera_to_torso_status'] == 'verified')
    check('settings_match', lambda: t.get('settings_sha256') == settings_hash)
    check('template_contract', lambda: t.get('schema') == 'g1d_cube_tcp_template_v1' and
          t.get('frame_id') == 'torso_link' and t.get('tcp_link') == 'left_grasp_tcp' and
          t.get('status') in {'captured_unreviewed', 'operator_verified'})

    def geometry():
        copy_t = copy.deepcopy(t)
        copy_t['status'] = 'operator_verified'  # local validation only, original never changes
        result = candidates(copy_t['reference_cube'], copy_t, settings_hash, config)
        for c in result:
            finite(c['position_m'], (3,)); qmatrix(c['quaternion_xyzw'])
        return result

    preview = check('template_geometry', geometry)
    p = t.get('provenance', {})
    check('physical_capture_attestation', lambda: p.get('operator_cube_unmoved') is True and bool(p.get('note', '').strip()))

    def joint_record():
        names = p['joint_names']
        if len(set(names)) != len(names) or not set(LEFT_JOINTS).issubset(names):
            raise ValueError('missing or duplicate left-arm joint names')
        finite(p['joint_positions'], (len(names),))
        ranges = finite(p['stability_ranges_rad'], (7,))
        if np.any(ranges < 0) or np.any(ranges > stability_limit):
            raise ValueError('stability range outside live registration limit')
        return True

    check('joint_record', joint_record)
    model = t.get('robot_model_sha256', '')
    check('model_fingerprint_present', lambda: isinstance(model, str) and re.fullmatch('[0-9a-f]{64}', model) is not None)
    if robot_model_sha256 is None:
        blocks.append('current_robot_model_not_compared')
    else:
        check('current_robot_model_matches', lambda: model == robot_model_sha256)

    def observation():
        path = Path(observation_path or p['observation_file'])
        if file_digest(path) != p['observation_sha256']:
            raise ValueError('observation hash mismatch')
        saved = read_json(path)
        decode_adaptive_packet(path.read_bytes(), config, cal, settings_hash, saved['capture_unix_s'])
        cube = next(c for c in saved['cubes'] if c['color'] == t['reference_cube']['color'])
        if digest(cube) != digest(t['reference_cube']):
            raise ValueError('template reference cube differs from source observation')
        captured = dt.datetime.fromisoformat(p['captured_utc'])
        if captured.tzinfo is None:
            raise ValueError('capture time must contain timezone')
        age = captured.timestamp()-saved['capture_unix_s']
        if not 0 <= age <= 300:
            raise ValueError('observation was not within 5 minutes at TCP capture')
        return {'path': str(path.resolve()), 'age_at_capture_s': age}

    source = check('observation_binding_and_capture_time', observation)
    return {'schema': 'g1d_cube_tcp_inspection_v1', 'template_file': str(template_path),
            'template_sha256': file_digest(template_path), 'settings_sha256': settings_hash,
            'status': 'record_consistent_pending_physical_review' if not blocks else 'blocked',
            'checks': checks, 'blockers': blocks, 'observation': source,
            'geometric_branches_for_review_only': preview,
            'execution_allowed': False, 'approved': False,
            'stability_limit_rad': stability_limit, 'stability_source_sha256': file_digest(stability_source),
            'limitations': ['Cannot prove actual contact from a JSON record.',
                           'Offline inspection does not query current ROS model or recompute FK.',
                           'Saved sampling ranges are checked against the live registration limit; raw samples are not replayed.',
                           'This is a cube-relative template, not a GraspNet-origin transform.']}
