"""Inspect saved D435 observations without devices, subprocesses or inference.

The optional output_dir is only a destination for suggested future commands.
This function never writes calibration, activates a profile or creates that dir.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import sys

import numpy as np

from .perception_io import load_observation, read_calibration


def _read_object(path):
    with Path(path).open(encoding='utf-8') as stream:
        result = json.load(stream, parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON metadata')))
    if not isinstance(result, dict):
        raise ValueError('metadata/config must be a JSON object')
    return result


def _finite(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _resolve(path, root):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else root/path).resolve()


def _dependencies(root, add_issue):
    records = []

    def add(name, path, kind='file', required_for=None):
        candidate = _resolve(path, root) if isinstance(path, str) and path else None
        exists = bool(candidate and (candidate.is_dir() if kind == 'directory' else candidate.is_file()))
        needs_execution = name.endswith('python') or name == 'launcher'
        executable = os.access(candidate, os.X_OK) if candidate and needs_execution and exists else None
        records.append(dict(id=name, path=str(candidate) if candidate else None,
                            kind=kind, exists=exists, required_for=required_for,
                            executable=executable,
                            scope='仅路径存在性检查；不导入模型或验证运行时/GPU'))
        if not exists:
            add_issue('dependency_missing', f'{name} 路径缺失：{candidate or "未登记"}',
                      f'核对 {name} 的本地安装路径；本工具不会下载或安装依赖。', scope='dependency')
        elif executable is False:
            add_issue('dependency_not_executable', f'{name} 存在但没有可执行权限：{candidate}',
                      '核对解释器或启动脚本的文件类型和执行权限；不要把存在性当运行可用。', scope='dependency')
        return exists and executable is not False

    add('launcher', str(root/'g1-move'), required_for='inspect/prepare/infer/adapt')
    add('main_python', str(root/'.venv/bin/python'), required_for='inspect/adapt')
    add('perception_python', str(root/'.venv-perception/bin/python'), required_for='prepare')
    add('backend_worker', str(root/'tools/run_grasp_backend.py'), required_for='infer')
    add('scene_config', str(root/'config/perception_scene.json'), required_for='prepare')
    try:
        runtime = _read_object(root/'config/grasp_backends.local.json')
        settings = runtime.get('backends', {}).get('graspnet', {})
        if not isinstance(settings, dict):
            raise ValueError('backends.graspnet must be an object')
    except (OSError, ValueError, AttributeError) as exc:
        settings = {}
        add_issue('backend_config_invalid', str(exc), '修复 config/grasp_backends.local.json 的 GraspNet 路径登记。', scope='dependency')
    for key, kind in [('python','file'), ('repo','directory'), ('checkpoint','file')]:
        add('graspnet_'+key, settings.get(key), kind, 'infer')
    return records


def _commands(root, source, output_dir, roi, input_valid, calibration, serial_match, dependencies):
    # prepare() writes manifest.json with objects[].cloud_file, not points.npz.
    # Resolve the actual object only after prepare, and require a unique eligible
    # object. Multiple objects need an explicit human selection rather than [0].
    prepared = output_dir/'prepared'
    selector = '''import json, sys
from pathlib import Path
import numpy as np
manifest_path, expected_source = map(Path, sys.argv[1:3])
m = json.loads(manifest_path.read_text())
if Path(m.get('source', '')).resolve() != expected_source.resolve():
    raise SystemExit('manifest 来源与本次快照不一致，请重新 prepare')
base = manifest_path.resolve().parent
scene_path = Path(m.get('scene_file', '')).resolve()
if scene_path != base / 'scene.json':
    raise SystemExit('scene_file 不是本次 prepare 的 scene.json')
scene = json.loads(scene_path.read_text())
objects = [x for x in m.get('objects', []) if x.get('inference_available') is True]
selected_id = sys.argv[3] if len(sys.argv) > 3 else ''
if selected_id:
    selected = [x for x in objects if x.get('id') == selected_id]
    if len(selected) != 1:
        raise SystemExit('指定 ID 不属于本次 manifest 的唯一可推理对象；可用 ID: ' + ', '.join(str(x.get('id')) for x in objects))
    obj, = selected
else:
    if len(objects) != 1:
        raise SystemExit('请先 export G1_FIELD_OBJECT_ID=明确的对象ID；不自动取第一个；可用 ID: ' + ', '.join(str(x.get('id')) for x in objects))
    obj, = objects
cloud = Path(obj['cloud_file']).resolve()
if cloud.parent != base or cloud.suffix != '.npz' or not cloud.is_file():
    raise SystemExit('对象 cloud_file 不属于本次 prepare 输出')
with np.load(cloud, allow_pickle=False) as data:
    metadata = json.loads(str(data['metadata'].item()))
if (metadata.get('object_id') != obj['id'] or not metadata.get('scene_observation_id') or
    metadata.get('scene_observation_id') != scene.get('observation_id') or
    obj['id'] not in {x['name'] for x in scene.get('boxes', [])} or
    metadata.get('T_torso_camera_used') != scene.get('T_torso_camera_used')):
    raise SystemExit('对象云与本次 scene 的对象/观测/外参绑定不一致')
print(cloud)
'''
    launcher = str(root/'g1-move')
    inspect = [launcher, 'grasp', 'inspect', '--input', str(source), '--output', str(output_dir/'inspect.json')]
    prepare = [launcher, 'grasp', 'prepare', '--input', str(source), '--output', str(prepared),
               '--calibration', str(root/'config/grasp_calibration.json'),
               '--scene-config', str(root/'config/perception_scene.json')]
    if roi is not None:
        inspect += ['--roi', *map(str, roi)]
        prepare += ['--roi', *map(str, roi)]
    select = shlex.join([str(root/'.venv/bin/python'), '-c', selector, str(prepared/'manifest.json'), str(source)])
    select += ' "${G1_FIELD_OBJECT_ID:-}"'
    infer = ('G1_FIELD_OBJECT=$(' + select + ') && ' + shlex.join([launcher, 'grasp', 'infer',
             '--backend', 'graspnet', '--input']) + ' "$G1_FIELD_OBJECT" ' +
             shlex.join(['--output', str(output_dir/'graspnet.json'), '--backend-config', str(root/'config/grasp_backends.local.json')]))
    adapt = [launcher, 'grasp', 'adapt', '--input', str(output_dir/'graspnet.json'),
             '--output', str(output_dir/'adapted.json'), '--calibration', str(root/'config/grasp_calibration.json'),
             '--profile', 'legacy_two_finger']
    paths_ready = {row['id']: row['exists'] and row['executable'] is not False for row in dependencies}
    prepare_ready = bool(input_valid and calibration.get('camera_transform_valid') and serial_match is not False
                         and all(paths_ready.get(k) for k in ('launcher','main_python','perception_python','scene_config')))
    return [
        dict(id='inspect', label='1. 检查同一实拍输入', command=shlex.join(inspect), ready=bool(input_valid and paths_ready.get('launcher') and paths_ready.get('main_python')),
             note='纯文件检查；输出文件必须尚不存在。'),
        dict(id='prepare', label='2. 构建同一观测的场景与对象云', command=shlex.join(prepare), ready=prepare_ready,
             note='输出 prepared/manifest.json、scene.json、scene_camera.npz 与每个 objects[].cloud_file；外参未核验时仅作离线预览。'),
        dict(id='infer', label='3. 从本次 manifest 选定对象再运行 GraspNet', command=infer, ready=False,
             note='需先完成 prepare。命令核对 source、scene、object_id 与外参；多个对象时先查看 manifest.json，再执行 export G1_FIELD_OBJECT_ID=明确的对象ID；仅接受本次 manifest 中 inference_available=true 的唯一匹配。未指定 ID 时仅单对象继续，多对象停止。此命令会运行模型，但本次预检没有执行。'),
        dict(id='adapt', label='4. 用同一候选与标定做 RH56H1 离线适配', command=shlex.join(adapt), ready=False,
             note='需先产生本次 graspnet.json；缺 TCP 或未核验标定会保留阻断，不会用假变换代替。'),
    ]


def inspect_snapshot(root, input_path, output_dir=None, roi=None):
    """Return actionable file-readiness evidence; no field deployment can pass."""
    root = Path(root).expanduser().resolve()
    source = _resolve(input_path, root)
    created_at = datetime.now(timezone.utc).isoformat()
    planned_output = (_resolve(output_dir, root) if output_dir is not None else
                      root/'runs'/('field_preflight_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')))
    issues = []

    def issue(code, message, action, scope='deployment'):
        issues.append(dict(code=code, message=str(message), next_action=action, scope=scope))

    result = dict(schema_version=1, kind='field_snapshot_preflight', created_at=created_at,
                  provenance='offline_saved_observation', source_path=str(source),
                  input_kind='rgbd_directory' if source.is_dir() else 'npz' if source.suffix=='.npz' else 'unknown',
                  input_valid=False, status='blocked', execution_allowed=False, deployment_pass=False,
                  fresh_capture_verified=False, physical_grasp_verified=False,
                  hardware_commands_sent=0, inference_executed=False,
                  quality={}, capture={}, identity={}, calibration={}, hand_profile={},
                  dependencies=[], issues=issues, commands=[],
                  paths=dict(planned_output_dir=str(planned_output), prepared_dir=str(planned_output/'prepared'),
                             manifest=str(planned_output/'prepared/manifest.json'), scene_file=str(planned_output/'prepared/scene.json'),
                             scene_cloud=str(planned_output/'prepared/scene_camera.npz'),
                             object_cloud='由同一 manifest.json 的 objects[].cloud_file 确定，不能把整场景云当选定对象'),
                  evidence_limit='读取已保存数据，不连接相机；采集时间和来源来自文件声明，不证明新采集、当前场景、真实抓持或部署完成。')
    observation = None
    if not source.exists():
        issue('input_missing', f'输入不存在：{source}', '提供包含 metadata.json、color.png、depth_raw.png 的 D435 实拍目录，或声明坐标系的 NPZ。', 'input')
    else:
        try:
            # Validate directory metadata as an object before the inherited
            # reader, which then owns geometry, distortion and ROI checks.
            if source.is_dir():
                _read_object(source/'metadata.json')
            observation = load_observation(source, roi=roi)
            if not isinstance(observation.get('metadata'), dict):
                raise ValueError('observation metadata must be an object')
            result['input_valid'] = True
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            code = 'distortion_requires_rectification' if 'distortion' in str(exc).lower() else 'observation_invalid'
            action = ('使用与原始深度对齐的已校正图像及真实内参；不能把非零畸变系数直接清零。' if code.startswith('distortion') else
                      '核对三个实拍文件、RGB/深度尺寸、内参、深度单位及 ROI；NPZ 需 points/colors 和明确 camera frame/metres 元数据。')
            issue(code, f'{type(exc).__name__}: {exc}', action, 'input')
    metadata = observation['metadata'] if observation else {}
    timestamp = _finite(metadata.get('captured_unix_s'))
    captured_iso = None
    if timestamp is not None:
        try:
            captured_iso = datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
        except (ValueError, OverflowError, OSError):
            timestamp = None
    if timestamp is None:
        issue('capture_time_invalid' if 'captured_unix_s' in metadata else 'capture_time_missing',
              '未得到有效 captured_unix_s；不以文件修改时间代替采集时刻。', '核对原采集 metadata.json；无法追溯时保留时间未知。', 'provenance')
    result['capture'] = dict(captured_unix_s=timestamp, captured_at_utc=captured_iso,
                             declared_provenance=metadata.get('provenance') if isinstance(metadata.get('provenance'), str) else None,
                             historical_record=True, fresh_capture_verified=False,
                             clock_authenticated=False, inspection_at_utc=created_at)
    if timestamp is not None and timestamp > datetime.now(timezone.utc).timestamp():
        issue('capture_time_in_future', '文件声明采集时间晚于当前检查时间。', '核对采集机时钟，不将该时间解释为新鲜观测。', 'provenance')
    if observation:
        points = observation['points_camera']
        depths = points[:, 2]
        quality = dict(point_count=int(len(points)), units='metres', frame='color_optical_frame',
                       depth_min_m=float(depths.min()), depth_median_m=float(np.median(depths)), depth_max_m=float(depths.max()),
                       depth_p05_m=float(np.percentile(depths,5)), depth_p95_m=float(np.percentile(depths,95)),
                       bounds_camera_m={'min':points.min(0).tolist(), 'max':points.max(0).tolist()},
                       depth_filter_applied=source.is_dir(), depth_filter_m=[.2,1.2] if source.is_dir() else None,
                       zero_depth_pixels=None, selected_pixels=None, valid_depth_fraction=None,
                       below_depth_range_pixels=None, above_depth_range_pixels=None,
                       pixel_roi=roi, color_shape=metadata.get('color_shape'), depth_shape=metadata.get('depth_shape'),
                       object_segmented=metadata.get('object_id') is not None,
                       inference_point_minimum=100, whole_observation_has_100_points=bool(len(points)>=100))
        if source.is_dir():
            from PIL import Image
            with Image.open(source/'depth_raw.png') as image:
                raw = np.asarray(image)
            if roi is not None:
                left,top,right,bottom = roi; raw = raw[top:bottom,left:right]
            depths_all = raw.astype(float) * float(metadata['depth_scale_m_per_unit'])
            quality.update(selected_pixels=int(raw.size), zero_depth_pixels=int(np.count_nonzero(raw==0)),
                           valid_depth_fraction=float(len(points)/raw.size),
                           below_depth_range_pixels=int(np.count_nonzero((depths_all>0)&(depths_all<.2))),
                           above_depth_range_pixels=int(np.count_nonzero(depths_all>1.2)))
        result['quality'] = quality
        if len(points) < 100:
            issue('too_few_points', '有效点少于现有模型入口要求的 100 点；整场景点数也不能保证分割后对象有足够点。',
                  '检查 ROI、遮挡和深度空洞；在 prepare 后查看每个对象的 point_count/inference_available。', 'quality')

    calibration = {}
    try:
        calibration = read_calibration(root/'config/grasp_calibration.json')
        result['calibration'] = dict(path=str(root/'config/grasp_calibration.json'), camera_transform_valid=True,
             camera_status=calibration.get('camera_status','unverified'), tcp_status=calibration.get('tcp_status','missing'),
             tcp_present=calibration.get('T_grasp_tcp') is not None, tcp_verified=calibration.get('tcp_status')=='verified')
        if calibration.get('camera_status') != 'verified':
            issue('camera_extrinsic_unverified', '相机外参未核验：'+str(calibration.get('camera_status')), '采集独立实测标定证据；已有继承外参仅能用于明确离线预览。')
        if calibration.get('T_grasp_tcp') is None:
            issue('tcp_missing', 'T_grasp_tcp 缺失，无法把模型抓取姿态变成已核验 RH56H1 TCP 目标。', '按当前手侧、手型和抓取坐标采集 TCP 训练与独立留出样本，不复用未经核验的旧偏移。')
        elif calibration.get('tcp_status') != 'verified':
            issue('tcp_unverified', '已有 TCP 数值但尚未核验。', '核对 TCP 适用手型、开度/深度范围和独立留出误差。')
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        result['calibration'] = dict(path=str(root/'config/grasp_calibration.json'), camera_transform_valid=False,
                                     camera_status='invalid', tcp_present=None, tcp_verified=False)
        issue('calibration_invalid', str(exc), '检查 config/grasp_calibration.json 的真实来源、刚体矩阵和左右手绑定。')
    recorded_serial = metadata.get('camera_serial')
    expected_serial = calibration.get('camera_serial')
    recorded_serial = recorded_serial if isinstance(recorded_serial,str) and recorded_serial else None
    expected_serial = expected_serial if isinstance(expected_serial,str) and expected_serial else None
    serial_match = recorded_serial == expected_serial if recorded_serial and expected_serial else None
    result['identity'] = dict(recorded_camera_serial=recorded_serial, expected_camera_serial=expected_serial, serial_match=serial_match)
    if serial_match is False:
        issue('camera_serial_mismatch', '实拍相机序列号与活动外参配置不一致。', '核对本次 D435 与标定对应关系；不要修改 serial 标签伪装匹配。', 'input')
    elif serial_match is None:
        issue('camera_serial_missing', '实拍或标定缺少相机序列号。', '查明真实设备编号并保存可追溯来源；未知身份不算匹配。')
    try:
        profiles = _read_object(root/'config/grasp_hand_profiles.json')
        profile = profiles.get('profiles', {}).get('legacy_two_finger')
        if not isinstance(profile, dict):
            raise ValueError('legacy_two_finger profile missing')
        verified = profile.get('verified') is True or profile.get('evidence_status') == 'verified'
        result['hand_profile'] = dict(id='legacy_two_finger', hand=profiles.get('hand'), verified=verified,
             evidence_status=profile.get('evidence_status','unverified'),
             active_for_offline_preview=profile.get('active_for_offline_preview') is True,
             object_width_range_m=profile.get('object_width_range_m'), execution_allowed=False)
        if not verified:
            issue('hand_profile_unverified', 'legacy_two_finger 只有预览/继承记录，当前实物手型未核验。', '核对六通道语义、实测开度、接触、保持及释放；闭手 ACK 不证明抓稳。')
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        issue('hand_profile_invalid', str(exc), '核对 config/grasp_hand_profiles.json，保留真实手型来源与指令域。')
        result['hand_profile'] = dict(id='legacy_two_finger', verified=False, execution_allowed=False)
    result['dependencies'] = _dependencies(root, issue)
    result['commands'] = _commands(root, source, planned_output, roi, result['input_valid'], result['calibration'], serial_match, result['dependencies'])
    result['status'] = 'blocked' if any(x['scope']=='input' for x in issues) else 'checked'
    result['diagnosis'] = dict(title='实拍文件预检完成' if result['input_valid'] else '实拍文件未通过读取检查',
        code=issues[0]['code'] if issues else 'recorded_snapshot_checked',
        observed=[f"输入有效点数：{result['quality'].get('point_count','未知')}；来源为已保存数据。"]+[x['message'] for x in issues],
        possible_causes=['缺项与失败条件按文件记录列出；不能据此断定传感器损坏、阈值不合理或现场状态。'],
        next_actions=list(dict.fromkeys(x['next_action'] for x in issues)) or ['在同一输入上按命令继续离线检查。'])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='仅检查已保存的 D435 实拍目录或 camera-frame NPZ；不连接设备。')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--roi', nargs=4, type=int)
    args = parser.parse_args(argv)
    try:
        # Exclusive create prevents overwriting another run, including symlinks.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            report = inspect_snapshot(args.root, args.input, output_dir=args.output.parent/(args.output.stem+'_pipeline'), roi=args.roi)
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
    except FileExistsError:
        print(json.dumps({'error':'output already exists: '+str(args.output), 'execution_allowed':False}), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({'error':str(exc), 'execution_allowed':False}), file=sys.stderr)
        return 2
    print(json.dumps({'output':str(args.output.resolve()), 'status':report['status'],
                      'input_valid':report['input_valid'], 'point_count':report['quality'].get('point_count'),
                      'execution_allowed':False, 'deployment_pass':False}, ensure_ascii=False))
    return 0 if report['input_valid'] and report['status'] != 'blocked' else 2


if __name__ == '__main__':
    raise SystemExit(main())
