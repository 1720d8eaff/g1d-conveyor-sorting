#!/usr/bin/env python3
"""Prepare/review static-cube evidence offline; no device or activation API."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from g1_move.conveyor_cube_reference import build_reference_draft


def read_json(path):
    def invalid(value):
        raise ValueError('JSON 不允许 '+value)
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, parse_constant=invalid)


def write_new(path, value):
    body = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite a previous measurement, template, report or live config.
    with path.open('x', encoding='utf-8') as stream:
        stream.write(body)
    return path.resolve()


def blank_template(project=None):
    context = dict(frame_id='AGV_link', tcp_link='left_grasp_tcp',
        center_definition='cube_geometric_center', camera_serial=None,
        source_session=None, board_clock_id=None, recognition_roi=None,
        object_width_m=None, recorded_bias_agv_xy_m=None,
        camera_mount_reference=None, urdf_reference=None, taught_profile_reference=None,
        taught_profile=None)
    configuration_sources = []
    configuration_hints = {}
    if project is not None:
        project = Path(project).expanduser().resolve()
        hardware_path = project/'config/hardware.json'
        taught_path = project/'config/conveyor_taught_height.json'
        camera_path = project/'config/grasp_calibration.json'
        hardware, taught, camera = (read_json(path) for path in
                                   (hardware_path, taught_path, camera_path))
        if not all(isinstance(value, dict) for value in (hardware, taught, camera)):
            raise ValueError('项目配置必须是 JSON 对象')
        if hardware.get('conveyor_grasp_bias_frame') != 'AGV_link':
            raise ValueError('项目未使用固定 AGV 偏置，不能自动填写 XY 参考')
        bias = [hardware.get('conveyor_grasp_base_forward_offset_m'),
                hardware.get('conveyor_grasp_base_left_offset_m')]
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in bias):
            raise ValueError('项目固定 AGV 偏置不是有限数字')
        context.update(recorded_bias_agv_xy_m=bias, taught_profile=deepcopy(taught),
            taught_profile_reference=str(taught_path), camera_mount_reference=str(camera_path))
        configuration_hints.update(camera_serial=camera.get('camera_serial'),
            camera_status=camera.get('camera_status'),
            T_torso_camera=deepcopy(camera.get('T_torso_camera')),
            semantics='配置快照；不能代替本次真实帧的相机身份、时钟、ROI 或现场确认')
        urdf = project.parent/('G1D_Grasp_Project/tracks/predecessor_anygrasp/runtime/'
                              'laptop/ros_packages/g1_d_description/g1_d_ros.urdf')
        if urdf.is_file():
            context['urdf_reference'] = str(urdf)
        roi_path = project/'config/conveyor_recognition_roi.json'
        if roi_path.is_file():
            configuration_hints['saved_recognition_roi'] = read_json(roi_path)
            configuration_sources.append(str(roi_path))
        configuration_sources.extend(map(str, (hardware_path, taught_path, camera_path)))

    sample = {key: deepcopy(context[key]) for key in
              ('frame_id', 'tcp_link', 'center_definition', 'camera_serial',
               'source_session', 'board_clock_id', 'recognition_roi', 'object_width_m')}
    sample.update(placement_id=None, workspace_zone=None, seq=None, sample_id=None,
        source_frame_age_s=None, board_received_monotonic_s=None, tcp_feedback_monotonic_s=None,
        operator_static_confirmed=False, operator_enclosure_center_confirmed=False,
        object_center_agv_m=None, tcp_position_agv_m=None, tcp_rotation_agv=None,
        evidence_paths=[])
    return dict(schema_version=1, artifact_type='cube_static_reference_evidence_template',
        execution_allowed=False, hardware_commands_sent=0, physical_calibration_verified=False,
        instructions=[
            '传送带必须由操作者现场手动暂停；网页速度设为 0 不能证明实物停止。',
            'sample_template 仅为字段说明，不是观测。获得真实证据后复制到 samples，并填入真实值。',
            '确认方块静止且位于期望夹持中心后，才可将相应 operator_*_confirmed 改为 true。',
            '物体中心必须使用明确的 cube_geometric_center，不能填入可见表面质心冒充几何中心。',
            'context 中相机/会话/boot/ROI/宽度须来自本次证据，并与每个样本一致。',
            '每次独立重新放置使用不同 placement_id；workspace_zone 使用 near/middle/far。',
            '每个位置收集多帧并记录图像/点云路径，复核近远位置。不要用一次成功偏移代替标定。',
            '此工具只生成离线草稿，不修改机器人、网页配置、Z/手姿、速度或启用抓取偏移。'],
        configuration_sources=configuration_sources, configuration_hints=configuration_hints,
        context=context, samples=[], sample_template=sample)


def parser():
    result = argparse.ArgumentParser(description='静止方块 XY 参考的纯离线准备/核对工具（不控制机器人）')
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument('--input', type=Path, help='已填写真实 context/samples 的证据 JSON')
    mode.add_argument('--template', type=Path, help='新建待填写模板，samples 为空')
    result.add_argument('--output', type=Path, help='离线草稿输出；必须为尚不存在的新文件')
    result.add_argument('--project', type=Path, help='仅生成模板时读取此项目的现有姿态和偏置配置')
    return result


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    if args.template is not None:
        if args.output is not None:
            command.error('--template 不接受 --output；模板路径直接跟在 --template 后')
    elif args.output is None or args.project is not None:
        command.error('--input 必须配合 --output，且不接受 --project')
    try:
        if args.template is not None:
            path = write_new(args.template, blank_template(args.project))
            print(f'已新建空白核对模板：{path}')
            print('真实观测样本数：0；未替操作者确认停带或夹持中心。')
        else:
            evidence = read_json(args.input)
            if not isinstance(evidence, dict) or not {'context', 'samples'} <= set(evidence):
                raise ValueError('证据文件需要 context 和 samples')
            draft = build_reference_draft(evidence['samples'], evidence['context'])
            path = write_new(args.output, draft)
            summary = draft['summary']
            print(f'已新建离线核对草稿：{path}')
            print(f"计入 {summary['included_sample_count']} 帧，排除 {summary['excluded_sample_count']} 帧；"
                  f"独立摆放 {summary['independent_placement_count']} 次。")
            estimate = draft['estimate_tcp_minus_object_xy_m']
            if estimate is None:
                print('没有可用于估计的已确认静止样本。')
            else:
                print(f'草稿总偏移：X {estimate[0]*1000:+.2f} mm，Y {estimate[1]*1000:+.2f} mm。')
            comparison = summary['near_far']
            if comparison['available']:
                delta = comparison['far_minus_near_offset_xy_m']
                print(f'远端减近端偏移差：X {delta[0]*1000:+.2f} mm，Y {delta[1]*1000:+.2f} mm。')
            else:
                print('近远位置复核尚不完整。')
        print('传送带只能由操作者现场手动暂停并确认；本工具不发送停带或机器人命令。')
        print('仅准备/计算离线草稿，未完成标定，未启用或修改抓取偏移。')
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print('离线核对失败：'+str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
