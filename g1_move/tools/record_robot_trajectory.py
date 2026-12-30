#!/usr/bin/env python3
"""只读记录机械臂轨迹，并人工标注成功／失败及失败备注。

只访问板端 /state/live。采样仅缓存在内存，结束后明确输入 save 才保存到本地。
结束程序只结束记录，不发送机器人停止或释放命令。
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

CONFIG_KEYS = (
    'schema_version', 'lift_reference_m', 'lift_reference_source',
    'conveyor_grasp_execution_mode', 'conveyor_tracking_speed_profile',
    'conveyor_grasp_robot_left_offset_m', 'conveyor_grasp_camera_right_offset_m',
    'conveyor_grasp_upward_offset_m', 'conveyor_grasp_robot_forward_offset_m',
    'conveyor_target_motion', 'conveyor_scene_settings',
)
HEIGHT_KEYS = ('enabled', 'frame_id', 'tcp_link', 'height_m', 'rotation')


def _positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('请输入大于 0 的有限数值')
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--root', type=Path, default=ROOT, help='项目根目录')
    result.add_argument('--directory', type=Path,
                        help='覆盖 config/trajectory_recording.json 的 manual_directory；勿与运行中的网页共用')
    commands = result.add_subparsers(dest='command', required=True)
    record = commands.add_parser('record', help='采样到内存；Ctrl-C 结束后输入 save 才保存')
    record.add_argument('--duration', type=_positive, help='录制秒数，省略则直到 Ctrl-C')
    record.add_argument('--rate-hz', type=_positive, default=10., help='请求记录频率，默认 10 Hz，最高 100 Hz')
    commands.add_parser('list', help='列出最近 30 轮记录，不连接机器人')
    annotate = commands.add_parser('annotate', help='人工标注；可修改结果和备注，不连接机器人')
    annotate.add_argument('--id', required=True, help='record/list 输出的记录编号')
    annotate.add_argument('--label', required=True, choices=('success', 'failure', 'unlabeled'))
    annotate.add_argument('--note', default='', help='失败原因或补充说明，最多 2000 字')
    export = commands.add_parser('export', help='导出一轮记录，不连接机器人')
    export.add_argument('--id', required=True)
    export.add_argument('--format', choices=('csv', 'jsonl', 'json'), default='csv')
    export.add_argument('--output', required=True, type=Path, help='新输出文件路径，不覆盖已有文件')
    return result


def _live_inputs(root):
    """Create only a passive state client; allowlist experiment configuration."""
    from g1_move.hardware_control import BoardHTTPClient

    config = json.loads((root / 'config/hardware.json').read_text(encoding='utf-8'))
    client = BoardHTTPClient(config['forwarded_url'], root / config['token_file'], timeout=.4)
    metadata = dict(recording_mode='standalone_manual',
                    hardware={key: deepcopy(config[key]) for key in CONFIG_KEYS if key in config})
    taught_path = root / 'config/conveyor_taught_height.json'
    if taught_path.exists():
        try:
            taught = json.loads(taught_path.read_text(encoding='utf-8'))
            metadata['taught_height'] = {key: taught[key] for key in HEIGHT_KEYS if key in taught}
        except (OSError, ValueError, TypeError) as exc:
            metadata['taught_height_error'] = str(exc)

    def read_state():
        return client.request('/state/live')

    def pose_reader(live):
        from g1_move.conveyor_height_teaching import read_only_tcp_pose
        return read_only_tcp_pose(root, live, config)

    return read_state, lambda: deepcopy(metadata), pose_reader


def _make_recorder(args):
    from g1_move.trajectory_recorder import TrajectoryRecorder

    root = args.root.resolve()
    directory = root / 'runs/robot_trajectory_manual'
    if args.directory is not None:
        directory = args.directory.resolve()
    else:
        recording_config = root / 'config/trajectory_recording.json'
        if recording_config.is_file():
            settings = json.loads(recording_config.read_text(encoding='utf-8'))
            if not isinstance(settings, dict):
                raise ValueError('trajectory_recording.json 必须为 JSON 对象')
            selected = settings.get('manual_directory')
            if selected is not None:
                if not isinstance(selected, str) or not selected.strip():
                    raise ValueError('manual_directory 必须为非空路径')
                directory = (root / selected).resolve()
    if args.command == 'record':
        read_state, metadata_provider, pose_reader = _live_inputs(root)
    else:
        # Browsing and annotation must work with the robot powered off and
        # without a hardware configuration or authentication token file.
        def read_state():
            raise RuntimeError('离线命令不读取机器人')
        metadata_provider = pose_reader = None
    return TrajectoryRecorder(directory, read_state,
        lambda: dict(stage='manual_recording', operation='manual_recording'),
        metadata_provider=metadata_provider, pose_reader=pose_reader,
        rate_hz=getattr(args, 'rate_hz', 10.))


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def _record(recorder, args):
    state = recorder.start(source='standalone_manual')
    if not state.get('active'):
        raise RuntimeError(state.get('error') or '未能开始记录')
    episode_id = state['active']['id']
    print('正在采样到内存：' + episode_id + '；Ctrl-C 只结束采样，之后确认保存，不停止机器人。',
          file=sys.stderr, flush=True)
    deadline = None if args.duration is None else time.monotonic() + args.duration
    reason = 'duration_elapsed'
    try:
        while deadline is None or time.monotonic() < deadline:
            if recorder.status().get('error'):
                reason = 'recorder_error'
                break
            time.sleep(.1 if deadline is None else min(.1, max(0., deadline - time.monotonic())))
    except KeyboardInterrupt:
        reason = 'operator_ended_recording'
    finally:
        recorder.stop(reason=reason)
    # Let the final in-flight read settle. Closing the recorder before the
    # decision would discard its deliberately volatile buffer.
    settle_deadline = time.monotonic() + 2.
    while True:
        state = recorder.status()
        record = next(item for item in state['recent'] if item['id'] == episode_id)
        if record['status'] != 'finishing':
            break
        if time.monotonic() >= settle_deadline:
            raise RuntimeError('采样尚未结束，未保存数据')
        time.sleep(.02)
    if record['status'] != 'pending_save':
        raise RuntimeError('本轮未进入待保存状态，未保存数据')
    saved = False
    while True:
        print('保存本轮数据到本地？输入 save 保存，其他输入不保存：', file=sys.stderr, end='', flush=True)
        try:
            save_requested = input().strip().lower() == 'save'
        except (EOFError, KeyboardInterrupt):
            save_requested = False
        if not save_requested:
            recorder.discard(episode_id)
            record = dict(record, status='discarded')
            break
        reply = recorder.save(episode_id, 'unlabeled', '')
        if reply.get('accepted') is not True:
            print(reply.get('error') or '保存未完成，数据仍在内存；可重试或放弃。', file=sys.stderr, flush=True)
            continue
        state = recorder.status()
        record = next(item for item in state['recent'] if item['id'] == episode_id)
        saved = record.get('persisted') is True
        if not saved:
            raise RuntimeError('未确认数据已保存')
        break
    state = recorder.status()
    _print(dict(directory=state['directory'], episode=record, saved=saved,
                discarded=not saved, error=state.get('error')))
    return 0 if record.get('valid_sample_count', 0) > 0 and not state.get('error') else 1


def main(argv=None):
    args = parser().parse_args(argv)
    recorder = None
    try:
        recorder = _make_recorder(args)
        if args.command == 'record':
            return _record(recorder, args)
        if args.command == 'list':
            state = recorder.status()
            _print(dict(directory=state['directory'], recent=state['recent'], error=state.get('error')))
            return 1 if state.get('error') else 0
        if args.command == 'annotate':
            state = recorder.annotate(args.id, args.label, args.note)
            # The chosen record may be older than the recent-30 window.
            _print(json.loads(recorder.artifact(args.id, 'metadata.json')))
            return 0
        kind = {'csv': 'trajectory.csv', 'jsonl': 'samples.jsonl', 'json': 'metadata.json'}[args.format]
        content = recorder.artifact(args.id, kind)
        with args.output.open('xb') as stream:
            stream.write(content)
        _print(dict(id=args.id, file=str(args.output.resolve()), format=args.format, bytes=len(content)))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print('记录程序：' + str(exc), file=sys.stderr)
        return 2
    finally:
        if recorder is not None:
            recorder.close()


if __name__ == '__main__':
    raise SystemExit(main())
