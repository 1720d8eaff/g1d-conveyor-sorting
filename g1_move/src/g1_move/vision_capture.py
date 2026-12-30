"""One D435 snapshot through an existing camera-only SSH master.

No authentication, retry, robot transport or control command is implemented.
Only this call's validated temporary directory is removed after a complete copy.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time
from uuid import uuid4
import warnings

CAPTURE_SCRIPT = (Path(__file__).resolve().parents[3] /
                  'G1D_Grasp_Project/tools/capture_d435_snapshot.py')
BOARD_PYTHON = '/home/unitree/miniconda3/envs/tv_jetson/bin/python3'
REQUIRED_FILES = ('color.png', 'depth_raw.png', 'depth_preview.png', 'metadata.json')
REMOTE_ROOT_PATTERN = re.compile(r'/tmp/g1d-vision-[A-Za-z0-9]{8}\Z')
_HOST_PATTERN = re.compile(r'[A-Za-z0-9_.-]+@[A-Za-z0-9][A-Za-z0-9.-]*\Z')
TOTAL_TIMEOUT_S = 55.


def _run(command, *, stage, timeout, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError(f'{stage}：本次采集超过总等待时限，未自动重试。')
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=min(timeout, remaining))
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'{stage}超时，未自动重试，也未结束其他相机或机器人进程。') from exc
    except OSError as exc:
        raise RuntimeError(f'{stage}无法启动：{exc}') from exc
    if result.returncode:
        detail = (result.stderr or result.stdout or f'退出码 {result.returncode}').strip()[-2000:]
        raise RuntimeError(f'{stage}失败：{detail}')
    return result


def capture_snapshot(session_root, ssh_socket, host='unitree@192.168.123.164') -> Path:
    """Capture once using a previously authenticated, server-configured session.

    Callers must keep host/socket/script out of request parameters. A failed
    capture preserves the remote directory for diagnosis and never reconnects.
    """
    if not isinstance(host, str) or not _HOST_PATTERN.fullmatch(host):
        raise ValueError('相机主机必须是明确的 user@host，不能包含选项或命令。')
    if not CAPTURE_SCRIPT.is_file():
        raise RuntimeError(f'已审阅的本地采集脚本不存在：{CAPTURE_SCRIPT}')
    root = Path(session_root).expanduser().resolve()
    socket_path = Path(ssh_socket).expanduser().resolve()
    options = ['-o', 'ControlMaster=no', '-o', 'BatchMode=yes', '-o', 'ProxyCommand=false',
               '-o', 'ConnectTimeout=3', '-o', 'ConnectionAttempts=1',
               '-o', 'NumberOfPasswordPrompts=0']
    ssh = ['ssh', '-S', str(socket_path), *options]
    scp = ['scp', '-o', f'ControlPath={socket_path}', *options]
    deadline = time.monotonic() + TOTAL_TIMEOUT_S
    try:
        _run([*ssh, '-O', 'check', '--', host], stage='检查已登录的相机 SSH 会话', timeout=3, deadline=deadline)
    except RuntimeError as exc:
        raise RuntimeError(f'相机 SSH 会话不可用，请先在终端登录；本工具不会要求密码或重新认证。{exc}') from exc

    remote_root = None
    target = None
    try:
        created = _run([*ssh, '--', host, 'mktemp -d /tmp/g1d-vision-XXXXXXXX'],
                       stage='创建本次相机临时目录', timeout=4, deadline=deadline)
        candidate = created.stdout.strip()
        if not REMOTE_ROOT_PATTERN.fullmatch(candidate):
            raise RuntimeError('板端返回了不符合约定的临时目录；已停止，不复制、不删除该路径。')
        remote_root = candidate
        remote_script = remote_root + '/capture_d435_snapshot.py'
        name = 'd435_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid4().hex[:8]
        remote_snapshot = remote_root + '/' + name
        _run([*scp, str(CAPTURE_SCRIPT), f'{host}:{shlex.quote(remote_script)}'],
             stage='上传已审阅的相机采集脚本', timeout=5, deadline=deadline)
        command = shlex.join([BOARD_PYTHON, remote_script, '--output-dir', remote_snapshot])
        _run([*ssh, '--', host, command], stage='采集单次 D435 彩色与深度图', timeout=30, deadline=deadline)
        snapshots = root/'snapshots'
        if snapshots.is_symlink():
            raise RuntimeError('本地 snapshots 目录不能是符号链接。')
        snapshots.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.d435-transfer-', dir=snapshots) as temporary:
            staging = Path(temporary)
            sources = [f'{host}:{shlex.quote(remote_snapshot + "/" + filename)}' for filename in REQUIRED_FILES]
            _run([*scp, *sources, str(staging)], stage='下载本次完整 RGB-D 快照', timeout=8, deadline=deadline)
            missing = [filename for filename in REQUIRED_FILES if
                       (staging/filename).is_symlink() or not (staging/filename).is_file() or
                       (staging/filename).stat().st_size == 0]
            if missing:
                raise RuntimeError('传输结果不完整，缺失或空文件：' + '、'.join(missing))
            try:
                metadata = json.loads((staging/'metadata.json').read_text(encoding='utf-8'),
                    parse_constant=lambda value: (_ for _ in ()).throw(ValueError('非有限数值')))
                if not isinstance(metadata, dict):
                    raise ValueError('metadata 顶层必须是 JSON 对象')
            except (ValueError, UnicodeError) as exc:
                raise RuntimeError(f'快照 metadata.json 无效：{exc}') from exc
            target = snapshots/name
            if target.exists():
                raise RuntimeError(f'本地快照目录已经存在，未覆盖：{target}')
            staging.rename(target)  # Complete four-file snapshot becomes visible atomically.
    except (RuntimeError, OSError) as exc:
        retained = f' 板端本次目录已保留：{remote_root}；未自动重试或清理。' if remote_root else ''
        raise RuntimeError(str(exc) + retained) from exc

    try:
        _run([*ssh, '--', host, shlex.join(['rm', '-rf', '--', remote_root])],
             stage='清理本次相机临时目录', timeout=3, deadline=deadline)
    except RuntimeError as exc:
        # The complete snapshot is usable even if cleanup cannot finish.
        warnings.warn(f'快照已保存到 {target}，但清理失败；板端目录保留 {remote_root}。{exc}', RuntimeWarning)
    return target
