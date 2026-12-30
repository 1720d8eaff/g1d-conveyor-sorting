#!/usr/bin/env python3
"""Press q on the laptop to capture D435 RGB-D snapshots into a local folder."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

if __package__:
    from .capture_d435_snapshot import single_key_input
else:
    from capture_d435_snapshot import single_key_input


REQUIRED_FILES = ("color.png", "depth_raw.png", "depth_preview.png", "metadata.json")
BOARD_PYTHON = "/home/unitree/miniconda3/envs/tv_jetson/bin/python3"
REMOTE_ROOT_PATTERN = re.compile(r"/tmp/g1d-photo-[A-Za-z0-9]+\Z")


def copy_snapshot(host, remote_dir, output_root, scp_options=()):
    """Publish a remote snapshot only after all expected files arrive."""
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    name = Path(remote_dir).name
    with tempfile.TemporaryDirectory(prefix=".d435-transfer-", dir=output_root) as temporary:
        staging = Path(temporary)
        subprocess.run(
            ["scp", *scp_options, "-r", f"{host}:{remote_dir}", str(staging)],
            check=True,
        )
        snapshot = staging / name
        if not all((snapshot / filename).is_file() and
                   (snapshot / filename).stat().st_size > 0 for filename in REQUIRED_FILES):
            raise RuntimeError(f"incomplete remote snapshot: {remote_dir}")
        try:
            json.loads((snapshot / "metadata.json").read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise RuntimeError(f"invalid snapshot metadata: {remote_dir}") from exc
        target = output_root / name
        if target.exists():
            raise FileExistsError(f"local snapshot already exists: {target}")
        snapshot.rename(target)
    return target


def collect_photos(host, output_root, keys=None):
    """Use one SSH login for repeated board captures and laptop downloads."""
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    local_script = Path(__file__).with_name("capture_d435_snapshot.py")
    with tempfile.TemporaryDirectory(prefix="g1d-photo-ssh-") as ssh_temp:
        ssh_options = [
            "-o", f"ControlPath={Path(ssh_temp) / 'socket'}",
            "-o", "ControlMaster=auto",
            "-o", "ControlPersist=600",
            "-o", "ConnectTimeout=8",
        ]
        remote_root = None
        keep_remote = False
        try:
            result = subprocess.run(
                ["ssh", *ssh_options, host, "mktemp -d /tmp/g1d-photo-XXXXXXXX"],
                check=True, capture_output=True, text=True,
            )
            remote_root = result.stdout.strip()
            if not REMOTE_ROOT_PATTERN.fullmatch(remote_root):
                raise RuntimeError(f"unexpected remote temporary path: {remote_root!r}")
            remote_script = f"{remote_root}/capture_d435_snapshot.py"
            subprocess.run(
                ["scp", *ssh_options, str(local_script), f"{host}:{remote_script}"],
                check=True,
            )
            print(f"相机终端已就绪，照片将保存到 {output_root}。按 q 拍照，按 w 退出。", flush=True)

            def process_keys(input_keys):
                nonlocal keep_remote
                for number, raw_key in enumerate(input_keys, 1):
                    key = raw_key.lower()
                    if key == b"w" or not key:
                        break
                    if key != b"q":
                        continue
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    remote_dir = f"{remote_root}/d435_{stamp}_{number:03d}"
                    command = (
                        f"{shlex.quote(BOARD_PYTHON)} {shlex.quote(remote_script)} "
                        f"--output-dir {shlex.quote(remote_dir)}"
                    )
                    try:
                        subprocess.run(
                            ["ssh", *ssh_options, host, command],
                            check=True, capture_output=True, text=True,
                        )
                        saved = copy_snapshot(host, remote_dir, output_root, ssh_options)
                        print(f"SNAPSHOT_DIR={saved}", flush=True)
                    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                            print(exc.stderr.strip(), file=sys.stderr, flush=True)
                        if (output_root / Path(remote_dir).name).exists():
                            print(f"拍照未完成：{exc}", file=sys.stderr, flush=True)
                        else:
                            keep_remote = True
                            print(f"拍照或传输失败：{exc}；板载临时目录保留在 {remote_root}",
                                  file=sys.stderr, flush=True)
                print("已退出拍照。", flush=True)

            if keys is None:
                with single_key_input() as fd:
                    process_keys(iter(lambda: os.read(fd, 1), b""))
            else:
                process_keys(keys)
        finally:
            if remote_root and not keep_remote:
                subprocess.run(
                    ["ssh", *ssh_options, host, f"rm -rf -- {shlex.quote(remote_root)}"],
                    check=False, capture_output=True, text=True,
                )
            subprocess.run(
                ["ssh", *ssh_options, "-O", "exit", host],
                check=False, capture_output=True, text=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/home/user/photo"),
                        help="local laptop directory (default: /home/user/photo)")
    parser.add_argument("--host", default="unitree@192.168.123.164",
                        help="board SSH login")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("interactive q/w capture requires a terminal")
    try:
        collect_photos(args.host, args.output_dir)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"无法启动拍照：{exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
