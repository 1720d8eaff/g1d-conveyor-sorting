#!/usr/bin/env python3
"""Independent RGB-D/Open3D page. Camera capture is the only device operation."""
import argparse
from functools import partial
from pathlib import Path
import sys
import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--ssh-socket', type=Path)
    parser.add_argument('--board', default='unitree@192.168.123.164')
    parser.add_argument('--port', type=int, default=8773)
    parser.add_argument('--green-belt', action='store_true', help='附加绿色带面只读检测，不授权抓取')
    args = parser.parse_args()
    def terminate(signum, frame):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, terminate)
    from g1_move.vision_web import serve
    from g1_move.vision_live import LiveVision
    callback = None
    if args.ssh_socket:
        from g1_move.vision_capture import capture_snapshot
        callback = partial(capture_snapshot, ssh_socket=args.ssh_socket, host=args.board)
    options = {}
    if args.green_belt:
        from g1_move.conveyor_real_camera import process_frame_with_belt
        options['processor'] = process_frame_with_belt
    live = LiveVision(ROOT, args.session.resolve(), ssh_socket=args.ssh_socket, host=args.board, **options)
    serve(ROOT, args.session.resolve(), host='127.0.0.1', port=args.port,
          capture_callback=callback, live_runtime=live)


if __name__ == '__main__':
    main()
