#!/usr/bin/env python3
"""Open the actual workbench with synthetic data and no device dependencies."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from g1_move.conveyor_hardware_demo import DemoObservation, DemoRuntime, DemoWorkbench
from g1_move.conveyor_web import make_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8776)
    args = parser.parse_args()
    workbench = DemoWorkbench()
    server = make_server(DemoRuntime(), args.port, hardware_context=workbench,
                         hardware_observation=DemoObservation(workbench))
    print(f'离线工作台 demo（无设备连接）：http://127.0.0.1:{server.server_port}/hardware', flush=True)
    try:
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
