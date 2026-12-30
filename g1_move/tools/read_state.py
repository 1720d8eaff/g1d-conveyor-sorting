#!/usr/bin/env python3
"""Explicit read-only raw measured-state check; never publishes commands."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from g1_move.ros_gateway import SSHMeasuredState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, help="explicit SSH host/user@host")
    parser.add_argument("--board-python", default="python3")
    args = parser.parse_args()
    source = SSHMeasuredState(args.board, args.board_python)
    try:
        print(json.dumps(source.get_state(), ensure_ascii=False, indent=2, allow_nan=False))
    finally:
        source.close()


if __name__ == "__main__":
    main()
