#!/usr/bin/env python3
"""Create an unverified mapping from existing paired records; no hardware I/O."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graspnet_offline.tcp_calibration import main

if __name__ == '__main__':
    raise SystemExit(main())
