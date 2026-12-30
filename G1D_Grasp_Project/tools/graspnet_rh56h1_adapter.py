#!/usr/bin/env python3
"""Offline candidate adapter. Does not import ROS or connect to hardware."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graspnet_offline.rh56h1_adapter import main
if __name__ == '__main__':
    raise SystemExit(main())
