#!/usr/bin/env python3
"""Entry point for file-only GraspNet evaluation; no ROS/robot imports."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graspnet_offline.evaluate import main

if __name__ == "__main__":
    raise SystemExit(main())
