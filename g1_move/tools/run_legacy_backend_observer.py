#!/usr/bin/env python3
"""Launch the original backend with same-instance HTTP observation and stop.

Requires G1D_ENABLE_BOUNDED_ENDPOINT_FEEDBACK=1 in the explicit launch shell.
Use the predecessor ROS environment; do not also run trajectory_backend.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from g1_move.legacy_backend_observer import main

if __name__ == '__main__':
    main()
