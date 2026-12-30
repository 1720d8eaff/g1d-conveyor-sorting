#!/usr/bin/env python3
"""Run the device-free saved-snapshot preflight with the project interpreter."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from g1_move.field_preflight import main

if __name__ == '__main__':
    raise SystemExit(main())
