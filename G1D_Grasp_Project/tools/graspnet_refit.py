#!/usr/bin/env python3
"""Offline geometry-refit command."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graspnet_offline.refit import main
if __name__ == '__main__':
    raise SystemExit(main())
