#!/usr/bin/env python3
"""Print read-only precision reports from saved conveyor runs.

Example:
  .venv/bin/python tools/report_conveyor_precision.py RUN_A RUN_B --format text
  .venv/bin/python tools/report_conveyor_precision.py RUN_A --outcomes labels.json > report.json

Labels: {"run_basename": "success", "other_run": {"outcome": "failure",
"attempt_id": "observation_0002/motion", "note": "user observed hand behind cube"}}.
Multiple CLOSE attempts require an attempt_id or a run/attempt_id annotation key.
No log, calibration, experiment record, or device is modified by this command.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from g1_move.conveyor_precision_report import compare_runs, format_text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+', help='Saved run directories or event JSONL files')
    parser.add_argument('--outcomes', type=Path, help='Explicit user outcome labels; no labels are inferred')
    parser.add_argument('--format', choices=('json', 'text'), default='json')
    args = parser.parse_args(argv)
    try:
        outcomes = json.loads(args.outcomes.read_text(encoding='utf-8')) if args.outcomes else None
        report = compare_runs(args.runs, outcomes)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(format_text(report) if args.format == 'text' else
          json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
