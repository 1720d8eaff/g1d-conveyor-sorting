#!/usr/bin/env python3
"""Offline TCP field preparation and record inspection; no ROS or hardware access."""
import argparse
import html
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cube_grasp.tcp_review import prepare, inspect
from cube_grasp.calibration_review import write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--color', default='yellow')
    prep.add_argument('--output-dir', type=Path, required=True)
    review = sub.add_parser('inspect')
    review.add_argument('--template', type=Path, required=True)
    review.add_argument('--observation', type=Path)
    review.add_argument('--robot-model-sha256')
    review.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'prepare':
        report = prepare(ROOT, args.output_dir, args.color)
    else:
        report = inspect(ROOT, args.template, args.observation, args.robot_model_sha256)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write(args.output_dir/'inspection.json', report)
        text = (args.output_dir/'inspection.json').read_text()
        (args.output_dir/'report.html').write_text('<!doctype html><meta charset="utf-8"><h1>方块 TCP 模板检查（只读）</h1>'
                                                 '<pre style="white-space:pre-wrap">'+html.escape(text)+'</pre>')
    print('OUTPUT_DIR='+str(args.output_dir.resolve()))
    print('BLOCKERS='+str(report['blockers']))
    return 2 if args.command == 'inspect' and report['blockers'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
