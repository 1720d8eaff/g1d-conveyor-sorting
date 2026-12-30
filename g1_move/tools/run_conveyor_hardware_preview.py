#!/usr/bin/env python3
"""Yesterday's rehearsal and the independent real two-step experiment.

The recovered baseline is loaded for /simulation; /hardware uses only the
original real trajectory controller through explicit authenticated actions.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8775)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--resume-prepared', type=Path,
                        help='Read-only restore of a specific still-held prepared run; never replays motion')
    parser.add_argument('--grasp-execution', choices=('predictive_topdown', 'continuous_tracking', 'legacy_planned'),
                        default=None, help='Second-step controller; default predictive_topdown from hardware config')
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    manifest = json.loads((baseline / 'manifest.json').read_text())
    if not manifest:
        raise ValueError('缺少基线恢复记录')
    source = baseline / 'src/g1_move/conveyor_sim.py'
    name = 'g1_move.conveyor_sim'
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    config = json.loads((baseline / 'config/conveyor_web_preset.json').read_text())
    from g1_move.conveyor_hardware_context import create_hardware_context
    from g1_move.conveyor_web import serve
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    print(f'昨天基线：{baseline}；/simulation 仿真；/hardware 真实两步操作与独立停止。', flush=True)
    serve(ROOT, args.port, config, hardware_context=create_hardware_context(ROOT, enable_execution=True,
        grasp_execution_mode=args.grasp_execution, baseline_config=config, baseline_source=str(baseline),
        **({'resume_prepared': args.resume_prepared.resolve()} if args.resume_prepared is not None else {})))


if __name__ == '__main__':
    main()
