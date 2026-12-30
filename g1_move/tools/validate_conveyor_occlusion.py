#!/usr/bin/env python3
"""One rendered simulation episode, explicitly approving only its first target."""
import argparse
import json
from pathlib import Path

from g1_move.conveyor_visual_sequence import VisualConveyorSequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((root/'config/conveyor_web_preset.json').read_text())
    config.pop('grasp_backend', None)  # Isolate geometric-baseline occlusion from network planning.
    sim = VisualConveyorSequence(root, config)
    trace, transitions, approved = [], [], False
    previous = None
    try:
        for _ in range(2500):
            state = sim.step()
            source = state['perception_gate']['source']
            reason = state['occlusion_prediction']['reason']
            signature = (state['stage'], state['status'], source, reason)
            if state['time_s'] >= 12.:
                trace.append({k: state[k] for k in ('time_s', 'stage', 'status', 'vision',
                    'perception_gate', 'occlusion_prediction', 'target_position_m', 'tcp_position_m',
                    'position_error_m', 'capture', 'terminal_reason')})
            if signature != previous:
                row = dict(time_s=state['time_s'], stage=state['stage'], status=state['status'],
                           source=source, reason=reason)
                transitions.append(row)
                print(json.dumps(row), flush=True)
                previous = signature
                if source == 'prediction' or state['stage'] == 'vision_lost':
                    (args.output/f"camera_{state['time_s']:.2f}_{source}.jpg").write_bytes(sim.vision_frame())
            if state['status'] == 'awaiting_approval':
                if approved:
                    break
                assert state['vision']['track_confirmed'] and not state['perception_gate']['motion_allowed']
                sim.approve_tracking()
                approved = True
            if state['status'] in ('blocked', 'finished') or state['stage'] == 'vision_lost':
                break
        (args.output/'result.json').write_text(json.dumps(dict(state=state, transitions=transitions,
            prediction_ticks=sum(s['perception_gate']['source']=='prediction' for s in trace),
            scope='Rendered simulation; one explicit test approval; no physical robot validation'), indent=2))
        (args.output/'trace.json').write_text(json.dumps(trace, indent=2))
        if sim.vision_frame():
            (args.output/'camera_final.jpg').write_bytes(sim.vision_frame())
        assert approved, 'No visually confirmed target reached approval'
        assert state['hardware_enabled'] is False
    finally:
        sim.close()


if __name__ == '__main__':
    main()
