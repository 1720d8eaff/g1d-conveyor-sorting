#!/usr/bin/env python3
"""One offline camera-gated episode per process; save images and gate evidence."""
import argparse
import json
from pathlib import Path

from g1_move.conveyor_visual_sequence import VisualConveyorSequence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--side', choices=['left', 'right'], default='left')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--approve', action='store_true', help='Approve the simulated second step after camera confirmation')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    sim = VisualConveyorSequence(root, dict(profile='geometric', motion_speed_scale=5,
        belt_speed_m_s=.15, observation_side=args.side, direction=1 if args.side == 'left' else -1))
    history, previous, approved_at = [], None, None
    try:
        for _ in range(3000):
            state = sim.step()
            if state['stage'] != previous:
                row = {key: state[key] for key in ['time_s', 'stage', 'status', 'waist_angle_rad', 'terminal_reason']}
                history.append(row)
                print(json.dumps(row), flush=True)
                previous = state['stage']
            if state['status'] == 'awaiting_approval':
                (args.output/'camera_confirmed.jpg').write_bytes(sim.vision_frame())
                (args.output/'camera_confirmed.json').write_text(json.dumps(state, indent=2))
                if not args.approve or approved_at is not None:
                    break
                assert state['vision']['track_confirmed'] and not state['perception_gate']['motion_allowed']
                approved_at = state['time_s']
                sim.approve_tracking()
            if state['status'] in ('blocked', 'finished'):
                break
            if approved_at is not None and state['time_s'] >= approved_at+2.:
                break
        (args.output/'result.json').write_text(json.dumps(dict(state=state, history=history), indent=2))
        if sim.vision_frame():
            (args.output/'camera_final.jpg').write_bytes(sim.vision_frame())
        print(json.dumps({'status': state['status'], 'stage': state['stage'],
            'confirmed': state['vision']['track_confirmed'], 'approved_at_s': approved_at,
            'hardware_enabled': state['hardware_enabled']}), flush=True)
        if approved_at is None and not (not args.approve and state['status'] == 'awaiting_approval'):
            raise SystemExit('Camera confirmation was not reached')
    finally:
        sim.close()


if __name__ == '__main__':
    main()
