#!/usr/bin/env python3
"""Render one complete camera-driven second step with one test approval."""
import argparse
import json
from pathlib import Path

import numpy as np

from g1_move.conveyor_visual_sequence import VisualConveyorSequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--capture-rgbd', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((root/'config/conveyor_web_preset.json').read_text())
    config.pop('grasp_backend', None)  # This legacy validator covers the geometric baseline.
    sim = VisualConveyorSequence(root, config)
    if args.capture_rgbd:
        original_render = sim.vision._render
        frames = args.output/'rgbd'
        frames.mkdir(exist_ok=True)

        def record_camera():
            rgb, depth = original_render()
            if 12. <= sim.time_s <= 20.:
                camera_id = sim.vision.camera_id
                np.savez_compressed(frames/f'{sim.time_s:.2f}.npz', rgb=rgb, depth=depth,
                    camera_position=sim.data.cam_xpos[camera_id].copy(),
                    camera_rotation=sim.data.cam_xmat[camera_id].reshape(3, 3).copy(),
                    fovy_deg=sim.model.cam_fovy[camera_id])
            return rgb, depth

        sim.vision._render = record_camera
    trace, transitions, approvals = [], [], 0
    previous = None
    try:
        for _ in range(sim.max_episode_steps+2):
            state = sim.step()
            source = state['perception_gate']['source']
            signature = (state['stage'], state['status'], source,
                         state['occlusion_prediction']['reason'])
            if state['time_s'] >= 12.:
                trace.append({k: state[k] for k in (
                    'time_s', 'stage', 'status', 'vision', 'perception_gate',
                    'occlusion_prediction', 'target_position_m', 'tcp_position_m',
                    'position_error_m', 'capture', 'terminal_reason', 'environment',
                    'collision', 'hand_physics', 'saturation', 'joint_positions') if k in state})
            if signature != previous:
                row = dict(time_s=state['time_s'], stage=state['stage'],
                           status=state['status'], source=source,
                           reason=signature[3], captured=state['capture']['captured'])
                transitions.append(row)
                print(json.dumps(row), flush=True)
                previous = signature
                frame = sim.vision_frame()
                if frame and (source in ('prediction', 'contact_feedback')
                              or state['stage'] == 'vision_lost'):
                    (args.output/f"camera_{state['time_s']:.2f}_{source}.jpg").write_bytes(frame)
            if state['status'] == 'awaiting_approval':
                approvals += 1
                if approvals != 1:
                    break
                assert state['vision']['track_confirmed']
                assert not state['perception_gate']['motion_allowed']
                sim.approve_tracking()
            if state['status'] in ('blocked', 'finished'):
                break
        result = dict(state=state, transitions=transitions, approvals=approvals,
                      success=state['terminal_reason'] == 'lifted_contact',
                      prediction_ticks=sum(s['perception_gate']['source']=='prediction' for s in trace),
                      scope='Rendered simulation only; no physical robot validation')
        (args.output/'result.json').write_text(json.dumps(result, indent=2))
        (args.output/'trace.json').write_text(json.dumps(trace, indent=2))
        (args.output/'events.json').write_text(json.dumps(sim.events, indent=2))
        if sim.vision_frame():
            (args.output/'camera_final.jpg').write_bytes(sim.vision_frame())
        print(json.dumps(dict(approvals=approvals, outcome=state['terminal_reason'],
                              capture=state['capture'], block_reason=state['block_reason'])), flush=True)
        assert approvals == 1, 'The complete second step must require exactly one approval'
        assert state['hardware_enabled'] is False
        assert result['success'], f"Complete lift was not verified: {state['terminal_reason']}"
        assert state['capture']['captured'] and state['capture']['lift_completed']
        assert .049 <= state['capture']['lift_height_m'] <= .051
        assert state['capture']['object_attachment'] is False
    finally:
        sim.close()


if __name__ == '__main__':
    main()
