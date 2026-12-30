#!/usr/bin/env python3
"""Run a real grasp network and one explicitly test-approved simulated episode."""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np

from g1_move.conveyor_network_sequence import NetworkConveyorSequence


class RecordedNetworkResult:
    """Offline-only replay; reuse a real network output only for identical input."""
    def __init__(self, result_file):
        self.path = Path(result_file)
        self.result = json.loads(self.path.read_text())
        self.submitted = False

    def submit(self, **capture):
        if self.submitted:
            raise ValueError('Recorded job can only be submitted once')
        observation = capture.pop('observation')
        capture.pop('frame_id')
        with np.load(self.path.parent/'capture.npz', allow_pickle=False) as expected:
            for key, value in capture.items():
                if not np.array_equal(np.asarray(value), expected[key]):
                    raise ValueError(f'Replay input differs from the original {key}; cannot reuse network result')
        if observation != self.result['observation']:
            raise ValueError('Replay visual observation differs from the recorded network input')
        self.submitted = True
        return True

    def poll(self):
        return dict(state='ready' if self.submitted else 'idle', stage='recorded_input_verified',
                    output_dir=str(self.path.parent), result_file=str(self.path),
                    result=copy.deepcopy(self.result), wall_elapsed_s=0.)

    def close(self):
        pass


class RecordedLateralSample:
    """Inject a saved environment draw; never exposed to the controller."""
    def __init__(self, value):
        self.value = float(value)

    def uniform(self, lower, upper):
        if not lower <= self.value <= upper:
            raise ValueError('Recorded lateral sample is outside the current spawn policy')
        return self.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=['anygrasp', 'graspnet'], default='anygrasp')
    parser.add_argument('--speed', type=float)
    parser.add_argument('--shoulder-gap-m', type=float, help='Offline station geometry: shoulder to near belt edge')
    parser.add_argument('--column-raise-m', type=float, help='Offline column lift above its base pose')
    parser.add_argument('--fixed-lateral-offset-m', type=float,
                        help='Reproduce one environmental draw; never exposed to the visual controller')
    parser.add_argument('--network-screen-only', action='store_true',
                        help='Stop after real network, hand-profile and static scene screening; no action approval')
    parser.add_argument('--arrival-delay-s', type=float, help='Earliest environmental spawn time, still gated by completed preparation')
    parser.add_argument('--spawn-mode', choices=['random_left', 'fixed_legacy'])
    parser.add_argument('--sensor-profile', choices=['ideal', 'stereo_mild', 'reflection_stress'])
    parser.add_argument('--environment-seed', type=int, help='Environment-only reproducible test seed; never planner input')
    parser.add_argument('--sensor-seed', type=int, help='Sensor-only reproducible test seed')
    parser.add_argument('--perception-only', action='store_true', help='Stop at visual confirmation without running a network or approving')
    parser.add_argument('--replay-report', type=Path, help='Replay a saved episode environment and exact-input-verified real network result; no new inference')
    parser.add_argument('--save-tracking-frames', action='store_true')
    parser.add_argument('--wall-timeout', type=float, default=900.)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((root/'config/conveyor_web_preset.json').read_text())
    config['grasp_backend'] = args.backend
    if args.perception_only:
        config['grasp_backend'] = 'geometric'
    for key in ('spawn_mode', 'sensor_profile'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.speed is not None:
        config['belt_speed_m_s'] = args.speed
    if args.shoulder_gap_m is not None:
        config['shoulder_gap_m'] = args.shoulder_gap_m
    if args.column_raise_m is not None:
        config['column_raise_m'] = args.column_raise_m
    if args.arrival_delay_s is not None:
        config['arrival_delay_s'] = args.arrival_delay_s
    replay_state = None
    sequence_options = {}
    if args.replay_report:
        if args.perception_only or any(getattr(args, key) is not None for key in
                ('speed', 'shoulder_gap_m', 'column_raise_m', 'fixed_lateral_offset_m',
                 'arrival_delay_s', 'spawn_mode', 'sensor_profile', 'environment_seed', 'sensor_seed')):
            parser.error('Replay uses recorded conditions and cannot be combined with overrides')
        replay_state = json.loads(args.replay_report.read_text())['current_state']
        config = dict(replay_state['config'])
        config['automatic_spawn'] = False
        path = replay_state['network_grasp']['result_file']
        sequence_options['inference_factory'] = lambda *a, **kw: RecordedNetworkResult(path)
    sim = NetworkConveyorSequence(root, config, **sequence_options)
    if args.fixed_lateral_offset_m is not None:
        if args.environment_seed is not None:
            parser.error('Use either a fixed lateral offset or an environment seed')
        sim._spawn_sampler._rng = RecordedLateralSample(
            args.fixed_lateral_offset_m-config['lane_offset_m'])
    if replay_state is not None:
        placement = replay_state['environment']['actual_spawn']
        sim._spawn_sampler._rng = RecordedLateralSample(placement['lateral_offset_m']-config['lane_offset_m'])
        sim.vision._depth_sensor.reset(seed=replay_state['vision']['sensor']['seed'])
    if args.environment_seed is not None:
        sim._spawn_sampler.reset(seed=args.environment_seed)
    if args.sensor_seed is not None:
        sim.vision._depth_sensor.reset(seed=args.sensor_seed)
    trace, transitions, approvals = [], [], 0
    captured_cloud = False
    last_saved_stamp = None
    if args.save_tracking_frames:
        (args.output/'rgbd').mkdir(exist_ok=True)
    started, reported, signature = time.monotonic(), 0., None
    state = sim.snapshot()
    try:
        while time.monotonic()-started < args.wall_timeout:
            waiting = state['status'] == 'awaiting_grasp'
            state = sim.step()
            if (replay_state is not None and not sim._spawned
                    and state['time_s']+1e-9 >= replay_state['environment']['spawn_time_s']):
                state = sim.spawn_object()
            if args.save_tracking_frames and sim._spawned:
                frame = sim.vision.raw_capture()
                if frame and frame['capture_time_s'] != last_saved_stamp:
                    last_saved_stamp = frame['capture_time_s']
                    np.savez_compressed(args.output/'rgbd'/f'{last_saved_stamp:.2f}.npz', **frame)
            current = (state['stage'], state['status'], state['perception_gate']['source'])
            if not waiting:
                trace.append({key: state[key] for key in (
                    'time_s', 'stage', 'status', 'vision', 'perception_gate',
                    'occlusion_prediction', 'target_position_m', 'tcp_position_m',
                    'position_error_m', 'orientation_error_deg', 'capture', 'terminal_reason',
                    'environment', 'collision', 'hand_physics', 'saturation', 'joint_positions'
                ) if key in state})
            if current != signature or time.monotonic()-reported > 20.:
                row = dict(time_s=state['time_s'], stage=state['stage'], status=state['status'],
                    source=current[2], position_error_m=state.get('position_error_m'),
                    captured=state['capture']['captured'],
                    network_status=state['network_grasp']['status'],
                    worker_stage=state['network_grasp'].get('worker_stage'),
                    wall_elapsed_s=round(time.monotonic()-started, 2))
                transitions.append(row)
                print(json.dumps(row), flush=True)
                (args.output/'latest.json').write_text(json.dumps(state, indent=2))
                if current != signature and sim.vision_frame():
                    (args.output/f"camera_{state['time_s']:.2f}_{state['stage']}.jpg").write_bytes(sim.vision_frame())
                signature, reported = current, time.monotonic()
            if state['status'] == 'awaiting_grasp':
                time.sleep(.03)
            if state['status'] in ('awaiting_grasp', 'awaiting_approval') and not captured_cloud:
                captured_cloud = True
                np.savez_compressed(args.output/'sensor_frame.npz', **sim.vision.raw_capture())
                (args.output/'algorithm_view.json').write_text(json.dumps(sim.algorithm_view(), indent=2))
            if state['status'] == 'awaiting_approval':
                if args.perception_only or args.network_screen_only:
                    break
                approvals += 1
                assert approvals == 1
                assert state['network_grasp']['status'] == 'ready'
                assert state['approval']['pending'] and not state['approval']['approved']
                (args.output/'before_approval.json').write_text(json.dumps(state, indent=2))
                # This approval belongs only to this offline validation, never the web session.
                state = sim.approve_tracking()
            if state['status'] in ('blocked', 'finished'):
                break
        result = dict(state=state, transitions=transitions, approvals=approvals,
                      success=(bool(state['vision']['track_confirmed']) if args.perception_only
                               else state['status'] == 'awaiting_approval' and state['network_grasp']['status'] == 'ready'
                               if args.network_screen_only else state['terminal_reason'] == 'lifted_contact'),
                      wall_elapsed_s=time.monotonic()-started,
                      conditions=dict(perception_only=args.perception_only,
                                      network_screen_only=args.network_screen_only,
                                      fixed_lateral_offset_m=args.fixed_lateral_offset_m,
                                      environment_test_seed=args.environment_seed,
                                      sensor_test_seed=args.sensor_seed, config=config,
                                      replay_report=str(args.replay_report) if args.replay_report else None,
                                      network_inference_replayed=replay_state is not None),
                      scope=('Rendered perception only; no network inference, tracking approval or hardware'
                             if args.perception_only else
                             'Real network profile and static scene screening only; no tracking approval or hardware'
                             if args.network_screen_only else
                             'Exact-input-verified saved real network result with current simulation; no new inference or hardware'
                             if replay_state is not None else
                             'Actual network inference and rendered/contact simulation only; no hardware'))
        (args.output/'result.json').write_text(json.dumps(result, indent=2))
        (args.output/'trace.json').write_text(json.dumps(trace, indent=2))
        (args.output/'events.json').write_text(json.dumps(sim.events, indent=2))
        if sim.vision_frame():
            (args.output/'camera_final.jpg').write_bytes(sim.vision_frame())
        print(json.dumps(dict(approvals=approvals, outcome=state['terminal_reason'],
                              captured=state['capture']['captured'],
                              lift_height_m=state['capture']['lift_height_m'],
                              block_reason=state['block_reason'],
                              network_status=state['network_grasp']['status'],
                              selected_candidate=state['network_grasp']['selected_candidate_id'],
                              evidence=str(args.output/'result.json'))), flush=True)
        assert state['hardware_enabled'] is False
        if args.perception_only:
            assert result['success'] and state['status'] == 'awaiting_approval'
            assert approvals == 0 and not state['approval']['approved']
            return
        if args.network_screen_only:
            assert approvals == 0 and not state['approval']['approved']
            assert result['success'], f"Network screen not passed: {state['terminal_reason']}"
            return
        assert result['success'], f"Network contact lift not verified: {state['terminal_reason']}"
        assert state['capture']['captured'] and state['capture']['lift_completed']
        assert .049 <= state['capture']['lift_height_m'] <= .051
        assert state['capture']['object_attachment'] is False
    finally:
        sim.close()


if __name__ == '__main__':
    main()
