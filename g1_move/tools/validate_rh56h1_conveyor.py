"""Reproducible, isolated H1 contact episode. Never connects to hardware/web state.

Run with the existing MuJoCo Python and PYTHONPATH=src. Approval here applies
only to the new in-process test instance, never the user's running web episode.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from g1_move.conveyor_contact_sequence import ContactConveyorSequence
from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speed-cm-s', type=float, default=4.)
    parser.add_argument('--motion-speed-scale', type=int, choices=(1,3,5), default=1)
    parser.add_argument('--profile', choices=('constrained','geometric'), default='constrained')
    parser.add_argument('--approve-offline-tracking', action='store_true', required=True)
    parser.add_argument('--output-stem', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / 'runs' / args.output_stem
    output.mkdir(parents=True, exist_ok=False)
    sim = ContactConveyorSequence(root, {'belt_speed_m_s':args.speed_cm_s/100.,
        'motion_speed_scale':args.motion_speed_scale,'profile':args.profile})
    start = time.monotonic()
    state = sim.snapshot()
    snapshots = {'initial':state}
    right = {n:state['joint_positions'][n] for n in RIGHT_JOINTS}
    trace, previous_stage = [], None
    maxima = {'arm_speed_rad_s':0., 'waist_speed_rad_s':0.}
    checks = dict(approval_gate=False, right_arm_frozen=True, speed_limits=True,
                  free_cube=True, finite_state=True, contact_required=True)
    try:
        for tick in range(state['max_episode_steps']+1):
            before = state
            state = sim.step()
            joints = state['joint_positions']
            arm_speed = max(abs(joints[n]-before['joint_positions'][n])/.01 for n in LEFT_JOINTS)
            waist_speed = abs(state['waist_angle_rad']-before['waist_angle_rad'])/.01
            maxima['arm_speed_rad_s'] = max(maxima['arm_speed_rad_s'], arm_speed)
            maxima['waist_speed_rad_s'] = max(maxima['waist_speed_rad_s'], waist_speed)
            preparing = before['stage'] in ('natural','preparing','awaiting_approval')
            arm_cap = state['limits']['preparation_arm_speed_rad_s'] if preparing else state['limits']['arm_speed_rad_s']
            waist_cap = 0. if preparing else state['limits']['waist_speed_rad_s']
            assert arm_speed <= arm_cap+1e-7 and waist_speed <= waist_cap+1e-7
            assert all(abs(joints[n]-q) < 1e-12 for n,q in right.items())
            assert np.isfinite(list(joints.values())).all()
            assert np.isfinite(state['cube_position_m']).all()
            assert state['hand_physics']['actuator_count'] == 6
            assert state['hand_physics']['model_joint_count'] == 10
            assert not state['hand_physics']['object_welded']
            if state['stage'] == 'awaiting_approval':
                assert sim.step() == state
                assert state['tracking_time_s'] == 0. and not state['approval']['approved']
                assert state['cube_visible']
                snapshots['awaiting_approval'] = state
                checks['approval_gate'] = True
                state = sim.approve_tracking()
            if state['capture']['captured'] and 'capture' not in snapshots:
                assert state['hand_interface']['feedback_fresh']
                assert state['hand_physics']['opposing_contact']
                assert state['hand_physics']['details']['contact_hold_ready']
                snapshots['capture'] = state
            if state['stage'] != previous_stage:
                print(json.dumps({k:state[k] for k in
                      ('stage','status','time_s','tracking_time_s','terminal_reason')},ensure_ascii=False),flush=True)
                previous_stage = state['stage']
            if tick % 10 == 0 or state['status'] in ('finished','blocked'):
                row = {k:state[k] for k in ('time_s','tracking_time_s','stage','status','terminal_reason',
                    'cube_position_m','tcp_position_m','position_error_m','waist_angle_rad')}
                row['hand_interface'] = {k:v for k,v in state['hand_interface'].items() if k not in ('packets','commands')}
                row['hand_physics'] = {k:v for k,v in state['hand_physics'].items() if k != 'details'}
                row['lift_height_m'] = state['capture']['lift_height_m']
                trace.append(row)
            if state['status'] in ('finished','blocked'):
                break
        assert state['status'] in ('finished','blocked'), 'Episode did not terminate'
        if state['terminal_reason'] == 'lifted_contact':
            assert state['capture']['lift_completed']
            assert state['hand_physics']['opposing_contact']
            assert state['capture']['lift_height_m'] >= .049
        snapshots['final'] = state
        report = dict(snapshots=snapshots,trace=trace,checks=checks,maxima=maxima,
            wall_s=time.monotonic()-start,physical_grasp_verified=False,
            configuration={name:json.loads((root/'config'/name).read_text()) for name in
                           ('rh56h1_sim_profile.json','rh56h1_physics.json','rh56h1_grasp_control.json')})
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        (output/'final.jpg').write_bytes(sim.render(dict(lookat=state['cube_position_m'],distance=.5,azimuth=135.,elevation=-20.)))
        print(json.dumps(dict(outcome=state['terminal_reason'],lift_height_m=state['capture']['lift_height_m'],
            capture_time_s=state['capture']['capture_tracking_time_s'],tracking_time_s=state['tracking_time_s'],
            checks=checks,maxima=maxima,wall_s=report['wall_s'],report=str(output/'report.json')),ensure_ascii=False),flush=True)
    finally:
        sim.close()


if __name__ == '__main__':
    main()
