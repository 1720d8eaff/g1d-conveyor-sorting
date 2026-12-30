#!/usr/bin/env python3
"""Explicitly approved offline trial; does not control/approve any web session."""
import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
from g1_move.conveyor_sequence import ConveyorSequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-stem', default='conveyor_sequence_verified_default')
    parser.add_argument('--approve-offline-tracking', action='store_true', required=True,
                        help='Explicit approval for this isolated offline experiment only')
    args = parser.parse_args()
    root = args.root.resolve()
    sim = ConveyorSequence(root)
    out = root/'runs'
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    before = sim.snapshot()
    initial = copy.deepcopy(before)
    right = {n:q for n,q in before['joint_positions'].items() if n.startswith('right_')}
    peak_speed = {n:0. for n in before['joint_positions']}
    right_change = 0.
    waist_range = [before['waist_angle_rad'],before['waist_angle_rad']]
    snapshots = {'natural':initial}
    rendered = {}
    trace_columns = ['time_s','tracking_time_s','stage','position_error_m','orientation_error_deg',
                     'waist_angle_rad','desired_waist_angle_rad','cube_z_m','captured','lift_height_m','status',
                     'hand_close_fraction','hand_phase']
    trace = []
    mesh_minimum = math.inf
    clearance_evidence_count = 0
    capture_step_cube_delta = None
    try:
        natural_image = out/(args.output_stem+'_natural.jpg')
        natural_image.write_bytes(sim.render())
        rendered['natural'] = str(natural_image)
        for _ in range(before['max_episode_steps']):
            state = sim.step()
            dt = state['time_s']-before['time_s']
            if dt>0.:
                for name,value in state['joint_positions'].items():
                    speed = abs(value-before['joint_positions'][name])/dt
                    peak_speed[name] = max(peak_speed[name],speed)
                    preparing = before['stage'] in ('natural','preparing','awaiting_approval')
                    limit = ((0. if preparing else state['limits']['waist_speed_rad_s']) if name=='torso_Joint' else
                             float(np.ptp(sim.model.joint(name).range))/.5 if name in sim.hand_model.joint_names else
                             state['limits']['preparation_arm_speed_rad_s'] if preparing else state['limits']['arm_speed_rad_s'])
                    assert speed <= limit+1e-8,(name,speed)
            right_change = max(right_change,max(abs(state['joint_positions'][n]-q) for n,q in right.items()))
            assert right_change == 0., 'Right arm must remain joint-fixed'
            waist_range = [min(waist_range[0],state['waist_angle_rad']),max(waist_range[1],state['waist_angle_rad'])]
            for item in state['collision'].get('narrowphase',{}).get('evidence',[]):
                distance = item.get('minimum_distance_m')
                if distance is not None:
                    mesh_minimum = min(mesh_minimum,distance)
                    clearance_evidence_count += 1
            trace.append([state[k] for k in trace_columns[:7]] + [state['cube_position_m'][2],
                state['capture']['captured'],state['capture']['lift_height_m'],state['status'],
                state.get('hand',{}).get('close_fraction'), state.get('hand',{}).get('phase')])
            if state.get('hand',{}).get('close_fraction',0.) >= .5 and 'closing' not in snapshots:
                snapshots['closing'] = copy.deepcopy(state)
                image = out/(args.output_stem+'_closing_hand.jpg')
                image.write_bytes(sim.render({'lookat':state['cube_position_m'], 'distance':.45, 'azimuth':135., 'elevation':-20.}))
                rendered['closing_hand'] = str(image)
            if state['status']=='awaiting_approval':
                snapshots['awaiting_approval'] = copy.deepcopy(state)
                image = out/(args.output_stem+'_awaiting_approval.jpg')
                image.write_bytes(sim.render());rendered['awaiting_approval']=str(image)
                frozen = sim.step()
                assert frozen==state,'Approval wait must freeze the complete model'
                state = sim.approve_tracking()
                snapshots['approved'] = copy.deepcopy(state)
            if state['capture']['captured'] and 'captured' not in snapshots:
                snapshots['captured'] = copy.deepcopy(state)
                capture_step_cube_delta = float(np.linalg.norm(np.asarray(state['cube_position_m'])-before['cube_position_m']))
                assert capture_step_cube_delta <= state['config']['belt_speed_m_s']*.01+1e-8,'Capture must not snap the object'
                image = out/(args.output_stem+'_captured.jpg')
                image.write_bytes(sim.render());rendered['captured']=str(image)
                image = out/(args.output_stem+'_captured_hand.jpg')
                image.write_bytes(sim.render({'lookat':state['cube_position_m'], 'distance':.45, 'azimuth':135., 'elevation':-20.}))
                rendered['captured_hand'] = str(image)
            before = state
            if state['status'] in ('finished','blocked'):
                break
        snapshots['final'] = copy.deepcopy(state)
        image = out/(args.output_stem+'_final.jpg')
        image.write_bytes(sim.render({'lookat':[.1,0.,.63], 'distance':2.65, 'azimuth':135., 'elevation':-14.}));rendered['final']=str(image)
        image = out/(args.output_stem+'_final_hand.jpg')
        image.write_bytes(sim.render({'lookat':state['cube_position_m'], 'distance':.45, 'azimuth':135., 'elevation':-20.}));rendered['final_hand']=str(image)
        checks = dict(right_max_joint_change_rad=right_change,
            peak_speed_by_joint_rad_s=peak_speed, waist_angle_range_rad=waist_range,
            all_speed_limits_respected=True,
            capture_step_cube_displacement_m=capture_step_cube_delta,
            minimum_reported_clearance_bound_m=None if not math.isfinite(mesh_minimum) else mesh_minimum,
            reported_clearance_evidence_count=clearance_evidence_count,
            clearance_distance_basis='Exact convex-hull distance or conservative bounding-sphere lower bound; evidence entries may cover multiple geometry pairs',
            finger_speed_basis='0.5 s kinematic closure assumption; not verified hardware finger speed',
            mesh_distance_scope='Registered hand/column and hand/table pairs including articulated descendants; not a global or hardware safety certificate',
            exact_original_taught_preparation=True, explicit_offline_approval=True,
            browser_episode_approved=False)
        evidence = dict(config=state['config'], snapshots=snapshots, checks=checks,
            trace_columns=trace_columns,trace=trace,images=rendered,
            outcome=state['terminal_reason'],wall_s=time.monotonic()-start,
            hardware_enabled=False,physical_grasp_verified=False,
            note='CAD finger articulation with inferred axes; geometric capture and lift proxy, no contact dynamics')
        filename=out/(args.output_stem+'.json')
        filename.write_text(json.dumps(evidence,ensure_ascii=False,separators=(',',':'))+'\n')
        print(json.dumps({'artifact':str(filename),'outcome':evidence['outcome'],'capture':state['capture'],
                          'checks':checks,'images':rendered,'wall_s':evidence['wall_s']},indent=2))
        if state['terminal_reason'] != 'lifted_proxy':
            raise SystemExit('Default episode did not complete the geometric lift')
    finally:
        sim.close()


if __name__=='__main__':
    main()
