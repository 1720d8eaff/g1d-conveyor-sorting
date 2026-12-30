#!/usr/bin/env python3
"""Offline shoulder comparison using existing gravity/precision tools; no robot I/O.

Reads archived JSON and URDF files only. All candidate limits are inherited
synthetic benchmark assumptions, never robot limits or permission to execute.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
JOINT = 'left_shoulder_roll_joint'
SCREENSHOT_DEG = [7.0, 29.8, 6.4, 75.0, .6, 9.2, -20.1]
SOURCES = {
    'g1d_pd_example': 'https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/g1/g1d/g1d_arm_example.cpp',
    'official_gravity_feedforward': 'https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_arm_ik.py',
    'official_torque_output': 'https://github.com/unitreerobotics/xr_teleoperate/blob/main/teleop/robot_control/robot_arm.py',
    'pd_formula': 'https://github.com/unitreerobotics/unitree_mujoco/blob/main/simulate_python/unitree_sdk2py_bridge.py',
}


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-root', type=Path, default=Path(__file__).resolve().parents[2]/'G1D_Grasp_Project')
    parser.add_argument('--state', type=Path, default=ROOT/'runs/shoulder_issue_initial_state.json')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/shoulder_support_evaluation.json')
    args = parser.parse_args()
    old = args.legacy_root.resolve()
    sys.path.insert(0, str(old/'onboard/trajectory_bridge'))
    sys.path.insert(0, str(old))
    # These modules are pure math. Do not import trajectory_backend or SDK.
    from g1_d_trajectory_bridge.gravity_shadow import GravityModel, LEFT_JOINTS, origin, rotation
    from onboard.trajectory_bridge.g1_d_trajectory_bridge.shoulder_precision import ShoulderPrecision
    from tools.check_shoulder_precision import _limits
    import numpy as np

    paths = {
        'original_urdf': old/'data/gravity_model/official_sources/g1_d.urdf',
        'rh56h1_working_urdf': old/'data/gravity_model/rh56h1_working_model_20261014/g1d_rh56h1.urdf',
    }
    models, trees, assumptions = {}, {}, {}
    for label, path in paths.items():
        trees[label] = ET.parse(path).getroot()
        assumptions[label] = {j.get('name'): 0.0 for j in trees[label].findall('joint')
                              if j.get('name', '').startswith('left_hand_') and j.get('type') != 'fixed'}
        models[label] = GravityModel(path.read_text(), 'torso_link', LEFT_JOINTS, assumptions[label])

    def gravity_in_torso(label, positions):
        # Follow the complete base-to-torso rotation chain. Lift translation
        # cannot rotate gravity; its numerical placeholder is deliberately unused.
        tree = trees[label]
        parents = {j.find('child').get('link'): j for j in tree.findall('joint')}
        chain, link = [], 'torso_link'
        while link in parents:
            joint = parents[link]
            chain.append(joint)
            link = joint.find('parent').get('link')
        orient = np.eye(3)
        for joint in reversed(chain):
            orient = orient @ origin(joint.find('origin'))[:3, :3]
            if joint.get('type') in ('revolute', 'continuous'):
                name = joint.get('name')
                if name not in positions:
                    raise ValueError('missing upstream rotation: '+name)
                axis = [float(v) for v in joint.find('axis').get('xyz').split()]
                orient = orient @ rotation(axis, positions[name])
        return orient.T @ np.array([0., 0., -9.80665])

    def evaluate(q):
        return {label: model.evaluate(q, gravity_in_torso(label, q))['torque_nm']
                for label, model in models.items()}

    state_rows = read_json(args.state)
    fixed = {j: float(np.median([r['positions'][j] for r in state_rows]))
             for j in state_rows[0]['positions']}
    screenshot = dict(fixed, **dict(zip(LEFT_JOINTS, map(math.radians, SCREENSHOT_DEG))))
    screen_values = evaluate(screenshot)
    screen_support = 40. * math.radians(36.7-29.8)

    history_dir = old/'runs/shoulder-baseline-20261013-164021'
    thirty_summary = read_json(history_dir/'results-30-40.json')
    last, samples = None, []
    for line in (history_dir/'shoulder-series-30-40-20261013.jsonl').open():
        row = json.loads(line)
        if row.get('kind') == 'state':
            last = row
        if row.get('kind') == 'measurement' and row.get('phase') == 'hold' and row.get('group') == 30:
            if last is None or row['monotonic']-last['monotonic'] > .1:
                raise ValueError('30-degree hold lacks recent archived state')
            samples.append(last)
    if not samples:
        raise ValueError('missing 30-degree hold')
    q30 = {j: float(np.mean([s['q'][j] for s in samples])) for j in samples[0]['q']}
    sixty_dir = old/'runs/shoulder-trace-live-20261013-restart'
    sixty_summary = read_json(sixty_dir/'raw_trace_analysis.json')
    sixty_window = next(w for w in sixty_summary['windows'] if w['seconds'] == [39, 41])
    start60 = read_json(sixty_dir/'start.json')
    q60 = dict(zip(start60['name'], start60['position']))
    q60[JOINT] = math.radians(sixty_window['q'])
    observed = [
        ('screenshot', screenshot, 36.7, screen_support, None,
         'Rounded screenshot angles; zero speed assumed for P-term estimate; not a torque measurement.'),
        ('historical_30_hold', q30, 30.,
         thirty_summary['thirty_degree_last_two_seconds']['ideal_pd_torque_mean_nm'],
         thirty_summary['thirty_degree_last_two_seconds']['tau_est_mean_nm'],
         'Mean posture across all 508 hold records; reported support comes from final two seconds, so aggregation windows differ.'),
        ('historical_60_hold', q60, 60., sixty_window['pd'], sixty_window['tau'],
         'Motor16 39..41s measured hold summary; other joints from same-run earlier start.json, not synchronized hold feedback.'),
    ]
    cases = []
    for label, q, target, support, estimated, note in observed:
        values = evaluate(q)
        cases.append(dict(
            name=label, positions_rad=q, target_deg=target, measured_shoulder_deg=math.degrees(q[JOINT]),
            observed_ideal_pd_support_nm=support, motor_estimated_torque_nm=estimated,
            gravity_nm=values,
            ideal_pd_minus_gravity_nm={name: support-v[JOINT] for name, v in values.items()},
            motor_estimate_minus_gravity_nm={name: estimated-v[JOINT] for name, v in values.items()} if estimated is not None else None,
            evidence_note=note,
        ))

    # Numerical curve only, fixed six other left-arm joints. Never fitted to the holds.
    curve = []
    for deg in sorted(set(list(range(0, 61, 5))+[29.8, 36.7])):
        q = dict(screenshot, **{JOINT: math.radians(deg)})
        curve.append(dict(shoulder_deg=deg, **{name: v[JOINT] for name, v in evaluate(q).items()}))
    sensitivity = []
    for joint, delta_deg in [('left_elbow_joint', -10), ('left_elbow_joint', 10),
                              ('Yaw_Joint', -2), ('Yaw_Joint', 5)]:
        q = dict(screenshot)
        q[joint] += math.radians(delta_deg)
        sensitivity.append(dict(varied_joint=joint, delta_deg=delta_deg,
                                rh56h1_shoulder_gravity_nm=evaluate(q)['rh56h1_working_urdf'][JOINT],
                                meaning='Illustrative posture dependence, not a measured uncertainty bound.'))

    # Verify only the math: gravity equals derivative of potential energy.
    fd_max = 0.
    for label, model in models.items():
        gravity = gravity_in_torso(label, screenshot)
        for joint in LEFT_JOINTS:
            plus, minus = dict(screenshot), dict(screenshot)
            plus[joint] += 1e-6
            minus[joint] -= 1e-6
            fd = (model.evaluate(plus, gravity)['potential_j']-model.evaluate(minus, gravity)['potential_j'])/2e-6
            fd_max = max(fd_max, abs(fd-screen_values[label][joint]))
    if fd_max > 1e-6:
        raise ValueError('gravity finite difference check failed')

    limits = _limits()  # Existing illustrative limits; do not tune to force success.
    gate_rows = []
    for case in cases:
        q = case['positions_rad']
        posture = case['name']+'-fixed-other-joints'
        support_curve = lambda angle, q=q: evaluate(dict(q, **{JOINT: angle}))['rh56h1_working_urdf'][JOINT]
        # Historical PD includes the small -Kd*dq term. Use reported target q and
        # a stationary zero-dq assumption for this separate algebraic check.
        candidate = ShoulderPrecision(kp=40., kd=1., ki=2., limits=limits,
            support_curve=support_curve, posture_id=posture,
            initial_q_cmd=math.radians(case['target_deg']), initial_tau=0.)
        prep = candidate.prepare(q=q[JOINT], dq=0., age=0., posture_id=posture)
        gate = dict(name=case['name'], synthetic_stationary_gate=True,
                    initial_residual_nm=40.*(math.radians(case['target_deg'])-q[JOINT])-support_curve(q[JOINT]),
                    prepare_snapshot=prep, preparation_passed=prep['phase']=='preparing',
                    actual_motion_evaluated=False, execution_allowed=False)
        if case['name'] == 'screenshot' and prep['phase'] == 'preparing':
            # Reuse SupportTransfer through ShoulderPrecision. Hold q fixed only
            # to check the algebraic handoff, not to fabricate plant dynamics.
            total_before = screen_support
            worst = 0.
            for count in range(2000):
                out = candidate.step(q=q[JOINT], dq=0., age=0., dt=.01, posture_id=posture)
                worst = max(worst, abs(40.*(out['q_cmd']-q[JOINT])+out['tau_nm']-total_before))
                if out['phase'] != 'preparing':
                    break
            if out['phase'] == 'ready':
                candidate.set_target(math.radians(36.7))
            before_cancel = candidate.snapshot()
            candidate.cancel('offline scope ended before any physical or synthetic motion')
            after_cancel = candidate.snapshot()
            gate['algebraic_transfer'] = dict(
                elapsed_s=(count+1)*.01, max_ideal_torque_discontinuity_nm=worst,
                before_cancel=before_cancel, after_cancel=after_cancel,
                cancel_retained_pair=before_cancel['q_cmd']==after_cancel['q_cmd'] and before_cancel['tau_nm']==after_cancel['tau_nm'],
                target_deg=36.7, nominal_target_reached=False,
                scope='Fixed measured q; algebraic torque allocation only. No plant integration and no precision prediction.')
            if worst > 1e-9 or not gate['algebraic_transfer']['cancel_retained_pair']:
                raise ValueError('offline transfer invariant failed')
        gate_rows.append(gate)

    manifest_path = old/'data/gravity_model/rh56h1_working_model_20261014/manifest.json'
    manifest = read_json(manifest_path)
    report = dict(
        schema='g1_move_shoulder_support_evaluation/v1',
        model_verified=False, gravity_frame_verified=False, execution_allowed=False,
        command_messages_sent=0, robot_interfaces_imported=False, hardware_precision_verified=False,
        methodology='Reuse GravityModel on each full URDF left-arm subtree and transform gravity through its complete base-to-torso rotation chain. No fitted correction curve.',
        model_sources={name: str(path) for name, path in paths.items()},
        reused_modules=[str(old/'onboard/trajectory_bridge/g1_d_trajectory_bridge'/name) for name in ['gravity_shadow.py','shoulder_precision.py','shoulder_support_transfer.py']],
        snapshot_source=str(args.state.resolve()),
        screenshot=dict(left_joint_order=LEFT_JOINTS, left_angles_deg=SCREENSHOT_DEG, command_shoulder_deg=36.7,
                        fixed_posture_source='Median of saved initial-state snapshots; NOT synchronous with screenshot.',
                        lift='Reference placeholder only; translation does not change this fixed-base gravity torque.',
                        payload='User reports RH56H1 only, no grasped object or obvious obstruction.'),
        hand_model=dict(mass_kg=manifest['hands']['left']['mass_kg'],
                        status=manifest['hand_mass_status'],
                        finger_posture=manifest['hands']['left']['finger_posture'],
                        source_manifest=str(manifest_path),
                        limitations='CAD/report and STEP versions differ; right-hand mass template reused on left; not installed-load calibration.'),
        historical_sources=[str(history_dir/'results-30-40.json'),str(history_dir/'shoulder-series-30-40-20261013.jsonl'),
                            str(sixty_dir/'raw_trace_analysis.json'),str(sixty_dir/'start.json')],
        cases=cases,
        historical_40=dict(hold_complete=False, hold_samples=0, gravity_validation_result=None,
                          reason=thirty_summary['abort']['reason'], note='No 40-degree endpoint accuracy or model-validation result exists.'),
        fixed_posture_numerical_curve=curve,
        curve_scope='0..60 degrees is a numerical sweep, NOT a calibrated or execution-approved domain; six other arm joints, hand posture, payload, mounting, torso tilt must stay fixed.',
        posture_sensitivity=sensitivity,
        numerical_check=dict(finite_difference_max_error_nm=fd_max, pass_check=fd_max<1e-6),
        offline_candidate_gate=dict(pass_check=False, deployment_allowed=False,
            inherited_synthetic_limits=asdict(limits), cases=gate_rows,
            blocker='RH56H1 model is below historical60 ideal PD support by more than the existing 2 Nm synthetic residual budget. Screenshot-only algebraic success cannot validate gravity or real dynamics.',
            plant_simulation_performed=False,
            reason_no_plant_simulation='No identified inertia/friction/damping or synchronized current screenshot torque; selecting a synthetic plant to match one static point would not establish robot response.'),
        minimum_next_experiment=dict(status='proposal_only_not_executable',
            scope='One left shoulder roll joint, RH56H1 unloaded, other joints and torso fixed, one supported stationary pose before any new lift.',
            prerequisites=['Fresh synchronous q/dq/qcmd/tau/kp/kd, estimated torque, motor fault and temperature record.',
                           'A separately approved feedforward cap and slew limit; synthetic benchmark limits are not hardware limits.',
                           'Verify physical stop and preserve the last q/tau pair on cancel; no automatic retries.'],
            stages=['Read-only stationary baseline first; compute live gravity residual without publishing.',
                    'If residual and physical checks permit, transfer only a bounded portion of existing PD support into feedforward with equal-and-opposite qcmd change, retaining ideal total support.',
                    'Observe stability and force/velocity evidence before a separately bounded small target increment; do not start with a 60-degree trial.'],
            success_criterion='Measured support transfer stability, then reduced actual position error without changed acceptance/guard thresholds; no claim until hardware evidence exists.'),
        official_sources=SOURCES,
        limitations=['Base assumed upright; gravity direction not IMU verified.',
                     'tau_est is an uncalibrated motor estimate, not pure gravity; friction, cables and model error may contribute.',
                     'Screenshot angle rounding and non-synchronous fixed state preclude a quantitative current calibration.',
                     'Original model agreement at some angles does not validate its incorrect installed hand.',
                     'Historical30/60 have different six-joint posture from the screenshot; no two-point fit or extrapolation was performed.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(args.output.resolve()), model_verified=False, execution_allowed=False,
                         cases=[dict(name=c['name'], gravity_nm={k:v[JOINT] for k,v in c['gravity_nm'].items()},
                                     pd_support_nm=c['observed_ideal_pd_support_nm']) for c in cases],
                         offline_deployment_gate_passed=False),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
