#!/usr/bin/env python3
"""Prepare a strictly offline, local shoulder compensation proposal.

Only archived JSON and a URDF are read. Reuses the existing pure numerical
GravityModel, ShoulderPrecision and SupportTransfer; no robot interfaces are
imported. A prescribed constant-q input checks arithmetic, never plant dynamics.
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


def read_json(path):
    return json.loads(Path(path).read_text())


def validate_config(cfg):
    if cfg.get('schema') != 'g1_move_shoulder_compensation_candidate/v1':
        raise ValueError('unsupported offline candidate schema')
    if cfg.get('mode') != 'offline_preparation_only':
        raise ValueError('only offline preparation is supported')
    for name in ('execution_allowed', 'model_verified', 'gravity_frame_verified',
                 'hardware_precision_verified'):
        if cfg.get(name) is not False:
            raise ValueError('offline candidate must remain unverified: '+name)
    if cfg.get('joint') != JOINT or cfg.get('motor_index') != 16:
        raise ValueError('only left shoulder roll motor 16 is in scope')
    if cfg['gains'] != {'kp': 40., 'kd': 1., 'ki': 0.}:
        raise ValueError('retain archived Kp/Kd and disable integral growth')
    for group in (cfg['gains'], cfg['limits']):
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
               for v in group.values()):
            raise ValueError('configuration numbers must be finite')
    for key in ('reference_delta_deg', 'offline_step_s', 'partial_transfer_nm',
                'entry_hold_s', 'partial_observation_s', 'transfer_deadline_s',
                'path_observation_s', 'other_joint_position_drift_deg'):
        if isinstance(cfg[key], bool) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError('invalid positive configuration: '+key)
    lo, hi = cfg['local_domain_relative_deg']
    if not -0.25 <= lo < 0 < cfg['reference_delta_deg'] <= 1.0 < hi <= 1.25:
        raise ValueError('candidate is limited to the declared local one-degree experiment')
    if cfg['offline_step_s'] > cfg['limits']['max_dt_s']:
        raise ValueError('offline step exceeds proposed update interval')
    if cfg['limits']['integral_speed_rad_s'] > .03:
        raise ValueError('do not relax the inherited raw transfer speed gate')
    if cfg['partial_transfer_nm'] > cfg['limits']['ff_cap_nm']:
        raise ValueError('partial transfer exceeds candidate feedforward cap')


def reused_modules(legacy_root):
    directory = Path(legacy_root) / 'onboard/trajectory_bridge'
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    from g1_d_trajectory_bridge.gravity_shadow import GravityModel, LEFT_JOINTS, origin, rotation
    from g1_d_trajectory_bridge.shoulder_precision import ShoulderPrecision, PrecisionLimits
    from g1_d_trajectory_bridge.shoulder_support_transfer import SupportTransfer
    return GravityModel, LEFT_JOINTS, origin, rotation, ShoulderPrecision, PrecisionLimits, SupportTransfer


class LocalGravity:
    """URDF function in one declared local domain; no fitted correction curve."""
    def __init__(self, model_path, positions, domain, imports):
        import numpy as np
        GravityModel, joints, self.origin, self.rotation = imports[:4]
        self.np, self.positions, self.domain = np, dict(positions), domain
        self.tree = ET.parse(model_path).getroot()
        self.assumed_fingers = {j.get('name'): 0. for j in self.tree.findall('joint')
                               if j.get('name', '').startswith('left_hand_') and j.get('type') != 'fixed'}
        self.model = GravityModel(Path(model_path).read_text(), 'torso_link', joints, self.assumed_fingers)
        self.gravity = self.gravity_in_torso(self.positions)
        self.model.evaluate(self.positions, self.gravity)

    def gravity_in_torso(self, positions):
        parents = {j.find('child').get('link'): j for j in self.tree.findall('joint')}
        chain, link, seen = [], 'torso_link', set()
        while link in parents:
            if link in seen:
                raise ValueError('cycle in upstream gravity chain')
            seen.add(link)
            joint = parents[link]
            chain.append(joint)
            link = joint.find('parent').get('link')
        orient = self.np.eye(3)
        for joint in reversed(chain):
            orient = orient @ self.origin(joint.find('origin'))[:3, :3]
            if joint.get('type') in ('revolute', 'continuous'):
                name = joint.get('name')
                if name not in positions:
                    raise ValueError('missing upstream rotation: '+name)
                axis = [float(v) for v in joint.find('axis').get('xyz').split()]
                orient = orient @ self.rotation(axis, positions[name])
        return orient.T @ self.np.array([0., 0., -9.80665])

    def evaluate(self, angle):
        if not math.isfinite(angle) or not self.domain[0] <= angle <= self.domain[1]:
            raise ValueError('angle outside local domain; no extrapolation')
        q = dict(self.positions, **{JOINT: angle})
        return self.model.evaluate(q, self.gravity)

    def __call__(self, angle):
        return float(self.evaluate(angle)['torque_nm'][JOINT])


def load_local_gravity(cfg, root):
    validate_config(cfg)
    analysis = read_json(Path(root) / cfg['analysis_file'])
    positions = analysis['constant_command_window']['median_positions_rad']
    q = positions[JOINT]
    domain = tuple(q + math.radians(v) for v in cfg['local_domain_relative_deg'])
    model_path = Path(cfg['legacy_root']) / cfg['model_relative_path']
    return LocalGravity(model_path, positions, domain, reused_modules(cfg['legacy_root']))


def same_pair(before, after):
    return before['q_cmd'] == after['q_cmd'] and before['tau_nm'] == after['tau_nm']


def transfer_check(transfer, target, q, dq, dt, kp, kd):
    before = transfer.snapshot()
    initial_total = kp*(before['q_cmd']-q)-kd*dq+before['tau_nm']
    peak_error, peak_rate, elapsed = 0., 0., 0.
    while abs(transfer.snapshot()['tau_nm']-target) > 1e-10:
        before = transfer.snapshot()
        after = transfer.step(target_nm=target, dt=dt, age=0., dq=dq)
        if after['fault']:
            raise ValueError('algebraic transfer rejected: '+after['fault'])
        total = kp*(after['q_cmd']-q)-kd*dq+after['tau_nm']
        peak_error = max(peak_error, abs(total-initial_total))
        peak_rate = max(peak_rate, abs(after['tau_nm']-before['tau_nm'])/dt)
        elapsed += dt
        if elapsed > 60:
            raise ValueError('offline transfer failed to finish')
    return dict(final_tau_nm=after['tau_nm'], final_q_cmd_deg=math.degrees(after['q_cmd']),
                max_ideal_torque_discontinuity_nm=peak_error,
                max_feedforward_rate_nm_s=peak_rate, elapsed_s=elapsed)


def replay_raw_transfer(trace, transfer, target, kp, kd):
    last_command, start, previous_time = None, None, None
    max_error, count, max_dq, exceedances = 0., 0, 0., 0
    fault_info, end_marker_seen = None, False
    anchor = transfer.snapshot()
    with Path(trace).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('kind') == 'command':
                last_command = row
            elif row.get('kind') == 'summary':
                end_marker_seen = True
            elif row.get('kind') == 'state':
                count += 1
                max_dq = max(max_dq, abs(row['dq']))
                exceedances += int(abs(row['dq']) > .03)
                if start is None:
                    start = previous_time = row['received']
                    continue
                dt = row['received']-previous_time
                previous_time = row['received']
                if fault_info is not None:
                    continue  # Count all later raw peaks; never resume a faulted transfer.
                before = transfer.snapshot()
                age = row['received']-last_command['received'] if last_command else math.inf
                after = transfer.step(target_nm=target, dt=dt, age=age, dq=row['dq'])
                if after['fault']:
                    fault_info = dict(fault=after['fault'], fault_at_s=row['received']-start,
                                      fault_retained_pair=same_pair(before, after))
                    continue
                old = kp*(anchor['q_cmd']-row['q'])-kd*row['dq']+anchor['tau_nm']
                new = kp*(after['q_cmd']-row['q'])-kd*row['dq']+after['tau_nm']
                max_error = max(max_error, abs(new-old))
    return dict(fault_info or dict(fault=None, fault_at_s=None, fault_retained_pair=None),
                state_samples=count, max_abs_dq_rad_s=max_dq, raw_velocity_exceedances=exceedances,
                capture_end_marker_seen=end_marker_seen,
                max_ideal_torque_discontinuity_nm_before_fault=max_error,
                sample_filtering_applied=False, replay_only=True,
                note='Recorded inputs with a hypothetical command allocation, not a closed-loop trajectory or a live safety assessment.')


def prepare_report(cfg, root=ROOT):
    validate_config(cfg)
    root = Path(root)
    source = read_json(root / cfg['analysis_file'])
    if source.get('capture_end_marker_seen') is not True:
        raise ValueError('complete capture required')
    window = source['constant_command_window']
    if (window['kp'], window['kd'], window['feedforward_nm']) != (40., 1., 0.):
        raise ValueError('source command differs from the proposed unchanged-gain baseline')
    model = load_local_gravity(cfg, root)
    *_, Precision, Limits, Transfer = reused_modules(cfg['legacy_root'])
    q0 = model.positions[JOINT]
    qcmd0 = math.radians(window['target_deg'])
    kp, kd, dt = cfg['gains']['kp'], cfg['gains']['kd'], cfg['offline_step_s']
    required = kp*(qcmd0-q0)
    residual = required-model(q0)
    margin = math.radians(cfg['command_envelope_margin_deg'])
    limits = Limits(q_lower=model.domain[0], q_upper=max(qcmd0+margin, model.domain[1]),
                    model_lower=model.domain[0], model_upper=model.domain[1], **cfg['limits'])
    limits.validate()
    posture_id = 'held-passive-20261019-fixed-other-joints'

    def new_transfer():
        return Transfer(kp=kp, held_q=qcmd0, initial_tau=0., cap_nm=limits.ff_cap_nm,
                        rate_nm_s=min(limits.ff_rate_nm_s, kp*limits.reference_rate_rad_s),
                        lower_q=limits.q_lower, upper_q=limits.q_upper)

    def new_candidate(curve=model):
        return Precision(kp=kp, kd=kd, ki=0., limits=limits, support_curve=curve,
                         posture_id=posture_id, initial_q_cmd=qcmd0, initial_tau=0.)

    sample = dict(q=q0, dq=0., age=0., posture_id=posture_id)
    partial = transfer_check(new_transfer(), cfg['partial_transfer_nm'], q0, 0., dt, kp, kd)
    candidate = new_candidate()
    prepared = candidate.prepare(**sample)
    if prepared['phase'] != 'preparing':
        raise ValueError('local algebraic candidate rejected: '+str(prepared['fault']))
    rows, peak_error, peak_rate = [], 0., 0.
    for i in range(math.ceil(cfg['transfer_deadline_s']/dt)):
        before = candidate.snapshot()
        result = candidate.step(**sample, dt=dt)
        peak_error = max(peak_error, abs(kp*(result['q_cmd']-q0)+result['tau_nm']-required))
        peak_rate = max(peak_rate, abs(result['tau_nm']-before['tau_nm'])/dt)
        if i % max(1, round(.5/dt)) == 0 or result['phase'] != 'preparing':
            rows.append(dict(t_s=(i+1)*dt, q_cmd_deg=math.degrees(result['q_cmd']), tau_nm=result['tau_nm']))
        if result['phase'] != 'preparing':
            break
    if result['phase'] != 'ready':
        raise ValueError('full transfer did not become algebraically ready before deadline')
    ready = dict(result)
    candidate.cancel('offline continuity check')
    full = dict(initial_proportional_support_nm=required, initial_model_residual_nm=residual,
                max_ideal_torque_discontinuity_nm=peak_error, max_feedforward_rate_nm_s=peak_rate,
                final_q_cmd_deg=math.degrees(ready['q_cmd']), final_tau_nm=ready['tau_nm'],
                allocation_duration_s=required/min(limits.ff_rate_nm_s,kp*limits.reference_rate_rad_s),
                ready_after_assumed_settle_s=(i+1)*dt,
                cancel_retained_pair=same_pair(ready,candidate.snapshot()), samples=rows,
                assumptions='q fixed at archived median, dq=0, fresh samples. These assumptions were not met as a strict continuous hold by the capture.')

    # Start a separate numerical instance. No state changes to the cancelled instance.
    reference = new_candidate()
    reference.prepare(**sample)
    for _ in range(i+1):
        reference.step(**sample, dt=dt)
    target = q0+math.radians(cfg['reference_delta_deg'])
    reference.set_target(target)
    path_duration = (target-q0)/limits.reference_rate_rad_s
    path, max_total = [], 0.
    for j in range(math.ceil((path_duration+cfg['path_observation_s'])/dt)):
        result = reference.step(**sample, dt=dt)
        if result['fault']:
            raise ValueError('constant-q algebraic check faulted: '+result['fault'])
        max_total = max(max_total, abs(result['ideal_torque_nm']))
        if j % max(1, round(.25/dt)) == 0 or j == math.ceil((path_duration+cfg['path_observation_s'])/dt)-1:
            path.append(dict(t_s=(j+1)*dt, reference_deg=math.degrees(result['q_cmd']),
                             prescribed_actual_deg=math.degrees(q0), tau_nm=result['tau_nm'],
                             ideal_total_nm=result['ideal_torque_nm']))

    guards = {}
    injections = {'speed': dict(dq=.051), 'state_age':dict(age=.021),
                  'local_domain':dict(q=model.domain[1]+.001), 'posture':dict(posture_id='changed'),
                  'interval':dict(dt=.051), 'transfer_speed':dict(dq=.031)}
    for name, change in injections.items():
        tested = new_candidate()
        tested.prepare(**sample)
        before = tested.step(**sample, dt=dt)
        bad = dict(sample, dt=dt)
        bad.update(change)
        rejected = tested.step(**bad)
        later = tested.step(**sample, dt=dt)
        guards[name] = dict(rejected=rejected['phase']=='recovery_required', reason=rejected['fault'],
                            pair_retained_after_rejection=same_pair(before,rejected) and same_pair(rejected,later))
    mismatch = new_candidate(curve=lambda angle: model(angle)-2.2)
    before = mismatch.snapshot()
    rejected = mismatch.prepare(**sample)
    guards['residual'] = dict(rejected=rejected['phase']=='recovery_required', reason=rejected['fault'],
                              pair_retained_after_rejection=same_pair(before,rejected))

    fd = abs((model.evaluate(q0+1e-6)['potential_j']-model.evaluate(q0-1e-6)['potential_j'])/2e-6-model(q0))
    curve = [dict(shoulder_deg=math.degrees(q0+math.radians(v)), gravity_nm=model(q0+math.radians(v)))
             for v in (-.25, 0., .25, .5, .75, 1., 1.25)]
    replay = replay_raw_transfer(source['trace'], new_transfer(), required, kp, kd)
    if (not replay['capture_end_marker_seen']
            or replay['state_samples'] != source['record_counts']['state']
            or replay['raw_velocity_exceedances'] != window['raw_velocity_threshold_exceeded_samples']):
        raise ValueError('raw trace and analysis completeness/velocity statistics disagree')
    checks_passed = (peak_error < 1e-10 and peak_rate <= limits.ff_rate_nm_s+1e-10
                     and fd < 1e-6 and full['cancel_retained_pair']
                     and partial['max_ideal_torque_discontinuity_nm'] < 1e-10
                     and partial['max_feedforward_rate_nm_s'] <= limits.ff_rate_nm_s+1e-10
                     and max_total <= limits.torque_cap_nm+1e-10 and result['phase']=='tracking'
                     and all(v['rejected'] and v['pair_retained_after_rejection'] for v in guards.values()))
    if not checks_passed:
        raise ValueError('offline arithmetic or guard check failed')
    blockers = ['fresh_stationary_hold_required', 'physical_stop_and_recovery_unverified',
                'experiment_limits_and_stages_require_approval', 'writer_timing_and_atomic_pair_update_unverified',
                'temperature_condition_unavailable', 'gravity_frame_motor14_mapping_unverified',
                'publisher_identity_and_hardware_time_unverified', 'installed_hand_model_uncalibrated']
    return dict(
        schema='g1_move_shoulder_compensation_preparation/v1', mode='offline_preparation_only',
        execution_allowed=False, model_verified=False, gravity_frame_verified=False,
        hardware_precision_verified=False, command_messages_sent=0, robot_interfaces_imported=False,
        offline_checks_passed=checks_passed, source_analysis=str((root/cfg['analysis_file']).resolve()),
        reused_modules=[str(Path(cfg['legacy_root'])/'onboard/trajectory_bridge/g1_d_trajectory_bridge'/name)
                        for name in ('gravity_shadow.py','shoulder_precision.py','shoulder_support_transfer.py')],
        current_evidence=dict(actual_deg=window['actual_deg'], command_deg=window['target_deg'],
                              ideal_pd_median_nm=window['ideal_pd_median_nm'],
                              tau_est_median_nm=window['tau_est_median_nm'],
                              strict_continuous_hold_qualified=window['qualified_continuous_hold'],
                              physical_stop_confirmed=None,
                              note='Median measured PD includes measured velocity; the separate stationary algebra uses dq=0 and median posture, so these values need not match.'),
        local_model=dict(anchor_shoulder_rad=q0, anchor_shoulder_deg=math.degrees(q0),
                         domain_deg=list(map(math.degrees,model.domain)),
                         fixed_full_positions_rad=model.positions, assumed_finger_positions_rad=model.assumed_fingers,
                         gravity_torso_m_s2=model.gravity.tolist(), gravity_at_anchor_nm=model(q0),
                         finite_difference_error_nm=fd, curve=curve,
                         residual_is_fitted_gravity=False, extrapolation_allowed=False,
                         note='Single-pose local URDF calculation; the finite-difference check verifies mathematics only. Historical 60-degree mismatch excludes global use.'),
        proposed_limits=dict(asdict(limits), kp=kp, kd=kd, ki=0.,
                             raw_transfer_speed_rad_s=.03, partial_transfer_nm=cfg['partial_transfer_nm'],
                             status=cfg['limit_status'], rationale=cfg['rationale']),
        hardware_entry_gate=dict(passed=False, blocker_codes=blockers,
                                 capture_velocity_exceedance_samples=replay['raw_velocity_exceedances'],
                                 required_fresh_hold_s=cfg['entry_hold_s'],
                                 no_automatic_retry=True, no_automatic_rearm=True),
        partial_transfer_algebra=partial, full_transfer_algebra=full,
        reference_path=dict(start_deg=math.degrees(q0), target_deg=math.degrees(target),
                            delta_deg=cfg['reference_delta_deg'], nominal_ramp_s=path_duration,
                            max_reference_rate_deg_s=math.degrees(limits.reference_rate_rad_s),
                            observation_s=cfg['path_observation_s'], plant_simulated=False,
                            actual_target_reached=None,
                            note='Reference path only. Actual trajectory, reach time and precision are not predicted.'),
        nonresponsive_input_check=dict(prescribed_input='actual q held at archived median and dq=0; no dynamical plant',
                                       final_phase=result['phase'], position_error_deg=math.degrees(target-q0),
                                       max_ideal_total_nm=max_total, samples=path,
                                       note='This deliberately nonmoving input must stay tracking, never be counted as successful arrival.'),
        raw_transfer_gate_replay=replay, guard_rejections=guards,
        experiment_stages=cfg['experiment_stages'], stop_policy=cfg['stop_policy'],
        limitations=source['limitations']+[
            'All amplitude, slew, timing, drift and speed numbers are proposed experiment hypotheses, not established hardware limits.',
            'The numerical fault latch retaining q/tau is not a physical stop or a verified stale-state response.',
            'No inertia, friction, damping, torque saturation, cable load or contact plant was identified or simulated.',
            'No production configuration or original-project source was changed.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/examples/shoulder_compensation.candidate.json')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/shoulder_compensation_preparation.json')
    args = parser.parse_args()
    report = prepare_report(read_json(args.config), ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(args.output.resolve()), offline_checks_passed=report['offline_checks_passed'],
                         execution_allowed=False, hardware_entry_gate_passed=False,
                         blockers=report['hardware_entry_gate']['blocker_codes']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
