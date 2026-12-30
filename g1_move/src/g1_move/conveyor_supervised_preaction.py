"""User-requested supervised taught replay preparation; no collision query.

Only first-step preparation uses this policy. Grasp path checks remain in the
second-step controller. A fresh measured joint sample joins the original taught
waypoints through a sampled quintic blend; original position and speed limits,
execution feedback checks and STOP still apply.
"""
from copy import deepcopy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .conveyor_preaction_mode import validate_preaction_mode
from .conveyor_real_timing import SESSION_SPEED_RAD_S, TIME_SCALE, _raw_time
from .joints import LEFT_JOINTS, RIGHT_JOINTS, UPPER_JOINTS


ARM_LIMIT_MARGIN_RAD = .1
REVIEW_POLICIES = ('cad_checked', 'supervised_taught')


def load_joint_limits(root):
    tree = ET.parse(Path(root)/'models/g1_move.urdf')
    return {joint.get('name'): [float(joint.find('limit').get('lower')),
                              float(joint.find('limit').get('upper'))]
            for joint in tree.findall('joint') if joint.find('limit') is not None}


def validate_joint_limits(trajectories, limits):
    minimum = math.inf
    for trajectory in trajectories:
        names = trajectory['joint_names']
        if not names or len(set(names)) != len(names) or not trajectory['points']:
            raise ValueError('预动作轨迹关节或采样为空/重复')
        for point in trajectory['points']:
            if len(point['positions']) != len(names):
                raise ValueError('预动作轨迹关节数量不匹配')
            for name, value in zip(names, point['positions']):
                if type(value) not in (int,float) or not math.isfinite(value) or name not in limits:
                    raise ValueError(f'预动作关节 {name} 数值或限位无效')
                lower, upper = limits[name]
                margin = min(value-lower, upper-value)
                required = ARM_LIMIT_MARGIN_RAD if name in LEFT_JOINTS else 0.
                if margin < required-1e-10:
                    raise ValueError(f'预动作关节 {name} 超出原位置限位/余量')
                if name in LEFT_JOINTS:
                    minimum = min(minimum, margin)
    return dict(passed=True, minimum_arm_margin_rad=minimum,
                required_arm_margin_rad=ARM_LIMIT_MARGIN_RAD)


def build_supervised_taught_plan(sample, taught, limits, *, preaction_mode='with_waist'):
    mode = validate_preaction_mode(preaction_mode)
    if taught.get('joint_names') != list(LEFT_JOINTS) or len(taught.get('points', [])) < 2:
        raise ValueError('必须使用原左臂七关节示教轨迹')
    if len(sample['name']) != len(sample['position']):
        raise ValueError('实测姿态长度不匹配')
    measured = dict(zip(sample['name'], sample['position']))
    if any(name not in measured for name in UPPER_JOINTS):
        raise ValueError('实测腰臂姿态不完整')
    validate_joint_limits([taught, dict(joint_names=list(UPPER_JOINTS),
        points=[dict(positions=[measured[name] for name in UPPER_JOINTS])])], limits)
    taught_times = [_raw_time(point) for point in taught['points']]
    if taught_times[0] != 0 or any(b <= a for a,b in zip(taught_times,taught_times[1:])):
        raise ValueError('原示教时间戳无效')
    start = [measured[name] for name in LEFT_JOINTS]
    target = taught['points'][0]['positions']
    delta = max(abs(a-b) for a,b in zip(start,target))
    # Quintic smoothstep peak derivative is 1.875. Existing retiming also
    # independently checks every relay-interpolated segment before execution.
    count = max(2, math.ceil(delta*1.875/.015))
    duration_ns = max(1_000_000, math.ceil(1.875*delta/SESSION_SPEED_RAD_S/TIME_SCALE*1e9))
    alignment = []
    for index in range(count+1):
        u = index/count
        weight = u*u*u*(10+u*(-15+6*u))
        q = list(target) if index == count else [a+(b-a)*weight for a,b in zip(start,target)]
        sec,nanosec = divmod(duration_ns*index//count, 1_000_000_000)
        alignment.append(dict(positions=q, velocities=[], accelerations=[], effort=[],
                              time_from_start=dict(sec=sec,nanosec=nanosec)))
    combined = deepcopy(alignment)
    for original, stamp in zip(taught['points'],taught_times):
        point = deepcopy(original)
        sec,nanosec = divmod(duration_ns+40_000_000+stamp,1_000_000_000)
        point['time_from_start'] = dict(sec=sec,nanosec=nanosec)
        combined.append(point)
    trajectory = dict(joint_names=list(LEFT_JOINTS), points=combined)
    review = validate_joint_limits([trajectory],limits)
    return dict(phase='supervised_taught_plan_available', review_policy='supervised_taught',
        review_scope='operator_supervised_replay', cad_checked=False,
        execution_allowed=False, hardware_commands_sent=0,
        preaction_mode=mode, waist_motion_requested=mode == 'with_waist',
        motion_scope=('arm_then_waist_preparation' if mode == 'with_waist'
                      else 'arm_preparation_fixed_measured_waist'),
        measured_state=deepcopy(measured), measured_state_provenance=deepcopy(sample['metadata']),
        operator_confirmed_stationary_baseline=dict(
            right_joint_reference={name:measured[name] for name in RIGHT_JOINTS},
            binding_tolerance_rad=.008,
            scope='fixed right arm during operator-supervised taught replay'),
        alignment=dict(joint_trajectory=dict(joint_names=list(LEFT_JOINTS),points=alignment)),
        combined=dict(joint_trajectory=trajectory), joint_limit_review=review,
        alignment_source='fresh_measured_to_original_taught_start_quintic_blend',
        taught_waypoint_count=len(taught['points']))
