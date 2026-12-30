"""Candidate-to-SortingTask bridge with explicit, file-only simulated execution.

This compiles object-relative placement goals and exercises the existing task
state machine. It neither solves joint trajectories nor owns robot transports.
"""
from __future__ import annotations

import copy
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from .core import number, quaternion, validate_goal, validate_scene, vector
from .grasp_hand import legacy_commands
from .perception_io import validate_transform
from .sorting import SortingTask, validate_catalog


def _matrix(pose):
    goal = validate_goal(pose)
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(quaternion(goal.get('quaternion_xyzw'))).as_matrix()
    out[:3, 3] = goal['position']
    return out


def _goal(matrix):
    return {'frame': 'torso_link', 'position': matrix[:3, 3].tolist(),
            'quaternion_xyzw': Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
            'execution_allowed': False}


def _corners(box):
    local = np.array(list(product((-0.5, 0.5), repeat=3))) * box['size']
    rotation = Rotation.from_quat(box['quaternion_xyzw']).as_matrix()
    return local @ rotation.T + box['position']


def compile_task(payload):
    """Compile one candidate and a registered object/region into offline phases."""
    if payload.get('schema_version') != 1 or payload.get('execution_allowed') is not False:
        raise ValueError('task schema 1 and execution_allowed=false are required')
    adapted, request = payload['adapted'], payload['request']
    if adapted.get('execution_allowed') is not False or adapted.get('hand') != 'left_RH56H1' or adapted.get('frame') != 'torso_link':
        raise ValueError('only offline left_RH56H1 candidates in torso_link are supported')
    scene = validate_scene(payload['scene'], 'torso_link')
    state = copy.deepcopy(payload['state'])
    if state.get('schema_version') != 1 or state.get('provenance') != 'offline' or not state.get('joint_positions'):
        raise ValueError('an explicit offline joint state is required')
    for name, value in state['joint_positions'].items():
        number(value, name)
    observation = adapted.get('input_observation', {})
    if not observation.get('scene_observation_id') or observation['scene_observation_id'] != scene.get('observation_id'):
        raise ValueError('candidate and scene observation identities differ')
    camera = validate_transform(observation.get('T_torso_camera_used'))
    current_camera = validate_transform(scene.get('T_torso_camera_used'))
    if not np.allclose(camera, current_camera, rtol=0, atol=1e-9):
        raise ValueError('candidate and scene camera transforms differ')
    if not observation.get('camera_serial'):
        raise ValueError('camera identity is required')
    if scene.get('camera_serial') not in (None, observation['camera_serial']):
        raise ValueError('candidate and scene camera identities differ')
    target_id = observation.get('object_id')
    targets = [box for box in scene['boxes'] if box['name'] == target_id]
    if len(targets) != 1:
        raise ValueError('candidate target must appear exactly once in the scene')
    selected = [c for c in adapted['candidates'] if c.get('id') == request['candidate_id']]
    if len(selected) != 1 or selected[0].get('execution_allowed') is not False:
        raise ValueError('exactly one offline candidate must be selected')
    candidate = selected[0]
    catalog = copy.deepcopy(payload['catalog'])
    check = validate_catalog(catalog)
    if not check['valid']:
        raise ValueError('invalid catalog: ' + '; '.join(check['issues']))
    objects = [obj for obj in catalog['objects'] if obj['id'] == request['object_id']]
    regions = [r for r in catalog['regions'] if r['id'] == request['region_id']]
    if len(objects) != 1 or len(regions) != 1 or not request.get('trial_id'):
        raise ValueError('registered object, region and trial identity required')
    obj, region = objects[0], regions[0]
    blockers = []
    if candidate.get('T_torso_tcp') is None or candidate.get('pose_preview_available') is not True:
        blockers.append('tcp_missing')
    payload_id = obj.get('payload_id')
    if payload_id in (None, 'empty') or not catalog['payloads'].get(payload_id):
        blockers.append('registered_payload_missing')
    if region.get('target_pose') is None:
        blockers.append('placement_pose_missing')
    base = {'schema_version': 1, 'provenance': payload.get('provenance', 'offline'),
            'ready_for_replay': False, 'trial': None, 'blockers': blockers,
            'hardware_blockers': list(dict.fromkeys(candidate.get('blockers', []) + check['readiness_issues'] +
                ['full_robot_trajectory_not_checked', 'hand_geometry_not_calibrated', 'physical_evidence_missing'])),
            'hardware_ready': False, 'execution_allowed': False, 'collision_checked_trajectory': False,
            'robot_commands_sent': 0}
    if blockers:
        return base
    if region.get('frame_id') != 'torso_link':
        raise ValueError('placement region must be registered in torso_link')
    registered_payload = catalog['payloads'][payload_id]
    if registered_payload['attachment_link'] != 'left_grasp_tcp':
        raise ValueError('left hand requires a left_grasp_tcp payload')
    pick_tcp = validate_transform(candidate['T_torso_tcp'])
    if not np.allclose(_matrix(candidate['grasp_goal']), pick_tcp, atol=1e-9, rtol=0):
        raise ValueError('grasp goal differs from candidate TCP transform')
    pregrasp = _goal(_matrix(candidate['pregrasp_goal']))
    pick_object = _matrix(request['object_pose_torso'])
    registration = scene.get('object_registrations', {}).get(target_id, {})
    if not registration:
        base['blockers'].append('object_pose_registration_missing')
        return base
    if (registration.get('catalog_object_id') != obj['id'] or not registration.get('evidence_id')
            or registration.get('provenance') not in {'synthetic', 'recorded_measurement'}
            or not np.allclose(_matrix(registration['pose_torso']), pick_object, atol=1e-9, rtol=0)):
        raise ValueError('object pose must match the selected target registration')
    place_object = _matrix({'frame': 'torso_link', 'position': region['target_pose']['position_m'],
                            'quaternion_xyzw': region['target_pose']['quaternion_xyzw']})
    tcp_object = np.linalg.inv(pick_tcp) @ pick_object
    grasp_binding = {'candidate_id': candidate['id'], 'scene_observation_id': scene['observation_id'],
                     'target_id': target_id, 'grasp_frame': adapted['grasp_frame'], 'hand': adapted['hand']}
    payload_binding = registered_payload.get('grasp_binding', {})
    if not payload_binding:
        base['blockers'].append('payload_grasp_binding_missing')
        return base
    if (any(payload_binding.get(key) != value for key, value in grasp_binding.items())
            or not np.allclose(validate_transform(payload_binding.get('T_tcp_object')), tcp_object, atol=1e-9, rtol=0)):
        raise ValueError('payload COM/inertia registration belongs to a different grasp/TCP relation')
    place_tcp = place_object @ np.linalg.inv(tcp_object)
    clearance = number(request['clearance_m'], 'clearance_m')
    if not 0 < clearance <= .5:
        raise ValueError('clearance_m must be in (0, 0.5]')
    lift, hover = pick_tcp.copy(), place_tcp.copy()
    lift[2, 3] += clearance
    hover[2, 3] += clearance
    width_evidence = request.get('width_evidence', {})
    if not width_evidence:
        base['blockers'].append('object_width_evidence_missing')
        return base
    width = number(request['object_width_m'], 'object_width_m')
    if (any(width_evidence.get(key) != value for key, value in grasp_binding.items())
            or not width_evidence.get('evidence_id')
            or width_evidence.get('provenance') not in {'synthetic', 'recorded_measurement'}
            or number(width_evidence.get('object_width_m')) != width
            or not np.allclose(validate_transform(width_evidence.get('T_torso_tcp')), pick_tcp, atol=1e-9, rtol=0)):
        raise ValueError('object width evidence must match the selected grasp, target and TCP')
    if candidate.get('width_m') is not None and number(candidate['width_m']) < width:
        base['blockers'].append('candidate_aperture_smaller_than_measured_object_width')
        return base
    commands = {phase: legacy_commands(width, phase, adapted['profile_id'])
                for phase in ('preopen', 'close', 'release')}
    if commands['preopen']['target_width_m'] < request['object_width_m']:
        base['blockers'].append('legacy_preopen_narrower_than_object')
        return base
    goals = {'approach': pregrasp, 'grasp': _goal(pick_tcp),
             'transport': _goal(hover), 'preplace': _goal(place_tcp)}
    segments = {stage: [copy.deepcopy(goal)] for stage, goal in goals.items()}
    segments['transport'] = [_goal(lift), _goal(hover)]
    # Keep the entire observed OBB in the TCP-attached payload, including the
    # prior registered collision envelope. Target removal alone is unsafe.
    target_points = _corners(targets[0])
    points_tcp = (target_points - pick_tcp[:3, 3]) @ pick_tcp[:3, :3]
    old = registered_payload['collision']
    lower = np.minimum(points_tcp.min(0), np.array(old['center_m']) - np.array(old['size_m']) / 2)
    upper = np.maximum(points_tcp.max(0), np.array(old['center_m']) + np.array(old['size_m']) / 2)
    registered_payload['collision'] = {'center_m': ((lower+upper)/2).tolist(), 'size_m': (upper-lower).tolist()}
    registered_payload['verified'] = False
    registered_payload['collision_source'] = 'union_of_observed_target_and_registered_payload'
    loaded, released = copy.deepcopy(scene), copy.deepcopy(scene)
    loaded['boxes'] = [b for b in loaded['boxes'] if b['name'] != target_id]
    moved = next(b for b in released['boxes'] if b['name'] == target_id)
    target_transform = _matrix({'position': moved['position'], 'quaternion_xyzw': moved['quaternion_xyzw']})
    destination = _goal(place_object @ np.linalg.inv(pick_object) @ target_transform)
    moved.update(position=destination['position'], quaternion_xyzw=destination['quaternion_xyzw'])
    for revision, phase_scene in enumerate((loaded, released), start=1):
        phase_scene.update(revision=scene['revision']+revision, onsite_verified=False,
                           provenance='predicted_symbolic_scene')
    binding = {'scene_id': scene['observation_id'], 'camera_id': observation['camera_serial'],
               'camera_transform_id': observation.get('camera_transform_id', 'embedded-extrinsics'),
               'target_id': target_id, 'T_torso_camera_used': camera.tolist()}
    trial = {'trial_id': request['trial_id'], 'object_id': obj['id'], 'region_id': region['id'],
             'arm': 'left', 'object_width_m': width, 'goals': goals}
    return {**base, 'ready_for_replay': True, 'trial': trial, 'motion_segments': segments,
            'catalog': catalog, 'scenes': {'empty': scene, 'loaded': loaded, 'released': released},
            'state': state, 'hand_commands': commands, 'binding': binding,
            'T_tcp_object': tcp_object.tolist(), 'payload_id': payload_id,
            'scope': 'Object-relative goals and symbolic task replay; no IK or collision-checked robot trajectory.'}


class _Simulation:
    supports_live = False
    native_interface_verified = False
    source_provenance = 'synthetic'

    def __init__(self, bundle, data):
        self.bundle, self.data = bundle, copy.deepcopy(data)
        self.payload_id, self.state_revision, self.load_revision = 'empty', 0, 0
        self.indices, self.snapshots, self.actions, self.monitors = {}, {}, [], {}
        self.closed = self.opened = False
        self.evidence_ids = set()
        self.time = -1.
        self.frame_sequence = {}
        self.scene_capture = self.scene_receipt = None
        self.scene_deadline = None

    def snapshot(self, stage, trial):
        self.snapshots[stage] = self.snapshots.get(stage, 0)+1
        if self.data.get('state_change_before_dispatch') == stage and self.snapshots[stage] == 2:
            self.state_revision += 1
        return {'state_revision': self.state_revision, 'load_revision': self.load_revision,
                'payload_id': self.payload_id, 'provenance': 'synthetic',
                'joint_positions': copy.deepcopy(self.bundle['state']['joint_positions'])}

    def plan(self, stage, trial, snapshot):
        if stage not in self.bundle['motion_segments']:
            raise ValueError('this replay requires a fresh compiled goal for correction')
        if trial['goals'][stage] != self.bundle['trial']['goals'][stage]:
            raise ValueError('phase goal changed after task compilation')
        row = self.data.get('motion_outcomes', {}).get(stage, {})
        if row.get('planned') is not True:
            raise ValueError('explicit synthetic planning outcome missing or failed: '+stage)
        return {'plan_id': trial['trial_id']+':'+stage, 'stage': stage, 'valid': True,
                'state_revision': snapshot['state_revision'], 'load_revision': snapshot['load_revision'],
                'segments': copy.deepcopy(self.bundle['motion_segments'][stage]),
                'provenance': 'synthetic', 'evidence_scope': 'symbolic_candidate_task_replay_not_collision_checked'}

    def execute(self, plan, snapshot):
        from .grasp_monitor import run_monitor_replay
        stage = plan['stage']
        monitor_input = self.data.get('monitor_sequences', {}).get(stage)
        if monitor_input is None:
            raise ValueError('explicit scene monitor sequence missing for '+stage)
        if monitor_input.get('provenance') != 'synthetic' or monitor_input.get('plan') != {
                'plan_id': plan['plan_id'], 'binding': self.bundle['binding']}:
            raise ValueError('monitor sequence is not bound to the compiled phase plan and scene')
        policy = monitor_input.get('policy', {})
        for event in monitor_input.get('events', []):
            received = number(event.get('receipt_time_s'), 'receipt_time_s')
            if received < self.time:
                raise ValueError('task-level clock moved backwards between phases')
            self.time = received
            if event.get('type') == 'observation':
                captured = number(event.get('captured_time_s'), 'captured_time_s')
                source = event.get('binding', {}).get('camera_id')
                sequence = event.get('frame_sequence')
                if type(sequence) is not int or sequence <= self.frame_sequence.get(source, -1):
                    raise ValueError('task-level frame sequence was reused between phases')
                if self.scene_capture is not None and captured <= self.scene_capture:
                    raise ValueError('task-level scene capture was reused between phases')
                if self.scene_deadline is not None and received > self.scene_deadline:
                    raise ValueError('scene observation expired between task phases')
                self.frame_sequence[source] = sequence
                self.scene_capture, self.scene_receipt = captured, received
                self.scene_deadline = min(captured+number(policy.get('max_observation_age_s', 1.)),
                                          received+number(policy.get('max_observation_gap_s', 1.)))
        monitor = run_monitor_replay(monitor_input)
        self.monitors[stage] = monitor
        if monitor['status'] != 'completed_simulated':
            raise ValueError('scene monitor blocked phase: '+monitor['status'])
        self.state_revision += 1
        return {'status': self.data['motion_outcomes'][stage].get('status'), 'plan_id': plan['plan_id'],
                'provenance': 'synthetic', 'segments': plan['segments'], 'robot_commands_sent': 0}

    def close(self, trial):
        self.actions.append('close')
        if self.data.get('gripper_ack', {}).get('close') is not True:
            raise ValueError('synthetic close acknowledgement missing or failed')
        self.closed = True
        return {'ack': True, 'provenance': 'synthetic', 'command': self.bundle['hand_commands']['close']}

    def open(self, trial):
        self.actions.append('open')
        if self.data.get('gripper_ack', {}).get('open') is not True:
            raise ValueError('synthetic open acknowledgement missing or failed')
        self.opened = True
        return {'ack': True, 'provenance': 'synthetic', 'command': self.bundle['hand_commands']['release']}

    def observe(self, stage, trial):
        rows = self.data.get('observations', {}).get(stage, [])
        index = self.indices.get(stage, 0)
        if index >= len(rows):
            raise ValueError('synthetic observation missing or exhausted: '+stage)
        row = copy.deepcopy(rows[index]); self.indices[stage] = index+1
        if (row.get('trial_id') != trial['trial_id'] or row.get('object_id') != trial['object_id']
                or row.get('stage') != stage or row.get('binding') != self.bundle['binding']
                or row.get('clock_source') != 'local_monotonic_recording'
                or row.get('source_kind') not in {'external_metrology', 'external_observation', 'tactile_sensor'}):
            raise ValueError('observation stage/trial/object/scene/clock binding mismatch')
        captured = number(row.get('captured_time_s'), 'captured_time_s')
        received = number(row.get('receipt_time_s'), 'receipt_time_s')
        if captured <= self.time or received < captured or received-captured > 1.:
            raise ValueError('task observation is stale or has an invalid local timestamp')
        if self.scene_deadline is None or received > self.scene_deadline:
            raise ValueError('scene observation expired before task observation/action')
        self.time = received
        if not row.get('evidence_id') or row['evidence_id'] in self.evidence_ids:
            raise ValueError('missing or reused observation evidence')
        self.evidence_ids.add(row['evidence_id'])
        if stage == 'hold' and row.get('grasp_verified') is True and self.closed and not self.opened:
            if self.payload_id == 'empty':
                self.payload_id = self.bundle['payload_id']; self.load_revision += 1
        if stage == 'settle' and row.get('released') is True and row.get('settled') is True and self.opened:
            self.payload_id = 'empty'; self.load_revision += 1
        return row


def run_task_replay(payload):
    bundle = compile_task(payload)
    report = {'schema_version': 1, 'provenance': 'synthetic', 'bundle': bundle,
              'execution_allowed': False, 'robot_commands_sent': 0, 'physical_grasp_verified': False,
              'physical_stop_verified': False, 'collision_checked_trajectory': False}
    if not bundle['ready_for_replay']:
        return {**report, 'status': 'blocked', 'blockers': bundle['blockers'], 'attempt': None}
    simulation = payload.get('simulation', {})
    if simulation.get('provenance') != 'synthetic' or simulation.get('execution_allowed') is not False:
        raise ValueError('explicit synthetic simulation with execution_allowed=false required')
    for rows in simulation.get('observations', {}).values():
        if not isinstance(rows, list) or any(row.get('provenance') != 'synthetic' for row in rows):
            raise ValueError('every simulation observation must explicitly be synthetic')
    adapter = _Simulation(bundle, simulation)
    task = SortingTask(bundle['catalog'], planner=adapter, executor=adapter, gripper=adapter, observer=adapter)
    attempt = task.run(bundle['trial'], mode='replay')
    return {**report, 'status': 'completed_simulated' if attempt['terminal_state'] == 'completed' else 'failed_simulated',
            'attempt': attempt, 'final_payload_id': adapter.payload_id,
            'simulation_actions': adapter.actions, 'monitors': adapter.monitors}
