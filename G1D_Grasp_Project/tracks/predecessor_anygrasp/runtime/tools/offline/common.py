"""Small input and environment adapters for the restored planner, without ROS imports."""
import json
import math
import os
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[2]
NAMESPACE = '/predecessor_replay'
LEFT_JOINTS = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
    'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint',
    'left_wrist_pitch_joint', 'left_wrist_yaw_joint']
ROS_ENV_KEYS = ('ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY', 'RMW_IMPLEMENTATION', 'CYCLONEDDS_URI')
ENDPOINTS = ('move_action', 'execute_trajectory', 'get_planning_scene', 'apply_planning_scene',
    'check_state_validity', 'compute_ik', 'compute_fk', 'compute_cartesian_path',
    'joint_states', 'display_planned_path', 'anygrasp/left_target_candidate_a',
    'g1_d/trajectory_status', 'tf', 'tf_static')


def require_offline_environment():
    if os.environ.get('ROS_DOMAIN_ID') != '91' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
        raise RuntimeError('Predecessor replay requires domain 91 and localhost-only DDS')


def import_preserving_offline_environment(callback):
    require_offline_environment()
    before = {key: os.environ.get(key) for key in ROS_ENV_KEYS}
    try:
        return callback()
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        require_offline_environment()


def remappings():
    return [('/' + name, NAMESPACE + '/' + name) for name in ENDPOINTS]


def install_offline_init(rclpy):
    original_init = rclpy.init

    def isolated_init(*, args=None, **kwargs):
        require_offline_environment()
        ros_args = ['--ros-args', '-r', '__ns:=' + NAMESPACE]
        for source, destination in remappings():
            ros_args.extend(['-r', source + ':=' + destination])
        return original_init(args=ros_args, **kwargs)

    rclpy.init = isolated_init


def execution_disabled(*args, **kwargs):
    raise RuntimeError('Predecessor replay is plan-only: execution and hand commands are unavailable')


def offline_moveit_parameters(parameters):
    result = dict(parameters)
    for name in ('moveit_controller_manager', 'moveit_simple_controller_manager', 'trajectory_execution'):
        result.pop(name, None)
    result.update(allow_trajectory_execution=False, moveit_manage_controllers=False,
        disable_capabilities='move_group/MoveGroupExecuteTrajectoryAction',
        publish_robot_description=True, publish_robot_description_semantic=True,
        publish_planning_scene=True, publish_geometry_updates=True,
        publish_state_updates=True, publish_transforms_updates=True)
    return result


def finite_vector(values, count):
    result = [float(value) for value in values]
    if len(result) != count or not all(math.isfinite(value) for value in result):
        raise ValueError(f'Recorded inputs require {count} finite numbers')
    return result


def load_recorded_inputs(metadata_path, state_path):
    metadata_path, state_path = Path(metadata_path).resolve(), Path(state_path).resolve()
    metadata = json.loads(metadata_path.read_text())
    report = json.loads(state_path.read_text())
    state = report['joint_state']
    names = list(state['name'])
    positions = finite_vector(state['position'], len(names))
    if len(set(names)) != len(names):
        raise ValueError('Recorded joint names contain duplicates')
    if metadata['joint_names'] != LEFT_JOINTS:
        raise ValueError('Metadata must describe the original seven left-arm joints')
    start = finite_vector(metadata['initial_measured_positions_rad'], 7)
    for name, value in zip(LEFT_JOINTS, start):
        positions[names.index(name)] = value
    position = finite_vector(metadata['live_anygrasp_position_before_manual_reference'], 3)
    quaternion = finite_vector(metadata['live_anygrasp_quaternion_before_manual_reference'], 4)
    if sum(value * value for value in quaternion) < 1e-12:
        raise ValueError('Recorded candidate quaternion is zero')
    return {'schema': 'g1d_predecessor_recorded_inputs_v1', 'execution_allowed': False,
        'source': 'recorded_state_and_candidate_A_replay',
        'metadata_file': str(metadata_path), 'state_file': str(state_path),
        'joint_state': {'name': names, 'position': positions},
        'candidate': {'frame_id': metadata['target_frame'], 'position': position,
                      'quaternion_xyzw': quaternion},
        'left_start_source': 'metadata.initial_measured_positions_rad',
        'limitation': 'Historical inputs are republished with current timestamps for offline sampling; '
                      'other joints retain the recorded bridge values, not current physical feedback.'}
