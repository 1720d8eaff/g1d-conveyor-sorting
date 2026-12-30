"""Construct a passive recorder for the real conveyor workbench."""
import json
from pathlib import Path

from .hardware_control import BoardHTTPClient
from .conveyor_height_teaching import read_only_tcp_pose


CONFIG_FIELDS = (
    'lift_reference_m', 'lift_reference_source', 'conveyor_target_motion',
    'conveyor_scene_settings', 'conveyor_grasp_execution_mode', 'conveyor_tracking_speed_profile',
    'conveyor_grasp_speed_scale',
    'conveyor_grasp_robot_left_offset_m', 'conveyor_grasp_camera_right_offset_m',
    'conveyor_grasp_upward_offset_m', 'conveyor_grasp_robot_forward_offset_m',
)


def create_recorder(root, context):
    from .trajectory_recorder import TrajectoryRecorder
    root = Path(root)
    config_path = root / 'config/hardware.json'
    config = json.loads(config_path.read_text())
    settings_path = root / 'config/trajectory_recording.json'
    settings = json.loads(settings_path.read_text()) if settings_path.is_file() else {}
    if settings.get('enabled', True) is False:
        return None
    destination = settings.get('web_directory', str(root / 'runs/robot_trajectories'))
    if not isinstance(destination, str) or not destination.strip():
        raise ValueError('web_directory 需要有效的数据保存路径')
    directory = Path(destination).expanduser()
    if not directory.is_absolute():
        directory = root / directory
    # An independent timeout-bound GET client; recording never uses a writer
    # or sends a robot action, including when it is stopped or closed.
    reader = BoardHTTPClient(config['forwarded_url'], root / config['token_file'], timeout=.4)

    def metadata():
        current = json.loads(config_path.read_text())
        height_path = root / 'config/conveyor_taught_height.json'
        height = json.loads(height_path.read_text()) if height_path.is_file() else None
        prepared = getattr(context.workflow.adapter, 'prepared', None) or {}
        return dict(project_root=str(root.resolve()),
                    hardware_settings={k: current[k] for k in CONFIG_FIELDS if k in current},
                    taught_height=height, prepared_run_dir=prepared.get('run_dir'),
                    baseline=context.baseline,
                    tcp_semantics='URDF FK from measured joints with boot-bound column reference; not independent pose measurement',
                    torque_available=False, image_recording=False)

    def pose(live):
        current = json.loads(config_path.read_text())
        return read_only_tcp_pose(root, live, current)

    return TrajectoryRecorder(directory,
                              lambda: reader.request('/state/live'), context.workflow.snapshot,
                              metadata_provider=metadata, pose_reader=pose, rate_hz=10.)
