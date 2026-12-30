"""Controller-free MoveIt in domain 91; retain only MoveGroup's planning action."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMESPACE, offline_moveit_parameters, remappings, require_offline_environment
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    require_offline_environment()
    cfg = MoveItConfigsBuilder('G1_D', package_name='g1_d_moveit_config').to_moveit_configs()
    return LaunchDescription([
        Node(package='moveit_ros_move_group', executable='move_group', namespace=NAMESPACE,
             parameters=[offline_moveit_parameters(cfg.to_dict())], remappings=remappings(), output='screen'),
        Node(package='robot_state_publisher', executable='robot_state_publisher', namespace=NAMESPACE,
             parameters=[cfg.robot_description], remappings=remappings(), output='screen'),
        Node(package='tf2_ros', executable='static_transform_publisher', namespace=NAMESPACE,
             arguments=['0', '0', '0', '0', '0', '0', 'world', 'AGV_link'], remappings=remappings()),
        Node(package=None, executable=str(Path(__file__).with_name('recorded_inputs.py')),
             namespace=NAMESPACE, output='screen'),
    ])
