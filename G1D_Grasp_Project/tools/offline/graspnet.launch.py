"""Isolated, controller-free MoveIt. Invoke through g1d-offline-moveit."""
import os
from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    if os.environ.get('ROS_DOMAIN_ID') != '91' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
        raise RuntimeError('offline wrapper required (domain 91, localhost only)')
    cfg = MoveItConfigsBuilder('G1_D', package_name='g1_d_moveit_config').to_moveit_configs()
    params = cfg.to_dict()
    params.update(allow_trajectory_execution=False,
                  disable_capabilities='move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupMoveAction', publish_robot_description=True,
                  publish_robot_description_semantic=True, publish_planning_scene=True,
                  publish_geometry_updates=True, publish_state_updates=True, publish_transforms_updates=True)
    tf = [('/tf', '/offline_graspnet/tf'), ('/tf_static', '/offline_graspnet/tf_static')]
    return LaunchDescription([
        Node(package='moveit_ros_move_group', executable='move_group', namespace='offline_graspnet',
             parameters=[params], remappings=tf, output='screen'),
        Node(package='robot_state_publisher', executable='robot_state_publisher', namespace='offline_graspnet',
             parameters=[cfg.robot_description], remappings=tf, output='screen'),
        Node(package='tf2_ros', executable='static_transform_publisher', namespace='offline_graspnet',
             arguments=['0','0','0','0','0','0','world','AGV_link'], remappings=tf),
        Node(package=None, executable=str(Path(__file__).with_name('static_state.py')),
             namespace='offline_graspnet', parameters=[cfg.robot_description], output='screen'),
    ])
