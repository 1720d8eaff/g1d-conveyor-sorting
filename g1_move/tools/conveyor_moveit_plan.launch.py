"""Existing predecessor MoveIt model, with execution disabled for live preflight.

The model AGV origin is 113 mm above its rendered floor. Column extension is
provided once by the explicit JointState reference, not a second world lift.
No relay, hardware controller, gripper, or ARM service is started here.
"""
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    config = MoveItConfigsBuilder('G1_D', package_name='g1_d_moveit_config').to_moveit_configs()
    return LaunchDescription([
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='conveyor_model_floor_reference',
             arguments=['0', '0', '0.113', '0', '0', '0', 'world', 'AGV_link']),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[config.robot_description]),
        Node(package='moveit_ros_move_group', executable='move_group', output='screen',
             parameters=[config.to_dict(), {
                 'allow_trajectory_execution': False,
                 'publish_robot_description_semantic': True,
                 'publish_planning_scene': True,
                 'publish_geometry_updates': True,
                 'publish_state_updates': True,
                 'publish_transforms_updates': True,
             }]),
    ])
