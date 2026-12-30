#!/usr/bin/python3
"""Replay only recorded JointState and candidate A; no controller or sensor connection."""
import os
from common import load_recorded_inputs, require_offline_environment


def main():
    require_offline_environment()
    data = load_recorded_inputs(os.environ['G1D_REPLAY_METADATA'], os.environ['G1D_REPLAY_STATE'])
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import PoseStamped
    rclpy.init()
    node = Node('recorded_predecessor_inputs')
    state = JointState()
    state.name = data['joint_state']['name']
    state.position = data['joint_state']['position']
    state.velocity = [0.] * len(state.name)
    candidate = PoseStamped()
    candidate.header.frame_id = data['candidate']['frame_id']
    candidate.pose.position.x, candidate.pose.position.y, candidate.pose.position.z = data['candidate']['position']
    (candidate.pose.orientation.x, candidate.pose.orientation.y,
     candidate.pose.orientation.z, candidate.pose.orientation.w) = data['candidate']['quaternion_xyzw']
    states = node.create_publisher(JointState, 'joint_states', 20)
    targets = node.create_publisher(PoseStamped, 'anygrasp/left_target_candidate_a', 20)

    def publish():
        stamp = node.get_clock().now().to_msg()
        state.header.stamp = stamp
        candidate.header.stamp = stamp
        states.publish(state)
        targets.publish(candidate)

    node.create_timer(.05, publish)
    node.get_logger().info('Recorded predecessor inputs only; no hardware feedback')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
