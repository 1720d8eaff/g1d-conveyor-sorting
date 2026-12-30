#!/usr/bin/python3
"""Synthetic zero joint state, published only in isolated domain 91."""
import os
import xml.etree.ElementTree as ET
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
assert os.environ.get('ROS_DOMAIN_ID') == '91' and os.environ.get('ROS_LOCALHOST_ONLY') == '1'
rclpy.init()
node = Node('synthetic_joint_states', automatically_declare_parameters_from_overrides=True)
root = ET.fromstring(node.get_parameter('robot_description').value)
msg = JointState()
for joint in root.findall('joint'):
    if joint.get('type') != 'fixed' and joint.find('mimic') is None:
        msg.name.append(joint.get('name'))
        limit = joint.find('limit')
        lower = float(limit.get('lower', '0')) if limit is not None else 0.
        upper = float(limit.get('upper', '0')) if limit is not None else 0.
        msg.position.append(min(upper, max(lower, 0.)))
pub = node.create_publisher(JointState, 'joint_states', 10)
def publish():
    msg.header.stamp = node.get_clock().now().to_msg()
    pub.publish(msg)
node.create_timer(.1, publish)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    node.destroy_node()
    rclpy.shutdown()
