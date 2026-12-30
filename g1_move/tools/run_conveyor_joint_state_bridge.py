#!/usr/bin/env python3
"""Publish read-only real upper joints plus explicit lift/wheel model references.

Does not start robot services, use a robot SDK, or send hardware writes.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--lift-reference-m', type=float,
                        help='Fixed diagnostic model reference; default follows verified current-boot column results in hardware.json')
    args = parser.parse_args(argv)
    if args.lift_reference_m is not None and (not math.isfinite(args.lift_reference_m)
                                            or not 0. <= args.lift_reference_m <= .5):
        parser.error('--lift-reference-m must be finite and within 0..0.5 m')

    # ROS is imported only by this explicit launcher, never by pure validation.
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from g1_move.conveyor_joint_state import JointStateReader, ConfiguredJointStateReader
    from g1_move.conveyor_protection import LOWSTATE_MAX_AGE_S
    from g1_move.hardware_control import BoardHTTPClient

    root = args.root.resolve()
    config = json.loads((root / 'config/hardware.json').read_text())
    client = BoardHTTPClient(config['forwarded_url'], root / config['token_file'], timeout=.1)
    reader = (ConfiguredJointStateReader(client, root / 'config/hardware.json')
              if args.lift_reference_m is None else
              JointStateReader(client, lift_reference_m=args.lift_reference_m))

    class ReadOnlyJointStateNode(Node):
        def __init__(self):
            super().__init__('conveyor_readonly_joint_state')
            self.publisher = self.create_publisher(JointState, '/joint_states', 10)
            self.provenance = self.create_publisher(String, '/conveyor/joint_state_provenance', 10)
            self.last_error = None
            self.timer = self.create_timer(.05, self.publish_sample)
            reference = ('following verified current-boot column results in hardware.json; '
                         'waiting without publication until confirmed'
                         if args.lift_reference_m is None else
                         f'fixed diagnostic lift={args.lift_reference_m:.9f} m')
            self.get_logger().info(
                'Read-only board state -> /joint_states; 16 measured upper joints; ' + reference + '. '
                'Wheel zero and equal-split LZ_mt/it lift are MODEL REFERENCES, NOT measured axes. '
                'No hardware writes or execution authority.')

        def publish_sample(self):
            try:
                result = reader.poll()
                if result is None:
                    return
                metadata = result['metadata']
                age = time.monotonic() - metadata['estimated_source_receive_monotonic_s']
                if not 0. <= age <= LOWSTATE_MAX_AGE_S:
                    raise ValueError('state expired before ROS publication')
                now = self.get_clock().now()
                stamp_ns = now.nanoseconds - int(age * 1_000_000_000)
                if stamp_ns < 0:
                    raise ValueError('ROS clock cannot represent source receipt time')
                message = JointState()
                message.header.stamp = Time(nanoseconds=stamp_ns, clock_type=now.clock_type).to_msg()
                message.name, message.position, message.velocity = result['name'], result['position'], result['velocity']
                metadata.update(age_sec=age, ros_stamp_ns=stamp_ns)
                details = String()
                details.data = json.dumps(metadata, allow_nan=False)
                self.provenance.publish(details)
                self.publisher.publish(message)
                self.last_error = None
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                if error != self.last_error:
                    self.get_logger().warning('No JointState published: ' + error)
                    self.last_error = error

    rclpy.init(args=[])
    node = None
    try:
        node = ReadOnlyJointStateNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
