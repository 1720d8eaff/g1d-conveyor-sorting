#!/usr/bin/env python3
"""Validate cube UDP packets and publish semantic observations only."""
import json
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cube_grasp.core import MAX_PACKET_BYTES
from cube_grasp.adaptive import decode_adaptive_packet, load_adaptive_settings


def main():
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    config, calibration, settings_hash = load_adaptive_settings(ROOT)
    rclpy.init()
    node = Node("color_cube_observation_bridge")
    publisher = node.create_publisher(String, "/color_cube/observations", 10)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", config["network"]["port"]))
    sock.setblocking(False)
    sequence = {}
    last_warning = 0.

    def receive():
        nonlocal last_warning
        # Drain the queue but publish only the newest valid frame. Queued data
        # must never be counted as multiple freshly captured observations.
        newest = None
        for _ in range(100):
            try:
                raw, source = sock.recvfrom(MAX_PACKET_BYTES+1)
            except BlockingIOError:
                break
            try:
                if source[0] != config["network"]["source_ip"]:
                    raise ValueError("unexpected camera source IP")
                p = decode_adaptive_packet(raw, config, calibration, settings_hash, time.time())
                if p["seq"] <= sequence.get(p["session"], -1):
                    continue
                sequence[p["session"]] = p["seq"]
                if len(sequence) > 32:
                    sequence.pop(next(iter(sequence)))
                if newest is None or p["capture_unix_s"] > newest["capture_unix_s"]:
                    newest = p
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                if time.monotonic()-last_warning > 2:
                    node.get_logger().warning(f"Discarded cube observation: {exc}")
                    last_warning = time.monotonic()
        if newest is not None:
            message = String()
            message.data = json.dumps(newest, allow_nan=False)
            publisher.publish(message)

    node.create_timer(.02, receive)
    print("Color cube bridge ready. /color_cube/observations", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
