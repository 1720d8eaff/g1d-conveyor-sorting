#!/usr/bin/env python3
"""Persistent board ROS bridge. JSONL on stdin/stdout; no serial/force writes.

``stop`` sends the original controller's RELEASE once. It is not a motor brake.
Controller ACKs are never presented as measured contact or completed motion.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time

FINGER_NAMES = ["Pinky", "Ring Finger", "Middle Finger", "Index Finger", "Thumb Flexion", "Thumb Abduction"]


class HandBridgeProtocol:
    """Keep ROS callbacks live while one command waits for an acknowledgement."""

    def __init__(self, session, publish_width, publish_command, emit, *, clock=time.monotonic):
        self.session, self.publish_width, self.publish_command = session, publish_width, publish_command
        self.emit, self.clock = emit, clock
        self.last_seq, self.frame_seq = 0, 0
        self.pending = None
        self.width_ready = self.stopped = False
        self.rows = {"angle": None, "force": None}
        self.controller = None

    def output(self, kind, **fields):
        self.emit(dict(schema_version=1, type=kind, session=self.session,
                       board_monotonic_s=self.clock(), physical_grasp_verified=False, **fields))

    def ack(self, command, status, **fields):
        self.output("ack", seq=command["seq"], command=command["op"], status=status, **fields)

    def receive(self, command, *, connected=True):
        if not isinstance(command, dict) or command.get("session") != self.session:
            self.output("protocol_error", error="session_mismatch")
            return
        if command.get("type") == "ping":
            token = command.get("token")
            if isinstance(token, str) and len(token) <= 80:
                self.output("pong", token=token)
            return
        seq, op = command.get("seq"), command.get("op")
        if type(seq) is not int or seq <= self.last_seq:
            self.output("protocol_error", error="nonincreasing_command_sequence")
            return
        self.last_seq = seq
        if op not in ("preopen", "close", "stop"):
            self.output("protocol_error", error="unknown_command")
            return
        if not connected:
            self.ack(command, "rejected", error="original_controller_unavailable")
            return
        if op == "stop":
            if self.pending is not None:
                self.ack(self.pending, "cancelled", error="release_requested")
            self.pending = None
            if self.stopped:
                self.ack(command, "already_stopped", effect="no_second_release")
                return
            self.stopped, self.width_ready = True, False
            self.publish_command("RELEASE")
            self.ack(command, "published", effect="release_to_78mm_not_motor_brake")
            self.pending = dict(command, phase="RELEASE_COMMAND_SENT", deadline=self.clock() + 2.)
            return
        if self.stopped or self.pending is not None:
            self.ack(command, "rejected", error="session_stopped" if self.stopped else "command_in_progress")
            return
        if op == "preopen":
            width = command.get("width_m")
            if type(width) not in (float, int) or not math.isfinite(width) or not .025 <= width <= .078:
                self.ack(command, "rejected", error="object_width_out_of_range")
                return
            self.width_ready = False
            self.pending = dict(command, phase="WIDTH_READY", deadline=self.clock() + 2.)
            self.publish_width(float(width))
            self.ack(command, "accepted", phase="waiting_width_ack")
        elif not self.width_ready:
            self.ack(command, "rejected", error="preopen_width_not_ready")
        else:
            self.pending = dict(command, phase="CLOSE_COMMAND_SENT", deadline=self.clock() + 2.)
            self.publish_command("CLOSE")
            self.ack(command, "published")

    def state(self, value):
        state = str(value).strip().upper()
        self.controller = dict(state=state, received_board_monotonic_s=self.clock(),
                               evidence="controller_ack_not_measured_contact")
        pending = self.pending
        if pending is None:
            return
        if state == "ERROR":
            self.ack(pending, "rejected", error="controller_error")
            self.pending, self.width_ready = None, False
        elif state == pending["phase"]:
            if state == "WIDTH_READY":
                self.width_ready = True
                pending.update(phase="PREOPEN_COMMAND_SENT", deadline=self.clock() + 2.)
                self.publish_command("PREOPEN")
                self.ack(pending, "published")
            else:
                self.ack(pending, "controller_ack", controller_state=state,
                         evidence="command_sent_not_motion_complete")
                self.pending = None

    def feedback(self, kind, values, finger_ids, finger_names):
        if (kind not in self.rows or list(finger_ids) != [1, 2, 3, 4, 5, 6]
                or list(finger_names) != FINGER_NAMES or len(values) != 6
                or any(type(v) is not int or not -32768 <= v <= 32767 for v in values)):
            if kind in self.rows:
                self.rows[kind] = None
            self.output("feedback_error", channel=kind, error="invalid_six_channel_feedback")
            return
        self.rows[kind] = dict(values=list(values), finger_ids=list(finger_ids), finger_names=list(finger_names),
                               received_board_monotonic_s=self.clock(),
                               native_unit="0.1_degree" if kind == "angle" else "raw_register_physical_unit_unverified")

    def tick(self):
        if self.pending is not None and self.clock() >= self.pending["deadline"]:
            self.ack(self.pending, "timeout", error="controller_ack_timeout_no_retry")
            self.pending, self.width_ready = None, False

    def snapshot(self, publishers):
        self.frame_seq += 1
        self.output("feedback", frame_seq=self.frame_seq, angle=self.rows["angle"], force=self.rows["force"],
                    controller=self.controller, publishers=publishers, source="original_rh56h1_ros_driver",
                    hand_unique_serial_verified=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    args = parser.parse_args(argv)
    import rclpy
    from rclpy.node import Node
    from service_interfaces.msg import GetAngleAct1, GetForceAct1
    from std_msgs.msg import Float32, String
    rclpy.init()
    node = Node("conveyor_hand_stream_bridge")
    width_pub = node.create_publisher(Float32, "/virtual_gripper/object_width", 10)
    command_pub = node.create_publisher(String, "/virtual_gripper/command", 10)
    protocol = HandBridgeProtocol(args.session,
        lambda width: width_pub.publish(Float32(data=width)),
        lambda command: command_pub.publish(String(data=command)),
        lambda packet: print(json.dumps(packet, allow_nan=False, separators=(",", ":")), flush=True))
    subscriptions = [
        node.create_subscription(GetAngleAct1, "/angle_data",
            lambda msg: protocol.feedback("angle", list(msg.angle_values), list(msg.finger_ids), list(msg.finger_names)), 10),
        node.create_subscription(GetForceAct1, "/force_data",
            lambda msg: protocol.feedback("force", list(msg.force_values), list(msg.finger_ids), list(msg.finger_names)), 10),
        node.create_subscription(String, "/virtual_gripper/state", lambda msg: protocol.state(msg.data), 10),
    ]
    incoming, ended = queue.Queue(maxsize=32), threading.Event()

    def read_input():
        try:
            for line in sys.stdin:
                if len(line) > 16384:
                    break
                try:
                    packet = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                    incoming.put(packet, timeout=.1)
                except (ValueError, queue.Full):
                    break
        finally:
            ended.set()

    threading.Thread(target=read_input, name="hand-jsonl-input", daemon=True).start()
    protocol.output("ready", stop_effect="RELEASE_once_not_motor_brake", automatic_command_retry=False)
    next_snapshot = next_publishers = 0.
    publishers = {}
    try:
        while rclpy.ok() and not ended.is_set():
            rclpy.spin_once(node, timeout_sec=.01)
            while not incoming.empty():
                packet = incoming.get_nowait()
                connected = command_pub.get_subscription_count() > 0
                if isinstance(packet, dict) and packet.get("op") == "preopen":
                    connected = connected and width_pub.get_subscription_count() > 0
                protocol.receive(packet, connected=connected)
            now = time.monotonic()
            protocol.tick()
            if now >= next_publishers:
                publishers = {kind: [dict(node_name=p.node_name, node_namespace=p.node_namespace)
                                      for p in node.get_publishers_info_by_topic(topic)]
                              for kind, topic in (("angle", "/angle_data"), ("force", "/force_data"))}
                next_publishers = now + 1.
            if now >= next_snapshot:
                protocol.snapshot(publishers)
                next_snapshot = now + .05
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        # EOF neither replays CLOSE nor silently releases a held object.
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
