#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Reusable planner for segment 1: current state -> taught motion end."""

import math


def scale_trajectory_time(trajectory, factor):
    """Scale generated trajectory timing in place, keeping its joint path."""
    from rclpy.duration import Duration

    if not math.isfinite(factor) or factor <= 0.0:
        raise RuntimeError("轨迹时间缩放因子必须是有限正数")
    if factor == 1.0:
        return trajectory
    for point in trajectory.joint_trajectory.points:
        seconds = float(point.time_from_start.sec) + float(point.time_from_start.nanosec) * 1e-9
        point.time_from_start = Duration(seconds=seconds * factor).to_msg()
        if point.velocities:
            point.velocities = [float(value) / factor for value in point.velocities]
        if point.accelerations:
            point.accelerations = [
                float(value) / (factor * factor) for value in point.accelerations
            ]
    return trajectory


def plan_left_taught_segment(node, taught, metadata, measured, *, alignment_time_scale=1.0):
    taught_start = [
        float(value) for value in metadata["taught_start_positions_rad"]
    ]
    node.validate_path_shape(taught, "taught path")
    node.validate_taught_collisions(taught, measured)
    alignment, start_state, planning_time = node.plan_alignment(
        measured, taught_start
    )
    alignment = node.densify_trajectory(alignment, "alignment path")
    alignment_metrics = node.validate_path_shape(
        alignment.joint_trajectory, "alignment path"
    )
    node.validate_path_collisions(
        alignment.joint_trajectory, measured, "对齐轨迹"
    )
    scale_trajectory_time(alignment, alignment_time_scale)
    combined = node.combine_alignment_and_taught(alignment, taught)
    return {
        "trajectory": combined,
        "start_state": start_state,
        "alignment_point_count": len(alignment.joint_trajectory.points),
        "taught_point_count": len(taught.points),
        "alignment_planning_time_sec": planning_time,
        "alignment_metrics": alignment_metrics,
    }
