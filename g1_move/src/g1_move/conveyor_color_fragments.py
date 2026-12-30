"""Associate color fragments only when measured RGB-D supports one small object.

Color connected components are not object instances: a shadowed cube face can
split from its other faces. A merge needs the original local support checks,
continuous observed depth across the color gap, and the existing measured
object footprint bound. No bridge pixels are added to the target point set.
"""
from __future__ import annotations

import math
import numpy as np


def _footprint(points, normal):
    # Reuse the quantile/rotation method of vision_detail's observed footprint.
    axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
    first = np.cross(normal, axis)
    first /= np.linalg.norm(first)
    xy = points @ np.column_stack((first, np.cross(normal, first)))
    best = None
    for degrees in range(90):
        angle = math.radians(degrees)
        rotation = np.array([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]])
        span = np.diff(np.quantile(xy @ rotation, [.02, .98], axis=0), axis=0)[0]
        if best is None or np.prod(span) < np.prod(best):
            best = span
    return best


def _bridge_count(a, b, points, valid, normal, offset, min_height, max_height, max_step):
    import cv2
    kernel = np.ones((3, 3), np.uint8)
    edges = []
    for mask in (a, b):
        edge = np.argwhere(mask & ~(cv2.erode(mask.astype(np.uint8), kernel) > 0))
        edges.append(edge[np.linspace(0, len(edge)-1, min(512, len(edge)), dtype=int)])
    left, right = sorted(edges, key=len)
    distance = np.sum((left[:, None]-right[None, :])**2, axis=2)
    nearest = distance.argmin(axis=1)
    passed, endpoints = 0, set()
    for index in np.argsort(distance[np.arange(len(left)), nearest])[:32]:
        begin, end = left[index], right[nearest[index]]
        line = np.rint(np.linspace(begin, end, int(max(abs(end-begin)))+1)).astype(int)
        rows, cols = line.T
        samples = points[rows, cols]
        height = samples @ normal + offset
        if (valid[rows, cols].all() and (height > min_height).all() and (height < max_height).all()
                and (np.linalg.norm(np.diff(samples, axis=0), axis=1) <= max_step).all()):
            passed += 1
            endpoints.add(int(nearest[index]))
    return min(passed, len(endpoints))


def group_supported_fragments(associations, points, valid, cfg, limits, *, lift_extra_m=0.):
    """Return associations plus JSON diagnostics; never choose the largest object."""
    if len(associations) < 2:
        return associations, []
    graph = [set([index]) for index in range(len(associations))]
    evidence = []
    for i, a in enumerate(associations):
        for j in range(i+1, len(associations)):
            b = associations[j]
            normal, other = np.asarray(a['belt_normal_camera']), np.asarray(b['belt_normal_camera'])
            offset, other_offset = a['support_plane_offset_m'], b['support_plane_offset_m']
            centers = np.asarray([a['target_camera_m'], b['target_camera_m']])
            if (normal @ other < math.cos(cfg['top_normal_tilt_rad'])
                    or np.max(np.abs(centers @ (normal-other)+offset-other_offset)) > limits['plane_distance_m']):
                continue
            union = a['_pixel_mask'] | b['_pixel_mask']
            span = _footprint(points[union], normal)
            maximum = min(a['width_m'], b['width_m']) + cfg['measured_edge_max_footprint_excess_m']
            row = dict(component_ids=[a['region_observation']['color_component_id'],
                                      b['region_observation']['color_component_id']],
                       observed_footprint_m=span.tolist(), max_footprint_m=maximum, grouped=False)
            evidence.append(row)
            if max(span) > maximum:
                row['reason'] = 'combined_footprint_exceeds_existing_object_size'
                continue
            bridges = _bridge_count(a['_pixel_mask'], b['_pixel_mask'], points, valid, normal, offset,
                                    cfg['edge_range_m'][0]/2,
                                    cfg['edge_range_m'][1]+.015+lift_extra_m, limits['plane_distance_m'])
            row.update(independent_depth_bridges=bridges, max_depth_step_m=limits['plane_distance_m'])
            if bridges < 3:
                row['reason'] = 'no_continuous_observed_raised_surface'
                continue
            row.update(grouped=True, reason='continuous_depth_and_existing_object_footprint')
            graph[i].add(j)
            graph[j].add(i)
    grouped, unseen = [], set(range(len(associations)))
    while unseen:
        group, pending = set(), [min(unseen)]
        while pending:
            index = pending.pop()
            if index in group:
                continue
            group.add(index)
            pending.extend(graph[index]-group)
        unseen -= group
        members = [associations[index] for index in sorted(group)]
        if len(members) == 1:
            grouped.extend(members)
            continue
        anchor = max(members, key=lambda value: int(value['_pixel_mask'].sum()))
        mask = np.logical_or.reduce([value['_pixel_mask'] for value in members])
        span = _footprint(points[mask], np.asarray(anchor['belt_normal_camera']))
        if max(span) > anchor['width_m']+cfg['measured_edge_max_footprint_excess_m']:
            grouped.extend(members)  # Transitive links cannot combine an oversized chain.
            continue
        bounds = np.asarray([value['pixel_bounds'] for value in members])
        component_ids = [value['region_observation']['color_component_id'] for value in members]
        grouped.append({**anchor, '_pixel_mask': mask, 'target_camera_m': points[mask].mean(axis=0).tolist(),
                        'pixel_bounds': [*bounds[:, :2].min(axis=0).tolist(), *bounds[:, 2:].max(axis=0).tolist()],
                        'region_observation': {**anchor['region_observation'],
                            'color_component_ids': component_ids, 'region_points': int(mask.sum()),
                            'fragment_grouping': 'continuous_measured_depth_with_size_bound',
                            'observed_footprint_m': span.tolist(), 'bridge_pixels_added_to_target': False}})
    return grouped, evidence
