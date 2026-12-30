"""Read-only RGB-D support-plane / planning-scene coordinate diagnostics.

This module never changes calibration, target coordinates, scene geometry or
execution permission. One plane cannot identify a full camera-to-robot pose.
"""
import math
import numpy as np


def support_plane_scene_audit(request, T_base_torso, scene_readback):
    result = dict(status='unavailable', calibration_modified=False, target_modified=False,
                  frame_id='AGV_link', scope='support_plane_vs_padded_planning_table')
    try:
        transform = np.asarray(T_base_torso)@np.asarray(request['T_torso_camera'])
        local_normal = np.asarray(request['belt_normal_camera'], dtype=float)
        planes = []
        if 'support_plane_offset_m' in request:
            planes.append(dict(normal_camera=local_normal,
                plane_offset_m=request['support_plane_offset_m'], source='same_frame_local_support'))
        else:
            # Historical requests omitted the local offset. Keep that evidence
            # distinction; never invent it from a new fit or a target point.
            for row in request.get('global_belt_evidence', {}).get('candidates', []):
                geometry = row.get('geometry', {})
                if row.get('accepted') and geometry.get('frame_id') == 'color_optical_frame':
                    normal = np.asarray(geometry['normal_camera'])
                    if float(normal@local_normal) >= math.cos(math.radians(5.)):
                        planes.append(dict(normal_camera=normal, plane_offset_m=geometry['plane_offset_m'],
                            source='saved_global_plane_agrees_with_local_normal', candidate_id=row['id']))
        point = transform[:3, :3]@np.asarray(request['observed_object_center_camera_m'])+transform[:3, 3]
        table = scene_readback['work_table']
        quat = table['pose']['orientation']
        if any(abs(quat[a]) > 1e-8 for a in ('x', 'y', 'z')) or abs(abs(quat['w'])-1.) > 1e-8:
            raise ValueError('Diagnostic currently expects a horizontal planning table')
        table_top = table['pose']['position']['z']+table['primitives'][0]['dimensions'][2]/2.
        checked = []
        for plane in planes:
            n = np.asarray(plane['normal_camera'], dtype=float)
            if not np.isfinite(n).all() or abs(np.linalg.norm(n)-1.) > 1e-4:
                continue
            normal = transform[:3, :3]@n
            offset = float(plane['plane_offset_m'])-float(normal@transform[:3, 3])
            if not math.isfinite(offset) or abs(normal[2]) < math.cos(math.radians(10.)):
                continue
            height = -(offset+normal[:2]@point[:2])/normal[2]
            checked.append(dict(source=plane['source'], normal_agv=normal.tolist(),
                offset_agv_m=offset, observed_height_at_object_xy_m=float(height),
                padded_scene_top_m=float(table_top), height_residual_m=float(height-table_top)))
        result.update(status='measured' if checked else 'unavailable', planes=checked,
                      limitation='Height residual alone cannot distinguish extrinsics from robot-height reference; no automatic correction')
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        result['diagnostic_error'] = str(exc)
    return result
