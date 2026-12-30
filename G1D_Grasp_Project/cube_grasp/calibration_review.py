"""Evidence-bound review of a fixed, inherited camera transform; no robot I/O."""
import copy
import datetime as dt
import json
from pathlib import Path
import shutil

import numpy as np

from .core import digest, file_digest, finite, read_json


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def seal(directory):
    directory = Path(directory)
    files = {str(p.relative_to(directory)): file_digest(p) for p in sorted(directory.rglob('*'))
             if p.is_file() and p.name != 'manifest.json'}
    write(directory/'manifest.json', {'schema': 'g1d_calibration_bundle_manifest_v1', 'files': files})


def verify(directory):
    directory = Path(directory).resolve()
    manifest = read_json(directory/'manifest.json')
    if manifest.get('schema') != 'g1d_calibration_bundle_manifest_v1' or not manifest.get('files'):
        raise ValueError('missing calibration bundle manifest; regenerate legacy candidate')
    for name, expected in manifest['files'].items():
        path = (directory/name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or file_digest(path) != expected:
            raise ValueError('calibration bundle changed or missing: '+name)
    for required in ('cube_grasp.json', 'cube_scene_calibration.json', 'calibration_report.json'):
        if required not in manifest['files']:
            raise ValueError('unbound calibration file: '+required)
    return manifest


def rigid(matrix):
    t = finite(matrix, (4, 4))
    if (not np.allclose(t[3], [0, 0, 0, 1]) or
            not np.allclose(t[:3, :3].T@t[:3, :3], np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)):
        raise ValueError('invalid inherited rigid transform')
    return t


def check_fixed_transform(matrix, camera_points, torso_points):
    """Measure residuals of the ORIGINAL matrix, never fit a replacement."""
    t = rigid(matrix)
    camera, torso = finite(camera_points), finite(torso_points)
    if camera.shape != torso.shape or camera.ndim != 2 or camera.shape[1] != 3 or len(camera) < 6:
        raise ValueError('six independently measured paired 3-D check points required')
    for points in (camera, torso):
        singular = np.linalg.svd(points-points.mean(axis=0), compute_uv=False)
        if singular[1] < .04 or singular[0]/singular[1] > 20:
            raise ValueError('check points must span two independent directions')
    errors = np.linalg.norm(camera@t[:3, :3].T+t[:3, 3]-torso, axis=1)
    report = {'points': len(camera), 'rms_m': float(np.sqrt(np.mean(errors**2))),
              'max_error_m': float(errors.max()), 'point_errors_m': errors.tolist(),
              'transform_refitted': False, 'thresholds_m': {'rms': .008, 'maximum': .015}}
    if report['rms_m'] > .008 or report['max_error_m'] > .015:
        raise ValueError('inherited transform check exceeds 8 mm RMS / 15 mm maximum; investigate or recalibrate')
    return report


def table_measurements(values):
    limits = {'work_width': (.12, .35), 'support_near_extension': (.01, .15), 'support_top_below': (.03, .15)}
    result = {}
    for key, (low, high) in limits.items():
        if values.get(key) is None or isinstance(values[key], bool):
            raise ValueError('missing measured table value: '+key)
        value = float(finite(values[key], ()))
        if not low <= value <= high:
            raise ValueError('measured table dimension outside supported range: '+key)
        result[key] = value
    return result


def init_reuse(root, output):
    root, output = Path(root), Path(output)
    camera = read_json(root/'config/cube_grasp.json')
    calibration = read_json(root/'config/cube_scene_calibration.json')
    rigid(camera['T_torso_color_optical'])
    # Frozen request, explicitly not an approval or new active calibration.
    report = {'status': 'reuse_request_only', 'method': 'inherited_fixed_transform',
              'source_settings_sha256': digest({'config': camera, 'calibration': calibration}),
              'created_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    evidence = {'schema': 'g1d_inherited_camera_evidence_v1',
                'request_settings_sha256': report['source_settings_sha256'],
                'camera_serial': calibration['camera_serial'], 'camera_mount_unchanged': None,
                'independent_measurement_note': '', 'correspondences_file': None,
                'rviz_review_image': None,
                'measured_table_m': {'work_width': None, 'support_near_extension': None, 'support_top_below': None}}
    output.mkdir(parents=True, exist_ok=False)
    write(output/'cube_grasp.json', camera)
    write(output/'cube_scene_calibration.json', calibration)
    write(output/'calibration_report.json', report)
    write(output/'evidence_template.json', evidence)
    seal(output)
    return report


def prepare_reuse(request, evidence_file, output):
    request, evidence_file, output = Path(request), Path(evidence_file), Path(output)
    verify(request)
    report = read_json(request/'calibration_report.json')
    if report.get('status') != 'reuse_request_only':
        raise ValueError('expected frozen reuse request')
    evidence = read_json(evidence_file)
    if (evidence.get('schema') != 'g1d_inherited_camera_evidence_v1' or
            evidence.get('request_settings_sha256') != report['source_settings_sha256'] or
            evidence.get('camera_mount_unchanged') is not True or
            len(evidence.get('independent_measurement_note', '').strip()) < 12):
        raise ValueError('incomplete reuse evidence or mismatched request; independent torso measurements required')
    camera, calibration = read_json(request/'cube_grasp.json'), read_json(request/'cube_scene_calibration.json')
    if evidence['camera_serial'] != calibration['camera_serial']:
        raise ValueError('camera serial mismatch')
    paths = []
    for key in ('correspondences_file', 'rviz_review_image'):
        if not isinstance(evidence.get(key), str) or not evidence[key]:
            raise ValueError('missing evidence file: '+key)
        p = Path(evidence[key])
        paths.append(p if p.is_absolute() else evidence_file.parent/p)
    pairs_path, rviz = paths
    pairs = read_json(pairs_path)
    snapshot = Path(pairs['source_snapshot'])
    if not snapshot.is_absolute():
        snapshot = pairs_path.parent/snapshot
    meta = read_json(snapshot/'metadata.json')
    if pairs.get('camera_serial') != calibration['camera_serial'] or meta.get('camera_serial') != calibration['camera_serial']:
        raise ValueError('check-point snapshot camera serial mismatch')
    metrics = check_fixed_transform(camera['T_torso_color_optical'], pairs['camera_optical_m'], pairs['torso_link_m'])
    table = table_measurements(evidence['measured_table_m'])
    # Ensure all evidence is readable before creating a candidate directory.
    artifacts = {'evidence/record.json': evidence_file, 'evidence/correspondences.json': pairs_path,
                 'evidence/rviz_review'+rviz.suffix: rviz}
    for name in ('metadata.json', 'color.png', 'depth_raw.png'):
        artifacts['evidence/snapshot/'+name] = snapshot/name
    hashes = {name: file_digest(path) for name, path in artifacts.items()}
    calibration = copy.deepcopy(calibration)
    calibration['verified'] = False
    calibration['camera_to_torso_status'] = 'inherited_pending_physical_review'
    calibration['calibration_id'] = 'cube_reuse_'+digest({'evidence': evidence, 'files': hashes})[:12]
    calibration['work_surface']['width_m'] = table['work_width']
    calibration['support_surface']['near_edge_extension_m'] = table['support_near_extension']
    calibration['support_surface']['top_below_work_m'] = table['support_top_below']
    report.update(metrics, status='candidate_only', measured_table_m=table, evidence_sha256=hashes,
                  camera_matrix_sha256=digest(camera['T_torso_color_optical']),
                  candidate_settings_sha256=digest({'config': camera, 'calibration': calibration}),
                  instructions='Physical overlay review is still required. No active config was changed.')
    output.mkdir(parents=True, exist_ok=False)
    for name, path in artifacts.items():
        dest = output/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        if file_digest(dest) != hashes[name]:
            raise ValueError('evidence changed during capture')
    write(output/'cube_grasp.json', camera)
    write(output/'cube_scene_calibration.json', calibration)
    write(output/'calibration_report.json', report)
    seal(output)
    return report


def approve_bundle(candidate, output, note):
    candidate, output = Path(candidate), Path(output)
    manifest = verify(candidate)
    report = read_json(candidate/'calibration_report.json')
    camera, calibration = read_json(candidate/'cube_grasp.json'), read_json(candidate/'cube_scene_calibration.json')
    rigid(camera['T_torso_color_optical'])
    method = report.get('method')
    expected = {'inherited_fixed_transform': 'inherited_pending_physical_review',
                'solved_correspondences': 'solved_pending_physical_review'}.get(method)
    metrics = finite([report.get('rms_m'), report.get('max_error_m')], (2,))
    if (report.get('status') != 'candidate_only' or expected is None or
            np.any(metrics < 0) or metrics[0] > .008 or metrics[1] > .015 or
            calibration.get('verified') is not False or calibration.get('camera_to_torso_status') != expected or
            report.get('candidate_settings_sha256') != digest({'config': camera, 'calibration': calibration}) or
            len(note.strip()) < 12):
        raise ValueError('candidate calibration is not eligible for physical approval')
    if method == 'inherited_fixed_transform':
        pairs = read_json(candidate/'evidence/correspondences.json')
        check_fixed_transform(camera['T_torso_color_optical'], pairs['camera_optical_m'], pairs['torso_link_m'])
        if digest(camera['T_torso_color_optical']) != report['camera_matrix_sha256']:
            raise ValueError('inherited matrix changed')
    calibration['verified'] = True
    calibration['camera_to_torso_status'] = 'verified'
    calibration['verification_note'] = note.strip()
    report.update(status='operator_reviewed', review_note=note.strip(),
                  reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  approved_settings_sha256=digest({'config': camera, 'calibration': calibration}),
                  candidate_manifest_sha256=file_digest(candidate/'manifest.json'))
    output.mkdir(parents=True, exist_ok=False)
    for name in manifest['files']:
        if name.startswith('evidence/'):
            dest = output/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(candidate/name, dest)
    write(output/'cube_grasp.json', camera)
    write(output/'cube_scene_calibration.json', calibration)
    write(output/'calibration_report.json', report)
    seal(output)
    return report
