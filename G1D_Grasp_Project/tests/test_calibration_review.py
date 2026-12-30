import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from cube_grasp.calibration_review import (init_reuse, prepare_reuse, approve_bundle, check_fixed_transform,
                                           read_json, write, verify, seal)
from cube_grasp.core import digest, file_digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path):
    root = tmp_path/'project'
    (root/'config').mkdir(parents=True)
    for n in ('cube_grasp.json', 'cube_scene_calibration.json'):
        shutil.copyfile(ROOT/'config'/n, root/'config'/n)
    return root


def evidence(project, tmp_path):
    request = tmp_path/'request'
    init_reuse(project, request)
    record = read_json(request/'evidence_template.json')
    snapshot = tmp_path/'snapshot'
    snapshot.mkdir()
    write(snapshot/'metadata.json', {'camera_serial': record['camera_serial']})
    for name in ('color.png', 'depth_raw.png'):
        (snapshot/name).write_bytes(b'synthetic test artifact, not a real image')
    image = tmp_path/'rviz.png'
    image.write_bytes(b'synthetic RViz evidence TEST ONLY')
    camera = np.array([[x, y, .6] for x in (-.1, 0, .1) for y in (-.1, .1)])
    t = np.array(read_json(request/'cube_grasp.json')['T_torso_color_optical'])
    pairs = tmp_path/'pairs.json'
    write(pairs, {'camera_serial': record['camera_serial'], 'source_snapshot': str(snapshot),
                  'camera_optical_m': camera.tolist(), 'torso_link_m': (camera@t[:3, :3].T+t[:3, 3]).tolist()})
    record.update(camera_mount_unchanged=True, independent_measurement_note='SYNTHETIC UNIT TEST ONLY: not physical evidence',
                  correspondences_file=str(pairs), rviz_review_image=str(image),
                  measured_table_m={'work_width': .20, 'support_near_extension': .047, 'support_top_below': .07})
    record_path = tmp_path/'record.json'
    write(record_path, record)
    return request, record_path


def test_reuse_does_not_refit_or_mutate_active_config(project, tmp_path):
    before = {p.name: file_digest(p) for p in (project/'config').iterdir()}
    request, record = evidence(project, tmp_path)
    out = tmp_path/'candidate'
    report = prepare_reuse(request, record, out)
    assert report['transform_refitted'] is False and report['rms_m'] < 1e-12
    assert read_json(out/'cube_grasp.json') == read_json(request/'cube_grasp.json')
    assert read_json(out/'cube_scene_calibration.json')['verified'] is False
    verify(out)
    approved = tmp_path/'approved'
    approve_bundle(out, approved, 'UNIT TEST synthetic review only, no physical approval')
    assert read_json(approved/'cube_scene_calibration.json')['verified'] is True
    verify(approved)
    assert before == {p.name: file_digest(p) for p in (project/'config').iterdir()}
    assert read_json(out/'cube_scene_calibration.json')['verified'] is False


def test_blank_request_cannot_be_approved(project, tmp_path):
    out = tmp_path/'request'
    init_reuse(project, out)
    with pytest.raises((ValueError, TypeError)):
        approve_bundle(out, tmp_path/'bad', 'This is only an empty request form')
    with pytest.raises(ValueError, match='incomplete'):
        prepare_reuse(out, out/'evidence_template.json', tmp_path/'bad2')
    assert not (tmp_path/'bad').exists() and not (tmp_path/'bad2').exists()


@pytest.mark.parametrize('mutation', ['serial', 'mount', 'measurements', 'error'])
def test_bad_evidence_rejected_before_output(project, tmp_path, mutation):
    request, path = evidence(project, tmp_path)
    r = read_json(path)
    if mutation == 'serial':
        r['camera_serial'] = 'wrong'
    elif mutation == 'mount':
        r['camera_mount_unchanged'] = False
    elif mutation == 'measurements':
        r['measured_table_m']['work_width'] = None
    else:
        pair = read_json(r['correspondences_file'])
        pair['torso_link_m'] = (np.array(pair['torso_link_m'])+[.03, 0, 0]).tolist()
        write(r['correspondences_file'], pair)
    write(path, r)
    with pytest.raises(ValueError):
        prepare_reuse(request, path, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


@pytest.mark.parametrize('name', ['cube_grasp.json', 'calibration_report.json', 'evidence/correspondences.json', 'evidence/rviz_review.png'])
def test_mutated_candidate_cannot_be_approved(project, tmp_path, name):
    request, record = evidence(project, tmp_path)
    out = tmp_path/'candidate'
    prepare_reuse(request, record, out)
    with (out/name).open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError, match='changed'):
        approve_bundle(out, tmp_path/'bad', 'UNIT TEST attempted review of altered record')


def test_fixed_transform_checks_not_new_fit():
    points = np.array([[x, y, .5] for x in (-.1, 0, .1) for y in (-.1, .1)])
    with pytest.raises(ValueError, match='exceeds'):
        check_fixed_transform(np.eye(4), points, points+[.02, 0, 0])
    with pytest.raises(ValueError, match='independent directions'):
        check_fixed_transform(np.eye(4), np.tile([0, 0, .5], (6, 1)), np.tile([0, 0, .5], (6, 1)))
    with pytest.raises(ValueError):
        check_fixed_transform(np.diag([1, -1, 1, 1]), points, points)


def test_solved_bundle_still_supports_approval(project, tmp_path):
    out = tmp_path/'solved'
    out.mkdir()
    c = read_json(project/'config/cube_grasp.json')
    cal = read_json(project/'config/cube_scene_calibration.json')
    cal['verified'] = False
    cal['camera_to_torso_status'] = 'solved_pending_physical_review'
    write(out/'cube_grasp.json', c)
    write(out/'cube_scene_calibration.json', cal)
    write(out/'calibration_report.json', {'status': 'candidate_only', 'method': 'solved_correspondences',
          'rms_m': .001, 'max_error_m': .002, 'candidate_settings_sha256': digest({'config': c, 'calibration': cal})})
    seal(out)
    result = approve_bundle(out, tmp_path/'approved', 'UNIT TEST solved calibration review')
    assert result['status'] == 'operator_reviewed'
