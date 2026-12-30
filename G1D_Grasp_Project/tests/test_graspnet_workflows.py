"""Offline integration tests; all calibrated robot fixtures are synthetic."""
import copy
import json
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from graspnet_offline.dataset import case_record, validate, summarize
from graspnet_offline.planning import prepare, fingerprint, validate_context
from graspnet_offline.rh56h1_adapter import ROOT, read
from test_graspnet_rh56h1_adapter import bundle, calibrated

SNAP = ROOT/'runs/g1d_d435_snapshot_20261012_160650'


def context(cal):
    scene = dict(robot_state=dict(joint_state=dict(name=['fixture_joint'], position=[0.]), attached_collision_objects=[]),
                 world=dict(collision_objects=[dict(id=i) for i in ('work_table', 'support_table', 'color_cube_yellow')]))
    return dict(schema='g1d_offline_moveit_context_v1', namespace='/offline_graspnet', scene=scene,
                scene_sha256=fingerprint(scene), robot_model_sha256='a'*64,
                calibration_id=cal['calibration_id'], adapter_calibration_sha256=fingerprint(cal),
                source_candidates_sha256=fingerprint(bundle()), hand_model_reviewed=True)


def test_pending_calibration_stays_blocked():
    cal = read(ROOT/'config/rh56h1_candidate_adapter.json')
    result = prepare(bundle(), cal, context(cal))
    assert result['candidates'][0]['status'] == 'blocked'
    assert 'pregrasp_TCP_missing' in result['candidates'][0]['blockers']
    assert result['execution_allowed'] is False


def test_synthetic_ready_is_pregrasp_only():
    cal = calibrated(read(ROOT/'config/rh56h1_candidate_adapter.json'))
    cal['hand_geometry'].update(status='verified', evidence='SYNTHETIC TEST')
    result = prepare(bundle(), cal, context(cal))
    assert result['candidates'][0]['status'] == 'ready_for_pregrasp_service'
    assert not result['complete_grasp_validated']
    assert 'attached_object_lift' in result['unchecked_stages']
    assert not result['execution_allowed']
    changed = context(cal)
    changed['adapter_calibration_sha256'] = 'b'*64
    assert 'scene_calibration_content_mismatch' in prepare(bundle(), cal, changed)['blockers']


def test_context_rejects_live_namespace_and_changed_scene():
    cal = read(ROOT/'config/rh56h1_candidate_adapter.json')
    ctx = context(cal)
    ctx['namespace'] = ''
    with pytest.raises(ValueError, match='namespace'):
        validate_context(ctx)
    ctx = context(cal)
    ctx['scene']['robot_state']['joint_state']['position'] = [.1]
    with pytest.raises(ValueError, match='hash mismatch'):
        validate_context(ctx)


def test_collision_rejection_cannot_be_promoted():
    cal = calibrated(read(ROOT/'config/rh56h1_candidate_adapter.json'))
    cal['hand_geometry'].update(status='verified', evidence='SYNTHETIC TEST')
    b = bundle()
    b['candidates'][0]['checks']['observed_cloud_collision'] = True
    assert prepare(b, cal, context(cal))['candidates'][0]['status'] == 'blocked'


def test_dataset_hashes_and_group_leakage():
    c = case_record(SNAP, 'yellow', 'setup1', 'development', 'reflection')
    manifest = dict(schema='g1d_grasp_dataset_v1', cases=[c])
    assert validate(manifest)['independent_setups'] == 1
    c['input_sha256']['color.png'] = 'bad'
    with pytest.raises(ValueError, match='changed'):
        validate(manifest)
    c = case_record(SNAP, 'yellow', 'setup1', 'development', 'reflection')
    other = case_record(ROOT/'runs/g1d_d435_snapshot_20261012_120125', 'yellow', 'setup1', 'heldout', 'reflection')
    with pytest.raises(ValueError, match='leakage'):
        validate(dict(schema='g1d_grasp_dataset_v1', cases=[c, other]))


def test_missing_results_and_hash_mismatch_not_success():
    c = case_record(SNAP, 'yellow', 'setup1', 'development', 'reflection')
    m = dict(schema='g1d_grasp_dataset_v1', cases=[c])
    assert summarize(m, [])['cases'][0]['status'] == 'not_evaluated'
    r = dict(snapshot=str(SNAP), color='yellow', status='offline_candidates_found', input_sha256={}, repeats=[dict(usable_count=10)])
    assert summarize(m, [dict(cases=[r])])['cases'][0]['status'] == 'failed'


def test_unchanged_report_preserves_failures_and_sampling_label():
    c = case_record(SNAP, 'yellow', 'setup1', 'development', 'reflection')
    m = dict(schema='g1d_grasp_dataset_v1', cases=[c])
    r = dict(snapshot=str(SNAP), color='yellow', status='insufficient_candidates', input_sha256=c['input_sha256'],
             repeats=[dict(usable_count=2), dict(usable_count=0)], top_position_sampling_spread_m=.01)
    out = summarize(m, [dict(cases=[r])])
    assert out['cases'][0]['same_frame_sampling_spread_m'] == .01
    assert not out['groups'][0]['all_frames_have_model_candidates']


def test_dataset_evaluate_preserves_explicit_hash_bound_reports(tmp_path, monkeypatch):
    from graspnet_offline import dataset
    # Synthetic input identity; this test covers orchestration, not file hashing or GPU inference.
    case = dict(id='fixture', snapshot=str(tmp_path/'snapshot'), color='yellow', setup_id='setup1',
        split='development', condition='fixture', input_sha256={'color.png': 'registered-image'})
    manifest = tmp_path/'dataset.json'
    manifest.write_text(json.dumps(dict(schema='g1d_grasp_dataset_v1', cases=[case])))
    monkeypatch.setattr(dataset, 'validate', lambda value: {'frames': 1, 'independent_setups': 1})
    def run_evaluation(argv, **kwargs):
        out = tmp_path/'report'/'yellow'
        out.mkdir()
        result = dict(snapshot=case['snapshot'], color='yellow', status='offline_candidates_found',
            input_sha256=case['input_sha256'] if '--verify-artifacts' in argv else None,
            repeats=[dict(usable_count=1)])
        (out/'report.json').write_text(json.dumps({'cases': [result]}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(dataset.subprocess, 'run', run_evaluation)
    monkeypatch.setattr(sys, 'argv', ['dataset', 'evaluate', '--manifest', str(manifest),
        '--output-dir', str(tmp_path/'report'), '--repeats', '1'])
    assert dataset.main() == 0
    result = json.loads((tmp_path/'report/report.json').read_text())
    assert result['cases'][0]['status'] == 'offline_candidates_found'
    assert result['cases'][0]['model_all_seeds_have_candidates']


def test_quaternion_matches_rotation_including_half_turn():
    from graspnet_offline.planning import quaternion
    from cube_grasp.core import qmatrix
    for q in ([0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0], [.5, -.5, .5, .5]):
        r = qmatrix(q)
        np.testing.assert_allclose(qmatrix(quaternion(r)), r, atol=1e-12)


def test_candidate_scene_binding():
    cal = read(ROOT/'config/rh56h1_candidate_adapter.json')
    c = context(cal)
    c['source_candidates_sha256'] = 'b'*64
    assert 'scene_candidate_source_mismatch' in prepare(bundle(), cal, c)['blockers']
