import copy
import numpy as np
import pytest

from graspnet_offline.data import export_candidates
from graspnet_offline.rh56h1_adapter import (
    ROOT, read, transform, load_hand_profile, finger_preview, adapt_bundle,
)


@pytest.fixture
def cal():
    return read(ROOT/'config/rh56h1_candidate_adapter.json')


@pytest.fixture
def hand():
    return load_hand_profile()


def bundle(width=.0535):
    row = np.r_[.8, width, .02, .02, np.eye(3).ravel(), [.1, .2, .5], -1.]
    checks = {k: np.array([v]) for k, v in dict(offline_usable=True,
              target_associated=True, observed_cloud_collision=False, empty_closing_volume=False,
              sampled_opening_sweep_clear=True).items()}
    return export_candidates(row[None], 'graspnet', checks)


def cube_bundle():
    b = bundle()
    c = b['candidates'][0]
    c['source'] = 'known_cube_contact_hypothesis'
    c['model_score'] = None
    p = np.array(c['position_m']) + [.01, 0, 0]
    c['contact_hypothesis'] = dict(centres_camera_m=[(p-[0, .02475, 0]).tolist(), (p+[0, .02475, 0]).tolist()],
                                 outward_normals_camera=[[0, -1, 0], [0, 1, 0]])
    return b


def calibrated(cal):
    cal = copy.deepcopy(cal)
    for key in ('camera', 'tcp'):
        cal[key]['status'] = 'verified'
        cal[key]['evidence'] = 'synthetic unit test ONLY; never use on hardware'
    cam = np.eye(4)
    cam[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    cam[:3, 3] = [1, 2, 3]
    cal['camera']['T_parent_child'] = cam.tolist()
    tcp = np.eye(4)
    tcp[:3, 3] = [.03, .01, -.02]
    cal['tcp']['T_parent_child'] = tcp.tolist()
    cal['tcp']['candidate_width_range_m'] = [.025, .066]
    cal['tcp']['candidate_depth_range_m'] = [.015, .025]
    return cal


def one(b, cal, hand):
    return adapt_bundle(b, cal, hand)['candidates'][0]


def test_missing_calibration_does_not_invent_tcp_or_close(cal, hand):
    c = one(bundle(), cal, hand)
    assert c['status'] == 'calibration_pending'
    assert c['tcp_draft'] is None and c['left_grasp_tcp_pose'] is None
    assert c['object_extent'] is None and c['hand_stage_draft']['CLOSE'] is None
    assert c['hand_commands'] is None and c['execution_allowed'] is False


def test_transform_order_axes_and_retreat_not_camera_z(cal, hand):
    cal = calibrated(cal)
    b = bundle()
    c = b['candidates'][0]
    r = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.]])
    c['rotation_matrix'] = r.tolist()
    out = one(b, cal, hand)
    camera_tcp = np.eye(4)
    camera_tcp[:3, :3] = r
    camera_tcp[:3, 3] = c['position_m']
    camera_tcp = camera_tcp @ np.array(cal['tcp']['T_parent_child'])
    torso_tcp = np.array(cal['camera']['T_parent_child']) @ camera_tcp
    np.testing.assert_allclose(out['tcp_draft']['torso_grasp']['T_frame_tcp'], torso_tcp)
    np.testing.assert_allclose(out['tcp_draft']['thumb_direction_camera'], -r[:, 1])
    pre = np.array(out['tcp_draft']['camera_pregrasp']['position_m'])
    np.testing.assert_allclose(camera_tcp[:3, 3]-pre, .05*r[:, 0])
    assert out['planning_allowed'] is False and out['execution_allowed'] is False
    assert out['status'] == 'kinematic_draft_only'


def test_preserve_rejected_collision_and_missing_checks(cal, hand):
    for key, bad in [('observed_cloud_collision', True), ('offline_usable', False),
                     ('target_associated', False), ('sampled_opening_sweep_clear', False)]:
        b = cube_bundle()
        b['candidates'][0]['checks'][key] = bad
        c = one(b, calibrated(cal), hand)
        assert c['status'] == 'candidate_rejected'
        assert c['source_candidate'] == b['candidates'][0]
        assert c['hand_commands'] is None
    b = bundle()
    del b['candidates'][0]['checks']['observed_cloud_collision']
    assert one(b, cal, hand)['status'] == 'candidate_rejected'


def test_aperture_is_not_object_extent_and_no_clamping(cal, hand):
    assert one(bundle(.06), cal, hand)['hand_stage_draft']['CLOSE'] is None
    c = one(cube_bundle(), cal, hand)
    assert c['object_extent']['closing_extent_m'] == pytest.approx(.0495)
    assert c['hand_stage_draft']['CLOSE']['virtual_width_m'] == pytest.approx(.0445)
    assert c['candidate_aperture_m'] == .0535
    assert one(bundle(.069), cal, hand)['status'] == 'candidate_rejected'
    with pytest.raises(ValueError, match='not clamped'):
        finger_preview(.079, hand)
    b = cube_bundle()
    b['candidates'][0]['width_m'] = .04
    assert 'object_extent_incompatible' in one(b, cal, hand)['candidate_blockers'][0]


def test_finger_preview_agrees_with_inherited_mapper(hand):
    assert finger_preview(.07, hand)['angles_preview'] == [1491, 1491, 1350, 880]
    assert finger_preview(.045, hand)['angles_preview'] == [1307, 1307, 1350, 880]
    assert finger_preview(.078, hand)['angles_preview'] == [1570, 1570, 1350, 880]
    assert finger_preview(.07, hand)['finger_ids'] == [3, 4, 5, 6]
    assert finger_preview(.07, hand)['uncommanded_finger_ids'] == [1, 2]


def test_mapping_domain_and_axis_changes_require_new_validation(cal, hand):
    cal = calibrated(cal)
    cal['tcp']['candidate_depth_range_m'] = [.03, .04]
    c = one(bundle(), cal, hand)
    assert c['tcp_draft'] is None and c['calibration_blockers']
    cal = calibrated(cal)
    cal['tcp']['T_parent_child'][:3] = [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0]]
    c = one(bundle(), cal, hand)
    assert c['tcp_draft'] is None and 'tcp_axes_change' in c['calibration_blockers'][0]


def test_no_automatic_jaw_flip(cal, hand):
    cal = calibrated(cal)
    a = one(bundle(), cal, hand)
    b = bundle()
    b['candidates'][0]['rotation_matrix'] = np.diag([1, -1, -1]).tolist()
    second = one(b, cal, hand)
    assert a['tcp_draft']['thumb_direction_camera'] == [0., -1., 0.]
    assert second['tcp_draft']['thumb_direction_camera'] == [0., 1., 0.]


def test_bad_frames_evidence_transforms_and_duplicate_id_fail(cal, hand):
    b = bundle()
    b['frame_id'] = 'torso_link'
    with pytest.raises(ValueError, match='contract'):
        one(b, cal, hand)
    b = bundle()
    b['candidates'].append(copy.deepcopy(b['candidates'][0]))
    with pytest.raises(ValueError, match='duplicate'):
        one(b, cal, hand)
    cal = calibrated(cal)
    cal['tcp']['evidence'] = None
    with pytest.raises(ValueError, match='evidence'):
        one(bundle(), cal, hand)
    for bad in [np.diag([1, -1, 1, 1]), np.full((4, 4), np.nan)]:
        with pytest.raises(ValueError, match='rigid'):
            transform(bad)


def test_unverified_matrix_is_only_draft(cal, hand):
    cal = calibrated(cal)
    cal['tcp']['status'] = 'unverified'
    out = one(bundle(), cal, hand)
    assert out['tcp_draft'] is not None
    assert out['status'] == 'calibration_pending'
    assert out['left_grasp_tcp_pose'] is None and out['planning_allowed'] is False


def test_contact_direction_and_schema_are_not_guessed(cal, hand):
    b = cube_bundle()
    b['candidates'][0]['contact_hypothesis']['centres_camera_m'][0][0] += .01
    with pytest.raises(ValueError, match='closing extent'):
        one(b, cal, hand)
    b = bundle()
    b['schema'] = 'unknown'
    with pytest.raises(ValueError, match='contract'):
        one(b, cal, hand)
    b = bundle()
    b['candidates'][0]['checks']['offline_usable'] = 'true'
    with pytest.raises(ValueError, match='booleans'):
        one(b, cal, hand)


def test_refit_schema_support_keeps_original(cal, hand):
    b = bundle()
    b['schema'] = 'g1d_offline_refit_candidates_v1'
    b['candidates'][0]['source'] = 'graspnet_observed_envelope_refit'
    original = copy.deepcopy(b)
    c = one(b, cal, hand)
    assert c['status'] == 'calibration_pending' and b == original
    assert c['object_extent'] is None


def test_scalar_broadcast_and_nonfinite_metadata_rejected(cal, hand):
    b = bundle()
    b['candidates'][0]['position_m'] = [.5]
    with pytest.raises(ValueError, match='length 3'):
        one(b, cal, hand)
    b = bundle()
    b['candidates'][0]['model_score'] = float('nan')
    with pytest.raises(ValueError):
        one(b, cal, hand)
