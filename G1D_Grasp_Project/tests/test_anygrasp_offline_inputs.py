"""Offline comparison must keep target points and selection policy intact."""
import numpy as np
import pytest


def test_context_keeps_exact_legacy_target_and_does_not_steer_background():
    from tools.evaluate_anygrasp_offline import comparison_inputs
    from tools.replay_anygrasp_snapshot import build_request
    v, u = np.indices((40, 40))
    xyz = np.stack((u*.001, v*.001, np.full((40,40), .5)), axis=-1)
    data = {'xyz':xyz, 'bgr':np.zeros((40,40,3), np.uint8)}
    target, _ = build_request(data, [10,10,30,30])
    points, colors, region = comparison_inputs(data, [10,10,30,30], 20)
    np.testing.assert_array_equal(points[region], target)
    assert np.count_nonzero(~region) == 20
    assert points.shape == colors.shape
    assert not np.any(np.all(points[~region,None,:] == target[None,:,:], axis=2))


def test_empty_target_does_not_turn_into_unrestricted_scene_inference():
    from tools.evaluate_anygrasp_offline import comparison_inputs
    data = {'xyz':np.zeros((40,40,3)), 'bgr':np.zeros((40,40,3),np.uint8)}
    with pytest.raises(ValueError, match='50'):
        comparison_inputs(data, [10,10,30,30], 20)


def test_initial_selector_applies_tilt_preference_and_excludes_unsupported_angles():
    from tools.evaluate_anygrasp_offline import select_initial
    rows = np.zeros((3,17)); rows[:,0] = [.99,.2,.15]
    for row, tilt in zip(rows, [5,25,35]):
        a = np.radians(tilt)
        row[4:13] = np.array([[np.sin(a),0,np.cos(a)],[0,1,0],[-np.cos(a),0,np.sin(a)]]).ravel()
    index, stats = select_initial(rows, np.eye(3))
    assert index == 2
    assert stats['tilt_eligible_top30'] == 2
    assert stats['selected_score'] == .15


def test_empty_candidates_have_no_selected_pose():
    from tools.evaluate_anygrasp_offline import select_initial
    index, stats = select_initial(np.empty((0,17)), np.eye(3))
    assert index is None and stats['tilt_eligible_top30'] == 0
