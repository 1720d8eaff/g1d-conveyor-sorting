import copy

import numpy as np
import pytest

from graspnet_offline.rh56h1_adapter import ROOT, read
from test_graspnet_rh56h1_adapter import bundle


def paired_records():
    cal = read(ROOT / 'config/rh56h1_candidate_adapter.json')
    cal['camera']['T_parent_child'] = [
        [0., -1., 0., .4], [1., 0., 0., .1],
        [0., 0., 1., .2], [0., 0., 0., 1.],
    ]
    b = bundle()
    b['candidates'][0]['position_m'] = [.1, 0., .1]
    template = dict(schema='g1d_cube_tcp_template_v1', frame_id='torso_link',
                    tcp_link='left_grasp_tcp', status='captured_unreviewed',
                    reference_cube=dict(center_m=[.4, .2, .3], yaw_rad=np.pi/2),
                    tcp_in_cube_m=[.02, 0., 0.],
                    reference_tcp_quaternion_xyzw=[0., 0., 2**-.5, 2**-.5])
    return b, template, cal


def test_pair_solves_grasp_to_tcp_without_approving_or_widening_domain():
    from graspnet_offline.tcp_calibration import from_cube_template
    b, template, cal = paired_records()
    before = copy.deepcopy((b, template, cal))
    output, review = from_cube_template(b, 0, template, cal, 'paired contact sample')
    np.testing.assert_allclose(output['tcp']['T_parent_child'],
        [[1., 0., 0., .02], [0., 1., 0., 0.],
         [0., 0., 1., 0.], [0., 0., 0., 1.]], atol=1e-12)
    assert output['tcp']['status'] == 'unverified'
    assert output['camera'] == cal['camera']
    assert output['tcp']['candidate_width_range_m'] == [.0535, .0535]
    assert output['tcp']['candidate_depth_range_m'] == [.02, .02]
    assert review['execution_allowed'] is False
    assert review['adapter_axes_compatible'] is True
    assert (b, template, cal) == before


def test_incompatible_hand_orientation_is_reported_without_rotating_candidate():
    from graspnet_offline.tcp_calibration import from_cube_template
    b, template, cal = paired_records()
    template['reference_tcp_quaternion_xyzw'] = [0., 0., 0., 1.]
    output, review = from_cube_template(b, 0, template, cal, 'orientation mismatch')
    assert review['adapter_axes_compatible'] is False
    assert output['tcp']['status'] == 'unverified'
    np.testing.assert_allclose(np.array(output['tcp']['T_parent_child'])[:3, :3],
                               [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def test_pair_rejects_wrong_frame_legacy_offsets_and_rejected_candidates():
    from graspnet_offline.tcp_calibration import from_cube_template
    b, template, cal = paired_records()
    with pytest.raises(ValueError, match='candidate'):
        from_cube_template(b, 99, template, cal, 'sample')
    wrong = {**template, 'frame_id': 'camera'}
    with pytest.raises(ValueError, match='template'):
        from_cube_template(b, 0, wrong, cal, 'sample')
    legacy = read(ROOT / 'data/references/left_grasp_manual_teach_calibration_20260909.json')
    with pytest.raises(ValueError, match='template'):
        from_cube_template(b, 0, legacy, cal, 'sample')
    b['candidates'][0]['checks']['observed_cloud_collision'] = True
    with pytest.raises(ValueError, match='candidate'):
        from_cube_template(b, 0, template, cal, 'sample')


def test_hand_profile_does_not_hash_files_by_default(monkeypatch):
    from graspnet_offline import rh56h1_adapter as adapter
    def unexpected_hash(_):
        pytest.fail('ordinary profile loading must not hash source files')
    monkeypatch.setattr(adapter, 'digest', unexpected_hash)
    assert adapter.load_hand_profile()['controller']['PREOPEN_WIDTH'] == .07
