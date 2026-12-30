"""Synthetic, device-free checks for review-only cube XY reference drafts."""
from copy import deepcopy
import json

import numpy as np
import pytest

from g1_move.conveyor_cube_reference import (
    build_reference_draft, preview_reference_xy, validate_reference_draft,
)


def context():
    return dict(frame_id='AGV_link', tcp_link='left_grasp_tcp',
        center_definition='cube_geometric_center', camera_serial='camera',
        source_session='session', board_clock_id='boot',
        recognition_roi={'enabled': True, 'bounds': [.1, .1, .9, .9]},
        object_width_m=.05, recorded_bias_agv_xy_m=[-.0155, .04],
        camera_mount_reference='synthetic/mount.json', urdf_reference='synthetic/robot.urdf',
        taught_profile_reference='synthetic/taught.json',
        taught_profile=dict(height_m=.815, rotation=np.eye(3).tolist()))


def sample(seq=1, placement='p1', zone='near', offset=(.02, .01), x=.35, **changes):
    ctx = context()
    keys = ('frame_id', 'tcp_link', 'center_definition', 'camera_serial',
            'source_session', 'board_clock_id', 'recognition_roi', 'object_width_m')
    value = {key: deepcopy(ctx[key]) for key in keys}
    value.update(placement_id=placement, workspace_zone=zone, seq=seq,
        sample_id=f'session:{seq}', source_frame_age_s=.1,
        board_received_monotonic_s=100.+seq*.2, tcp_feedback_monotonic_s=100.1+seq*.2,
        operator_static_confirmed=True, operator_enclosure_center_confirmed=True,
        object_center_agv_m=[x, .2, .8], tcp_position_agv_m=[x+offset[0], .2+offset[1], .815],
        tcp_rotation_agv=np.eye(3).tolist(), evidence_paths=['synthetic/frame.png'])
    value.update(changes)
    return value


def test_empty_draft_never_invents_a_reference_or_allows_preview():
    draft = build_reference_draft([], context())
    assert draft['estimate_tcp_minus_object_xy_m'] is None
    assert draft['summary']['independent_placement_count'] == 0
    assert not draft['summary']['all_placements_have_temporal_support']
    assert validate_reference_draft(draft) == draft
    with pytest.raises(ValueError, match='No confirmed'):
        preview_reference_xy([], draft, object_center_agv_m=[.3, 0., .8],
            center_definition='cube_geometric_center', current_bias_agv_xy_m=[0., 0.])


def test_unconfirmed_samples_are_visible_but_never_used_as_calibration():
    rows = [sample(operator_static_confirmed=False),
            sample(2, operator_enclosure_center_confirmed=False)]
    draft = build_reference_draft(rows, context())
    assert draft['samples'] == rows
    assert draft['estimate_tcp_minus_object_xy_m'] is None
    assert draft['summary']['excluded_sample_count'] == 2
    assert all(not row['calibration_verified'] for row in draft['sample_review'])
    assert 'operator_static_confirmed_missing' in draft['sample_review'][0]['reasons']


def test_zero_web_speed_does_not_replace_manual_conveyor_stop_confirmation():
    ctx = context()
    ctx['target_motion'] = dict(mode='manual', manual_speed_cm_s=0.)
    draft = build_reference_draft([sample(operator_static_confirmed=False)], ctx)
    assert draft['estimate_tcp_minus_object_xy_m'] is None
    assert draft['sample_review'][0]['reasons'] == ['operator_static_confirmed_missing']


def test_many_frames_from_one_placement_have_one_vote_and_cannot_fake_repeats():
    rows = [sample(i, offset=(.1, .1)) for i in range(1, 51)]
    rows += [sample(51, 'p2', offset=(.02, .01)), sample(52, 'p3', offset=(.02, .01))]
    draft = build_reference_draft(rows, context())
    assert draft['estimate_tcp_minus_object_xy_m'] == pytest.approx([.02, .01])
    assert draft['summary']['independent_placement_count'] == 3
    one = build_reference_draft(rows[:50], context())
    assert not one['summary']['three_independent_placements_available']
    assert one['summary']['independent_placement_count'] == 1


def test_near_far_report_shows_systematic_difference_without_auto_approval():
    rows = [sample(1), sample(2, 'p2'),
            sample(3, 'p3', 'far', offset=(.025, -.01), x=.5)]
    draft = build_reference_draft(rows, context())
    comparison = draft['summary']['near_far']
    assert comparison['far_minus_near_offset_xy_m'] == pytest.approx([.005, -.02])
    assert comparison['far_minus_near_object_x_m'] == pytest.approx(.15)
    assert comparison['labels_consistent_with_agv_x']
    assert draft['status'] == 'draft'
    assert draft['enabled'] is False
    assert draft['execution_allowed'] is False
    assert draft['physical_calibration_verified'] is False
    assert draft['evidence_limits']['general_T_grasp_tcp'] is False
    json.dumps(draft, allow_nan=False)


def test_reversed_near_far_labels_are_reported_not_called_a_verified_comparison():
    draft = build_reference_draft([sample(x=.5), sample(2, 'p2', 'far', x=.3)], context())
    assert draft['summary']['near_far']['available']
    assert not draft['summary']['near_far']['labels_consistent_with_agv_x']


@pytest.mark.parametrize('change,reason', [
    ({'camera_serial': 'other'}, 'camera_serial_mismatch'),
    ({'board_clock_id': 'reboot'}, 'board_clock_id_mismatch'),
    ({'source_session': 'other'}, 'source_session_mismatch'),
    ({'recognition_roi': {'enabled': False}}, 'recognition_roi_mismatch'),
    ({'object_width_m': .051}, 'object_width_m_mismatch'),
    ({'center_definition': 'visible_centroid'}, 'center_definition_mismatch'),
    ({'frame_id': 'torso_link'}, 'frame_id_mismatch'),
    ({'source_frame_age_s': .701}, 'source_frame_stale_or_future'),
    ({'source_frame_age_s': -.01}, 'source_frame_stale_or_future'),
    ({'tcp_feedback_monotonic_s': 99.}, 'tcp_feedback_not_freshly_paired'),
    ({'tcp_rotation_agv': np.zeros((3, 3)).tolist()}, 'tcp_rotation_agv must be SO(3)'),
    ({'evidence_paths': []}, 'evidence_paths are required'),
])
def test_invalid_or_incompatible_observations_are_excluded(change, reason):
    draft = build_reference_draft([sample(**change)], context())
    assert reason in draft['sample_review'][0]['reasons']
    assert draft['estimate_tcp_minus_object_xy_m'] is None


def test_duplicate_frame_cannot_be_relabelled_as_an_independent_placement():
    draft = build_reference_draft([sample(), sample(placement='p2')], context())
    assert draft['summary']['independent_placement_count'] == 1
    assert draft['sample_review'][1]['reasons'] == ['duplicate_source_frame']


def test_three_fresh_frames_span_and_stationary_dispersion_are_reported():
    rows = [sample(i, offset=(.02+i*.001, .01)) for i in (1, 2, 3)]
    draft = build_reference_draft(rows, context())
    placement = draft['placements'][0]
    assert placement['three_fresh_frames_over_static_span']
    assert placement['tcp_minus_object_xy']['range_m'] == pytest.approx([.002, 0.])
    assert placement['max_taught_rotation_difference_rad'] == 0.
    assert placement['max_taught_height_difference_m'] == 0.


def test_nonadvancing_timestamp_or_sequence_does_not_inflate_temporal_support():
    row = sample(2, board_received_monotonic_s=100.2)
    draft = build_reference_draft([sample(), row], context())
    assert draft['summary']['included_sample_count'] == 1
    assert draft['sample_review'][1]['reasons'] == ['nonadvancing_source_frame']


def test_conflicting_zone_labels_for_one_placement_exclude_that_placement():
    draft = build_reference_draft([sample(), sample(2, zone='far')], context())
    assert draft['summary']['independent_placement_count'] == 0
    assert all(row['reasons'] == ['placement_zone_conflict'] for row in draft['sample_review'])


@pytest.mark.parametrize('field,value', [
    ('enabled', True), ('status', 'verified'), ('execution_allowed', True),
    ('physical_calibration_verified', True), ('estimate_tcp_minus_object_xy_m', [1., 1.]),
])
def test_validator_rejects_activation_or_forged_estimates(field, value):
    draft = build_reference_draft([sample()], context())
    draft[field] = value
    with pytest.raises(ValueError):
        validate_reference_draft(draft)


def test_preview_changes_only_xy_and_applies_only_bias_delta_without_mutation():
    ctx, rows = context(), [sample()]
    draft = build_reference_draft(rows, ctx)
    rotation = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    candidates = [dict(position_m=[.9, .9, .815], rotation=rotation,
                       velocity_m_s=[0., -.015, 0.], candidate_id=8, metadata={'score': .4})]
    before = deepcopy((ctx, rows, draft, candidates))
    result = preview_reference_xy(candidates, draft,
        object_center_agv_m=[.4, -.1, .78], center_definition='cube_geometric_center',
        current_bias_agv_xy_m=[-.0055, .04])
    # Recorded total offset (.02,.01) plus only the NEW 1 cm forward correction.
    assert result['candidates'][0]['position_m'] == pytest.approx([.43, -.09, .815])
    assert result['candidates'][0]['rotation'] == rotation
    assert result['candidates'][0]['velocity_m_s'] == candidates[0]['velocity_m_s']
    assert result['bias_delta_agv_xy_m'] == pytest.approx([.01, 0.])
    assert not result['execution_allowed'] and result['hardware_commands_sent'] == 0
    assert (ctx, rows, draft, candidates) == before
    result['candidates'][0]['metadata']['score'] = 5.
    assert candidates[0]['metadata']['score'] == .4


def test_preview_with_unchanged_bias_keeps_recorded_total_offset():
    draft = build_reference_draft([sample()], context())
    row = dict(position_m=np.array([0., 0., .82]), rotation=np.eye(3))
    result = preview_reference_xy([row], draft, object_center_agv_m=[.4, .3, .8],
        center_definition='cube_geometric_center', current_bias_agv_xy_m=[-.0155, .04])
    np.testing.assert_allclose(result['candidates'][0]['position_m'], [.42, .31, .82])
    np.testing.assert_array_equal(row['position_m'], [0., 0., .82])
    np.testing.assert_array_equal(result['candidates'][0]['rotation'], np.eye(3))


def test_visible_centroid_is_never_silently_used_in_geometric_reference_preview():
    draft = build_reference_draft([sample()], context())
    with pytest.raises(ValueError, match='cube_geometric_center'):
        preview_reference_xy([], draft, object_center_agv_m=[.4, .3, .8],
            center_definition='visible_centroid', current_bias_agv_xy_m=[0., 0.])


def test_nonfinite_input_cannot_create_a_json_reference():
    with pytest.raises(ValueError, match='finite JSON'):
        build_reference_draft([sample(object_center_agv_m=[float('nan'), 0., 0.])], context())


def test_context_must_explicitly_name_the_source_reference_and_geometry():
    ctx = context()
    del ctx['camera_mount_reference']
    with pytest.raises(ValueError, match='camera_mount_reference'):
        build_reference_draft([], ctx)


def test_taught_snapshot_cannot_silently_use_a_different_frame():
    ctx = context()
    ctx['taught_profile']['frame_id'] = 'torso_link'
    with pytest.raises(ValueError, match='taught_profile frame_id mismatch'):
        build_reference_draft([], ctx)


def test_draft_validator_recomputes_statistics_and_returns_detached_evidence():
    draft = build_reference_draft([sample()], context())
    validated = validate_reference_draft(draft)
    validated['samples'][0]['tcp_position_agv_m'][0] = 9.
    assert draft['samples'][0]['tcp_position_agv_m'][0] != 9.
    draft['summary']['independent_placement_count'] = 100
    with pytest.raises(ValueError, match='rebuild'):
        validate_reference_draft(draft)
