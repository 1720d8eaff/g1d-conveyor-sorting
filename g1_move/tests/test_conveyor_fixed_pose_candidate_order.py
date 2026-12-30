"""Fixed hand orientation must not inherit the old reference's cone priority."""
from copy import deepcopy

import numpy as np
import pytest

from g1_move.conveyor_grasp_planner import mapped_candidates
from g1_move.conveyor_taught_height import apply_taught_height


def profile():
    return dict(schema_version=1, enabled=True, frame_id='AGV_link',
                tcp_link='left_grasp_tcp', height_m=.815,
                rotation=np.eye(3).tolist(),
                provenance=dict(source='offline_test_fixture'))


def candidate(identifier, rank, x):
    return dict(id=identifier, rank=rank, tcp_target_torso=dict(
        frame_id='torso_link', tcp_link='left_grasp_tcp',
        position_m=[x, .1, .8], quaternion_xyzw=[0., 0., 0., 1.]))


def test_fixed_pose_uses_network_rank_and_keeps_lower_rank_cad_alternative():
    # The old reference-cone priority put candidate 9 ahead despite lower rank.
    target = dict(planning_candidates=[candidate(9, .896, .371),
                                       candidate(0, 1.490, .406)])
    original = deepcopy(target)
    mapped = mapped_candidates(target, np.eye(4))
    tool = np.eye(4)
    tool[:3, 3] = [.044, -.005, .008]
    result = apply_taught_height(mapped, profile(), tool)

    assert [row['id'] for row in result] == [0, 9]
    # Ranking must not manufacture a center-based TCP or alter the grasp point.
    np.testing.assert_allclose(result[0]['position_m'], [.406, .1, .815])
    np.testing.assert_allclose(result[1]['position_m'], [.371, .1, .815])
    assert target == original
    assert [row['id'] for row in mapped] == [9, 0]


def test_original_candidate_order_is_unchanged_without_fixed_pose():
    rows = mapped_candidates(dict(planning_candidates=[candidate(9, .896, .371),
                                                      candidate(0, 1.490, .406)]), np.eye(4))
    result = apply_taught_height(rows, None, None)
    assert [row['id'] for row in result] == [9, 0]
    np.testing.assert_allclose(result[0]['position_m'], [.371, .1, .8])


def test_old_unranked_candidates_keep_original_order_in_fixed_pose_replay():
    target = dict(planning_candidates=[candidate(9, .896, .371), candidate(0, 1.490, .406)])
    for row in target['planning_candidates']:
        del row['rank']
    result = apply_taught_height(mapped_candidates(target, np.eye(4)), profile(), np.eye(4))
    assert [row['id'] for row in result] == [9, 0]


def test_equal_network_rank_keeps_existing_order_and_all_candidates():
    target = dict(planning_candidates=[candidate(9, 1.2, .371), candidate(0, 1.2, .406)])
    result = apply_taught_height(mapped_candidates(target, np.eye(4)), profile(), np.eye(4))
    assert [row['id'] for row in result] == [9, 0]


# Recorded candidate ranks from the five existing 2026-11-02 field attempts.
# This checks selection only; it does not assert face identity or grasp success.
@pytest.mark.parametrize('candidates,expected', [
    ([(0, 1.4691887162488557), (1, 1.265303876237259), (12, 1.1203543288469013)], 0),
    ([(2, 1.4196174126612362), (4, 1.1776059880137713), (7, 1.1300358413934977),
      (10, 1.0669216493924356)], 2),
    ([(9, .9178526963679249), (0, 1.4526452682775117), (1, .897108028903628)], 0),
    ([(3, 1.3030993356585772), (4, 1.2169950767636568), (6, 1.185916205759833)], 3),
    ([(9, .8962280753640587), (0, 1.490012880401001)], 0),
])
def test_existing_field_candidate_lists_choose_highest_network_rank(candidates, expected):
    target = dict(planning_candidates=[candidate(identifier, rank, .4+i*.004)
                                      for i, (identifier, rank) in enumerate(candidates)])
    result = apply_taught_height(mapped_candidates(target, np.eye(4)), profile(), np.eye(4))
    assert result[0]['id'] == expected
    assert {row['id'] for row in result} == {identifier for identifier, _ in candidates}
