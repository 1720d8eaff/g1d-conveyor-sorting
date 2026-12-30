"""A diagnostic sample must separate target drift from arm tracking error."""
import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    'alignment_runner', Path(__file__).resolve().parents[1]/'tools/run_conveyor_dynamic_grasp.py')
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def test_alignment_snapshot_keeps_observation_plan_command_and_feedback_in_one_frame():
    observation = dict(seq=31, timestamp_s=10., position_m=[.35, .02, .81],
        target_camera_m=[-.05, .12, .46], pixel_bounds=[200, 350, 285, 470],
        T_base_torso=[[1., 0., 0., .05], [0., 1., 0., 0.],
                      [0., 0., 1., .88], [0., 0., 0., 1.]])
    sample = RUNNER.alignment_snapshot(observation, [.01, 0., -.04],
        [.38, .01, .77], [.33, .02, .78], [.36, .02, .78], 10.25)

    assert sample['frame_id'] == 'AGV_link'
    assert sample['source_seq'] == 31
    assert sample['observation_age_s'] == pytest.approx(.25)
    assert sample['observed_grasp_tcp_m'] == pytest.approx([.36, .02, .77])
    assert sample['planned_minus_observed_m'] == pytest.approx([.02, -.01, 0.])
    assert sample['planned_observed_distance_m'] == pytest.approx(.0223606798)
    assert sample['command_minus_measured_m'] == pytest.approx([.03, 0., 0.])
    assert sample['command_tracking_distance_m'] == pytest.approx(.03)
    assert sample['target_camera_m'] == [-.05, .12, .46]
    assert sample['pixel_bounds'] == [200, 350, 285, 470]


def test_alignment_snapshot_does_not_relabel_missing_vision_as_zero_error():
    sample = RUNNER.alignment_snapshot(None, [.01, 0., -.04],
        [.38, .01, .77], [.33, .02, .78], [.36, .02, .78], 10.25)
    assert sample['source_seq'] is None
    assert sample['observed_grasp_tcp_m'] is None
    assert sample['planned_observed_distance_m'] is None
    assert sample['command_tracking_distance_m'] == pytest.approx(.03)
