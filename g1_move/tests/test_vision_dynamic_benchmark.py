"""Benchmark invariants, not blessed performance scores or hardware claims."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


TOOL = Path(__file__).resolve().parents[1]/'tools/benchmark_vision_tracking.py'
spec = importlib.util.spec_from_file_location('vision_dynamic_benchmark', TOOL)
benchmark_tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = benchmark_tool
spec.loader.exec_module(benchmark_tool)


class ConstantVelocityTestTracker:
    """Test double for one known test trajectory; never used in report CLI."""
    calls = []
    new_id_each_update = False
    reject_all = False

    def __init__(self):
        self.position = None
        self.timestamp = None
        self.counter = 0
        self.track_id = None

    def update(self, observations, timestamp_s, sample_id):
        self.calls.append((timestamp_s, sample_id, observations))
        self.counter += 1
        if not observations:
            return [] if self.track_id is None else [dict(state='missing', track_id=self.track_id)]
        self.position = np.array(observations[0]['center_camera_m'])
        self.timestamp = timestamp_s
        self.track_id = str(self.counter) if self.new_id_each_update else 'stable_track'
        return [{**observations[0], 'state': 'observed', 'track_id': self.track_id,
                 'filtered_camera_m': self.position.tolist(),
                 'kinematics': {'confirmed': True, 'velocity_camera_m_s': [.15, 0., 0.]}}]

    def predict(self, track_id, target_timestamp_s):
        horizon = target_timestamp_s-self.timestamp
        if self.reject_all or horizon > .35+1e-9:
            return dict(state='unavailable', reason='horizon_or_test_rejection')
        return dict(state='available', position_camera_m=(self.position+np.array([.15, 0., 0.])*horizon).tolist(),
                    velocity_camera_m_s=[.15, 0., 0.])


def test_scene_generation_is_reproducible_and_truth_is_not_an_input():
    scenario = benchmark_tool.Scenario('test', duration_s=2., jitter_fraction=.3, dropout_probability=.2, seed=7)
    first, second = benchmark_tool.generate_samples(scenario), benchmark_tool.generate_samples(scenario)
    assert first == second
    assert all(b.capture_time_s > a.capture_time_s for a, b in zip(first, first[1:]))
    for sample in first:
        for observation in sample.observations:
            assert set(observation) == {'id', 'center_camera_m', 'position_method', 'measurement_source', 'object_class', 'state'}
            assert not observation['id'].startswith('gt_')
    other = benchmark_tool.generate_samples(benchmark_tool.Scenario(**{**scenario.__dict__, 'seed': 8}))
    assert first != other


def test_all_prediction_rejections_remain_in_denominator_and_errors_are_null():
    class RejectingTracker(ConstantVelocityTestTracker):
        reject_all = True
    scenario = benchmark_tool.Scenario('test', duration_s=1., noise_std_m=0.)
    samples = benchmark_tool.generate_samples(scenario)
    result = benchmark_tool.evaluate_tracker(RejectingTracker, scenario, samples, backend='current')
    for metrics in result['delayed_position']['prediction'].values():
        assert metrics['attempted'] == len(samples)
        assert metrics['available'] == 0
        assert metrics['coverage'] == 0
        assert metrics['position_p95_m'] is None
        assert metrics['position_rmse_m'] is None
        assert sum(metrics['unavailable_reasons'].values()) == len(samples)


def test_horizon_rejection_is_not_hidden_behind_good_short_horizon_error():
    scenario = benchmark_tool.Scenario('test', duration_s=2., noise_std_m=0.)
    samples = benchmark_tool.generate_samples(scenario)
    result = benchmark_tool.evaluate_tracker(ConstantVelocityTestTracker, scenario, samples, backend='current')
    for delay in ('0.05s', '0.15s', '0.30s'):
        metrics = result['delayed_position']['prediction'][delay]
        assert metrics['coverage'] == 1.
        assert metrics['position_p95_m'] == pytest.approx(0., abs=1e-12)
        assert metrics['velocity_rmse_m_s'] == pytest.approx(0., abs=1e-12)
    long = result['delayed_position']['prediction']['0.60s']
    assert long['attempted'] == len(samples) and long['coverage'] == 0.
    assert result['observed_coverage'] == 1.


def test_zero_capture_error_does_not_hide_identity_fragmentation():
    class FragmentedTracker(ConstantVelocityTestTracker):
        new_id_each_update = True
    scenario = benchmark_tool.Scenario('test', duration_s=2., noise_std_m=0.)
    samples = benchmark_tool.generate_samples(scenario)
    result = benchmark_tool.evaluate_tracker(FragmentedTracker, scenario, samples, backend='current')
    assert result['capture_position']['position_rmse_m'] == 0.
    assert result['observed_coverage'] == 1.
    assert result['identity_fragmentation_count'] == len(samples)-1
    assert result['id_switches'] == len(samples)-1


def test_occluded_objects_count_even_when_no_detection_exists():
    scenario = benchmark_tool.Scenario('test', duration_s=2., noise_std_m=0.,
                                       occlusion_start_s=.4, occlusion_end_s=1.4)
    samples = benchmark_tool.generate_samples(scenario)
    result = benchmark_tool.evaluate_tracker(ConstantVelocityTestTracker, scenario, samples, backend='current')
    assert any(not sample.observations for sample in samples)
    assert result['ground_truth_object_slots'] == len(samples)
    assert result['observed_coverage'] < 1.
    assert result['reacquisition_fragments'] == 1
    for metrics in result['delayed_position']['prediction'].values():
        assert metrics['attempted'] == len(samples)


def test_both_backends_receive_identical_observations_and_no_future_frames():
    scenario = benchmark_tool.Scenario('test', duration_s=1., noise_std_m=0.)
    samples = benchmark_tool.generate_samples(scenario)
    ConstantVelocityTestTracker.calls = []
    benchmark_tool.benchmark(ConstantVelocityTestTracker, ConstantVelocityTestTracker, [scenario])
    calls = ConstantVelocityTestTracker.calls
    assert calls[:len(samples)] == calls[len(samples):]
    assert all(call[2] == sample.observations for call, sample in zip(calls, samples))


def test_default_scenarios_cover_required_rates_speeds_and_ambiguous_merges():
    scenarios = benchmark_tool.default_scenarios()
    constant = [s for s in scenarios if s.name.startswith('constant_')]
    assert {(s.fps, s.speed_m_s) for s in constant} == {(f, v) for f in (5., 1.7) for v in (.04, .15, .20)}
    merge = next(s for s in scenarios if s.profile == 'merge')
    samples = benchmark_tool.generate_samples(merge)
    assert any(any(len(ids) == 2 for ids in sample.truth_ids_by_detection.values()) for sample in samples)
    assert {'accelerate_stop_reverse', 'parallel', 'crossing', 'merge'} <= {s.profile for s in scenarios}


def test_baseline_loader_registers_dataclass_module(tmp_path):
    source = tmp_path/'baseline.py'
    source.write_text('from dataclasses import dataclass\n@dataclass\nclass Config:\n    value: int = 4\n')
    module = benchmark_tool.load_tracker_module(source, '_benchmark_dataclass_test')
    assert module.Config().value == 4


def test_tentative_identity_churn_is_reported_separately_from_confirmed_identity():
    class InitiallyTentativeTracker(ConstantVelocityTestTracker):
        def update(self, observations, timestamp_s, sample_id):
            rows = super().update(observations, timestamp_s, sample_id)
            if self.counter <= 2:
                rows[0]['track_id'] = f'tentative_{self.counter}'
                rows[0]['kinematics']['confirmed'] = False
            return rows
    scenario = benchmark_tool.Scenario('test', duration_s=1., noise_std_m=0.)
    samples = benchmark_tool.generate_samples(scenario)
    result = benchmark_tool.evaluate_tracker(InitiallyTentativeTracker, scenario, samples, backend='current')
    assert result['identity_fragmentation_count'] == 2
    assert result['id_switches'] == 2
    confirmed = result['confirmed_identity']
    assert confirmed['available'] is True
    assert confirmed['identity_fragmentation_count'] == confirmed['id_switches'] == 0
    assert confirmed['track_identity_reassignments'] == 0
    assert confirmed['observed_slots'] == len(samples)-2
    assert confirmed['observed_coverage'] == (len(samples)-2)/len(samples)


def test_baseline_confirmation_is_unavailable_instead_of_claiming_zero_switches():
    scenario = benchmark_tool.Scenario('test', duration_s=1., noise_std_m=0.)
    result = benchmark_tool.evaluate_tracker(ConstantVelocityTestTracker, scenario,
        benchmark_tool.generate_samples(scenario), backend='baseline')
    confirmed = result['confirmed_identity']
    assert confirmed['available'] is False
    assert confirmed['id_switches'] is None
    assert confirmed['observed_coverage'] is None


def test_confirmed_merged_centroids_do_not_count_as_verified_individual_identities():
    scenario = benchmark_tool.Scenario('test', duration_s=2., profile='merge', object_count=2, noise_std_m=0.)
    result = benchmark_tool.evaluate_tracker(ConstantVelocityTestTracker, scenario,
        benchmark_tool.generate_samples(scenario), backend='current')
    confirmed = result['confirmed_identity']
    assert confirmed['ambiguous_or_unlabelled_detection_acceptances'] > 0
    assert confirmed['observed_slots'] < result['ground_truth_object_slots']
