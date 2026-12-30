#!/usr/bin/env python3
"""Deterministic CPU-only dynamic tracker benchmark; never a camera benchmark.

Analytic ground truth is held outside the observations supplied to a tracker.
Both tracker versions receive identical geometry detections. Every extant object
at every capture/publish-delay pair counts in the prediction coverage denominator,
including occluded, unconfirmed, retired and horizon-rejected predictions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRECTORY = ROOT / 'runs/dynamic_tracking_20261025'
DEFAULT_DELAYS = (.05, .15, .30, .60)
GENERATOR_VERSION = 1


@dataclass(frozen=True)
class Scenario:
    name: str
    fps: float = 5.
    speed_m_s: float = .15
    duration_s: float = 12.
    noise_std_m: float = .004
    jitter_fraction: float = 0.
    dropout_probability: float = 0.
    profile: str = 'constant'
    object_count: int = 1
    occlusion_start_s: float | None = None
    occlusion_end_s: float | None = None
    outlier_every: int = 0
    seed: int = 20261025

    def truth(self, timestamp_s):
        """Evaluation-only analytic trajectories, including after final capture."""
        t, speed = float(timestamp_s), self.speed_m_s
        if self.profile == 'accelerate_stop_reverse':
            if t < 2.:
                distance, velocity = .25*speed*t*t, .5*speed*t
            elif t < 4.:
                distance, velocity = speed+speed*(t-2.), speed
            elif t < 5.:
                u = t-4.
                distance, velocity = 3.*speed+speed*u-.5*speed*u*u, speed*(1.-u)
            elif t < 6.:
                distance, velocity = 3.5*speed, 0.
            elif t < 8.:
                u = t-6.
                distance, velocity = 3.5*speed-.25*speed*u*u, -.5*speed*u
            else:
                distance, velocity = 2.5*speed-speed*(t-8.), -speed
        else:
            distance, velocity = speed*t, speed
        result = {}
        for index in range(self.object_count):
            if self.profile in ('crossing', 'merge'):
                sign = 1. if index == 0 else -1.
                position = [sign*speed*(t-self.duration_s/2.), sign*.006, .7]
                vector = [sign*speed, 0., 0.]
            else:
                position = [distance, (index-(self.object_count-1)/2.)*.16, .7]
                vector = [velocity, 0., 0.]
            result[f'gt_{index}'] = {'position_m': np.array(position), 'velocity_m_s': np.array(vector)}
        return result


@dataclass
class Sample:
    sample_id: str
    capture_time_s: float
    observations: list[dict]
    # These labels are evaluation metadata and are NEVER passed to update().
    truth_ids_by_detection: dict[str, tuple[str, ...]]


def default_scenarios(seed=20261025):
    scenarios = []
    for fps in (5., 1.7):
        for speed in (.04, .15, .20):
            scenarios.append(Scenario(f'constant_{fps:g}hz_{speed:.2f}mps', fps=fps, speed_m_s=speed))
    scenarios.extend([
        Scenario('low_rate_fast_zero_noise', fps=1.7, speed_m_s=.20, noise_std_m=0.),
        Scenario('jitter_dropout_5hz', jitter_fraction=.35, dropout_probability=.10),
        Scenario('jitter_dropout_1.7hz', fps=1.7, jitter_fraction=.35, dropout_probability=.10),
        Scenario('accelerate_stop_reverse', profile='accelerate_stop_reverse', jitter_fraction=.20),
        Scenario('short_occlusion', occlusion_start_s=3., occlusion_end_s=3.4),
        Scenario('long_occlusion', occlusion_start_s=3., occlusion_end_s=4.4),
        Scenario('outliers', outlier_every=9),
        Scenario('parallel_objects', profile='parallel', object_count=2),
        Scenario('crossing_objects', profile='crossing', object_count=2, speed_m_s=.08),
        Scenario('merge_split_objects', profile='merge', object_count=2, speed_m_s=.08),
    ])
    return [Scenario(**{**asdict(item), 'seed': seed+index}) for index, item in enumerate(scenarios)]


def generate_samples(scenario):
    """Generate once, replay twice; detection IDs and order carry no true identity."""
    rng = np.random.default_rng(scenario.seed)
    samples, timestamp, frame = [], 0., 0
    while timestamp <= scenario.duration_s+1e-9:
        truth = scenario.truth(timestamp)
        detections = []
        merged = scenario.profile == 'merge' and abs(timestamp-scenario.duration_s/2.) <= .6
        if merged:
            center = np.mean([obj['position_m'] for obj in truth.values()], axis=0)
            detections.append((center+rng.normal(0., scenario.noise_std_m, 3), tuple(truth)))
        else:
            for index, (truth_id, obj) in enumerate(truth.items()):
                occluded = (index == 0 and scenario.occlusion_start_s is not None
                            and scenario.occlusion_start_s-1e-9 <= timestamp <= scenario.occlusion_end_s+1e-9)
                if occluded or rng.random() < scenario.dropout_probability:
                    continue
                position = obj['position_m']+rng.normal(0., scenario.noise_std_m, 3)
                if scenario.outlier_every and frame and frame % scenario.outlier_every == 0:
                    position = position+np.array([.18, -.09, .04])
                detections.append((position, (truth_id,)))
        if len(detections) > 1:
            rng.shuffle(detections)
        observations, labels = [], {}
        for index, (position, truth_ids) in enumerate(detections):
            detection_id = f'detection_{frame:04d}_{index:02d}'
            observations.append(dict(id=detection_id, center_camera_m=position.tolist(),
                                     position_method='observed_cluster_centroid', measurement_source='geometry',
                                     object_class='unclassified_observed_cluster', state='observed'))
            labels[detection_id] = truth_ids
        samples.append(Sample(f'capture_{frame:06d}', float(timestamp), observations, labels))
        dt = (1.+rng.uniform(-scenario.jitter_fraction, scenario.jitter_fraction))/scenario.fps
        timestamp += dt
        frame += 1
    return samples


def load_tracker_module(path, module_name):
    """Load a frozen baseline without importing it as the current implementation."""
    spec = importlib.util.spec_from_file_location(module_name, Path(path))
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot load tracker from {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclass resolves its defining module here.
    spec.loader.exec_module(module)
    return module


class ErrorAccumulator:
    def __init__(self):
        self.attempted = 0
        self.errors = []
        self.velocity_errors = []
        self.reasons = Counter()

    def add(self, prediction, truth):
        self.attempted += 1
        if prediction is None or prediction.get('state') != 'available':
            self.reasons[str((prediction or {}).get('reason') or 'unavailable')] += 1
            return
        try:
            position = np.asarray(prediction['position_camera_m'], dtype=float)
        except (KeyError, TypeError, ValueError):
            position = np.empty(0)
        if position.shape != (3,) or not np.isfinite(position).all():
            self.reasons['invalid_prediction_position'] += 1
            return
        self.errors.append(float(np.linalg.norm(position-truth['position_m'])))
        try:
            velocity = np.asarray(prediction.get('velocity_camera_m_s'), dtype=float)
        except (TypeError, ValueError):
            velocity = np.empty(0)
        if velocity.shape == (3,) and np.isfinite(velocity).all():
            self.velocity_errors.append(float(np.linalg.norm(velocity-truth['velocity_m_s'])))

    def result(self):
        errors, velocities = np.asarray(self.errors), np.asarray(self.velocity_errors)
        return dict(attempted=self.attempted, available=len(errors), unavailable=self.attempted-len(errors),
                    coverage=len(errors)/self.attempted if self.attempted else 0.,
                    position_rmse_m=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
                    position_p95_m=float(np.percentile(errors, 95)) if len(errors) else None,
                    position_max_m=float(errors.max()) if len(errors) else None,
                    velocity_available=len(velocities),
                    velocity_coverage=len(velocities)/self.attempted if self.attempted else 0.,
                    velocity_rmse_m_s=float(np.sqrt(np.mean(velocities**2))) if len(velocities) else None,
                    unavailable_reasons=dict(sorted(self.reasons.items())))


def _baseline_latent_velocity(tracker, track_id):
    """Evaluation-only diagnostic; baseline never published this as a control API."""
    wrapped = getattr(tracker, '_tracker', None)
    for obj in getattr(wrapped, 'tracked_objects', ()):
        if tracker._id(obj) == track_id:
            return np.asarray(obj.filter.x, dtype=float)[3:6, 0].tolist()
    return None


def evaluate_tracker(factory, scenario, samples, *, backend, delays=DEFAULT_DELAYS):
    tracker = factory()
    metadata = copy.deepcopy(tracker.metadata()) if callable(getattr(tracker, 'metadata', None)) else None
    config = getattr(tracker, 'config', None)
    config = asdict(config) if is_dataclass(config) and not isinstance(config, type) else None
    modes = ('raw_hold', 'filtered_hold') if backend == 'baseline' else ('prediction',)
    accumulators = {mode: {delay: ErrorAccumulator() for delay in delays} for mode in modes}
    capture_positions, capture_velocities = ErrorAccumulator(), ErrorAccumulator()
    last_track_for_truth, last_published = {}, {}
    track_owner, identities_by_truth = {}, defaultdict(set)
    last_confirmed_track_for_truth, confirmed_track_owner = {}, {}
    confirmed_identities_by_truth = defaultdict(set)
    confirmed_slots = confirmed_switches = confirmed_reassignments = confirmed_ambiguous_accepted = 0
    previously_observed, ever_observed = set(), set()
    observed_count = observable_input_slots = total_slots = id_switches = identity_reassignments = 0
    reacquisition_fragments = ambiguous_accepted = update_rejections = 0
    row_states, reasons = Counter(), Counter()
    for sample in samples:
        truth = scenario.truth(sample.capture_time_s)
        total_slots += len(truth)
        observable_input_slots += sum(len(ids) == 1 for ids in sample.truth_ids_by_detection.values())
        try:
            rows = tracker.update(copy.deepcopy(sample.observations), sample.capture_time_s, sample.sample_id)
        except ValueError as exc:
            # An input rejection is visible in results, not silently skipped.
            rows = []
            update_rejections += 1
            reasons[str(exc)] += 1
        current_rows, active_tracks = {}, set()
        for row in rows:
            state, track_id = row.get('state'), row.get('track_id')
            row_states[str(state)] += 1
            if (track_id and state != 'uncertain'
                    and row.get('tracking_reason') not in ('track_expired', 'identity_ambiguous_track_retired')):
                active_tracks.add(track_id)
            if state != 'observed' or not track_id:
                continue
            labels = sample.truth_ids_by_detection.get(row.get('id'), ())
            if len(labels) != 1:
                ambiguous_accepted += 1
                confirmed_ambiguous_accepted += row.get('kinematics', {}).get('confirmed') is True
                continue
            truth_id = labels[0]
            current_rows[truth_id] = row
            if row.get('kinematics', {}).get('confirmed') is True:
                confirmed_slots += 1
                previous_confirmed = last_confirmed_track_for_truth.get(truth_id)
                if previous_confirmed is not None and previous_confirmed != track_id:
                    confirmed_switches += 1
                if track_id in confirmed_track_owner and confirmed_track_owner[track_id] != truth_id:
                    confirmed_reassignments += 1
                last_confirmed_track_for_truth[truth_id] = track_id
                confirmed_track_owner[track_id] = truth_id
                confirmed_identities_by_truth[truth_id].add(track_id)
            previous_track = last_track_for_truth.get(truth_id)
            if previous_track is not None and previous_track != track_id:
                id_switches += 1
            if track_id in track_owner and track_owner[track_id] != truth_id:
                identity_reassignments += 1
            track_owner[track_id] = truth_id
            identities_by_truth[truth_id].add(track_id)
            last_track_for_truth[truth_id] = track_id
            last_published[track_id] = dict(raw=row.get('center_camera_m'), filtered=row.get('filtered_camera_m'),
                                            capture_time_s=sample.capture_time_s)
        current_observed = set(current_rows)
        observed_count += len(current_observed)
        reacquisition_fragments += len((current_observed-previously_observed) & ever_observed)
        previously_observed = current_observed
        ever_observed.update(current_observed)
        for truth_id, captured_truth in truth.items():
            row = current_rows.get(truth_id)
            capture_positions.add(None if row is None else dict(state='available',
                                  position_camera_m=row.get('center_camera_m')), captured_truth)
            velocity = None
            if row is not None:
                if backend == 'baseline':
                    velocity = _baseline_latent_velocity(tracker, row['track_id'])
                elif row.get('kinematics', {}).get('confirmed') is True:
                    velocity = row['kinematics'].get('velocity_camera_m_s')
            capture_velocities.add(None if velocity is None else dict(state='available',
                                    position_camera_m=captured_truth['position_m'],
                                    velocity_camera_m_s=velocity), captured_truth)
            track_id = last_track_for_truth.get(truth_id)
            for delay in delays:
                target_time = sample.capture_time_s+delay
                future_truth = scenario.truth(target_time)[truth_id]
                if backend == 'baseline':
                    saved = last_published.get(track_id) if track_id in active_tracks else None
                    for mode, key in (('raw_hold', 'raw'), ('filtered_hold', 'filtered')):
                        prediction = dict(state='unavailable', reason='no_live_published_track')
                        if saved is not None and saved[key] is not None:
                            prediction = dict(state='available', position_camera_m=saved[key],
                                              velocity_camera_m_s=[0., 0., 0.])
                        accumulators[mode][delay].add(prediction, future_truth)
                else:
                    if track_id is None:
                        prediction = dict(state='unavailable', reason='no_associated_track')
                    elif not hasattr(tracker, 'predict'):
                        prediction = dict(state='unavailable', reason='prediction_api_missing')
                    else:
                        try:
                            prediction = tracker.predict(track_id, target_time)
                        except ValueError as exc:
                            prediction = dict(state='unavailable', reason=f'prediction_rejected:{exc}')
                    accumulators['prediction'][delay].add(prediction, future_truth)
    velocity_result = capture_velocities.result()
    return dict(backend=backend, tracker_metadata=metadata, tracker_config=config,
                captures=len(samples), ground_truth_object_slots=total_slots,
                observed_slots=observed_count, observed_coverage=observed_count/total_slots if total_slots else 0.,
                input_single_object_detection_slots=observable_input_slots,
                accepted_input_detection_fraction=observed_count/observable_input_slots if observable_input_slots else 0.,
                id_switches=id_switches, track_identity_reassignments=identity_reassignments,
                identity_fragmentation_count=sum(max(0, len(ids)-1) for ids in identities_by_truth.values()),
                distinct_track_ids_per_truth={key: len(identities_by_truth[key]) for key in scenario.truth(0.)},
                confirmed_identity=dict(available=backend != 'baseline',
                    reason='baseline_has_no_published_confirmation_api' if backend == 'baseline' else None,
                    observed_slots=confirmed_slots if backend != 'baseline' else None,
                    observed_coverage=confirmed_slots/total_slots if backend != 'baseline' and total_slots else None,
                    id_switches=confirmed_switches if backend != 'baseline' else None,
                    track_identity_reassignments=confirmed_reassignments if backend != 'baseline' else None,
                    identity_fragmentation_count=sum(max(0, len(ids)-1) for ids in confirmed_identities_by_truth.values())
                        if backend != 'baseline' else None,
                    distinct_track_ids_per_truth={key: len(confirmed_identities_by_truth[key]) for key in scenario.truth(0.)}
                        if backend != 'baseline' else None,
                    ambiguous_or_unlabelled_detection_acceptances=confirmed_ambiguous_accepted if backend != 'baseline' else None),
                reacquisition_fragments=reacquisition_fragments,
                ambiguous_or_unlabelled_detection_acceptances=ambiguous_accepted,
                update_rejections=update_rejections, update_rejection_reasons=dict(reasons),
                output_row_states=dict(row_states), capture_position=capture_positions.result(),
                capture_velocity=dict(attempted=velocity_result['attempted'],
                    available=velocity_result['velocity_available'], coverage=velocity_result['velocity_coverage'],
                    velocity_rmse_m_s=velocity_result['velocity_rmse_m_s'],
                    source='internal_filter_diagnostic_not_published' if backend == 'baseline' else 'confirmed_published_kinematics'),
                delayed_position={mode: {f'{delay:.2f}s': acc.result() for delay, acc in values.items()}
                                  for mode, values in accumulators.items()})


def benchmark(baseline_factory, current_factory, scenarios, *, delays=DEFAULT_DELAYS):
    results = []
    for scenario in scenarios:
        samples = generate_samples(scenario)
        item = dict(scenario=asdict(scenario), baseline=evaluate_tracker(baseline_factory, scenario, samples,
                                                                      backend='baseline', delays=delays))
        if current_factory is not None:
            item['current'] = evaluate_tracker(current_factory, scenario, samples, backend='current', delays=delays)
        results.append(item)
    return dict(schema_version=1, generator_version=GENERATOR_VERSION,
                evidence_scope='Independent analytic 3D ground truth and synthetic geometry detections; not RGB-D measurement, simulation physics, or hardware verification',
                hardware_enabled=False, execution_allowed=False,
                publish_delays_s=list(delays),
                policies={
                    'common_inputs': 'Generate once per scenario; pass independent deep copies to both implementations; truth labels never enter update/predict',
                    'prediction_denominator': 'Every capture times every extant ground-truth object times each publish delay; unavailable predictions remain in denominator',
                    'future_access': 'Predictions use only observations acquired up to the current capture; later captured frames are not supplied even if delay exceeds a frame interval',
                    'baseline_holds': 'Hold last published raw/filtered position while associated track is live; never fill retired/uncertain tracks. Hold-policy velocity is zero',
                    'velocity_comparison': 'Baseline internal Kalman velocity is diagnostic only; current capture velocity requires confirmed published kinematics; coverage accompanies both',
                    'position_errors': 'Conditional on available output. Identity errors and coverage must be assessed together; zero position error alone is not success',
                    'identity_switches': 'All observed IDs, including tentative ones: a ground-truth object is assigned a different tracker ID than its last matched ID, including after gaps',
                    'fragmentation': 'Sum of extra distinct IDs per ground-truth object; reacquisition fragments separately count observed to missing to observed interruptions',
                    'confirmed_identity': 'Separate current-only identity metrics include only observed rows with kinematics.confirmed=true; baseline has no published confirmation API. Multi-object merged observations are counted separately and cannot establish true instance identity from a centroid',
                    'clock': 'One synthetic monotonic clock; capture timestamp plus specified delay defines evaluation target time. No claim of cross-device clock synchronisation',
                }, results=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=DEFAULT_DIRECTORY/'baseline/vision_tracking.py')
    parser.add_argument('--output', type=Path, default=DEFAULT_DIRECTORY/'dynamic_tracking_benchmark.json')
    parser.add_argument('--seed', type=int, default=20261025)
    parser.add_argument('--scenario', action='append', help='Exact scenario name; may be repeated')
    parser.add_argument('--baseline-only', action='store_true')
    args = parser.parse_args(argv)
    baseline = load_tracker_module(args.baseline, '_vision_tracking_frozen_benchmark')
    current = None
    if not args.baseline_only:
        sys.path.insert(0, str(ROOT/'src'))
        from g1_move.vision_tracking import VisionTracker
        if not hasattr(VisionTracker, 'predict'):
            parser.error('Current tracker has no predict API yet; use --baseline-only while implementation is in progress')
        current = VisionTracker
    scenarios = default_scenarios(args.seed)
    if args.scenario:
        unknown = set(args.scenario)-{item.name for item in scenarios}
        if unknown:
            parser.error('Unknown scenarios: '+', '.join(sorted(unknown)))
        scenarios = [item for item in scenarios if item.name in args.scenario]
    report = benchmark(baseline.VisionTracker, current, scenarios)
    report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
    report['baseline_source'] = str(args.baseline.resolve())
    report['current_source'] = str(ROOT/'src/g1_move/vision_tracking.py') if current else None
    report['packages'] = {name: importlib.metadata.version(name) for name in ('numpy', 'norfair', 'filterpy')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(f'Synthetic CPU benchmark: {len(scenarios)} scenarios -> {args.output}')
    for result in report['results']:
        baseline_result, new_result = result['baseline'], result.get('current')
        suffix = '' if new_result is None else f"; current extra IDs={new_result['identity_fragmentation_count']}, observed={new_result['observed_coverage']:.1%}"
        print(f"{result['scenario']['name']}: baseline extra IDs={baseline_result['identity_fragmentation_count']}, observed={baseline_result['observed_coverage']:.1%}{suffix}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
