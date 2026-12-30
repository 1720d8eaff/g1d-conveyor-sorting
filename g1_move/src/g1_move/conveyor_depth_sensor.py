"""Image-only depth stress model, with no simulator or detection interfaces.

Profiles imitate qualitative stereo failure modes, not calibrated D435 error.
The static real-camera evidence in the config cannot identify per-pixel noise,
and its centroid statistics are deliberately not used as a noise coefficient.
No target mask, object pose, spawn event or geometry ID enters this module.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_CONFIG = Path(__file__).resolve().parents[2]/'config/conveyor_depth_sensor.json'


def _number(value, label, *, lower=0., upper=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{label} must be a finite number')
    value = float(value)
    if not math.isfinite(value) or value < lower or (upper is not None and value > upper):
        raise ValueError(f'{label} is out of range')
    return value


def _range(value, label, *, lower=0., upper=None):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f'{label} must contain two bounds')
    limits = [_number(v, label, lower=lower, upper=upper) for v in value]
    if limits[0] > limits[1]:
        raise ValueError(f'{label} bounds are reversed')
    return limits


class DepthSensorModel:
    """Apply depth perturbations to copies of a timestamped RGB-D frame.

    ``reset()`` replays the current seed; ``reset(seed=...)`` changes it. Burst
    timing/location depend only on seed and the absolute capture-time window,
    so dropped captures cannot move the patch toward a target. The RGB copy is
    unchanged. All invalid depth, including original NaN/Inf, is encoded as 0.
    """

    def __init__(self, profile='stereo_mild', seed=None, config=None):
        if config is None or isinstance(config, (str, Path)):
            config = json.loads(Path(DEFAULT_CONFIG if config is None else config).read_text())
        if not isinstance(config, dict) or not isinstance(config.get('profiles'), dict):
            raise ValueError('sensor config must define profiles')
        if profile not in ('ideal', 'stereo_mild', 'reflection_stress') or profile not in config['profiles']:
            raise ValueError('unknown depth sensor profile')
        self.config = copy.deepcopy(config)
        self.profile = profile
        self.parameters = copy.deepcopy(config['profiles'][profile])
        self._validate_parameters()
        self.seed = None
        self.reset(seed)

    def _validate_parameters(self):
        p = self.parameters
        for key in ('noise_std_at_1m_m', 'quantization_m', 'edge_threshold_m'):
            p[key] = _number(p.get(key), key)
        for key in ('random_hole_probability', 'edge_hole_probability'):
            p[key] = _number(p.get(key), key, upper=1.)
        if not isinstance(p.get('reflection_enabled'), bool):
            raise ValueError('reflection_enabled must be boolean')
        if self.profile == 'ideal' and (p['reflection_enabled'] or any(p[k] != 0. for k in (
                'noise_std_at_1m_m', 'quantization_m', 'random_hole_probability', 'edge_hole_probability'))):
            raise ValueError('ideal profile cannot corrupt valid pixels')
        if p['reflection_enabled']:
            p['burst_period_s'] = _number(p.get('burst_period_s'), 'burst_period_s', lower=.001)
            p['burst_start_offset_range_s'] = _range(p.get('burst_start_offset_range_s'), 'burst_start_offset_range_s')
            p['burst_duration_range_s'] = _range(p.get('burst_duration_range_s'), 'burst_duration_range_s', lower=1., upper=2.)
            if p['burst_start_offset_range_s'][1]+p['burst_duration_range_s'][1] > p['burst_period_s']:
                raise ValueError('burst intervals must fit within their period')
            for key in ('patch_width_fraction_range', 'patch_height_fraction_range'):
                p[key] = _range(p.get(key), key, lower=.001, upper=1.)
            for key in ('patch_hole_probability', 'patch_outlier_probability'):
                p[key] = _number(p.get(key), key, upper=1.)
            if p['patch_hole_probability']+p['patch_outlier_probability'] > 1.:
                raise ValueError('patch hole and outlier probabilities must sum to at most one')
            p['outlier_magnitude_range_m'] = _range(p.get('outlier_magnitude_range_m'), 'outlier_magnitude_range_m')

    def reset(self, seed=None):
        if seed is None:
            seed = self.seed if self.seed is not None else int(np.random.SeedSequence().generate_state(1)[0])
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**32:
            raise ValueError('seed must be an integer in 0..4294967295')
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._last_capture_time_s = -math.inf
        self._frame_index = 0

    @staticmethod
    def _edges(depth, valid, threshold):
        edges = np.zeros(depth.shape, dtype=bool)
        for axis in (0, 1):
            first = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
            second = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
            both = valid[first] & valid[second]
            step = np.abs(depth[first]-depth[second]) > threshold
            boundary = (both & step) | (valid[first] ^ valid[second])
            edges[first] |= boundary
            edges[second] |= boundary
        return edges & valid

    def _burst(self, capture_time_s, shape):
        p = self.parameters
        if not p['reflection_enabled']:
            return None
        cycle = int(capture_time_s // p['burst_period_s'])
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, cycle, 5317]))
        start = cycle*p['burst_period_s']+rng.uniform(*p['burst_start_offset_range_s'])
        duration = rng.uniform(*p['burst_duration_range_s'])
        width = rng.uniform(*p['patch_width_fraction_range'])
        height = rng.uniform(*p['patch_height_fraction_range'])
        left, top = rng.uniform(0., 1.-width), rng.uniform(0., 1.-height)
        if not start <= capture_time_s < start+duration:
            return None
        h, w = shape
        x0, y0 = int(left*w), int(top*h)
        x1, y1 = max(x0+1, int(math.ceil((left+width)*w))), max(y0+1, int(math.ceil((top+height)*h)))
        return dict(window_index=cycle, start_time_s=float(start), duration_s=float(duration),
                    end_time_s=float(start+duration), bbox_xyxy=[x0, y0, min(w, x1), min(h, y1)],
                    position_source='seeded_image_coordinates_independent_of_target')

    def apply(self, rgb, depth, capture_time_s):
        rgb, depth = np.asarray(rgb), np.asarray(depth)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('rgb must be H x W x 3 uint8')
        if depth.shape != rgb.shape[:2] or depth.dtype.kind != 'f' or min(depth.shape) < 2:
            raise ValueError('depth must be matching H x W floating metres, at least 2 x 2')
        timestamp = _number(capture_time_s, 'capture_time_s')
        if timestamp < self._last_capture_time_s:
            raise ValueError('capture time must be monotonic; reset before rewinding')
        p = self.parameters
        valid = np.isfinite(depth) & (depth > 0.)
        output = np.where(valid, depth, 0.).astype(np.float64)
        random_holes = np.zeros(depth.shape, dtype=bool)
        edge_holes = np.zeros(depth.shape, dtype=bool)
        burst_holes = np.zeros(depth.shape, dtype=bool)
        outliers = np.zeros(depth.shape, dtype=bool)
        if self.profile != 'ideal':
            edges = self._edges(output, valid, p['edge_threshold_m'])
            # The conveyor model's useful camera range ends at 3 m. Bounding
            # the coefficient at that distance avoids sky/far-plane overflow;
            # it is another declared engineering assumption, not a sensor spec.
            sigma = p['noise_std_at_1m_m']*np.minimum(output, 3.)**2
            output[valid] += self._rng.standard_normal(depth.shape)[valid]*sigma[valid]
            if p['quantization_m'] > 0.:
                output[valid] = np.round(output[valid]/p['quantization_m'])*p['quantization_m']
            random_holes = valid & (self._rng.random(depth.shape) < p['random_hole_probability'])
            edge_holes = edges & (self._rng.random(depth.shape) < p['edge_hole_probability'])
        burst = self._burst(timestamp, depth.shape)
        if burst is not None:
            x0, y0, x1, y1 = burst['bbox_xyxy']
            patch = np.zeros(depth.shape, dtype=bool)
            patch[y0:y1, x0:x1] = True
            draws = self._rng.random(depth.shape)
            burst_holes = valid & patch & (draws < p['patch_hole_probability'])
            outliers = (valid & patch & ~burst_holes & ~random_holes & ~edge_holes
                        & (draws < p['patch_hole_probability']+p['patch_outlier_probability']))
            delta = self._rng.uniform(*p['outlier_magnitude_range_m'], size=depth.shape)
            signs = self._rng.choice(np.array([-1., 1.]), size=depth.shape)
            output[outliers] += (delta*signs)[outliers]
            if p['quantization_m'] > 0.:
                output[outliers] = np.round(output[outliers]/p['quantization_m'])*p['quantization_m']
        output[random_holes | edge_holes | burst_holes | ~valid] = 0.
        output[~np.isfinite(output) | (output <= 0.)] = 0.
        output = output.astype(depth.dtype)
        output[~np.isfinite(output)] = 0.
        self._frame_index += 1
        self._last_capture_time_s = timestamp
        metadata = dict(profile=self.profile, seed=self.seed, frame_index=self._frame_index,
            capture_time_s=timestamp, calibrated=False, no_ground_truth_used=True,
            rgb_modified=False, invalid_depth_value=0., surface_completion=False,
            parameters=copy.deepcopy(p), noise_std_range_model='sigma(z)=sigma_1m*min(z_m,3)^2',
            input_missing_ratio=float(np.mean(~valid)), missing_ratio=float(np.mean(output <= 0.)),
            new_missing_ratio=float(np.mean(valid & (output <= 0.))),
            random_hole_pixels=int(random_holes.sum()), edge_hole_pixels=int(edge_holes.sum()),
            reflection_hole_pixels=int(burst_holes.sum()), reflection_outlier_pixels=int(outliers.sum()),
            burst_active=burst is not None, burst=burst,
            parameter_basis='engineering_assumptions_not_fitted_to_real_camera',
            measured_evidence_scope='static_centroid_repeatability_and_rectangle_depth_validity_only',
            centroid_statistics_used_as_pixel_noise=False,
            burst_is_reflection_physics=False, execution_allowed=False)
        return rgb.copy(), output, metadata
