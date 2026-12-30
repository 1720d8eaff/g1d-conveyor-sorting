"""Environment-only placement of an unseen conveyor cube.

Random placement is sampled at the actual post-preparation spawn event, never at
episode reset. The camera/controller must discover the resulting physical body
through rendered observations. This module has no controller, camera, robot or
MuJoCo imports, and deliberately offers no preview of a future sampled position.

The belt-local x axis uses ``belt_long_axis_world`` from robot left to right;
the belt-local y axis uses ``belt_normal_world`` across its width. The left-end
x coordinate is fixed; only belt-local y is random, not the world y coordinate.
Cubes retain the belt-aligned orientation
used by the existing environment; randomized object yaw is outside this contract.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np


def _number(value, name, *, minimum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return value


def _vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f'{name} must contain three finite values')
    return result.copy()


class SpawnSampler:
    """One environmental spawn per reset, with private fresh entropy by default.

    ``sample(preparation_complete=True)`` returns placement for the environment
    physics owner only. It does not authorize tracking, grasping or user approval.
    ``seed`` is a Python-only deterministic test hook, not a UI setting. Calling
    ``reset()`` without a seed always replaces the RNG with fresh OS entropy,
    even if the preceding episode used an explicit test seed.
    """

    MODES = ('random_left', 'fixed_legacy')

    def __init__(self, geometry, *, mode='random_left', lateral_half_range_m=.04,
                 lateral_center_m=0., edge_clearance_m=.005, legacy_direction=1,
                 seed=None):
        if mode not in self.MODES:
            raise ValueError('Spawn mode must be random_left or fixed_legacy')
        self._mode = mode
        self._center = _vector(geometry['belt_center_m'], 'belt centre')
        self._long_axis = _vector(geometry['belt_long_axis_world'], 'belt longitudinal axis')
        self._lateral_axis = _vector(geometry['belt_normal_world'], 'belt width axis')
        for name, axis in (('longitudinal', self._long_axis), ('width', self._lateral_axis)):
            if abs(np.linalg.norm(axis)-1.) > 1e-6 or abs(axis[2]) > 1e-6:
                raise ValueError(f'Belt {name} axis must be a horizontal unit vector')
        if abs(np.dot(self._long_axis, self._lateral_axis)) > 1e-6:
            raise ValueError('Belt longitudinal and width axes must be perpendicular')
        size = _vector(geometry['belt_dimensions_m'], 'belt dimensions')
        if np.any(size <= 0.):
            raise ValueError('Belt dimensions must be positive')
        self._width, self._length = float(size[0]), float(size[1])
        self._surface_z = _number(geometry['belt_surface_height_m'], 'belt surface height')
        self._cube_side = _number(geometry['cube_side_m'], 'cube side', minimum=1e-6)
        self._lateral_center = _number(lateral_center_m, 'lateral centre')
        self._lateral_half_range = _number(lateral_half_range_m, 'lateral half range', minimum=0.)
        self._edge_clearance = _number(edge_clearance_m, 'edge clearance', minimum=0.)
        if isinstance(legacy_direction, (bool, np.bool_)) or not isinstance(legacy_direction, Integral) or legacy_direction not in (-1, 1):
            raise ValueError('Legacy direction must be integer +1 or -1')
        self._legacy_direction = int(legacy_direction)
        self._fixed_left_inset = self._cube_side/2.+self._edge_clearance
        self._validate_region()
        self.reset(seed=seed)

    def _validate_region(self):
        half_cube = self._cube_side/2.
        if self._cube_side > min(self._width, self._length):
            raise ValueError('Cube does not fit on this belt')
        if self._mode == 'fixed_legacy':
            # Legacy regression reproduces the original end-centre position:
            # the cube touches the belt end with no extra random-mode inset.
            if abs(self._lateral_center)+half_cube > self._width/2.+1e-12:
                raise ValueError('Legacy lateral position leaves the belt')
            return
        inset = self._fixed_left_inset
        if inset > self._length/2.:
            raise ValueError('Fixed left entry cannot keep the cube inside the belt')
        if abs(self._lateral_center)+self._lateral_half_range+inset > self._width/2.+1e-12:
            raise ValueError('Random lateral span cannot keep the whole cube inside the belt')

    def reset(self, *, seed=None):
        """Start a new private environmental episode without drawing a position."""
        if seed is not None and (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral)
                                 or not 0 <= int(seed) < 2**64):
            raise ValueError('Test seed must be an integer in [0, 2**64) or None')
        self._rng = np.random.default_rng(None if seed is None else int(seed))
        self._sampled = False

    def public_config(self):
        """Known environment setup only: no seed, RNG state or future position."""
        return dict(mode=self._mode,
                    entry_side='robot_left' if self._mode == 'random_left' or self._legacy_direction == 1 else 'robot_right',
                    frame='fixed belt: x along conveyor, y across width; distinct from world axes',
                    fixed_distance_from_left_end_m=self._fixed_left_inset if self._mode == 'random_left' else None,
                    random_axes=['belt_y'] if self._mode == 'random_left' else [],
                    lateral_center_m=self._lateral_center,
                    lateral_half_range_m=self._lateral_half_range if self._mode == 'random_left' else 0.,
                    edge_clearance_m=self._edge_clearance if self._mode == 'random_left' else 0.,
                    cube_side_m=self._cube_side, sampled_only_at_post_preparation_spawn=True,
                    controller_source='camera observations only',
                    opens_tracking_approval=False)

    def sample(self, *, preparation_complete):
        """Return the physical spawn placement once; the caller owns visibility.

        The preparation signal is an environment lifecycle guard, not visual
        evidence. A sampled object must still be detected before manual tracking
        approval is offered by the controller. Sampling alone starts no motion.
        """
        if type(preparation_complete) is not bool:
            raise ValueError('preparation_complete must be a boolean')
        if not preparation_complete:
            raise RuntimeError('The object may only be spawned after step-one preparation')
        if self._sampled:
            raise RuntimeError('An object has already been sampled for this episode; reset first')
        if self._mode == 'random_left':
            from_left = self._fixed_left_inset
            longitudinal = -self._length/2.+from_left
            lateral = self._lateral_center+float(self._rng.uniform(-self._lateral_half_range, self._lateral_half_range))
            entry_side = 'robot_left'
        else:
            longitudinal = -(self._length/2.-self._cube_side/2.)*self._legacy_direction
            lateral = self._lateral_center
            entry_side = 'robot_left' if self._legacy_direction == 1 else 'robot_right'
            from_left = longitudinal+self._length/2.
        position = self._center+self._long_axis*longitudinal+self._lateral_axis*lateral
        position[2] = self._surface_z+self._cube_side/2.
        self._sampled = True
        return dict(position_world_m=position.tolist(), center_longitudinal_m=longitudinal,
                    lateral_offset_m=lateral, center_distance_from_left_end_m=from_left,
                    minimum_footprint_edge_clearance_m=float(min(
                        self._length/2.-abs(longitudinal)-self._cube_side/2.,
                        self._width/2.-abs(lateral)-self._cube_side/2.)),
                    entry_side=entry_side, mode=self._mode,
                    consumer='environment_physics_only', controller_observation=False,
                    tracking_approval_granted=False)
