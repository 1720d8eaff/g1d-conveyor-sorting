"""Static whole-hand CAD screening of network poses in the existing scene.

Only known table/support geometry participates. No target-object position is
read, and no IK or dynamics step is performed. Five samples of the actual
open-to-three-finger command profile are tested using the existing 2 mm margin.
This is a discrete static pre-screen: arm/path clearance and unsampled closure
states must continue to be checked by the runtime controller.

Instances borrow model/data and must run on their owner thread, outside stepping
or rendering. No second full-robot model/data or graphics context is created.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .conveyor_protection import MESH_CLEARANCE_M

def profile_joint_positions(config, fraction):
    """Match RH56H1's configured device-to-CAD map, without running a device."""
    if isinstance(fraction, bool) or not math.isfinite(float(fraction)) or not 0. <= fraction <= 1.:
        raise ValueError('Closure fraction must be in [0, 1]')
    specs = {item['name']: item for item in config['joints']}
    if len(specs) != len(config['joints']):
        raise ValueError('Duplicate hand joints')
    names = ('little_proximal', 'ring_proximal', 'middle_proximal',
             'index_proximal', 'thumb_flexion', 'thumb_abduction')
    arrays = {name: np.asarray(config[name], dtype=float) for name in
              ('cad_open_angles', 'fit_closed_angles', 'default_open_angles', 'default_grasp_angles')}
    if any(value.shape != (6,) or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('Hand command profiles require six finite channels')
    angles = arrays['default_open_angles']+float(fraction)*(arrays['default_grasp_angles']-arrays['default_open_angles'])
    result = {}
    for channel, name in enumerate(names):
        if name not in specs:
            continue
        spec = specs[name]
        if channel == 5:
            q = (angles[channel]-arrays['cad_open_angles'][channel])*math.pi/1800.
        else:
            span = arrays['fit_closed_angles'][channel]-arrays['cad_open_angles'][channel]
            if abs(span) < 1e-12:
                raise ValueError('Device-to-CAD mapping has zero range')
            q = (angles[channel]-arrays['cad_open_angles'][channel])/span*float(spec['closed'])
        lower, upper = map(float, spec['range'])
        distal = name.replace('_proximal', '_distal') if channel < 4 else None
        ratio = None
        if distal in specs:
            ratio = float(specs[distal]['closed'])/float(spec['closed'])
            if ratio <= 0 or not math.isfinite(ratio):
                raise ValueError('Finger coupling ratio must be positive')
            low, high = map(float, specs[distal]['range'])
            lower, upper = max(lower, low/ratio), min(upper, high/ratio)
        result[name] = float(np.clip(q, lower, upper))
        if ratio is not None:
            result[distal] = result[name]*ratio
    if set(result) != set(specs):
        raise ValueError('Hand configuration contains joints outside the six-channel map')
    return result


def _pose(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(matrix[:3, :3].T@matrix[:3, :3], np.eye(3), atol=2e-4, rtol=0)
            or abs(np.linalg.det(matrix[:3, :3])-1.) > 2e-4):
        raise ValueError('Candidate TCP must be a finite rigid transform')
    return matrix


class StaticHandClearance:
    """Caches sampled CAD geometry relative to the conveyor control site."""

    MARGIN_M = MESH_CLEARANCE_M
    QUERY_LIMIT_M = .10
    FRACTIONS = (0., .25, .5, .75, 1.)

    @classmethod
    def from_scene(cls, model, data, hand_geom_ids, control_site_id, physics_config,
                   *, obstacle_names=('conveyor_work_table', 'conveyor_support_table')):
        import mujoco

        instance = cls()
        instance.model, instance.data = model, data
        instance._mujoco = mujoco
        instance.hand_geom_ids = np.asarray(hand_geom_ids, dtype=int)
        if (instance.hand_geom_ids.ndim != 1 or len(instance.hand_geom_ids) == 0
                or len(set(instance.hand_geom_ids)) != len(instance.hand_geom_ids)
                or (instance.hand_geom_ids < 0).any() or (instance.hand_geom_ids >= model.ngeom).any()):
            raise ValueError('Expected unique hand geometry IDs')
        if any(model.geom_type[index] != mujoco.mjtGeom.mjGEOM_MESH for index in instance.hand_geom_ids):
            raise ValueError('Whole-hand pre-screen requires the registered CAD mesh geoms')
        if isinstance(control_site_id, bool) or not 0 <= int(control_site_id) < model.nsite:
            raise ValueError('Invalid conveyor control site')
        if not obstacle_names or len(set(obstacle_names)) != len(obstacle_names):
            raise ValueError('Expected named static table obstacles')
        instance.obstacle_ids = []
        for name in obstacle_names:
            index = int(model.geom(name).id)
            if (model.geom_type[index] != mujoco.mjtGeom.mjGEOM_BOX
                    or int(model.geom_bodyid[index]) != 0
                    or index in instance.hand_geom_ids):
                raise ValueError('Table obstacles must be static world-body boxes')
            instance.obstacle_ids.append(index)
        instance.obstacle_names = list(obstacle_names)
        addresses = {name: int(model.joint('left_h1_'+name).qposadr[0])
                     for name in profile_joint_positions(physics_config, 0.)}
        saved_qpos = data.qpos.copy()
        instance._samples = []
        try:
            for fraction in cls.FRACTIONS:
                for name, angle in profile_joint_positions(physics_config, fraction).items():
                    data.qpos[addresses[name]] = angle
                mujoco.mj_forward(model, data)
                tcp_rotation = data.site_xmat[control_site_id].reshape(3, 3)
                tcp_position = data.site_xpos[control_site_id]
                instance._samples.append(dict(fraction=fraction,
                    positions=(data.geom_xpos[instance.hand_geom_ids]-tcp_position)@tcp_rotation,
                    rotations=np.einsum('ij,njk->nik', tcp_rotation.T,
                        data.geom_xmat[instance.hand_geom_ids].reshape(-1, 3, 3))))
        finally:
            data.qpos[:] = saved_qpos
            mujoco.mj_forward(model, data)
        instance._obstacle_positions = data.geom_xpos[instance.obstacle_ids].copy()
        instance._obstacle_rotations = data.geom_xmat[instance.obstacle_ids].copy()
        instance._obstacle_sizes = model.geom_size[instance.obstacle_ids].copy()
        return instance

    def metadata(self):
        return dict(method='MuJoCo full CAD convex-hull distance at sampled hand profiles',
                    clearance_margin_m=self.MARGIN_M, closure_fractions=list(self.FRACTIONS),
                    hand_geom_count=len(self.hand_geom_ids), obstacles=list(self.obstacle_names),
                    hand_profile='configured default_open_angles to default_grasp_angles',
                    stationary_table_geometry=True, target_ground_truth_consumed=False,
                    simulation_only=True, hardware_enabled=False, physical_grasp_verified=False,
                    ik_checked=False, path_checked=False, continuous_closure_proven=False,
                    runtime_collision_checks_required=True)

    def evaluate(self, T_world_tcp):
        """Return fail-closed static clearance; restore every borrowed geom array."""
        result = dict(self.metadata(), passed=False, minimum_distance_m=None,
                      minimum_pair=None, minimum_closure_fraction=None,
                      checked_pairs=0, completed_closure_samples=0, reason=None)
        data, model = self.data, self.model
        try:
            pose = _pose(T_world_tcp)
        except (TypeError, ValueError) as error:
            result.update(reason='invalid_candidate_pose', error=str(error))
            return result
        if (not np.allclose(data.geom_xpos[self.obstacle_ids], self._obstacle_positions, atol=1e-10, rtol=0)
                or not np.allclose(data.geom_xmat[self.obstacle_ids], self._obstacle_rotations, atol=1e-10, rtol=0)
                or not np.allclose(model.geom_size[self.obstacle_ids], self._obstacle_sizes, atol=1e-10, rtol=0)):
            result['reason'] = 'static_geometry_changed_rebuild_screen'
            return result
        saved_positions = data.geom_xpos[self.hand_geom_ids].copy()
        saved_rotations = data.geom_xmat[self.hand_geom_ids].copy()
        minimum = math.inf
        try:
            for sample in self._samples:
                data.geom_xpos[self.hand_geom_ids] = sample['positions']@pose[:3, :3].T+pose[:3, 3]
                data.geom_xmat[self.hand_geom_ids] = np.einsum('ij,njk->nik', pose[:3, :3], sample['rotations']).reshape(-1, 9)
                for hand in self.hand_geom_ids:
                    for obstacle in self.obstacle_ids:
                        distance = float(self._mujoco.mj_geomDistance(model, data, int(hand), obstacle, self.QUERY_LIMIT_M, None))
                        result['checked_pairs'] += 1
                        if not math.isfinite(distance):
                            raise ValueError('Non-finite CAD distance')
                        if distance < minimum:
                            minimum = distance
                            result.update(minimum_distance_m=distance,
                                minimum_pair=[model.geom(int(hand)).name, model.geom(obstacle).name],
                                minimum_closure_fraction=sample['fraction'],
                                distance_censored_at_query_limit=distance >= self.QUERY_LIMIT_M-1e-10)
                        if distance <= self.MARGIN_M:
                            result['reason'] = 'hand_table_clearance_at_or_below_2mm'
                            return result
                result['completed_closure_samples'] += 1
            result.update(passed=True, reason='all_sampled_hand_poses_clear')
            return result
        except Exception as error:
            result.update(reason='geometry_query_failed', error=f'{type(error).__name__}: {error}')
            return result
        finally:
            data.geom_xpos[self.hand_geom_ids] = saved_positions
            data.geom_xmat[self.hand_geom_ids] = saved_rotations

    def filter_candidates(self, candidates):
        """Keep candidate ranking and select the first statically clear pose."""
        rejected = []
        for candidate in candidates:
            check = self.evaluate(candidate['T_world_tcp'])
            if check['passed']:
                selected = copy.deepcopy(candidate)
                selected['static_hand_clearance'] = check
                selected['hand_collision_checked'] = True
                selected['hand_collision_scope'] = 'sampled_static_hand_vs_named_tables_only'
                return dict(accepted=True, selected=selected, candidates=[selected], rejections=rejected,
                            evaluated_candidates=len(rejected)+1, metadata=self.metadata())
            rejected.append(dict(candidate_id=candidate.get('candidate_id'), clearance=check))
        return dict(accepted=False, selected=None, candidates=[], rejections=rejected,
                    evaluated_candidates=len(rejected), metadata=self.metadata())
