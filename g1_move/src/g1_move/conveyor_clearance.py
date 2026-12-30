"""Offline mesh-hull refinement of registered collision-envelope false positives.

The original sphere report remains untouched. A positive distance between the
convex hulls also separates their enclosed CAD meshes; no contact or hardware
clearance is inferred. Near contact, unsupported geometry and failures fail shut.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .control_model import mujoco
from .conveyor_protection import MESH_CLEARANCE_M


COLUMN_LINKS = frozenset(('LZ_ot_Link', 'LZ_mt_Link', 'LZ_it_Link', 'Pitching_Link', 'Yaw_Link'))
WORLD_BOXES = frozenset(('work_table', 'support_table'))
HAND_LINKS = {side+'_rh56h1_collision_link': side+'_rh56h1_visual' for side in ('left', 'right')}
# Each pair has a reproduced sphere false positive and separate rendered CAD
# meshes. Do not generalize this to unregistered body pairs or mechanical joints.
STRUCTURAL_SELF_PAIRS = {
    frozenset(('left_shoulder_roll_link', 'torso_link')): ('left_shoulder_roll_link', 'torso_link'),
    frozenset(('left_shoulder_yaw_link', 'torso_link')): ('left_shoulder_yaw_link', 'torso_link'),
    frozenset(('left_shoulder_yaw_link', 'logo_link')): ('left_shoulder_yaw_link', 'logo_link'),
    frozenset(('left_elbow_link', 'left_wrist_yaw_link')): ('left_elbow_link', 'left_wrist_yaw_link'),
    # Saved random-left AnyGrasp proposal: 0.049 mm sphere overlap while the
    # stationary right arm carried by the waist retains a 48.072 mm CAD gap.
    frozenset(('Pitching_Link', 'right_wrist_pitch_link')): ('Pitching_Link', 'right_wrist_pitch_link'),
    # The next replay proposal and saved-pose waist scan reproduce these three
    # additional proxy overlaps with separate CAD gaps; no other right-arm or
    # column pair is registered by that scan. Every query keeps the 2 mm gate.
    frozenset(('Pitching_Link', 'right_wrist_roll_link')): ('Pitching_Link', 'right_wrist_roll_link'),
    frozenset(('Pitching_Link', 'right_wrist_yaw_link')): ('Pitching_Link', 'right_wrist_yaw_link'),
    frozenset(('Pitching_Link', 'right_elbow_link')): ('Pitching_Link', 'right_elbow_link'),
}
# Separately reproduced hand-envelope false positives. These registrations use
# all articulated hand descendants against the named link's group-1 visual CAD;
# they deliberately do not add structural velocity-gradient constraints.
HAND_STRUCTURAL_SELF_PAIRS = frozenset((
    ('left_rh56h1_collision_link', 'left_wrist_roll_link'),
    ('left_rh56h1_collision_link', 'left_elbow_link'),
))


class HandMeshClearance:
    """Refine registered hand obstacles and explicitly registered arm CAD pairs."""
    def __init__(self, model, clearance_margin_m=MESH_CLEARANCE_M):
        if isinstance(clearance_margin_m, bool) or not isinstance(clearance_margin_m, (int, float)) or not math.isfinite(clearance_margin_m) or not 0. <= clearance_margin_m < .5:
            raise ValueError('Expected finite mesh clearance margin in [0, .5) metres')
        self.model = model
        self.margin = float(clearance_margin_m)
        self._hand_cache = {}

    def _hand_geom(self, name):
        return self._hand_geoms(name)[0]

    def _hand_geoms(self, name):
        if name in self._hand_cache:
            return self._hand_cache[name]
        m = self.model
        visual, collision = m.body(HAND_LINKS[name]), m.body(name)
        # Both are fixed children of the same wrist. The collision report uses
        # wrist coordinates; mj_geomDistance uses the rendered geom's own frame,
        # including MuJoCo's compiled mesh centering/rotation and mesh scaling.
        if (m.body_parentid[visual.id] != m.body_parentid[collision.id]
                or int(visual.jntnum[0]) or int(collision.jntnum[0])
                or not np.allclose(collision.pos, 0., atol=1e-10)
                or not np.allclose(collision.quat, [1., 0., 0., 0.], atol=1e-10)):
            raise ValueError('Hand collision frame no longer matches the registered wrist attachment')
        descendants = {visual.id}
        for body in range(visual.id+1, m.nbody):
            if int(m.body_parentid[body]) in descendants:
                descendants.add(body)
        ids = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in descendants]
        if not ids or any(int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH) for g in ids):
            raise ValueError('Expected registered rendered hand mesh parts')
        self._hand_cache[name] = ids
        return ids

    def _column_geoms(self, name):
        m = self.model
        body = m.body(name)
        ids = list(range(int(body.geomadr[0]), int(body.geomadr[0]+body.geomnum[0])))
        if not ids or any(int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH) for g in ids):
            raise ValueError('Registered column geometry is unavailable or no longer all mesh')
        return ids

    def _structural_geoms(self, name):
        m = self.model
        body = m.body(name)
        # The imported robot registers rendered CAD in group 1 and collision
        # approximations in group 0. In particular shoulder roll uses a group-0
        # cylinder, which is not the CAD surface being verified here.
        ids = [g for g in range(int(body.geomadr[0]), int(body.geomadr[0]+body.geomnum[0]))
               if int(m.geom_group[g]) == 1]
        if (not ids or any(int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH)
                           or int(m.geom_dataid[g]) < 0
                           or int(m.geom_contype[g]) or int(m.geom_conaffinity[g]) for g in ids)):
            raise ValueError('Registered structural visual CAD is missing or no longer mesh-only group 1')
        return ids

    def _structural_evidence(self, data, first, second):
        # Retain hand/obstacle keys for the existing diagnostic consumer; links
        # and geometry_role identify this as a structural check, not a hand.
        item = dict(kind='self', hand=first, obstacle=second, links=[first, second],
                    geometry_role='registered_structural_visual_mesh', decision='retain',
                    minimum_distance_m=None, geom_distances=[])
        try:
            first_geoms, second_geoms = self._structural_geoms(first), self._structural_geoms(second)
            item['first_geom_ids'], item['second_geom_ids'] = first_geoms, second_geoms
            for a in first_geoms:
                for b in second_geoms:
                    segment = np.zeros(6)
                    distance = float(mujoco.mj_geomDistance(self.model, data, a, b, .5, segment))
                    if not math.isfinite(distance):
                        raise ValueError('Non-finite structural mesh distance')
                    item['geom_distances'].append(dict(first_geom_id=int(a), other_geom_id=int(b),
                        signed_distance_m=distance, lower_bound_at_query_limit=distance >= .5-1e-12,
                        nearest_segment_m=segment.tolist() if distance < .5-1e-12 else None))
            item['minimum_distance_m'] = min(g['signed_distance_m'] for g in item['geom_distances'])
            item['evaluated_geom_pair_count'] = len(item['geom_distances'])
            if item['minimum_distance_m'] > self.margin:
                item['decision'] = 'clear'
                item['reason'] = 'Registered structural CAD hulls separated beyond offline margin'
            else:
                item['reason'] = 'Structural CAD hull intersection or clearance at/below offline margin'
        except Exception as exc:
            item['reason'] = 'Structural mesh refinement unavailable; retain collision'
            item['error'] = type(exc).__name__+': '+str(exc)
        return item

    def _world_geom(self, data, name, boxes):
        m = self.model
        matches = [b for b in boxes if b['name'] == name]
        if len(matches) != 1:
            raise ValueError('World box registration is missing or ambiguous')
        box = matches[0]
        geom = m.geom('conveyor_'+name)
        x, y, z, w = box['quaternion_xyzw']
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.array([w, x, y, z], dtype=float))
        if (int(geom.type[0]) != int(mujoco.mjtGeom.mjGEOM_BOX)
                or not np.allclose(geom.size, np.asarray(box['size'])/2., rtol=0., atol=1e-9)
                or not np.allclose(data.geom_xpos[geom.id], box['position'], rtol=0., atol=1e-9)
                or not np.allclose(data.geom_xmat[geom.id], rotation, rtol=0., atol=1e-9)):
            raise ValueError('World box dimensions/frame do not match the registered rendered geom')
        return [geom.id]

    def _obstacle_geoms(self, data, hand, other, kind, boxes):
        if kind == 'self' and (hand, other) in HAND_STRUCTURAL_SELF_PAIRS:
            return self._structural_geoms(other)
        if kind == 'self' and other in COLUMN_LINKS:
            return self._column_geoms(other)
        if kind == 'world' and other in WORLD_BOXES:
            return self._world_geom(data, other, boxes)
        raise ValueError('Hand/obstacle pair is not registered for mesh refinement')

    def _evidence(self, data, hand, other, kind, boxes):
        item = dict(kind=kind, hand=hand, obstacle=other, decision='retain',
                    minimum_distance_m=None, geom_distances=[])
        if kind == 'self' and (hand, other) in HAND_STRUCTURAL_SELF_PAIRS:
            item.update(links=[hand, other], geometry_role='registered_hand_structural_visual_mesh')
        try:
            hand_geoms = self._hand_geoms(hand)
            other_geoms = self._obstacle_geoms(data, hand, other, kind, boxes)
            item['hand_geom_id'] = hand_geoms[0] if len(hand_geoms)==1 else None
            item['hand_geom_ids'] = hand_geoms
            for hand_geom in hand_geoms:
                for geom in other_geoms:
                    segment = np.zeros(6)
                    bound = float(np.linalg.norm(data.geom_xpos[hand_geom]-data.geom_xpos[geom])
                                  - self.model.geom_rbound[hand_geom]-self.model.geom_rbound[geom])
                    bounded = len(hand_geoms)>1 and bound > self.margin
                    distance = bound if bounded else float(mujoco.mj_geomDistance(self.model, data, hand_geom, geom, .5, segment))
                    if not math.isfinite(distance):
                        raise ValueError('Non-finite mesh distance')
                    item['geom_distances'].append(dict(hand_geom_id=int(hand_geom), other_geom_id=int(geom), signed_distance_m=distance,
                        conservative_sphere_lower_bound=bounded,
                        lower_bound_at_query_limit=distance >= .5-1e-12,
                        nearest_segment_m=segment.tolist() if not bounded and distance < .5-1e-12 else None))
            item['minimum_distance_m'] = min(g['signed_distance_m'] for g in item['geom_distances'])
            item['evaluated_geom_pair_count'] = len(item['geom_distances'])
            if len(hand_geoms)>1:
                # The minimum is decisive; preserve every actual near/blocking
                # pair, without repeating distant positive parts at 100 Hz.
                closest = min(item['geom_distances'],key=lambda g:g['signed_distance_m'])
                item['geom_distances'] = [g for g in item['geom_distances'] if g is closest or g['signed_distance_m']<=self.margin]
            if item['minimum_distance_m'] > self.margin:
                item['decision'] = 'clear'
                item['reason'] = 'Both enclosing mesh hulls separated beyond offline margin'
            else:
                item['reason'] = 'Mesh hull intersection or clearance at/below offline margin'
        except Exception as exc:
            item['reason'] = 'Mesh refinement unavailable; retain collision'
            item['error'] = type(exc).__name__+': '+str(exc)
        return item

    def refine(self, data, raw_report, boxes):
        result = copy.deepcopy(raw_report)
        effective_self, effective_world, evidence, blocking = [], [], [], []
        for hit in result['self_collisions']:
            links = hit['links']
            structural = STRUCTURAL_SELF_PAIRS.get(frozenset(links))
            if structural is not None:
                item = self._structural_evidence(data, *structural)
                evidence.append(item)
                if item['decision'] != 'clear':
                    effective_self.append(hit)
                    blocking.append(item)
                continue
            eligible = [(hand, other) for hand, other in (links, links[::-1])
                        if hand in HAND_LINKS and (other in COLUMN_LINKS
                                                  or (hand, other) in HAND_STRUCTURAL_SELF_PAIRS)]
            if not eligible:
                effective_self.append(hit)
                continue
            hand, other = eligible[0]
            item = self._evidence(data, hand, other, 'self', boxes)
            evidence.append(item)
            if item['decision'] != 'clear':
                effective_self.append(hit)
                blocking.append(item)
        for hit in result['world_collisions']:
            hand, other = hit['link'], hit['obstacle']
            if hand not in HAND_LINKS or other not in WORLD_BOXES:
                effective_world.append(hit)
                continue
            item = self._evidence(data, hand, other, 'world', boxes)
            evidence.append(item)
            if item['decision'] != 'clear':
                effective_world.append(hit)
                blocking.append(item)
        # An articulated finger can leave the old static sphere cover. Inspect
        # registered moving-hand/obstacle pairs even when the old broad phase misses.
        checked = {(e['hand'],e['obstacle']) for e in evidence}
        direct_checks = 0
        for hand in HAND_LINKS:
            try:
                hand_geoms = self._hand_geoms(hand)
            except Exception as exc:
                item = dict(kind='registration',hand=hand,obstacle='registered_hand_frame',
                    decision='retain',minimum_distance_m=None,geom_distances=[],
                    reason='Hand registration unavailable; retain collision protection',
                    error=type(exc).__name__+': '+str(exc))
                evidence.append(item); blocking.append(item)
                continue
            if len(hand_geoms) <= 1:
                continue
            hand_structural = {other for registered_hand, other in HAND_STRUCTURAL_SELF_PAIRS
                               if registered_hand == hand}
            for kind, others in (('self',COLUMN_LINKS | hand_structural),('world',WORLD_BOXES)):
                for other in sorted(others):
                    if (hand,other) in checked:
                        continue
                    direct_checks += 1
                    try:
                        other_geoms = self._obstacle_geoms(data,hand,other,kind,boxes)
                        h, o = np.asarray(hand_geoms), np.asarray(other_geoms)
                        gap = np.linalg.norm(data.geom_xpos[h,None,:]-data.geom_xpos[None,o,:],axis=-1)-self.model.geom_rbound[h,None]-self.model.geom_rbound[None,o]
                        if float(gap.min()) > self.margin:
                            continue
                    except Exception:
                        # _evidence reports the same registration failure as a
                        # blocking decision, including the actual exception.
                        pass
                    item = self._evidence(data,hand,other,kind,boxes)
                    if item['decision'] != 'clear':
                        item['outside_static_broad_phase'] = True
                        evidence.append(item)
                        blocking.append(item)
        result['motion_self_collisions'] = effective_self
        result['motion_world_collisions'] = effective_world
        # These pairs cannot be excused by the initial sphere-overlap allowance.
        result['mesh_blocking_collisions'] = blocking
        result['narrowphase'] = dict(method='sphere broad phase plus registered MuJoCo mesh-convex-hull distance',
            clearance_margin_m=self.margin, offline_only=True, execution_clearance=False,
            evidence=evidence, articulated_direct_pair_checks=direct_checks,
            registered_structural_pairs=[list(pair) for pair in STRUCTURAL_SELF_PAIRS.values()],
            registered_hand_structural_pairs=[list(pair) for pair in sorted(HAND_STRUCTURAL_SELF_PAIRS)],
            scope='all rendered hand parts versus named column meshes and frozen conveyor/support boxes; '
                  'registered left shoulder-roll/torso, shoulder-yaw/torso, '
                  'shoulder-yaw/logo, elbow/wrist-yaw, pitching/right-wrist-pitch, '
                  'pitching/right-wrist-roll, pitching/right-wrist-yaw and pitching/right-elbow visual CAD pairs; '
                  'registered left hand descendants versus left wrist-roll and left elbow visual CAD')
        return result
