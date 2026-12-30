"""Numerical checks shared by isolated path experiments (not execution approval)."""
import copy
import numpy as np
from .rh56h1_adapter import transform


def require_cartesian_complete(error_code, fraction):
    if error_code != 1 or not np.isfinite(fraction) or not .999999 <= fraction <= 1.000001:
        raise ValueError(f'Cartesian incomplete: fraction={fraction}, code={error_code}')


def payload_in_tcp(torso_tcp, torso_object):
    return np.linalg.inv(transform(torso_tcp)) @ transform(torso_object)


def require_start_matches(names, positions, first_positions, tolerance=.02):
    first=np.asarray(first_positions,float)
    start=np.asarray(positions,float)
    if (len(set(names)) != len(names) or first.shape != (len(names),) or start.shape != first.shape
            or not np.isfinite([first,start]).all() or np.max(abs(first-start))>tolerance):
        raise ValueError('trajectory does not start at requested joint state')


LEFT_ARM_JOINTS = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
                   'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint']


def prepare_taught_trajectory(trajectory, metadata):
    """Validate the archived path and undo its relay timing compensation for display."""
    result = copy.deepcopy(trajectory)
    jt = result.joint_trajectory
    if (metadata.get('artifact_type') != 'g1_left_taught_motion' or
            metadata.get('waist_replay_disabled') is not True or
            list(jt.joint_names) != LEFT_ARM_JOINTS or metadata.get('joint_names') != LEFT_ARM_JOINTS or
            len(jt.points) < 2 or len(jt.points) != metadata.get('point_count') or
            result.multi_dof_joint_trajectory.points):
        raise ValueError('invalid left-arm taught trajectory metadata')
    scale = float(metadata['relay_time_scale_compensation'])
    if not np.isfinite(scale) or scale < 1:
        raise ValueError('invalid taught relay time scale')
    previous_time = -1.
    for point in jt.points:
        positions = np.asarray(point.positions, float)
        stamp = point.time_from_start
        seconds = float(stamp.sec) + float(stamp.nanosec)*1e-9
        if (positions.shape != (7,) or not np.isfinite(positions).all() or
                not 0 <= stamp.nanosec < 1_000_000_000 or not np.isfinite(seconds) or
                seconds < 0 or seconds <= previous_time):
            raise ValueError('invalid taught positions or timestamps')
        previous_time = seconds
        stamp.sec, stamp.nanosec = divmod(round(seconds*scale*1_000_000_000), 1_000_000_000)
        for field, power in (('velocities', 1), ('accelerations', 2), ('effort', 0)):
            values = list(getattr(point, field))
            if values:
                if np.asarray(values).shape != (7,) or not np.isfinite(values).all():
                    raise ValueError('invalid taught '+field)
                setattr(point, field, [float(value)/scale**power for value in values])
    for positions, key in ((jt.points[0].positions, 'taught_start_positions_rad'),
                           (jt.points[-1].positions, 'taught_end_positions_rad')):
        require_start_matches(jt.joint_names, metadata[key], positions, tolerance=1e-9)
    return result


def require_candidate_sources(bundle, adaptation):
    """Compare embedded original candidates, preserving rejection fields without hashes."""
    originals = bundle.get('candidates', [])
    embedded = adaptation.get('candidates', [])
    if len(originals) != len(embedded):
        raise ValueError('original candidate content missing/changed')
    by_id = {item['candidate_id']: item for item in originals}
    if len(by_id) != len(originals) or len({item['candidate_id'] for item in embedded}) != len(embedded):
        raise ValueError('duplicate original candidate id')
    for item in embedded:
        if item.get('source_candidate') is None or by_id.get(item['candidate_id']) != item['source_candidate']:
            raise ValueError('original candidate content missing/changed')


def review_display_files(report, candidate_id):
    """Select saved displays, including a prelude, while retaining old three-stage runs."""
    prelude = report.get('prelude', {})
    prefix = []
    if prelude.get('status') == 'taught_prelude_path_found':
        prefix = list(prelude['display_files'])
    if report.get('status') == 'taught_prelude_path_found':
        if not prefix:
            raise ValueError('prelude has no reviewed path')
        return prefix
    candidate = next((c for c in report['candidates'] if c['candidate_id'] == candidate_id), None)
    if not candidate or candidate['status'] not in (
            'three_stage_proxy_path_found', 'full_path_with_inherited_table_found',
            'two_stage_inherited_table_path_found'):
        raise ValueError('candidate has no complete proxy path')
    if candidate['status'] != 'three_stage_proxy_path_found':
        if candidate['status'] == 'full_path_with_inherited_table_found' and len(prefix) != 2:
            raise ValueError('complete AnyGrasp review requires alignment and taught prelude')
        stages = candidate.get('display_files', [])
        if len(stages) != 2:
            raise ValueError('AnyGrasp review requires both pregrasp and descent displays')
        return prefix + stages
    return prefix + candidate.get('display_files', [f'candidate_{candidate_id}_display_{i}.json' for i in range(3)])


def merge_observed_world(original, observed, *, synthetic=False):
    """Only the synthetic experiment replaces unrelated collision obstacles."""
    replacement_ids = {obj.id for obj in observed}
    if len(replacement_ids) != len(observed) or len({obj.id for obj in original}) != len(original):
        raise ValueError('duplicate collision object id')
    retained = [] if synthetic else [obj for obj in original if obj.id not in replacement_ids]
    return copy.deepcopy(retained + list(observed))
