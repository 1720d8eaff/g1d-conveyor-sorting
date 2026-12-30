"""Operator-supervised taught preparation, with no CAD or hardware calls."""
from copy import deepcopy
import importlib

import pytest

from g1_move.joints import LEFT_JOINTS, RIGHT_JOINTS, WAIST_JOINTS, UPPER_JOINTS


def module():
    return importlib.import_module('g1_move.conveyor_supervised_preaction')


def fixture():
    sample = dict(name=list(UPPER_JOINTS), position=[.02]*len(UPPER_JOINTS),
                  metadata=dict(sample_id='fresh', sample_kind='measured'))
    taught = dict(joint_names=list(LEFT_JOINTS), points=[
        dict(positions=[.2]*7, time_from_start=dict(sec=0,nanosec=0)),
        dict(positions=[.3]*7, time_from_start=dict(sec=1,nanosec=0))])
    limits = {name: [-2.,2.] for name in UPPER_JOINTS}
    return sample, taught, limits


@pytest.mark.parametrize('mode', ['with_waist','without_waist'])
def test_supervised_plan_starts_at_feedback_then_preserves_exact_taught_waypoints(mode):
    sample, taught, limits = fixture()
    before = deepcopy(taught)
    result = module().build_supervised_taught_plan(sample, taught, limits, preaction_mode=mode)
    assert result['review_policy'] == 'supervised_taught'
    assert result['review_scope'] == 'operator_supervised_replay'
    assert result['cad_checked'] is False
    assert result['phase'] == 'supervised_taught_plan_available'
    assert result['hardware_commands_sent'] == 0
    assert result['preaction_mode'] == mode
    points = result['combined']['joint_trajectory']['points']
    assert points[0]['positions'] == [.02]*7
    assert [p['positions'] for p in points[-2:]] == [p['positions'] for p in taught['points']]
    assert result['operator_confirmed_stationary_baseline']['right_joint_reference'] == dict.fromkeys(RIGHT_JOINTS,.02)
    assert taught == before
    assert result['joint_limit_review']['minimum_arm_margin_rad'] >= .1


@pytest.mark.parametrize('fault', ['measured_limit','taught_limit','nan','order'])
def test_supervised_replay_still_rejects_invalid_or_out_of_limit_path(fault):
    sample, taught, limits = fixture()
    if fault == 'measured_limit': sample['position'][sample['name'].index(LEFT_JOINTS[0])] = 3.
    elif fault == 'taught_limit': taught['points'][0]['positions'][0] = 1.95
    elif fault == 'nan': taught['points'][1]['positions'][0] = float('nan')
    elif fault == 'order': taught['joint_names'].reverse()
    with pytest.raises(ValueError):
        module().build_supervised_taught_plan(sample, taught, limits)


def test_final_joint_limits_cover_waist_as_well_as_arm():
    _, taught, limits = fixture()
    trajectory = deepcopy(taught)
    trajectory['joint_names'] += list(WAIST_JOINTS)
    for p in trajectory['points']: p['positions'] += [2.1,0.]
    with pytest.raises(ValueError,match='torso_Joint'):
        module().validate_joint_limits([trajectory], limits)
