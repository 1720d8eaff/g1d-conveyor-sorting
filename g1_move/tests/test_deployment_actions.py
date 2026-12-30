import copy
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_constraint_comparison_changes_only_candidate_and_preserves_failure():
    from g1_move.deployment_actions import compare_constraint
    report = {'diagnosis': {'constraints': [{'name': '更新间隔', 'actual': .063,
               'limit': .05, 'unit': 's', 'relation': '<=', 'source': 'recorded trace'}]}}
    before = copy.deepcopy(report)
    result = compare_constraint(report, {'constraint_index': 0, 'candidate_limit': .07})
    assert result['original_passes'] is False and result['candidate_passes'] is True
    assert result['deployment_pass'] is False and result['execution_allowed'] is False
    assert report == before
    assert result['active_configuration_modified'] is False


def test_unknown_actual_value_cannot_be_invented_for_constraint_trial():
    from g1_move.deployment_actions import compare_constraint
    report = {'diagnosis': {'constraints': [{'name': '更新间隔', 'actual': None,
               'limit': .05, 'unit': 's', 'relation': '<='}]}}
    result = compare_constraint(report, {'candidate_limit': .07})
    assert result['candidate_passes'] is None and result['status'] == 'insufficient_evidence'


def test_current_hand_range_conflict_is_reported_without_recommending_blind_relaxation():
    from g1_move.deployment_actions import inspect_constraints
    report = inspect_constraints(ROOT)
    row = next(r for r in report['diagnosis']['constraints'] if r['id'] == 'hand_preopen_range')
    assert row['actual'] == .078 and row['limit'] == .070
    assert row['passed'] is False
    assert '标定' in ' '.join(report['diagnosis']['next_actions'])
    assert report['execution_allowed'] is False


@pytest.mark.parametrize('value',[float('nan'),float('inf'),True,-1,0])
def test_candidate_constraint_must_be_finite_positive(value):
    from g1_move.deployment_actions import compare_constraint
    with pytest.raises(ValueError):compare_constraint({}, {'candidate_limit':value})


def test_registry_exposes_only_file_tools_not_hardware_commands():
    from g1_move.deployment_actions import stage_operations
    ids={op['id'] for stage in ('software','safety_stop','hand_camera_calibration','single_grasp','feedback_precision')
         for op in stage_operations(stage)}
    assert {'task_replay','monitor_replay','fit_tcp','fit_hand','inspect_constraints','compare_constraint'} <= ids
    assert not ids & {'arm','execute','retry','set_gain','apply_config'}


def test_synthetic_constraint_source_remains_explicit():
    from g1_move.deployment_actions import compare_constraint
    report = json.loads((ROOT/'config/examples/deployment/constraint_observation.json').read_text())
    result = compare_constraint(report, {'candidate_limit': .07})
    assert result['provenance'] == 'synthetic'
    assert '教学示例' in result['source_description']


@pytest.mark.parametrize('diagnosis', [ {'constraints': ['bad']}, {'constraints': 'bad'}, {'constraints': None} ])
def test_malformed_constraints_have_an_actionable_input_error(diagnosis):
    from g1_move.deployment_actions import compare_constraint
    with pytest.raises(ValueError, match='约束'):
        compare_constraint({'diagnosis': diagnosis}, {'candidate_limit': .07})


def test_malformed_parameters_have_an_actionable_input_error():
    from g1_move.deployment_actions import compare_constraint
    with pytest.raises(ValueError, match='JSON 对象'):
        compare_constraint({}, ['bad'])


def test_large_import_can_be_read_back_without_pretty_print_expansion(tmp_path):
    from g1_move.deployment_actions import save_console_artifact
    from g1_move.deployment import DeploymentTracker
    (tmp_path/'runs').mkdir()
    content = {'samples': [0]*300000}
    path = save_console_artifact(tmp_path, 'imports', 'large.json', content)
    assert DeploymentTracker(tmp_path).read_artifact(path)['content'] == content


def test_oversized_output_is_rejected_before_saving(tmp_path):
    from g1_move.deployment_actions import save_console_artifact
    with pytest.raises(ValueError, match='超过 2 MB'):
        save_console_artifact(tmp_path, 'imports', 'large.json', {'text': 'x'*2_097_153})
    assert not (tmp_path/'runs').exists()


def test_constraint_config_uses_safe_artifact_reading(tmp_path):
    from g1_move.deployment_actions import inspect_constraints
    (tmp_path/'config').mkdir()
    (tmp_path/'config/execution.json').symlink_to(ROOT/'config/execution.json')
    with pytest.raises(ValueError): inspect_constraints(tmp_path)
