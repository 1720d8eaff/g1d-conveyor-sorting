from pathlib import Path

import pytest

from g1_move import precision_service


def test_actions_do_not_accept_server_file_paths(tmp_path):
    with pytest.raises(ValueError):
        precision_service.precision_action(tmp_path,'report',{'path':'/etc/passwd'})


def test_unknown_action_cannot_mutate_catalog(tmp_path):
    with pytest.raises(ValueError):
        precision_service.precision_action(tmp_path,'arm',{})
    assert list(tmp_path.iterdir())==[]


def test_manifest_is_local_saved_artifact():
    root=Path(__file__).resolve().parents[1]
    result=precision_service.precision_action(root,'manifest',{})
    assert result['artifact_kind']=='manifest'
    assert Path(result['path']).is_file()
    assert result['hardware_action'] is False


def test_complete_synthetic_package_scores_raw_measurement_without_claiming_hardware():
    import json
    root=Path(__file__).resolve().parents[1]
    package=json.loads((root/'config/examples/sorting_benchmark_request.synthetic.json').read_text())
    result=precision_service.precision_action(root,'report',package)['result']
    assert result['overall']['successful_first_attempts']==119
    assert result['retry_count']==1
    assert result['coverage_complete'] is True
    assert result['integrity_pass'] is True
    assert result['replay_pass'] is True
    assert result['hardware_pass'] is False
