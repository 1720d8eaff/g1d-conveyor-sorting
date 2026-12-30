"""CPU-only model/cache checks for the approved fixed mount correction."""
import copy
import json
from pathlib import Path
import shutil
import pytest
from g1_move.model import load_model
from g1_move.joints import GROUPS

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def isolated_root(tmp_path):
    for name in ('config/model.json','config/station.json','config/teleop.json',
                 'models/g1_move.urdf','models/inertial_candidate.urdf','models/collision_geometry.json'):
        target=tmp_path/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    return tmp_path

@pytest.mark.parametrize('group',list(GROUPS))
def test_mount_revision_is_explicit_for_all_groups(group):
    model=load_model(ROOT,group=group)
    assert model.get('geometry_revision')=='rh56h1_mount_clocking_20261019'
    assert 'mount_clocking_20261019' in model['model_id']

@pytest.mark.parametrize('group',list(GROUPS))
def test_geometry_edit_invalidates_saved_plan_before_execution(isolated_root,group):
    from g1_move.core import validate_artifact
    before=load_model(isolated_root,group=group)
    path=isolated_root/'models/collision_geometry.json'
    geometry=json.loads(path.read_text())
    geometry['mount_review_test_revision']='changed'
    path.write_text(json.dumps(geometry))
    after=load_model(isolated_root,group=group)
    assert before['model_signature']!=after['model_signature']
    artifact={'schema_version':1,'model_id':before['model_id'],'model_signature':before['model_signature']}
    with pytest.raises(ValueError,match='配置已变化'):
        validate_artifact(artifact,after,{})


def test_group_identity_tracks_later_geometry_revision(isolated_root):
    old={g:load_model(isolated_root,group=g)['model_id'] for g in GROUPS if g!='left_arm'}
    path=isolated_root/'config/model.json';data=json.loads(path.read_text())
    data['geometry_revision']='future_mount_revision';path.write_text(json.dumps(data))
    for group,identity in old.items():
        assert load_model(isolated_root,group=group)['model_id']!=identity
