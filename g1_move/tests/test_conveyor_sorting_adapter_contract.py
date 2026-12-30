"""The real preaction returns a completion record, not the scene plan itself."""
import json
from pathlib import Path
from threading import Event

import pytest

from g1_move.conveyor_hardware_adapter import RealHardwareAdapter
from g1_move.conveyor_sorting_hardware import register_existing_sorting_scene


@pytest.fixture
def prepared_adapter(tmp_path):
    class NoBoard:
        def request(self, *args, **kwargs):
            pytest.fail('this contract test must not contact a robot')

    config = tmp_path/'config'
    config.mkdir()
    (config/'hardware.json').write_text(json.dumps({
        'conveyor_sort_after_lift_default': True,
        'conveyor_target_motion': {'mode': 'manual', 'manual_speed_cm_s': 1.5,
                                   'manual_direction': 'robot_right'}}))
    root = Path(__file__).resolve().parents[1]
    (config/'conveyor_sorting_layout.json').write_text(
        (root/'config/conveyor_sorting_layout.json').read_text())
    scene = {}
    for name, center, size in [
        ('work_table', [.38555, 0., .672], [.204, 1.104, .074]),
        ('support_table', [.60555, 0., .622], [.704, 1.104, .174]),
    ]:
        scene[name] = dict(header={'frame_id': 'AGV_link'},
            pose=dict(position=dict(zip('xyz', center)), orientation=dict(x=0., y=0., z=0., w=1.)),
            primitives=[dict(type=1, dimensions=size)],
            primitive_poses=[dict(position=dict(x=0., y=0., z=0.),
                                  orientation=dict(x=0., y=0., z=0., w=1.))])
    plan = dict(scene_readback=scene)
    run = tmp_path/'runs'/'this_preaction'
    run.mkdir(parents=True)
    path = run/'moveit_preaction_plan.json'
    path.write_text(json.dumps(plan))
    registration = register_existing_sorting_scene(plan, approve_existing_scene=True,
        approval_source='offline contract fixture', reference_source=str(path))
    (config/'hardware_sorting_layout.json').write_text(json.dumps(registration))
    adapter = RealHardwareAdapter(tmp_path, NoBoard(), inference=object())
    adapter.prepared = dict(completed=True, full_preaction_completed=True,
        holding_observation_pose=True, control_released=False, controller_state='ARMED',
        run_dir=str(run), plan_path=str(path))
    return adapter, plan, path


def test_real_completion_record_resolves_this_runs_scene(prepared_adapter):
    adapter, _, _ = prepared_adapter
    assert 'scene_readback' not in adapter.prepared
    sorting = adapter.execution_contract()['sorting']
    assert sorting['available'] is True
    assert sorting['default_enabled'] is True
    assert sorting['physical_layout_verified'] is False
    assert [zone['id'] for zone in sorting['zones']] == ['yellow', 'green']


def test_grasp_preflight_uses_same_scene_as_checkbox(prepared_adapter, monkeypatch):
    adapter, plan, _ = prepared_adapter
    seen = []

    class EndOfflineCheck(Exception):
        pass

    def validate(root, loaded):
        seen.append(loaded)
        assert loaded == plan
        raise EndOfflineCheck

    monkeypatch.setattr(adapter, '_check_hold', lambda cancel: None)
    monkeypatch.setattr('g1_move.conveyor_sorting_hardware.validate_hardware_sorting_layout', validate)
    with pytest.raises(EndOfflineCheck):
        adapter.grasp(Event(), lambda **kwargs: None, sort_after_lift=True)
    assert len(seen) == 1


def test_another_runs_declared_scene_is_rejected(prepared_adapter):
    adapter, _, path = prepared_adapter
    adapter.prepared['plan_path'] = str(path.parent.parent/'another_run'/'moveit_preaction_plan.json')
    sorting = adapter.execution_contract()['sorting']
    assert sorting['available'] is False
    assert '不属于本轮' in sorting['reason']


def test_missing_scene_is_explained_without_raw_key_error(prepared_adapter):
    adapter, _, path = prepared_adapter
    path.write_text('{}')
    sorting = adapter.execution_contract()['sorting']
    assert sorting['available'] is False
    assert '规划缺少场景回读' in sorting['reason']


def test_loading_plan_keeps_geometry_mismatch_rejection(prepared_adapter):
    adapter, plan, path = prepared_adapter
    plan['scene_readback']['work_table']['pose']['position']['x'] += .02
    path.write_text(json.dumps(plan))
    sorting = adapter.execution_contract()['sorting']
    assert sorting['available'] is False
    assert '超过 5 mm' in sorting['reason']
