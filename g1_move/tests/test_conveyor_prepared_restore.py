"""Saved/live hold restoration is metadata only; all input is offline."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from g1_move.conveyor_hardware_workflow import HardwareWorkflow
from g1_move.conveyor_planning_recovery import STREAM_JOINTS
from g1_move.conveyor_prepared_restore import load_prepared_restore, validate_prepared_restore

BOOT = '8a5d5768-a698-4fcf-b36e-1e28f4389091'


@pytest.fixture
def state():
    nominal = dict.fromkeys(STREAM_JOINTS, 0.)
    record = dict(completed=True, full_preaction_completed=True, holding_observation_pose=True,
                  controller_state='ARMED', control_released=False,
                  preaction_mode='without_waist', nominal_joint_positions=nominal,
                  control_cycle_stop_id='old-stop', lift_reference_m=.15,
                  lift_reference_source={'boot_id': BOOT})
    live = dict(mode='hardware', hardware_enabled=True, backend_state='ARMED',
                control_released=False, feedback_fresh=True, lowstate_age=.001,
                active_goal_id=None, command_writer_error=None,
                stop_status={'request_id': 'old-stop'}, board_clock_id=BOOT,
                positions=dict(nominal))
    config = dict(lift_reference_m=.15, lift_reference_source={'boot_id': BOOT})
    return record, live, config


def test_restore_preserves_existing_pd_error_and_does_not_mutate_evidence(state):
    record, live, config = state
    live['positions'][STREAM_JOINTS[0]] = .08
    original = deepcopy(record)
    result = validate_prepared_restore(record, live, config)
    assert result['restore_measured_error_rad'] == .08
    assert result['restored_without_motion'] is True
    assert record == original


@pytest.mark.parametrize('scope,key,value', [
    ('record', 'completed', False), ('record', 'full_preaction_completed', False),
    ('record', 'holding_observation_pose', False), ('record', 'controller_state', 'DISARMED'),
    ('record', 'control_released', True), ('record', 'control_cycle_stop_id', None),
    ('record', 'nominal_joint_positions', {}), ('record', 'lift_reference_m', .2),
    ('live', 'mode', 'simulation'), ('live', 'hardware_enabled', False),
    ('live', 'backend_state', 'DISARMED'), ('live', 'control_released', True),
    ('live', 'feedback_fresh', False), ('live', 'lowstate_age', .2),
    ('live', 'lowstate_age', float('nan')), ('live', 'active_goal_id', 'moving'),
    ('live', 'command_writer_error', 'writer failed'), ('live', 'positions', {}),
    ('live', 'stop_status', {'request_id': 'new-stop'}), ('live', 'board_clock_id', 'invalid'),
    ('config', 'lift_reference_source', {'boot_id': 'old-boot'}),
])
def test_bad_hold_is_not_restored(state, scope, key, value):
    record, live, config = state
    {'record': record, 'live': live, 'config': config}[scope][key] = value
    with pytest.raises((ValueError, RuntimeError)):
        validate_prepared_restore(record, live, config)


def test_network_time_counts_towards_freshness(state):
    with pytest.raises(ValueError, match='不新鲜'):
        validate_prepared_restore(*state, round_trip_s=.11)


def test_departed_measured_hold_is_rejected(state):
    state[1]['positions'][STREAM_JOINTS[0]] = .1001
    with pytest.raises(ValueError, match='离开'):
        validate_prepared_restore(*state)


def test_height_hold_may_differ_from_preaction_only_with_exact_completed_stream(state):
    record, live, config = state
    held = {name: .2 for name in STREAM_JOINTS}
    height = dict(source='height_teaching', preaction_anchor=deepcopy(record['nominal_joint_positions']),
                  control_cycle_stop_id='old-stop', stream_session_id='height-session',
                  held_joint_positions=held)
    live.update(positions=dict(held), stream=dict(session_id='height-session', finished=True,
                completed=True, active=False, joint_names=list(STREAM_JOINTS), positions=list(held.values())))
    result = validate_prepared_restore(record, live, config, height_hold=height)
    assert result['restore_origin'] == 'height_teaching'
    assert result['nominal_joint_positions'] == record['nominal_joint_positions']
    live['stream']['session_id'] = 'another-stream'
    with pytest.raises(RuntimeError):
        validate_prepared_restore(record, live, config, height_hold=height)


def test_explicit_loader_restores_workflow_without_adapter_actions(tmp_path, state):
    record, live, config = state
    result_path = tmp_path / 'real_first_step.json'
    result_path.write_text(json.dumps(record))
    (tmp_path / 'moveit_preaction_plan.json').write_text('{}')
    before = result_path.read_bytes()
    restored = load_prepared_restore(tmp_path, live, config)
    def forbidden(*args, **kwargs):
        raise AssertionError('restore must not call a motion/stop method')
    adapter = SimpleNamespace(prepared=None, prepare=forbidden, grasp=forbidden, stop=forbidden)
    workflow = HardwareWorkflow(adapter)
    response = workflow.restore_prepared(restored)
    assert response['accepted'] and response['can_grasp'] and not response['busy']
    assert response['preaction_mode'] == 'without_waist'
    assert adapter.prepared['run_dir'] == str(tmp_path)
    assert result_path.read_bytes() == before
    restored['nominal_joint_positions'][STREAM_JOINTS[0]] = 10
    assert adapter.prepared['nominal_joint_positions'][STREAM_JOINTS[0]] == 0


def test_workflow_refuses_restore_while_busy(state):
    record = validate_prepared_restore(*state)
    record['run_dir'] = '/explicit/run'
    workflow = HardwareWorkflow(SimpleNamespace(prepared=None))
    workflow._worker_running = True
    assert workflow.restore_prepared(record)['accepted'] is False
    assert workflow.adapter.prepared is None


def test_loader_rejects_malformed_sidecar_without_falling_back(tmp_path, state):
    record, live, config = state
    (tmp_path / 'real_first_step.json').write_text(json.dumps(record))
    (tmp_path / 'moveit_preaction_plan.json').write_text('{}')
    (tmp_path / 'last_height_teach_hold.json').write_text('{}')
    with pytest.raises(RuntimeError):
        load_prepared_restore(tmp_path, live, config)


@pytest.mark.parametrize('filename', ['last_height_teach_hold.json', 'last_planning_recovery.json'])
@pytest.mark.parametrize('content', ['null', '[]', '{broken'])
def test_loader_rejects_present_non_object_sidecar(tmp_path, state, filename, content):
    record, live, config = state
    (tmp_path / 'real_first_step.json').write_text(json.dumps(record))
    (tmp_path / 'moveit_preaction_plan.json').write_text('{}')
    (tmp_path / filename).write_text(content)
    with pytest.raises(ValueError):
        load_prepared_restore(tmp_path, live, config)
