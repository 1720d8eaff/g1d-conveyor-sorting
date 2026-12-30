"""The original conveyor UI's hardware panel is observation only."""
import copy
import json
import math
import pytest

from g1_move.conveyor_hardware_context import HardwareContext


class Board:
    def __init__(self): self.calls = []
    def request(self, path, payload=None):
        self.calls.append((path, payload))
        assert path == '/state/live' and payload is None
        return dict(mode='hardware', hardware_enabled=True, feedback_fresh=True,
                    lowstate_age=.001, backend_state='DISARMED', control_released=True,
                    measured_stopped=True, positions={'lift': .15, 'torso_Joint': .2})


def vision(fresh=True):
    return dict(state='running', last_result=dict(sample_id='frame-1', image_url='/api/live/image?id=frame-1',
                freshness=dict(current_observation_valid=fresh, receive_age_s=.1 if fresh else 4.),
                green_belt=dict(status='detected', execution_allowed=False)))


def test_live_camera_and_robot_do_not_authorize_simulation_or_motion():
    board = Board(); raw = vision()
    context = HardwareContext(board, lambda: copy.deepcopy(raw), lambda sample: b'jpeg', lift_reference_m=0.)
    state = context.snapshot()
    assert board.calls == [('/state/live', None)]
    assert state['connected'] and state['feedback_fresh'] and state['camera']['available']
    assert state['lift_reference_m'] == 0 and state['lift_measured'] is False
    assert state['measured_positions'] == {'torso_Joint': .2}
    assert state['motion_execution_available'] is False and state['geometry_confirmed'] is False
    assert context.frame() == b'jpeg'
    assert raw['last_result']['green_belt']['status'] == 'detected'


def test_motion_setting_is_persistent_and_never_sends_board_command(tmp_path):
    path=tmp_path/'hardware.json'
    path.write_text('{"lift_reference_m":0.15}')
    board=Board()
    context=HardwareContext(board,lambda:vision(),lambda _:b'',hardware_config_path=path)
    setting={'mode':'manual','manual_speed_cm_s':7.}
    reply=context.set_motion_settings(setting)
    assert reply['accepted'] and reply['target_motion_settings']==setting
    assert json.loads(path.read_text())['conveyor_target_motion']==setting
    assert json.loads(path.read_text())['lift_reference_m']==.15
    assert board.calls==[]
    class Busy:
        def snapshot(self): return {'busy':True}
    context.workflow=Busy()
    assert context.set_motion_settings({'mode':'vision','manual_speed_cm_s':4.})['accepted'] is False
    assert json.loads(path.read_text())['conveyor_target_motion']==setting


def test_scene_setting_persists_for_next_preaction_without_board_motion(tmp_path):
    path = tmp_path/'hardware.json'
    path.write_text('{"lift_reference_m":0.15}')
    board = Board()
    context = HardwareContext(board, lambda: vision(), lambda _: b'', hardware_config_path=path)
    settings = dict(shoulder_gap_m=.28, lateral_offset_m=-.03, belt_height_adjust_m=.056)
    reply = context.set_scene_settings(settings)
    assert reply['accepted'] and reply['hardware_commands_sent'] == 0
    assert context.snapshot()['scene_settings'] == settings
    assert json.loads(path.read_text())['conveyor_scene_settings'] == settings
    assert json.loads(path.read_text())['lift_reference_m'] == .15
    assert board.calls == [('/state/live', None)]  # snapshot read only
    class Prepared:
        def snapshot(self): return {'busy': False, 'stage': 'prepared'}
    context.workflow = Prepared()
    assert context.set_scene_settings(dict(settings, belt_height_adjust_m=0.))['accepted'] is False
    assert json.loads(path.read_text())['conveyor_scene_settings'] == settings


def test_stale_or_disconnected_camera_withdraws_observation():
    context = HardwareContext(Board(), lambda: vision(False), lambda sample: pytest.fail('must not request historical image'))
    state = context.snapshot()
    assert not state['camera']['available']
    assert state['green_belt']['status'] == 'unavailable'
    with pytest.raises(ValueError): context.frame()


def test_missing_board_never_falls_back_to_simulated_feedback():
    class Missing:
        def request(self, *args): raise RuntimeError('offline')
    state = HardwareContext(Missing(), lambda: {'state': 'stopped'}, lambda _: b'').snapshot()
    assert not state['connected'] and not state['feedback_fresh']
    assert state['measured_positions'] == {}
    assert state['control_released'] is None


def test_late_board_reply_is_not_fresh():
    ticks = iter([10., 10.4])
    state = HardwareContext(Board(), lambda: vision(), lambda _: b'', clock=lambda: next(ticks)).snapshot()
    assert state['connected'] and not state['feedback_fresh']
    assert state['measured_positions'] == {}


def test_fresh_raw_image_does_not_refresh_stale_green_analysis():
    raw = vision(False)
    raw['preview'] = dict(sample_id='raw-9', receive_age_s=.05, current_observation_valid=True)
    context = HardwareContext(Board(), lambda: raw, lambda sample: sample.encode())
    state = context.snapshot()
    assert state['camera']['available']
    assert state['camera']['sample_id'] == 'raw-9'
    assert state['green_belt']['status'] == 'unavailable'
    assert state['green_belt']['source_sample_id'] == 'frame-1'
    assert context.frame() == b'raw-9'


def test_shared_guards_do_not_promote_viewable_camera_or_green_belt_to_motion():
    state = HardwareContext(Board(), lambda: vision(), lambda _: b'jpeg').snapshot()
    protection = state['protection']
    assert protection['policy']['mesh_clearance_m'] == .002
    assert protection['policy']['occlusion_max_horizon_s'] == 20.
    assert protection['policy']['occlusion_max_error_m'] == .025
    first, second = protection['first_step'], protection['second_step']
    assert 'visual_tracking' not in first['checks']
    assert second['checks']['visual_tracking']['passed'] is False
    assert not first['execution_allowed'] and not second['execution_allowed']
    assert not first['checks']['authorization']['passed']
    # The existing board endpoint does not supply mode or velocities, so a
    # new-looking UI position alone cannot pass complete motion preflight.
    assert not first['checks']['lowstate']['passed']


def test_feedback_between_100_and_200_ms_is_no_longer_displayed_as_fresh():
    ticks = iter([0., .15])
    state = HardwareContext(Board(), lambda: vision(), lambda _: b'jpeg', clock=lambda: next(ticks)).snapshot()
    assert state['connected'] and not state['feedback_fresh']
    assert state['measured_positions'] == {}


def test_stop_reaches_real_controller_without_claiming_release_on_acceptance():
    class StopBoard:
        calls = []
        def request(self, path, payload=None):
            self.calls.append((path, payload))
            return dict(accepted=True, stop_request_id='stop-1', release_pending=True,
                        control_released=False)
    board = StopBoard()
    context = HardwareContext(board, lambda: vision(), lambda _: b'')
    result = context.stop()
    assert board.calls == [('/conveyor/stop', {})]
    assert result['accepted'] is True
    assert result['control_released'] is False
    assert result['release_pending'] is True


def test_failed_stop_transport_never_claims_success():
    class Missing:
        def request(self, *args): raise RuntimeError('offline')
    context = HardwareContext(Missing(), lambda: vision(), lambda _: b'')
    with pytest.raises(RuntimeError, match='offline'):
        context.stop()


def test_explicit_hardware_workflow_owns_buttons_and_stop():
    class Workflow:
        def __init__(self): self.calls = []
        def snapshot(self): return dict(stage='waiting', error=None)
        def start_preaction(self,preaction_mode='with_waist'):
            self.calls.append('prepare'); self.preaction_mode=preaction_mode; return {'accepted': True}
        def start_grasp(self, grasp_control_mode=None, target_motion=None):
            self.calls.append('grasp'); self.grasp_control_mode=grasp_control_mode; self.target_motion=target_motion; return {'accepted': True}
        def stop(self): self.calls.append('stop'); return {'stage': 'stopping'}
    workflow, board = Workflow(), Board()
    context = HardwareContext(board, lambda: vision(), lambda _: b'', workflow=workflow)
    assert context.start_preaction(preaction_mode='without_waist')['accepted']
    assert workflow.preaction_mode=='without_waist'
    assert context.start_grasp()['accepted']
    state = context.snapshot()
    assert state['workflow']['stage'] == 'waiting'
    assert state['motion_execution_available'] is True
    assert state['execution_allowed'] is False
    assert state['blockers'] == []
    assert context.stop()['control_released'] is None
    assert workflow.calls == ['prepare', 'grasp', 'stop']
    assert board.calls == [('/state/live', None)]


def test_new_preaction_can_leave_completed_arm_hold_without_moving_column():
    from types import SimpleNamespace
    boot = '56a4be91-2e76-4196-bb40-719183930750'
    class HoldingBoard(Board):
        def request(self, *args):
            return dict(super().request(*args), backend_state='ARMED', control_released=False,
                        board_clock_id=boot)
    starts = []
    context = HardwareContext(HoldingBoard(), lambda: {}, lambda _: b'', clock=lambda: 0.,
        workflow=SimpleNamespace(start_preaction=lambda **kw: starts.append(kw) or {'accepted': True}))
    context.column = SimpleNamespace(snapshot=lambda: {'busy': False, 'stop_confirmed': True})
    context.lift_reference_source = {'current_boot_verified': True, 'boot_id': boot}
    assert context.start_preaction('without_waist')['accepted']
    assert starts == [{'preaction_mode': 'without_waist'}]
    # A real column move must still require released arm control.
    with pytest.raises(RuntimeError, match='DISARM'):
        context._column_board_ready()


def test_no_workflow_never_routes_buttons_to_simulation():
    context = HardwareContext(Board(), lambda: vision(), lambda _: b'')
    with pytest.raises(RuntimeError, match='尚未连接'): context.start_preaction()
    with pytest.raises(RuntimeError, match='尚未连接'): context.start_grasp()


def onsite():
    return dict(source='operator_measurement', shoulder_gap_m=.23, belt_top_height_m=.82,
                rotation_clearance_confirmed=True, confirmation_scope='rotation_only',
                stationary_right_shoulder_clearance_operator_confirmed=True,
                stationary_right_shoulder_scope='current_pose_right_arm_fixed')


def test_confirmed_dimensions_and_column_snapshot_do_not_confirm_full_geometry():
    observed = onsite()
    observed.update(geometry_confirmed=True, execution_allowed=True, full_path_verified=True,
                    arbitrary={'unsafe': True})
    lift = dict(kind='column_motion_result_snapshot',
                boot_id='56a4be91-2e76-4196-bb40-719183930750', continuous_feedback=True)
    context = HardwareContext(Board(), lambda: vision(), lambda _: b'',
        lift_reference_m=.1491118920057488, lift_reference_source=lift, onsite_observations=observed)
    state = context.snapshot()
    assert state['onsite_observations']['shoulder_gap_m'] == .23
    assert state['onsite_observations']['belt_top_height_m'] == .82
    assert state['onsite_observations']['rotation_clearance_confirmed'] is True
    assert state['onsite_observations']['full_path_verified'] is False
    assert state['onsite_observations']['stationary_right_shoulder_clearance_operator_confirmed'] is True
    assert state['onsite_observations']['stationary_right_shoulder_scope'] == 'current_pose_right_arm_fixed'
    assert 'arbitrary' not in state['onsite_observations']
    assert 'geometry_confirmed' not in state['onsite_observations']
    assert state['lift_reference_m'] == .1491118920057488
    assert state['lift_reference_source']['kind'] == 'column_motion_result_snapshot'
    assert state['lift_reference_source']['boot_id'] == lift['boot_id']
    assert state['lift_reference_source']['continuous_feedback'] is False
    assert state['lift_reference_source']['current_boot_verified'] is False
    assert state['lift_measured'] is False
    assert state['geometry_confirmed'] is state['motion_execution_available'] is False
    assert state['baseline']['shoulder_gap_m'] is None
    assert not state['protection']['first_step']['checks']['geometry']['passed']
    assert all('待按现场重新核对' not in item for item in state['blockers'])
    observed['shoulder_gap_m'] = 9.
    assert context.snapshot()['onsite_observations']['shoulder_gap_m'] == .23


@pytest.mark.parametrize('value', [None, True, '0.23', math.nan, math.inf, -.01, 3.])
def test_invalid_site_dimensions_are_unknown_json_safe_and_never_measurements(value):
    observed = onsite()
    observed.update(shoulder_gap_m=value, belt_top_height_m=value)
    state = HardwareContext(Board(), lambda: vision(), lambda _: b'', onsite_observations=observed).snapshot()
    assert state['onsite_observations']['shoulder_gap_m'] is None
    assert state['onsite_observations']['belt_top_height_m'] is None
    assert state['geometry_confirmed'] is False
    json.dumps(state, allow_nan=False)


def test_unknown_source_and_broader_claims_cannot_promote_confirmation():
    observed = onsite()
    observed.update(source='simulation', confirmation_scope='full_path')
    state = HardwareContext(Board(), lambda: vision(), lambda _: b'',
        onsite_observations=observed, lift_reference_source=dict(
            kind='column_motion_result_snapshot', boot_id='not-a-boot-id')).snapshot()
    assert state['onsite_observations']['source'] == 'unknown'
    assert state['onsite_observations']['shoulder_gap_m'] is None
    assert state['onsite_observations']['rotation_clearance_confirmed'] is False
    assert state['onsite_observations']['full_path_verified'] is False
    assert state['lift_reference_m'] is None
    assert state['lift_reference_source']['kind'] == 'unknown'
    assert state['lift_reference_source']['boot_id'] is None


@pytest.mark.parametrize('confirmation', [False, 1, 'true', None])
def test_rotation_confirmation_requires_literal_true_and_exact_scope(confirmation):
    observed = onsite()
    observed['rotation_clearance_confirmed'] = confirmation
    state = HardwareContext(Board(), lambda: vision(), lambda _: b'', onsite_observations=observed).snapshot()
    assert state['onsite_observations']['rotation_clearance_confirmed'] is False
    observed.update(rotation_clearance_confirmed=True, confirmation_scope='full_path')
    state = HardwareContext(Board(), lambda: vision(), lambda _: b'', onsite_observations=observed).snapshot()
    assert state['onsite_observations']['rotation_clearance_confirmed'] is False


@pytest.mark.parametrize('received,expected', [(True, True), (False, False), (1, False), ('true', False)])
def test_debug_request_is_display_intent_not_executor_authorization(received, expected):
    state = HardwareContext(Board(), lambda: vision(), lambda _: b'',
                            hardware_debug_request_received=received).snapshot()
    assert state['hardware_debug_request_received'] is expected
    assert state['protection']['first_step']['checks']['authorization']['passed'] is False
    assert state['execution_allowed'] is state['motion_execution_available'] is False


def test_right_shoulder_confirmation_does_not_extend_to_other_poses():
    observed = onsite()
    observed['stationary_right_shoulder_scope'] = 'all_poses'
    state = HardwareContext(Board(), lambda: vision(), lambda _: b'', onsite_observations=observed).snapshot()
    assert state['onsite_observations']['stationary_right_shoulder_clearance_operator_confirmed'] is False
    assert state['onsite_observations']['stationary_right_shoulder_scope'] == 'unconfirmed'


def test_config_factory_passes_only_display_observations_without_connecting(tmp_path, monkeypatch):
    from g1_move.conveyor_hardware_context import create_hardware_context
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config/hardware.json').write_text(json.dumps(dict(
        forwarded_url='http://127.0.0.1:8877', token_file='not-read',
        lift_reference_m=.1491118920057488, onsite_observations=onsite(),
        hardware_debug_request_received=True,
        lift_reference_source=dict(kind='column_motion_result_snapshot',
                                   boot_id='56a4be91-2e76-4196-bb40-719183930750'))))
    board = Board()
    monkeypatch.setattr('g1_move.hardware_control.BoardHTTPClient', lambda *args: board)
    context = create_hardware_context(tmp_path)
    assert context.lift_reference_m == .1491118920057488
    assert context.onsite_observations['shoulder_gap_m'] == .23
    assert context.hardware_debug_request_received is True
    assert context.lift_reference_source['kind'] == 'column_motion_result_snapshot'
    assert board.calls == []


def test_baseline_display_uses_the_loaded_simulation_configuration():
    baseline = dict(label='实际加载基线', shoulder_gap_m=.30, column_raise_m=.15,
                    mode='coordinated', waist_speed_scale=2)
    context = HardwareContext(Board(), lambda: vision(), lambda _: b'', baseline=baseline)
    baseline['shoulder_gap_m'] = .99
    state = context.snapshot()
    assert state['baseline']['shoulder_gap_m'] == .30
    assert state['baseline']['mode'] == 'coordinated'
    assert state['geometry_confirmed'] is False


def test_static_alignment_context_forwards_explicit_request_without_config_or_board_write(tmp_path):
    class Workflow:
        def __init__(self): self.calls = []
        def snapshot(self): return {'busy':False, 'stage':'prepared'}
        def start_static_alignment(self, **kwargs):
            self.calls.append(kwargs)
            return {'accepted':True}
    path = tmp_path/'hardware.json'; path.write_text('{"conveyor_target_motion":{"mode":"manual","manual_speed_cm_s":4}}')
    old = path.read_text(); board = Board(); flow = Workflow()
    context = HardwareContext(board, lambda:vision(), lambda _:b'', workflow=flow,
                              hardware_config_path=path)
    setting = {'mode':'manual', 'manual_speed_cm_s':0.}
    for confirmation in (None, False, 1, 'true'):
        with pytest.raises(ValueError, match='本次明确确认'):
            context.start_static_alignment(target_motion=setting, operator_static_confirmed=confirmation)
    for motion in (None, {'mode':'vision','manual_speed_cm_s':0.}, {'mode':'manual','manual_speed_cm_s':4.}):
        with pytest.raises(ValueError, match='手动速度为 0'):
            context.start_static_alignment(target_motion=motion, operator_static_confirmed=True)
    assert not flow.calls
    assert context.start_static_alignment(grasp_control_mode='fixed', target_motion=setting,
                                          operator_static_confirmed=True)['accepted']
    assert flow.calls == [dict(grasp_control_mode='fixed', target_motion=setting, operator_static_confirmed=True)]
    assert path.read_text() == old and board.calls == []
    context.height_teaching = type('Height', (), {'is_busy':lambda _:True})()
    assert not context.start_static_alignment(target_motion=setting, operator_static_confirmed=True)['accepted']
    context.height_teaching = None
    context.column = type('Column', (), {'snapshot':lambda _:dict(busy=True, stop_confirmed=True)})()
    assert not context.start_static_alignment(target_motion=setting, operator_static_confirmed=True)['accepted']
    assert len(flow.calls) == 1 and board.calls == []


def test_static_alignment_hold_blocks_scene_and_column_changes():
    class Workflow:
        def snapshot(self): return {'busy':False, 'stage':'static_alignment_held'}
    class Column:
        def snapshot(self): return {'busy':False, 'stop_confirmed':True}
    board = Board()
    context = HardwareContext(board, lambda:vision(), lambda _:b'', workflow=Workflow())
    context.column = Column()
    assert not context.set_scene_settings(dict(shoulder_gap_m=.28,lateral_offset_m=0.,belt_height_adjust_m=0.))['accepted']
    assert not context.start_column_raise15()['accepted']
    assert board.calls == []
