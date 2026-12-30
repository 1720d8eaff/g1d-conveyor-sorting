"""Production pre-start recovery AST with fake RGB-D/board transports only."""
import ast
from copy import deepcopy
import inspect
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.conveyor_ambiguity_recovery import (
    AmbiguityRecoveryAnchor, PrestartTargetAmbiguity, RetryBudget,
)
from g1_move.conveyor_predictive_grasp import ThreeFrameTrack
from test_conveyor_prestart_runtime import RUNNER, setup_vision


ROI = {'enabled': False, 'roi': None}


def rig(*, visual_speed=False, used=0):
    """Reuse the established optical/waist rig, extracting actual new helpers."""
    h = setup_vision(lateral_shift=0., target_speed=.0132,
                     speed_correction=visual_speed)
    namespace = h.namespace
    namespace.update(initial_track=h.track, ThreeFrameTrack=ThreeFrameTrack,
        AmbiguityRecoveryAnchor=AmbiguityRecoveryAnchor,
        PrestartTargetAmbiguity=PrestartTargetAmbiguity, RetryBudget=RetryBudget,
        ambiguity_enabled=True,
        ambiguity_budget=RetryBudget(used=used), first_live={'board_clock_id': 'board-boot'},
        cfg={'conveyor_predictive_visual_speed_correction': visual_speed},
        taught_height=True, args=SimpleNamespace(_planning_retry_count=used))
    namespace['request'].update(recognition_roi=deepcopy(ROI), object_width_m=.0495)
    original_sample = h.sample
    def sample(*args, **kwargs):
        live, positions = original_sample(*args, **kwargs)
        live['board_clock_id'] = 'board-boot'
        h.clock.packet['measurement'].update(recognition_roi=deepcopy(ROI), width_m=.0495)
        return live, positions
    h.sample = sample
    tree = ast.parse(RUNNER.read_text())
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    wrapper = ast.parse('def make_recovery_helpers():\n'
        '    track = initial_track\n'
        '    latest_vision_seq = track.last_seq\n'
        '    recovery_anchor = None\n'
        '    recovering_ambiguity = False\n'
        '    ambiguity_recovered = False\n').body[0]
    wrapper.body += [deepcopy(n) for n in run.body if isinstance(n, ast.FunctionDef)
                     and n.name in ('accept_latest_vision', 'recover_ambiguous_target')]
    wrapper.body += ast.parse('return accept_latest_vision, recover_ambiguous_target').body
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                 str(RUNNER), 'exec'), namespace)
    h.accept, h.recover = namespace['make_recovery_helpers']()
    h.actuator_calls = []
    def forbidden(*args, **kwargs):
        h.actuator_calls.append((args, kwargs))
        raise AssertionError('Recovery must not issue an actuator operation')
    namespace['arm'] = SimpleNamespace(active=False, start=forbidden, update=forbidden,
                                      finish=forbidden, stop=forbidden)
    namespace['hand'] = SimpleNamespace(close=forbidden, preopen=forbidden)
    if visual_speed:
        for stamp in np.linspace(100.2, 103.6, 18):
            h.clock.now = float(stamp)
            live, _ = h.sample()
            h.accept(live)
    selection = h.track.freeze_prediction_speed(h.clock.now)
    assert selection['source'] == ('stable_visual_once' if visual_speed else 'manual')
    return h


def current_track(h):
    return inspect.getclosurevars(h.accept).nonlocals['track']


def cause_ambiguity(h):
    h.clock.now += .1
    live, _ = h.sample()
    h.clock.packet['measurement'].update(status='waiting',
        reason='检测到多个有深度及支撑的颜色目标，尚未确定抓取哪一个',
        reason_code='multiple_supported_objects', supported_object_count=2)
    with pytest.raises(PrestartTargetAmbiguity) as caught:
        h.accept(live)
    return caught.value


def install_reader(h, *, mode='unique'):
    reads = []
    fixed_packet = None
    fixed_pose = None
    def read(stage, *, active=False):
        nonlocal fixed_packet, fixed_pose
        assert active is False
        reads.append(stage)
        h.clock.now += .02
        if mode == 'stop' and len(reads) == 2:
            raise RuntimeError('STOP remains authoritative')
        yaw = .55 if len(reads) % 2 else -.45
        point = h.reference + [0., -.0132*(h.clock.now-100.), 0.]
        if mode == 'different_object': point[0] += .10
        live, positions = h.sample(point, yaw=yaw, age=1. if mode == 'stale' else 0.)
        measurement = h.clock.packet['measurement']
        if mode == 'ambiguous':
            measurement.update(status='waiting', reason='multiple targets',
                               reason_code='multiple_supported_objects', supported_object_count=2)
        elif mode == 'new_session':
            h.clock.packet['metadata']['source_session'] = 'restarted-camera'
        elif mode == 'new_roi':
            measurement['recognition_roi'] = {'enabled': True, 'roi': [0, 0, 30, 30]}
        elif mode == 'new_width':
            measurement['width_m'] = .05
        elif mode == 'duplicate':
            if fixed_packet is None:
                fixed_packet = deepcopy(h.clock.packet)
                fixed_pose = deepcopy(live['waist_feedback_history'][0])
            else:
                h.clock.packet = deepcopy(fixed_packet)
                live['waist_feedback_history'].insert(0, deepcopy(fixed_pose))
        return live, positions
    h.namespace['read_state'] = read
    return reads


@pytest.mark.parametrize('visual_speed', [False, True])
def test_frozen_manual_or_visual_plan_raises_recoverable_ambiguity_and_invalidates_track(visual_speed):
    h = rig(visual_speed=visual_speed)
    previous = deepcopy(h.track.snapshot())
    error = cause_ambiguity(h)
    assert not h.track.ready
    assert not h.track.samples
    assert error.anchor.source_seq == previous['latest_seq']
    assert error.anchor.center_agv_m == tuple(previous['latest_center_m'])
    assert error.anchor.identity_velocity_agv_m_s[1] == pytest.approx(
        -previous['effective_speed_cm_s']/100.)
    assert h.namespace['ambiguity_budget'].used == 0
    assert not h.actuator_calls


@pytest.mark.parametrize('visual_speed', [False, True])
def test_active_waist_writer_never_enters_blocking_ambiguity_recovery(visual_speed):
    h = rig(visual_speed=visual_speed)
    h.namespace['arm'].active = True
    h.clock.now += .1
    live, _ = h.sample()
    h.clock.packet['measurement'].update(status='waiting', reason='multiple targets',
                                        reason_code='multiple_supported_objects')
    before = h.clock.now
    if visual_speed:
        with pytest.raises(RuntimeError) as caught:
            h.accept(live)
        assert not isinstance(caught.value, PrestartTargetAmbiguity)
    else:
        h.accept(live)
    assert h.clock.now == before and not h.track.ready
    assert not any(e['event'].startswith('ambiguity_retry') for e in h.events)
    assert not h.actuator_calls


@pytest.mark.parametrize('guard', ['active', 'close_sent'])
def test_recovery_entry_rejects_started_writer_or_close(guard):
    h = rig()
    error = cause_ambiguity(h)
    if guard == 'active': h.namespace['arm'].active = True
    else: h.namespace['hand_close_sent'] = True
    with pytest.raises(RuntimeError, match='尚未启动'):
        h.recover(error)
    assert h.namespace['ambiguity_budget'].used == 0


def test_old_web_without_shared_budget_contract_keeps_recovery_disabled():
    h = rig(visual_speed=True)
    h.namespace['ambiguity_enabled'] = False
    h.clock.now += .1
    live, _ = h.sample()
    h.clock.packet['measurement'].update(status='waiting', reason='multiple targets',
                                        reason_code='multiple_supported_objects')
    with pytest.raises(RuntimeError) as caught:
        h.accept(live)
    assert not isinstance(caught.value, PrestartTargetAmbiguity)
    assert not h.track.ready and h.namespace['ambiguity_budget'].used == 0


@pytest.mark.parametrize('reason_code', ['no_color_component', 'invalid_rgbd',
                                        'recognition_roi_source_mismatch'])
def test_non_ambiguity_vision_failure_is_not_reclassified_as_retryable(reason_code):
    h = rig(visual_speed=True)
    h.clock.now += .1
    live, _ = h.sample()
    h.clock.packet['measurement'].update(status='waiting', reason=reason_code,
                                        reason_code=reason_code)
    with pytest.raises(RuntimeError) as caught:
        h.accept(live)
    assert not isinstance(caught.value, PrestartTargetAmbiguity)
    assert h.namespace['ambiguity_budget'].used == 0 and not h.actuator_calls


def test_three_distinct_fresh_fixed_frame_locations_recover_without_actuator_calls():
    h = rig(visual_speed=True, used=4)
    error = cause_ambiguity(h)
    before = h.clock.now
    reads = install_reader(h)
    h.recover(error)
    track = current_track(h)
    assert track is not h.track and track.ready
    assert len(track.samples) >= 3
    assert track.samples[-1][1]-track.samples[0][1] >= ThreeFrameTrack.MIN_SPAN_S
    assert len({s[0] for s in track.samples}) == len(track.samples)
    assert track.samples[-1][2] == pytest.approx(
        h.reference + [0., -.0132*(track.samples[-1][1]-100.), 0.])
    assert h.clock.now-before >= 1.5  # One observation per half-second retry.
    assert h.namespace['ambiguity_budget'].used == 7
    assert h.namespace['args']._planning_retry_count == 7
    assert reads and not h.actuator_calls
    assert track.snapshot()['speed_selection'] is None
    assert track.speed_source == 'manual'
    event = next(e for e in h.events if e['event'] == 'ambiguity_target_reconfirmed')
    assert event['full_replan_required'] is True
    assert inspect.getclosurevars(h.recover).nonlocals['recovering_ambiguity'] is False


def test_repeated_ambiguity_keeps_original_anchor_and_cumulative_budget():
    h = rig()
    first = cause_ambiguity(h)
    install_reader(h)
    h.recover(first)
    assert h.namespace['ambiguity_budget'].used == 3
    current_track(h).freeze_prediction_speed(h.clock.now)
    second = cause_ambiguity(h)
    assert second.anchor is first.anchor
    install_reader(h)
    h.recover(second)
    assert h.namespace['ambiguity_budget'].used == 6
    assert inspect.getclosurevars(h.accept).nonlocals['recovery_anchor'] is first.anchor


def test_original_anchor_cannot_be_renewed_by_later_successful_reconfirmation():
    h = rig()
    first = cause_ambiguity(h)
    install_reader(h)
    h.recover(first)
    current_track(h).freeze_prediction_speed(h.clock.now)
    h.clock.now = first.anchor.source_timestamp_s+12.1
    second = cause_ambiguity(h)
    assert second.anchor is first.anchor
    install_reader(h)
    with pytest.raises(ValueError, match='anchor expired'):
        h.recover(second)
    assert not current_track(h).ready and not h.actuator_calls


def test_persistent_ambiguity_uses_only_shared_remaining_attempts():
    h = rig(used=8)
    error = cause_ambiguity(h)
    install_reader(h, mode='ambiguous')
    with pytest.raises(RuntimeError, match='budget exhausted'):
        h.recover(error)
    waits = [e for e in h.events if e['event'] == 'ambiguity_retry_wait']
    assert [e['planning_retry_count'] for e in waits] == [9, 10]
    assert h.namespace['args']._planning_retry_count == 10
    assert not current_track(h).ready and not h.actuator_calls


@pytest.mark.parametrize('mode,match', [
    ('different_object', 'association corridor'), ('new_session', '采集会话'),
    ('new_roi', 'recognition ROI'), ('new_width', 'object width'), ('stop', 'STOP'),
])
def test_changed_object_camera_scene_or_stop_ends_recovery_without_more_attempts(mode, match):
    h = rig(used=3)
    error = cause_ambiguity(h)
    install_reader(h, mode=mode)
    with pytest.raises((RuntimeError, ValueError), match=match):
        h.recover(error)
    assert h.namespace['ambiguity_budget'].used == 4
    assert not current_track(h).ready and not h.actuator_calls
    assert inspect.getclosurevars(h.recover).nonlocals['recovering_ambiguity'] is False


@pytest.mark.parametrize('mode,expected_count', [('duplicate', 1), ('stale', 0)])
def test_duplicate_or_stale_frames_cannot_accumulate_three_frame_confirmation(mode, expected_count):
    h = rig(used=7)
    error = cause_ambiguity(h)
    install_reader(h, mode=mode)
    with pytest.raises(RuntimeError, match='budget exhausted'):
        h.recover(error)
    assert len(current_track(h).samples) == expected_count
    assert not current_track(h).ready
    assert h.namespace['ambiguity_budget'].used == 10
    assert not h.actuator_calls


def test_production_restart_wrapper_discards_old_plan_and_reenters_planning(tmp_path):
    """Exercise the actual exception/restart shell with a stub inner planner.

    Existing prestart tests exercise the complete inner planning algorithm.
    This isolates its new outer restart ownership: archives, resets and the
    duration-only prior. The replacement inner body never authorizes motion.
    """
    tree = ast.parse(RUNNER.read_text())
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    outer = next(n for n in ast.walk(run) if isinstance(n, ast.While) and any(
        isinstance(v, ast.Try) and any(isinstance(b, ast.For)
            and getattr(b.target, 'id', None) == 'attempt' for b in v.body) for v in n.body))
    outer = deepcopy(outer)
    inner_try = next(n for n in outer.body if isinstance(n, ast.Try))
    index = next(i for i, n in enumerate(inner_try.body)
                 if isinstance(n, ast.For) and getattr(n.target, 'id', None) == 'attempt')
    inner_try.body[index] = ast.parse('for attempt in range(1):\n'
        '    assert pending_preferred_plan is None\n'
        '    assert pending_retry_schedule is None\n'
        '    plan = GraspStagePlanner().plan(model.current_target, full_path=True)\n'
        '    planning_guess_s, approach_guess_s = 4., 8.\n'
        '    recheck(plan)\n'
        '    intercept = {"ready": True}\n').body[0]
    wrapper = ast.parse('def execute_restart_shell():\n'
        '    ambiguity_timing_prior = None\n'
        '    plan = intercept = None\n').body[0]
    wrapper.body += [outer]
    wrapper.body += ast.parse('return plan, intercept').body
    model = SimpleNamespace(current_target='old-target')
    plans, events, recovery_state = [], [], []
    anchor = AmbiguityRecoveryAnchor.from_track(rig().track, 'board-boot', 4, ROI, .0495)
    class Planner:
        def plan(self, target, *, full_path):
            assert full_path
            plan = dict(status='planned', target=target, unique_id=len(plans))
            plans.append(plan)
            (tmp_path/'whole_stage_plan_1.json').write_text(str(plan))
            return plan
    def recheck(plan):
        if len(plans) == 1:
            raise PrestartTargetAmbiguity(anchor)
        assert plan is not plans[0] and plan['target'] == 'fresh-target'
    budget = RetryBudget()
    def recover(error):
        frame = inspect.currentframe().f_back
        assert frame.f_locals['plan'] is None and frame.f_locals['intercept'] is None
        recovery_state.append(error.anchor)
        budget.claim()
        model.current_target = 'fresh-target'
    namespace = dict(np=np, moving_intercept=True, PrestartTargetAmbiguity=PrestartTargetAmbiguity,
        args=SimpleNamespace(run=tmp_path), ambiguity_budget=budget, hand_close_sent=False,
        arm=SimpleNamespace(active=False), shutil=shutil, recover_ambiguous_target=recover,
        GraspStagePlanner=Planner, model=model, recheck=recheck,
        event=lambda name, **fields: events.append(dict(event=name, **fields)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                 str(RUNNER), 'exec'), namespace)
    plan, intercept = namespace['execute_restart_shell']()
    assert len(plans) == 2 and plan is plans[1] and intercept['ready']
    assert len(recovery_state) == 1 and budget.used == 1
    assert (tmp_path/'discarded_plans/recovery_00/whole_stage_plan_1.json').is_file()
    prior = next(e for e in events if e['event'] == 'ambiguity_duration_prior')
    assert prior['planning_guess_s'] == 4. and prior['approach_guess_s'] == 8.
    assert prior['execution_allowed'] is False
