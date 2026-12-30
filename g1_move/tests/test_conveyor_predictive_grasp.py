"""Deterministic, device-free checks for the predictive grasp contract."""
import numpy as np
import pytest
import importlib.util
from pathlib import Path
import subprocess
import sys

from g1_move import conveyor_predictive_grasp as predictive
from g1_move.conveyor_predictive_grasp import ThreeFrameTrack, LockedTrajectory, path_duration_s, start_decision


def entry_timing_fixture():
    from g1_move.joints import LEFT_JOINTS
    names = list(LEFT_JOINTS)+['torso_Joint']
    return dict(status='entry_found', entry_board_s=100., slice_elapsed_s=12., estimated_handoff_s=9.8,
        plan=dict(status='planned', candidate_id=6, elapsed_s=4.13,
                  joint_names=names, approach_joint_path=[[0.]*8, [.1]*8]),
        handoff_timing=dict(status='estimated', speed_profile='grasp_3x',
                            estimated_handoff_s=9.8))


def test_entry_timing_prior_reuses_only_winning_plan_time_not_entry_execution_or_slice():
    entry = entry_timing_fixture()
    prior = predictive.entry_intercept_timing_prior(entry, speed_profile='grasp_3x')
    assert prior['planning_guess_s'] == 4.13
    assert prior['approach_guess_s'] == 9.8
    assert prior['candidate_id'] == 6
    assert 'plan' not in prior and 'approach_joint_path' not in prior
    assert prior['execution_allowed'] is False
    assert entry['plan']['approach_joint_path'] == [[0.]*8, [.1]*8]


def test_entry_prior_reserves_future_validation_time_without_changing_approach_or_paths():
    entry = entry_timing_fixture()
    prior = predictive.entry_intercept_timing_prior(entry, speed_profile='grasp_3x',
                                                   full_validation_reserve_s=2.)
    assert prior['planning_guess_s'] == pytest.approx(6.13)
    assert prior['entry_planning_elapsed_s'] == 4.13
    assert prior['full_validation_reserve_s'] == 2.
    assert prior['approach_guess_s'] == 9.8
    assert prior['execution_allowed'] is False
    entry['plan']['elapsed_s'] = 11.5
    prior = predictive.entry_intercept_timing_prior(entry, speed_profile='grasp_3x',
                                                   full_validation_reserve_s=2.)
    assert prior['planning_guess_s'] == 12.
    assert entry['plan']['elapsed_s'] == 11.5


@pytest.mark.parametrize('bad', [-.1, 3.1, True, float('nan'), float('inf'), '2'])
def test_entry_prior_rejects_invalid_future_validation_reserve(bad):
    with pytest.raises(ValueError, match='validation reserve'):
        predictive.entry_intercept_timing_prior(entry_timing_fixture(), speed_profile='grasp_3x',
                                                full_validation_reserve_s=bad)


@pytest.mark.parametrize('fault', ['absent', 'not_found', 'not_planned', 'timing_failed',
    'other_profile', 'invalid_elapsed', 'invalid_eta', 'missing_path', 'invalid_path'])
def test_unusable_entry_timing_prior_falls_back_to_existing_seed_search(fault):
    entry = entry_timing_fixture()
    if fault == 'absent': entry = None
    elif fault == 'not_found': entry['status'] = 'search_pending'
    elif fault == 'not_planned': entry['plan']['status'] = 'search_budget'
    elif fault == 'timing_failed': entry['handoff_timing']['status'] = 'timeout'
    elif fault == 'other_profile': entry['handoff_timing']['speed_profile'] = 'grasp_2x'
    elif fault == 'invalid_elapsed': entry['plan']['elapsed_s'] = float('nan')
    elif fault == 'invalid_eta': entry['handoff_timing']['estimated_handoff_s'] = -1.
    elif fault == 'missing_path': entry['plan'].pop('approach_joint_path')
    elif fault == 'invalid_path': entry['plan']['approach_joint_path'][1][0] = float('inf')
    assert predictive.entry_intercept_timing_prior(entry, speed_profile='grasp_3x') is None


def exercise_runner_planning_loop(*, moving=True, entry=None, suffix_ok=True, recheck_ok=True,
                                  plan_statuses=(), recheck_reasons=(), speed_drift=False):
    """Execute the production planning loop with device-free transport stubs.

    Extracting its AST avoids initializing the robot, camera or hand. The
    actual loop's suffix/recheck/continue branches, not a copied algorithm,
    determine whether the new path is accepted.
    """
    import ast
    from types import ModuleType, SimpleNamespace
    path = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'
    root = ast.parse(path.read_text())
    run = next(n for n in root.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    # The planning try is nested inside the ambiguity-recovery while loop.
    # Select its direct attempt loop rather than assuming a top-level try.
    outer = next(n for n in ast.walk(run) if isinstance(n, ast.Try) and any(
        isinstance(v, ast.For) and isinstance(v.target, ast.Name) and v.target.id == 'attempt'
        for v in n.body))
    first = next(i for i, n in enumerate(outer.body) if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Tuple) and any(isinstance(x, ast.Name)
            and x.id == 'planning_guess_s' for x in t.elts) for t in n.targets))
    last = next(i for i, n in enumerate(outer.body) if isinstance(n, ast.For)
        and isinstance(n.target, ast.Name) and n.target.id == 'attempt')
    wrapper = ast.parse('def exercise():\n'
        '    motion_started = watch_motion_started = False\n'
        '    command_origin = dict(original_command=True)\n'
        '    arm = initial_arm\n'
        '    started = time.monotonic()\n').body[0]
    wrapper.body += outer.body[first:last+1]
    wrapper.body += ast.parse('return dict(status="accepted", plan=plan, intercept=intercept)').body
    failure_details = next(n for n in root.body if isinstance(n, ast.FunctionDef)
                           and n.name == 'planning_failure_details')
    speed_selection = next(n for n in run.body if isinstance(n, ast.FunctionDef)
                           and n.name == 'select_prediction_speed')
    launch_wait = next(n for n in run.body if isinstance(n, ast.FunctionDef)
                       and n.name == 'scheduled_intercept_state')
    wrapper.body.insert(0, speed_selection)
    module = ast.fix_missing_locations(ast.Module(
        body=[failure_details, launch_wait, wrapper], type_ignores=[]))
    clock = SimpleNamespace(now=100.)
    calls = []
    generated = []
    plan_statuses, recheck_reasons = iter(plan_statuses), iter(recheck_reasons)
    def read_state(stage):
        calls.append(('read', stage))
        return dict(sample_monotonic=clock.now), dict(fresh_read=len(calls))
    def wait_for_entry(**kwargs):
        calls.append(('entry_watch',))
        return dict(entry=entry, live=dict(sample_monotonic=clock.now),
                    positions=dict(fresh_entry_state=True), command_origin=dict(fresh_entry_command=True))
    class Planner:
        def __init__(self, *args, **kwargs): pass
        def plan(self, positions, command, candidates, *, plan_validator=None, entry_plan=None,
                 preferred_plan=None):
            if entry_plan is not None:
                assert entry_plan is entry['plan'] and not generated
            if preferred_plan is not None:
                assert preferred_plan is generated[-1]
            calls.append(('plan', positions.copy(), command.copy(), candidates[0]['position_m'].copy(), clock.now))
            clock.now += .4
            plan = dict(status=next(plan_statuses, 'planned'), candidate_id=1, target_position_m=[.4, .1, .815],
                        approach_joint_path=[[0.]*8, [.1]*8], feedback_approach=False)
            generated.append(plan)
            if plan['status'] == 'planned' and plan_validator is not None:
                plan['plan_validation'] = plan_validator(plan, budget_s=10.)
                if plan['plan_validation']['status'] != 'checked':
                    plan.update(status='search_exhausted', reason='test_suffix')
            return plan
    def suffix(model, plan, velocity, **kwargs):
        assert plan is generated[-1]
        calls.append(('suffix', kwargs))
        clock.now += .2
        return dict(status='checked' if suffix_ok else 'blocked', reason='test_suffix')
    def recheck(track, **kwargs):
        assert calls[-1] == ('read', 'rechecking_intercept')
        calls.append(('recheck',))
        reason = next(recheck_reasons, 'ready' if recheck_ok else 'latest_location_stale')
        return dict(ready=reason == 'ready', reason=reason)
    # Keep the real speed-selection state machine in this planning-loop
    # fixture; only robot transport and expensive geometry are replaced.
    track = ThreeFrameTrack('fixture-session', 'fixture-camera', 1. if moving else 0.,
                            horizontal_only=True, manual_direction='robot_right',
                            collect_speed_history=speed_drift)
    for seq, stamp in enumerate((99.5, 99.75, 100.), 1):
        center = [.4, .1-.01*(stamp-100.) if moving else .1, .815]
        assert track.observe(track.session, track.camera_serial, seq, stamp, center)
    recheck_count = 0
    def rechecked_state(**kwargs):
        nonlocal recheck_count
        recheck_count += 1
        if speed_drift:
            clock.now += 4.4 if recheck_count == 1 else .6
            assert track.observe(track.session, track.camera_serial, track.last_seq+1,
                clock.now, [.4, .1-.012*(clock.now-100.), .815])
        return (*read_state('rechecking_intercept'), {})
    ns = dict(np=np, time=SimpleNamespace(monotonic=lambda:clock.now), moving_intercept=moving,
        entry_mode=entry is not None, entry_intercept_timing_prior=predictive.entry_intercept_timing_prior,
        read_state=read_state, accept_latest_vision=lambda live:None, hand_preopen_ready=lambda:True,
        rechecked_state=rechecked_state,
        read_entry_state=read_state, confirmed_state=lambda **kwargs:read_state('confirming_target'),
        progress=lambda *a,**k:None, event=lambda *a,**k:None, save=lambda *a:None,
        args=SimpleNamespace(run=Path('/unused')), track=track, taught_height=True,
        prepared={}, cfg={}, ambiguity_timing_prior=None, ambiguity_recovered=False,
        static_alignment_only=False, loc_mode='network_candidate',
        localization_evidence={'position_definition':'visible_point_cloud_centroid'},
        reference_center=np.array([.4,.1,.815]),
        candidates=[dict(id=1,position_m=np.array([.4,.1,.815]),rotation=np.eye(3))],
        command_origin=dict(original_command=True), wait_for_entry=wait_for_entry,
        initial_arm=object(), model=SimpleNamespace(speed_profile='grasp_3x',speed_caps=np.ones(8),
            lower=-np.ones(8),upper=np.ones(8)), mode='coordinated',
        policy=SimpleNamespace(config=SimpleNamespace(pregrasp_height_m=.01,lift_duration_s=2.5/3.,
            moving_follow_s=1. if moving else 0.)),
        motion=dict(manual_speed_cm_s=1. if moving else 0.,manual_direction='robot_right'),
        motion_speed_scale=3., GraspStagePlanner=Planner,
        travel_height_m=.05,
        moving_handoff_estimate=lambda *a,**k:dict(status='estimated',estimated_handoff_s=7.),
        check_moving_reachability=suffix, start_decision=recheck,
        path_duration_s=lambda *a:1.,wait_without_motion=lambda reason:dict(status='waiting',reason=reason))
    exec(compile(module, str(path), 'exec'), ns)
    # This fixture isolates the original entry-prior/fallback branches and
    # intentionally has no robot kinematics. The real timing helper and its
    # successful runner integration have separate device-free tests.
    from unittest.mock import patch
    import g1_move
    guess_module = ModuleType('g1_move.conveyor_intercept_guess')
    guess_module.current_start_intercept_guess = lambda *a, **k: dict(
        status='unavailable', elapsed_s=0., reason='fixture_no_kinematics')
    with patch.dict('sys.modules', {guess_module.__name__: guess_module}), patch.object(
            g1_move, 'conveyor_intercept_guess', guess_module, create=True):
        return ns['exercise'](), calls, generated


@pytest.mark.parametrize('case,expected_plans,expected_suffixes', [
    ('prior', 1, 1), ('no_entry', 2, 1), ('invalid_prior', 2, 1), ('static', 1, 0)])
def test_runner_entry_prior_skips_only_geometry_seed_and_keeps_full_future_validation(
        case, expected_plans, expected_suffixes):
    entry = entry_timing_fixture() if case in ('prior', 'invalid_prior') else None
    if case == 'invalid_prior': entry['handoff_timing']['status'] = 'invalid'
    result, calls, plans = exercise_runner_planning_loop(moving=case!='static', entry=entry)
    assert result['status'] == 'accepted'
    assert result['plan'] is plans[-1]
    assert sum(c[0] == 'plan' for c in calls) == expected_plans
    assert sum(c[0] == 'suffix' for c in calls) == expected_suffixes
    assert sum(c[0] == 'recheck' for c in calls) == expected_plans
    if entry is not None:
        first_plan = next(c for c in calls if c[0] == 'plan')
        assert 'fresh_read' in first_plan[1], 'entry needs a new visual/state confirmation before planning'
        assert first_plan[2] == dict(fresh_entry_command=True)
        assert result['plan'] is not entry['plan']
        assert first_plan[3][1] == pytest.approx(.1-.01*(4.13+9.8) if case == 'prior' else .1)


@pytest.mark.parametrize('failure', ['suffix', 'recheck'])
def test_runner_cannot_start_with_entry_prior_if_new_future_validation_fails(failure):
    result, calls, _ = exercise_runner_planning_loop(entry=entry_timing_fixture(),
        suffix_ok=failure!='suffix', recheck_ok=failure!='recheck')
    assert result['status'] == 'waiting'
    assert sum(c[0] == 'plan' for c in calls) == (3 if failure == 'suffix' else 1)
    assert sum(c[0] == 'suffix' for c in calls) == (2 if failure == 'suffix' else 1)
    assert sum(c[0] == 'recheck' for c in calls) == 1


def test_runner_checks_added_high_follow_but_keeps_coarse_intercept_eta():
    result, calls, _ = exercise_runner_planning_loop(entry=entry_timing_fixture())
    assert result['status'] == 'accepted'
    suffix = next(c[1] for c in calls if c[0] == 'suffix')
    assert suffix['estimated_high_follow_s'] == 1.
    assert suffix['estimated_closure_delay_s'] == 9.5
    assert result['intercept']['approach_duration_s'] == 7.
    first_plan = next(c for c in calls if c[0] == 'plan')
    # High following belongs after handoff; do not anchor coarse approach at
    # the later closing position and then make the hand move backwards.
    assert first_plan[3][1] == pytest.approx(.1-.01*(4.13+9.8))


def test_runner_rechecks_speed_drift_with_an_entire_new_plan_before_accepting():
    result, calls, plans = exercise_runner_planning_loop(
        entry=entry_timing_fixture(), speed_drift=True)
    assert result['status'] == 'accepted'
    assert result['plan'] is plans[-1]
    assert sum(c[0] == 'plan' for c in calls) == 2
    assert result['intercept']['speed_source'] == 'visual_gap_recheck'
    assert result['intercept']['effective_speed_cm_s'] == pytest.approx(1.2)


@pytest.mark.parametrize('first_failure', ['search_exhausted', 'search_budget'])
def test_bad_entry_time_prior_retries_latest_geometry_then_checks_future_path(first_failure):
    entry = entry_timing_fixture()
    result, calls, generated = exercise_runner_planning_loop(entry=entry,
        plan_statuses=[first_failure, 'planned', 'planned'])
    assert result['status'] == 'accepted' and result['plan'] is generated[-1]
    plans = [c for c in calls if c[0] == 'plan']
    assert len(plans) == 3
    assert sum(c[0] == 'entry_watch' for c in calls) == 1
    assert sum(c[0] == 'suffix' for c in calls) == 1
    assert sum(c[0] == 'recheck' for c in calls) == 2
    assert 'fresh_read' in plans[1][1], 'fallback must read current state again'
    # The fallback seed is at its NEW observation time, not the stale entry
    # point or failed future point. Only the following attempt moves ahead.
    assert plans[1][3][1] == pytest.approx(.1-.01*(plans[1][4]-100.))
    assert plans[2][3][1] < .1-.01*(plans[2][4]-100.)
    assert all(plan is not entry['plan'] for plan in generated)


def test_entry_prior_fallback_does_not_extend_total_planning_attempt_budget():
    result, calls, _ = exercise_runner_planning_loop(entry=entry_timing_fixture(),
        plan_statuses=['search_exhausted', 'planned', 'planned', 'planned'],
        recheck_reasons=['ready', 'future_target_mismatch', 'future_target_mismatch'])
    assert result['status'] == 'waiting'
    assert sum(c[0] == 'plan' for c in calls) == 4
    assert sum(c[0] == 'entry_watch' for c in calls) == 1
    assert sum(c[0] == 'suffix' for c in calls) == 2


def test_entry_prior_does_not_retry_an_invalid_actual_start():
    result, calls, _ = exercise_runner_planning_loop(entry=entry_timing_fixture(),
                                                    plan_statuses=['blocked_start'])
    assert result['status'] == 'waiting'
    assert sum(c[0] == 'plan' for c in calls) == 1
    assert not any(c[0] in ('suffix', 'recheck') for c in calls)


def test_entry_prior_fallback_geometry_failure_keeps_original_failure_behavior():
    result, calls, _ = exercise_runner_planning_loop(entry=entry_timing_fixture(),
        plan_statuses=['search_exhausted', 'search_exhausted'])
    assert result['status'] == 'waiting'
    assert sum(c[0] == 'plan' for c in calls) == 2
    assert sum(c[0] == 'entry_watch' for c in calls) == 1
    assert not any(c[0] in ('suffix', 'recheck') for c in calls)


def test_grasp_control_period_keeps_feedforward_in_step_with_target_despite_computation_time():
    clock = predictive.GraspControlPeriod()
    track = ThreeFrameTrack('s', 'c', 1., manual_direction='robot_right', horizontal_only=True)
    for seq, stamp in [(1, 1.), (2, 1.2), (3, 1.4)]:
        track.observe('s', 'c', seq, stamp, [.4, .1, .815])
    locked = LockedTrajectory(track, np.zeros(3), fixed_tcp_z_m=.815)
    # A delayed entry/planning phase is excluded from the first command step.
    board_now = 1000.
    assert clock.advance(board_now) == .05
    command = locked.estimate(board_now)['tcp_m'].copy()
    # Vary read, geometry and send costs. The old post-send timestamp only
    # counted the read/sleep portion, losing most of the required belt motion.
    for read_s, cad_s, send_s in [(.02, .09, .01), (.01, .13, .02), (.02, .04, .01)]*20:
        board_now += read_s+cad_s+send_s
        command += track.velocity_m_s*clock.advance(board_now)
    np.testing.assert_allclose(command, locked.estimate(board_now)['tcp_m'], atol=1e-12)


def test_grasp_control_period_bounds_a_stall_without_carrying_it_into_later_steps():
    clock = predictive.GraspControlPeriod()
    clock.advance(100.)
    assert clock.advance(102.) == .2
    assert clock.elapsed_s == 2.
    assert clock.advance(102.05) == pytest.approx(.05)
    assert clock.advance(102.051) == .005


@pytest.mark.parametrize('sample', [100., 99., float('nan'), float('inf'), True])
def test_grasp_control_period_rejects_regressing_or_invalid_board_time(sample):
    clock = predictive.GraspControlPeriod()
    clock.advance(100.)
    with pytest.raises(ValueError):
        clock.advance(sample)
    assert clock.advance(100.05) == pytest.approx(.05)


def test_three_distinct_frames_spanning_350_ms_confirm_manual_direction():
    track = ThreeFrameTrack('camera-session', 'camera-serial', 4.)
    for seq, stamp, y in [(10, 1., .10), (12, 1.2, .108), (13, 1.4, .116)]:
        track.observe('camera-session', 'camera-serial', seq, stamp, [.4, y, .2])
    assert track.ready
    np.testing.assert_allclose(track.velocity_m_s, [0., .04, 0.], atol=1e-9)
    np.testing.assert_allclose(track.predict(3.), [.4, .18, .2], atol=1e-9)
    assert track.visual_speed_cm_s == pytest.approx(4.)


def test_invalid_or_duplicate_frame_breaks_consecutive_confirmation():
    track = ThreeFrameTrack('s', 'c', 5.)
    track.observe('s', 'c', 1, 1., [.1, 0, 0])
    track.observe('s', 'c', 2, 1.2, [.1, .01, 0])
    track.invalidate('target_missing')
    track.observe('s', 'c', 3, 1.4, [.1, .02, 0])
    assert not track.ready
    assert not track.observe('s', 'c', 3, 1.4, [.1, .02, 0])
    track.observe('s', 'c', 4, 1.6, [.1, .03, 0])
    track.observe('s', 'c', 5, 1.8, [.1, .04, 0])
    assert track.ready


def test_stationary_manual_speed_needs_no_direction_but_still_three_frames():
    track = ThreeFrameTrack('s', 'c', 0.)
    for seq, stamp in [(1, 1.), (2, 1.2), (3, 1.4)]:
        track.observe('s', 'c', seq, stamp, [.4, .1, .2])
    assert track.ready
    np.testing.assert_array_equal(track.velocity_m_s, [0., 0., 0.])


def test_no_visual_direction_does_not_guess_moving_belt_direction():
    track = ThreeFrameTrack('s', 'c', 4.)
    for seq, stamp in [(1, 1.), (2, 1.2), (3, 1.4)]:
        track.observe('s', 'c', seq, stamp, [.4, .1, .2])
    assert not track.ready
    assert track.reason == 'direction_not_observed'


@pytest.mark.parametrize('direction,velocity', [
    ('robot_left', [0., .04, 0.]), ('robot_right', [0., -.04, 0.]),
    ('robot_forward', [.04, 0., 0.]), ('robot_backward', [-.04, 0., 0.])])
def test_operator_direction_needs_three_positions_but_no_visual_displacement(direction, velocity):
    track = ThreeFrameTrack('s', 'c', 4., manual_direction=direction, horizontal_only=True)
    for seq, t in [(1, 1.), (2, 1.2)]:
        track.observe('s', 'c', seq, t, [.4, .1, .82])
    assert not track.ready
    track.observe('s', 'c', 3, 1.4, [.4, .1, .82])
    assert track.ready and track.visual_speed_cm_s == 0.
    np.testing.assert_allclose(track.velocity_m_s, velocity)
    locked = LockedTrajectory(track, [.01, -.02, 0.], fixed_tcp_z_m=.815)
    # A changed camera location/direction after lock cannot rewrite this run.
    track.invalidate('occluded')
    for seq, t, x in [(4, 1.6, .41), (5, 1.8, .40), (6, 2., .39)]:
        track.observe('s', 'c', seq, t, [x, .1, .82])
    assert track.ready
    np.testing.assert_allclose(track.velocity_m_s, velocity)
    np.testing.assert_allclose(locked.estimate(2.4)['tcp_m'],
                               np.array([.41, .08, .815])+velocity)
    assert track.snapshot()['direction_source'] == 'operator_agv'


@pytest.mark.parametrize('jump', [[.026, 0., 0.], [0., 0., .013]])
def test_fixed_direction_moving_track_reconfirms_after_cross_belt_or_height_jump(jump):
    track = ThreeFrameTrack('s', 'c', 1.5, manual_direction='robot_right',
                            horizontal_only=True)
    for seq, stamp, y in [(1, 1., .100), (2, 1.2, .097), (3, 1.4, .094)]:
        assert track.observe('s', 'c', seq, stamp, [.4, y, .8])
    assert track.ready
    new_point = np.array([.4, .0805, .8])+jump
    # The old time-scaled distance limit would admit this frame after 0.9 s.
    assert track.observe('s', 'c', 4, 2.3, new_point)
    assert not track.ready and track.reason == 'object_association_changed'
    assert len(track.samples) == 1 and track.samples[0][0] == 4
    np.testing.assert_allclose(track.samples[0][2], new_point)
    for seq, stamp, y in [(5, 2.5, .0775), (6, 2.7, .0745)]:
        assert track.observe('s', 'c', seq, stamp,
                             [new_point[0], y, new_point[2]])
    assert track.ready


def test_fixed_direction_continuity_keeps_boundary_along_belt_and_static_behavior():
    moving = ThreeFrameTrack('s', 'c', 1.5, manual_direction='robot_right',
                              horizontal_only=True)
    static = ThreeFrameTrack('s', 'c', 0., horizontal_only=True)
    for track in (moving, static):
        for seq, stamp, y in [(1, 1., .100), (2, 1.2, .097), (3, 1.4, .094)]:
            assert track.observe('s', 'c', seq, stamp, [.4, y, .8])
        assert track.ready
    # Exactly at the new component limits is continuous; the original
    # along-belt rule still accepts a sparse but plausible 0.9 s step.
    assert moving.observe('s', 'c', 4, 2.3, [.425, -.056, .812])
    assert moving.ready
    # Static mode retains its old horizontal-only association behavior.
    assert static.observe('s', 'c', 4, 2.3, [.426, .094, .813])
    assert static.ready


def test_start_rechecks_future_intercept_and_lateness():
    track = ThreeFrameTrack('s', 'c', 4.)
    for seq, stamp, x in [(1, 1., .1), (2, 1.2, .108), (3, 1.4, .116)]:
        track.observe('s', 'c', seq, stamp, [x, 0., .2])
    planned = track.predict(3.4)
    assert start_decision(track, now_s=1.8, arrival_s=3.4, planned_center_m=planned)['ready']
    late = start_decision(track, now_s=4., arrival_s=3.4, planned_center_m=planned)
    assert late['reason'] == 'arrival_time_passed'
    shifted = start_decision(track, now_s=1.8, arrival_s=3.4,
                             planned_center_m=np.asarray(planned)+[.03, 0, 0])
    assert shifted['reason'] == 'future_target_mismatch'
    assert start_decision(track, now_s=2.1, arrival_s=3.4,
                          planned_center_m=planned)['reason'] == 'latest_location_stale'


def test_start_accepts_observation_within_vision_workers_freshness_window():
    track = ThreeFrameTrack('s', 'c', 0.)
    for seq, stamp in [(1, 1.), (2, 1.2), (3, 1.4)]:
        track.observe('s', 'c', seq, stamp, [.4, .1, .2])
    assert start_decision(track, now_s=1.95, arrival_s=4.,
                          planned_center_m=[.4, .1, .2])['ready']
    assert start_decision(track, now_s=2.11, arrival_s=4.,
                          planned_center_m=[.4, .1, .2])['reason'] == 'latest_location_stale'


def test_checked_path_time_uses_slowest_joint_segment():
    assert path_duration_s([[0., 0.], [.4, .2], [.6, .5]], [.2, .5]) == pytest.approx(3.)


def test_locked_trajectory_ignores_later_camera_changes_and_preserves_manual_velocity():
    track = ThreeFrameTrack('s', 'c', 5.)
    for seq, t, y in [(1, 1., .1), (2, 1.2, .11), (3, 1.4, .12)]:
        track.observe('s', 'c', seq, t, [.4, y, .2])
    locked = LockedTrajectory(track, [.01, 0., -.02])
    track.observe('s', 'c', 4, 1.6, [.5, .4, .2])
    np.testing.assert_allclose(locked.estimate(2.)['tcp_m'], [.41, .15, .18], atol=1e-9)


def test_taught_height_remains_exact_when_latest_visual_height_changes():
    track = ThreeFrameTrack('s', 'c', 5.)
    for seq, t, y, z in [(1, 1., .1, .80), (2, 1.2, .11, .81), (3, 1.4, .12, .82)]:
        track.observe('s', 'c', seq, t, [.4, y, z])
    planned = [.4, .15, .72]
    assert not start_decision(track, now_s=1.6, arrival_s=2., planned_center_m=planned)['ready']
    decision = start_decision(track, now_s=1.6, arrival_s=2., planned_center_m=planned, horizontal_only=True)
    assert decision['ready'] and decision['error_m'] == pytest.approx(0.)
    assert decision['predicted_center_m'][2] == pytest.approx(.82), 'keep raw visual Z for diagnosis'
    assert not start_decision(track, now_s=1.6, arrival_s=2.,
        planned_center_m=[.4, .10, .82], horizontal_only=True)['ready']
    locked = LockedTrajectory(track, [.01, 0., -.02], fixed_tcp_z_m=.765)
    for timestamp, y in [(2., .15), (4., .25)]:
        np.testing.assert_allclose(locked.estimate(timestamp)['tcp_m'], [.41, y, .765])
        np.testing.assert_allclose(locked.estimate(timestamp)['velocity_m_s'], [0., .05, 0.])
    with pytest.raises(ValueError):
        LockedTrajectory(track, [0., 0., 0.], fixed_tcp_z_m=float('nan'))


def test_fixed_height_track_confirms_xy_despite_visual_z_jump():
    track = ThreeFrameTrack('s', 'c', 4., horizontal_only=True)
    for seq, t, y, z in [(1, 1., .100, .8), (2, 1.2, .108, .92), (3, 1.4, .116, .8)]:
        assert track.observe('s', 'c', seq, t, [.4, y, z])
    assert track.ready
    assert track.visual_speed_cm_s == pytest.approx(4.)
    np.testing.assert_allclose(track.velocity_m_s, [0., .04, 0.])
    assert track.samples[1][2][2] == .92, 'retain raw depth for diagnostics'
    track.observe('s', 'c', 4, 1.6, [.6, .124, .8])
    assert not track.ready and track.reason == 'object_association_changed'


def test_original_track_still_requires_three_dimensional_association():
    track = ThreeFrameTrack('s', 'c', 4.)
    for seq, t, y, z in [(1, 1., .100, .8), (2, 1.2, .108, .92), (3, 1.4, .116, .8)]:
        track.observe('s', 'c', seq, t, [.4, y, z])
    assert not track.ready and len(track.samples) == 1


def test_only_explicitly_enabled_taught_profile_is_loaded(tmp_path):
    path = tmp_path/'conveyor_taught_height.json'
    assert predictive.load_taught_height_profile(path) is None
    path.write_text('{"enabled":false}')
    assert predictive.load_taught_height_profile(path) is None
    path.write_text('{"enabled":true}')
    with pytest.raises(ValueError):
        predictive.load_taught_height_profile(path)
    path.write_text('{invalid json')
    with pytest.raises(ValueError):
        predictive.load_taught_height_profile(path)
    path.write_text('null')
    with pytest.raises(ValueError):
        predictive.load_taught_height_profile(path)


def test_existing_null_height_hold_is_not_treated_as_absent(tmp_path):
    path = tmp_path/'last_height_teach_hold.json'
    assert predictive.load_height_teach_hold(path) is None
    for content in ['null', '[]', '{broken']:
        path.write_text(content)
        with pytest.raises(ValueError):
            predictive.load_height_teach_hold(path)


def height_hold_fixture():
    from g1_move.joints import LEFT_JOINTS, WAIST_JOINTS
    names = LEFT_JOINTS + WAIST_JOINTS
    anchor = dict.fromkeys(names, 0.)
    held = {**anchor, names[0]:.12, names[3]:-.20}
    record = dict(nominal_joint_positions=anchor, control_cycle_stop_id='cycle')
    stream = dict(session_id='height-session', finished=True, completed=True,
                  joint_names=names, positions=[held[name] for name in names])
    live = dict(stream=stream, stop_status=dict(request_id='cycle'))
    sidecar = dict(source='height_teaching', preaction_anchor=anchor.copy(),
                   control_cycle_stop_id='cycle', stream_session_id='height-session', held_joint_positions=held.copy())
    return live, record, sidecar, held


def test_height_hold_origin_precedes_old_recovery_and_can_differ_from_preaction():
    live, record, sidecar, held = height_hold_fixture()
    origin = predictive.predictive_command_origin(live, record, height_hold=sidecar, recovery={'stale':True})
    assert origin == held and origin != record['nominal_joint_positions']
    assert predictive.predictive_command_origin(live, record) == record['nominal_joint_positions']


@pytest.mark.parametrize('fault', ['source', 'anchor', 'cycle', 'live_cycle', 'session', 'unfinished', 'incomplete', 'joints', 'held', 'nonfinite'])
def test_height_hold_origin_rejects_damaged_or_expired_binding(fault):
    live, record, sidecar, held = height_hold_fixture()
    if fault == 'source': sidecar['source'] = 'planning_recovery'
    elif fault == 'anchor': sidecar['preaction_anchor'] = held
    elif fault == 'cycle': sidecar['control_cycle_stop_id'] = 'old-cycle'
    elif fault == 'live_cycle': live['stop_status']['request_id'] = 'new-cycle'
    elif fault == 'session': live['stream']['session_id'] = 'another-stream'
    elif fault == 'unfinished': live['stream']['finished'] = False
    elif fault == 'incomplete': live['stream']['completed'] = False
    elif fault == 'joints': live['stream']['joint_names'] = live['stream']['joint_names'][::-1]
    elif fault == 'held': sidecar['held_joint_positions'] = record['nominal_joint_positions']
    else: live['stream']['positions'][0] = float('nan')
    with pytest.raises(RuntimeError):
        predictive.predictive_command_origin(live, record, height_hold=sidecar)


def test_camera_right_bias_shifts_planning_and_locked_tcp_without_moving_object_track():
    torso = np.eye(4)
    torso[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    camera = np.eye(4)
    camera[:3, :3] = [[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]
    original = [dict(id=6, position_m=np.array([.4, .1, .2]), rotation=np.eye(3))]
    shifted, offset = predictive.apply_camera_right_bias(original, torso, camera, .02)
    np.testing.assert_allclose(offset, [.02, 0., 0.], atol=1e-9)
    np.testing.assert_allclose(shifted[0]['position_m'], [.42, .1, .2], atol=1e-9)
    np.testing.assert_allclose(original[0]['position_m'], [.4, .1, .2], atol=1e-9)
    track = ThreeFrameTrack('s', 'c', 0.)
    for seq, stamp in [(1, 1.), (2, 1.2), (3, 1.4)]:
        track.observe('s', 'c', seq, stamp, [.4, .1, .2])
    locked = LockedTrajectory(track, shifted[0]['position_m']-track.samples[-1][2])
    np.testing.assert_allclose(locked.estimate(2.)['tcp_m'], [.42, .1, .2], atol=1e-9)


def test_grasp_bias_can_close_two_cm_above_the_previous_target():
    candidate = dict(id=1, position_m=np.array([.4, .1, .2]), rotation=np.eye(3))
    shifted, offset = predictive.apply_camera_right_bias(
        [candidate], np.eye(4), np.eye(4), .02, upward_m=.02)
    np.testing.assert_allclose(offset, [.02, 0., .02], atol=1e-9)
    np.testing.assert_allclose(shifted[0]['position_m'], [.42, .1, .22], atol=1e-9)


@pytest.mark.parametrize('torso_rotation, expected', [
    (np.eye(3), [0., .05, 0.]),
    ([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], [-.05, 0., 0.]),
    ([[1., 0., 0.], [0., .8, -.6], [0., .6, .8]], [0., .05, 0.]),
])
def test_robot_left_bias_is_horizontal_body_left_and_reaches_locked_target(torso_rotation, expected):
    torso = np.eye(4)
    torso[:3, :3] = torso_rotation
    torso[:3, 3] = [.2, -.1, .6]
    # The existing camera/right compensation has already placed this target.
    original = [dict(id=1, position_m=np.array([.42, .1, .785]), rotation=np.eye(3))]
    shifted, offset = predictive.apply_robot_left_bias(original, torso, .05)
    np.testing.assert_allclose(offset, expected, atol=1e-12)
    np.testing.assert_allclose(shifted[0]['position_m'], [.42+expected[0], .1+expected[1], .785])
    np.testing.assert_array_equal(original[0]['position_m'], [.42, .1, .785])
    track = ThreeFrameTrack('s', 'c', 0., horizontal_only=True)
    for seq, stamp in [(1, 1.), (2, 1.2), (3, 1.4)]:
        track.observe('s', 'c', seq, stamp, [.4, .1, .8])
    locked = LockedTrajectory(track, shifted[0]['position_m']-track.samples[-1][2], fixed_tcp_z_m=.785)
    np.testing.assert_allclose(locked.estimate(2.)['tcp_m'], shifted[0]['position_m'])
    np.testing.assert_array_equal(locked.estimate(2.)['center_m'], [.4, .1, .8])


def early_close_policy():
    from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
    return DynamicGraspPolicy(predictive.predictive_grasp_config())


@pytest.mark.parametrize('measured_z', [.8133, .8157, .825])
def test_direct_terminal_never_visits_old_low_point_or_rebases_up_at_close(measured_z):
    """Recorded closure heights must not cause the old 78.5 -> 81.5 cm jump."""
    from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
    policy = DynamicGraspPolicy(predictive.predictive_grasp_config(taught_height=True))
    target = dict(ready=True, tcp_m=np.array([.4, .1, .815]),
                  center_m=np.array([.4, .1, .80]), velocity_m_s=np.zeros(3))
    heights, close_times = [], []
    for index in range(18):
        now = index*.05
        # The recorded 10 mm high pose must converge inside the same 5 mm
        # band used on a moving belt before closing. Do not alter its Z goal.
        actual_z = .819 if measured_z > .820 and now >= .4 else measured_z
        action = policy.step(now, [.4, .1, actual_z], 0., target)
        heights.append(action['position_m'][2])
        if actual_z > .820:
            assert not action['close_now']
        if action['close_now']:
            close_times.append(now)
            assert heights[-1] == pytest.approx(heights[-2])
    assert len(close_times) == 1
    assert (.4 <= close_times[0] <= .55) if measured_z > .820 else close_times[0] <= .30
    assert min(heights) == pytest.approx(.815)
    assert max(heights) <= .825
    assert np.all(np.diff(heights) <= 1e-9), 'no pre-close upward compensation'
    assert heights[-1] == pytest.approx(.815), 'closure retains the planned terminal Z'


def test_direct_terminal_preserves_manual_belt_motion_then_lifts_five_cm_without_vision():
    from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
    policy = DynamicGraspPolicy(predictive.predictive_grasp_config(taught_height=True))
    velocity = np.array([0., .04, 0.])
    closed_at = None
    for index in range(50):
        now = index*.05
        target = dict(ready=True, tcp_m=np.array([.4, .1+.04*now, .815]),
                      center_m=np.array([.4, .1+.04*now, .80]), velocity_m_s=velocity)
        measured = np.array([.4, .1+.04*now, .8157])
        action = policy.step(now, measured, 0., target, closure_ready=closed_at is not None)
        if action['close_now']:
            closed_at = now
        if closed_at is not None:
            assert action['position_m'][2] == pytest.approx(.815)
            np.testing.assert_allclose(action['velocity_m_s'], velocity)
        if action['stage'] == 'lifting':
            break
    assert closed_at is not None and action['stage'] == 'lifting'
    for index in range(1, 80):
        lift_now = now+index*.05
        action = policy.step(lift_now, measured, 0., dict(ready=False))
        measured = action['position_m'].copy()
    assert action['motion_completed']
    assert action['position_m'][2] == pytest.approx(.8657)


@pytest.mark.parametrize('torso_rotation, expected_forward', [
    (np.eye(3), [.015, 0., 0.]),
    ([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], [0., .015, 0.]),
    ([[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]], [.015, 0., 0.]),
])
def test_forward_correction_adds_to_left_bias_and_reaches_locked_target(torso_rotation, expected_forward):
    torso = np.eye(4)
    torso[:3, :3] = torso_rotation
    candidate = dict(id=1, position_m=np.array([.42, .1, .785]), rotation=np.eye(3))
    left, left_offset = predictive.apply_robot_left_bias([candidate], torso, .03)
    shifted, forward_offset = predictive.apply_robot_forward_bias(left, torso, .015)
    np.testing.assert_allclose(forward_offset, expected_forward, atol=1e-12)
    expected = candidate['position_m']+left_offset+expected_forward
    np.testing.assert_allclose(shifted[0]['position_m'], expected)
    assert shifted[0]['position_m'][2] == .785
    np.testing.assert_array_equal(candidate['position_m'], [.42, .1, .785])
    np.testing.assert_array_equal(shifted[0]['rotation'], candidate['rotation'])
    track = ThreeFrameTrack('s', 'c', 0., horizontal_only=True)
    for seq, stamp in [(1, 1.), (2, 1.2), (3, 1.4)]:
        track.observe('s', 'c', seq, stamp, [.4, .1, .8])
    locked = LockedTrajectory(track, shifted[0]['position_m']-track.samples[-1][2], fixed_tcp_z_m=.785)
    np.testing.assert_allclose(locked.estimate(2.)['tcp_m'], expected)
    np.testing.assert_array_equal(locked.estimate(2.)['center_m'], [.4, .1, .8])


@pytest.mark.parametrize('height_residual', [.006, -.02])
def test_taught_xy_alignment_finishes_descent_then_closes_despite_z_residual(height_residual):
    from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
    policy = DynamicGraspPolicy(predictive.predictive_grasp_config(taught_height=True))
    target = dict(ready=True, tcp_m=np.array([.4, .1, .8196]),
                  center_m=np.array([.4, .1, .82]), velocity_m_s=np.zeros(3))
    last_command_z = .8296
    for index in range(80):
        now = index*.05
        residual = .004 if height_residual > .005 and now >= .4 else height_residual
        measured = np.array([.402, .101, last_command_z+residual])
        action = policy.step(now, measured, 0., target)
        if index == 0:
            assert not action['close_now'] and policy.stage == 'descending'
        if policy.height > 0.:
            assert not action['close_now'], 'XY alignment cannot skip the planned descent'
        if residual > .005:
            assert not action['close_now'], 'XY alignment cannot skip measured height convergence'
        if action['close_now']:
            closed_at = now
            break
        last_command_z = action['position_m'][2]
    assert action['close_now']
    assert (.4 <= closed_at <= .55) if height_residual > .005 else (.2 <= closed_at <= .30)
    assert last_command_z == pytest.approx(.8196)
    assert action['close_vertical_error_m'] == pytest.approx(residual)
    assert action['alignment_position_error_m'] < .003
    np.testing.assert_allclose(action['position_m'], [measured[0], measured[1], .8196])
    for index in range(1, 7):
        action = policy.step(closed_at+index*.05, measured, 0., target, closure_ready=True)
    assert action['stage'] == 'lifting'
    for index in range(1, 54):
        action = policy.step(closed_at+.30+index*.05, measured+[0., 0., .05], 0., dict(ready=False))
    assert action['motion_completed']
    assert action['position_m'][2] == pytest.approx(measured[2]+.05)


def test_taught_xy_alignment_still_rejects_xy_error_and_preserves_actual_lift_check():
    from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
    policy = DynamicGraspPolicy(predictive.predictive_grasp_config(taught_height=True))
    policy.stage, policy.height = 'descending', 0.
    target = dict(ready=True, tcp_m=np.array([.4, .1, .8196]),
                  center_m=np.array([.4, .1, .82]), velocity_m_s=np.zeros(3))
    for index in range(10):
        action = policy.step(index*.05, [.43, .1, .8236], 0., target)
        assert not action['close_now']
    # Correcting XY alone must not permit closure while still 10 mm high.
    for index in range(10, 14):
        action = policy.step(index*.05, [.4, .1, .8296], 0., target)
        assert not action['close_now']
    for index in range(14, 24):
        now = index*.05
        action = policy.step(now, [.4, .1, .8236], 0., target)
        if action['close_now']:
            closed_at = now
            break
    assert action['close_now']
    for index in range(1, 7):
        policy.step(closed_at+index*.05, [.4, .1, .8236], 0., target, closure_ready=True)
    for index in range(1, 70):
        action = policy.step(closed_at+.30+index*.05, [.4, .1, .8236], 0., dict(ready=False))
    assert not action['motion_completed'], 'XY-only grasp must not report an unperformed lift as complete'


@pytest.mark.parametrize('dt', [.2, .5])
def test_taught_descent_commands_final_z_before_a_slow_tick_can_close(dt):
    from g1_move.conveyor_dynamic_grasp import DynamicGraspPolicy
    policy = DynamicGraspPolicy(predictive.predictive_grasp_config(taught_height=True))
    policy.stage, policy.height = 'descending', .002
    policy.last_tick, policy.last_tcp = 0., np.array([.4, .1, .8296])
    target = dict(ready=True, tcp_m=np.array([.4, .1, .8196]),
                  center_m=np.array([.4, .1, .82]), velocity_m_s=np.zeros(3))
    action = policy.step(dt, policy.last_tcp, 0., target)
    assert policy.height == 0.
    assert action['position_m'][2] == pytest.approx(.8196)
    assert not action['close_now'], 'first submit the final Z command, even on a slow tick'
    action = policy.step(dt+.025, policy.last_tcp, 0., target)
    assert not action['close_now']
    action = policy.step(dt+.075, policy.last_tcp, 0., target)
    assert not action['close_now'], 'elapsed dwell cannot close while measured TCP is 10 mm high'
    assert action['position_m'][2] == pytest.approx(.8196)
    action = policy.step(dt+.1, [.4, .1, .8236], 0., target)
    assert not action['close_now']
    action = policy.step(dt+.15, [.4, .1, .8236], 0., target)
    assert action['close_now']


def test_shorter_taught_descent_keeps_legacy_timing_and_other_motion_limits():
    from g1_move.conveyor_dynamic_grasp import DynamicGraspConfig
    default = DynamicGraspConfig()
    taught = predictive.predictive_grasp_config(taught_height=True)
    legacy = predictive.predictive_grasp_config(taught_height=False)
    assert taught.descent_speed_m_s == .05 and taught.alignment_s == .05
    assert legacy.descent_speed_m_s == default.descent_speed_m_s == .025
    assert legacy.alignment_s == default.alignment_s == .15
    assert taught.pregrasp_height_m == .01
    assert legacy.pregrasp_height_m == default.pregrasp_height_m == .04
    assert taught.close_height_m == 0.
    assert taught.hold_position_during_close
    assert taught.hold_planned_height_during_close
    assert not legacy.hold_planned_height_during_close
    assert taught.lift_m == default.lift_m == .05
    assert taught.lift_duration_s == default.lift_duration_s
    assert taught.close_position_tolerance_m == .02


def test_predictive_close_accepts_recorded_residual_then_lifts_without_vision():
    policy = early_close_policy()
    policy.stage, policy.height = 'descending', .01
    target = dict(ready=True, tcp_m=np.array([.4, .1, .2]),
                  center_m=np.array([.4, .1, .22]), velocity_m_s=np.zeros(3))
    # Last recorded failed descent: 13.901 mm residual, above the old 10 mm gate.
    measured = target['tcp_m'] + [.006154977, -.010760015, .006291596]
    close_actions = []
    for index in range(40):
        now = index*.05
        action = policy.step(now, measured, 0., target)
        if action['close_now']:
            close_actions.append(action)
            close_time = now
            break
    assert len(close_actions) == 1
    assert close_time < 2.
    assert policy.height == pytest.approx(.01)
    np.testing.assert_allclose(action['position_m'], measured)
    for index in range(1, 6):
        action = policy.step(close_time+index*.05, measured, 0., target)
        assert action['stage'] == 'closing'
        assert not action['close_now']
        np.testing.assert_allclose(action['position_m'], measured)
    action = policy.step(close_time+.30, measured, 0., target, closure_ready=True)
    assert action['stage'] == 'lifting'
    # Camera loss after CLOSE cannot gate the 5 cm lift or require another approval.
    lifted = measured+[0., 0., .05]
    for index in range(1, 52):
        action = policy.step(close_time+.30+index*.05, lifted, 0., dict(ready=False))
    assert action['motion_completed']
    np.testing.assert_allclose(action['position_m'], lifted)
    assert not action['physical_grasp_verified']


def test_predictive_descent_stops_one_cm_above_endpoint_before_closing():
    policy = early_close_policy()
    target = dict(ready=True, tcp_m=np.array([.4, .1, .2]),
                  center_m=np.array([.4, .1, .22]), velocity_m_s=np.zeros(3))
    measured = np.array([.4, .1, .24])
    for index in range(80):
        action = policy.step(index*.05, measured, 0., target)
        assert action['position_m'][2] >= .21-1e-9
        measured = action['position_m']
        if action['close_now']:
            break
    assert action['close_now']
    assert measured[2] == pytest.approx(.21)


def test_recorded_top_contact_does_not_command_another_downward_push_when_closing():
    policy = early_close_policy()
    policy.stage, policy.height = 'descending', .01
    target = dict(ready=True, tcp_m=np.array([.4, .1, .2]),
                  center_m=np.array([.4, .1, .22]), velocity_m_s=np.zeros(3))
    # Observed fingertip contact already occurred at this pose. Tightening
    # only the height gate would keep commanding another 15 mm down.
    measured = target['tcp_m']+[-.001783719, -.008881480, .025167961]
    closed = 0
    for index in range(20):
        action = policy.step(index*.05, measured, 0., target)
        closed += bool(action['close_now'])
        if closed:
            np.testing.assert_allclose(action['position_m'], measured)
    assert closed == 1
    assert policy.stage == 'closing'


@pytest.mark.parametrize('offset,rotation_error', [
    ([.03, 0., .01], 0.),  # Too far sideways is not a closing pose.
    ([0., 0., .045], 0.),  # Still above the enclosure zone.
    ([0., 0., .01], .5),   # Wrong hand orientation.
])
def test_early_close_still_requires_nearby_aligned_hand(offset, rotation_error):
    policy = early_close_policy()
    policy.stage = 'descending'
    target = dict(ready=True, tcp_m=np.array([.4, .1, .2]),
                  center_m=np.array([.4, .1, .22]), velocity_m_s=np.zeros(3))
    for index in range(60):
        action = policy.step(index*.05, target['tcp_m']+offset, rotation_error, target)
        assert not action['close_now']
    assert policy.stage == 'descending'


def test_early_close_tracks_belt_from_measured_close_pose_without_downward_chasing():
    policy = early_close_policy()
    policy.stage, policy.height = 'descending', .01
    closed_at = None
    for index in range(20):
        now = index*.05
        point = np.array([.4+.04*now, .1, .2])
        measured = point+[.005, -.01, .015]
        target = dict(ready=True, tcp_m=point, center_m=point, velocity_m_s=np.array([.04, 0., 0.]))
        action = policy.step(now, measured, 0., target)
        if action['close_now']:
            closed_at = now
            close_position = measured.copy()
        if closed_at is not None:
            np.testing.assert_allclose(action['position_m'], close_position+[.04*(now-closed_at), 0., 0.])
            np.testing.assert_allclose(action['velocity_m_s'], [.04, 0., 0.])
    assert closed_at is not None


def test_predictive_path_rejects_a_wrist_yaw_endpoint_at_the_urdf_limit():
    names = ['left_wrist_yaw_joint', 'torso_Joint']
    lower, upper = [-1.614429558, -2.], [1.614429558, 2.]
    touching = [[0., 0.], [1.61442, 0.]]
    alternate = [[0., 0.], [1.13, 0.]]
    assert predictive.wrist_yaw_path_margin(touching, names, lower, upper) < .05
    assert predictive.wrist_yaw_path_margin(alternate, names, lower, upper) > .05


def test_planning_timeout_returns_to_preaction_without_claiming_a_grasp():
    path = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'
    spec = importlib.util.spec_from_file_location('offline_predictive_executor_contract', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.waiting_result('whole_stage_search_budget')
    assert result['status'] == 'planning_failure_recovered'
    assert result['recovery']['returned_to_preaction'] is True
    assert result['recovery']['motion_started'] is False
    assert result['control_released'] is False
    assert result['physical_grasp_verified'] is False
    held = module.waiting_result('whole_stage_search_budget', taught_hold=True)
    assert held['status'] == 'planning_waiting_taught_height'
    assert held['holding_taught_height'] is True
    assert held['recovery']['returned_to_preaction'] is False
    assert held['recovery']['motion_started'] is False
    assert held['recovery']['held_origin_verified'] is True


def test_recovery_archives_taught_hold_only_after_new_recovery_is_persisted(tmp_path):
    import json
    path = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'
    spec = importlib.util.spec_from_file_location('offline_predictive_recovery_persistence', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    held_path = tmp_path/'last_height_teach_hold.json'
    held_path.write_text('{"source":"height_teaching","stream_session_id":"old"}')
    with pytest.raises(OSError):
        module.persist_recovery_hold(tmp_path/'missing'/'recovery.json', {'stream_session_id':'new'},
                                     height_hold_path=held_path)
    assert held_path.exists(), 'failed recovery save must leave the taught-hold binding in place'
    recovery_path = tmp_path/'last_planning_recovery.json'
    saved = module.persist_recovery_hold(recovery_path, {'stream_session_id':'new'}, height_hold_path=held_path)
    assert not held_path.exists()
    archived = Path(saved['supersedes_height_teaching']['archived_path'])
    assert archived.exists() and json.loads(archived.read_text())['stream_session_id'] == 'old'
    assert json.loads(recovery_path.read_text()) == saved


def test_predictive_executor_does_not_start_without_explicit_second_step(tmp_path):
    script = Path(__file__).resolve().parents[1]/'tools/run_conveyor_predictive_grasp.py'
    outcome = subprocess.run([sys.executable, str(script), '--target', str(tmp_path/'missing'),
        '--prepared-run', str(tmp_path/'missing'), '--track', str(tmp_path/'missing'),
        '--target-motion', str(tmp_path/'missing'), '--control-mode', 'fixed',
        '--run', str(tmp_path/'result')], capture_output=True, text=True, timeout=5)
    assert outcome.returncode == 2
    assert 'explicit web second-step' in outcome.stderr
    assert not (tmp_path/'result').exists()
