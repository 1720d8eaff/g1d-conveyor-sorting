"""Synthetic offline limits and states; none are hardware ratings or validation."""
import copy
import math

import pytest

from g1_move.joints import UPPER_JOINTS
from g1_move.partial_precision import PartialPrecision


LEFT = "left_shoulder_roll_joint"
RIGHT = "right_shoulder_roll_joint"


def inputs(selected=(LEFT, RIGHT)):
    commands = {n: dict(q=.1, tau=0., kp=40., kd=1., dq=0., mode=1)
                for n in UPPER_JOINTS}
    limits = {n: dict(q_lower=-2., q_upper=2., ff_cap_nm=3., ff_rate_nm_s=.2,
                     q_rate_rad_s=.01, ideal_torque_cap_nm=8., hard_speed_rad_s=.2,
                     max_tracking_error_rad=.15, command_torque_rate_nm_s=.2,
                     max_actual_excursion_rad=.05)
              for n in UPPER_JOINTS}
    return dict(commands=commands, limits=limits, selected_joints=list(selected),
                partial_delta_nm={n: -.25 if n == RIGHT else .5 for n in selected},
                context=dict(epoch=3, model_revision="synthetic-pose-v1", payload_revision="synthetic-load-v1"),
                state=dict(sample_monotonic=100., now_monotonic=100.005,
                           positions={n: .05 if n in selected else .1 for n in UPPER_JOINTS},
                           velocities=dict.fromkeys(UPPER_JOINTS, 0.)))


def step_args(controller, init, dt=.02):
    state = copy.deepcopy(init["state"])
    state["sample_monotonic"] = controller.last_sample + dt
    state["now_monotonic"] = controller.last_now + dt
    return dict(commands=controller.snapshot()["commands"], state=state,
                context=copy.deepcopy(init["context"]))


def finish_transfer(controller, init):
    for _ in range(200):
        out = controller.step(**step_args(controller, init))
        assert out["fault"] is None
        if out["phase"] == "ready_to_restore":
            return out
    pytest.fail("synthetic partial transfer did not reach its explicit endpoint")


def test_partial_transfer_preserves_support_and_does_not_restore_entire_error():
    init = inputs()
    controller = PartialPrecision(**init)
    original = controller.snapshot()
    max_ideal_delta = 0.
    for _ in range(200):
        previous = controller.snapshot()
        out = controller.step(**step_args(controller, init))
        assert out["fault"] is None
        for n in UPPER_JOINTS:
            assert out["ideal_torque_after_nm"][n] == pytest.approx(original["ideal_torque_after_nm"][n], abs=1e-12)
            max_ideal_delta = max(max_ideal_delta, abs(out["command_induced_ideal_delta_nm"][n]))
            assert abs(out["commands"][n]["q"]-previous["commands"][n]["q"]) <= .01*.02+1e-12
            assert abs(out["commands"][n]["tau"]-previous["commands"][n]["tau"]) <= .2*.02+1e-12
            if n not in (LEFT, RIGHT):
                assert out["commands"][n] == original["commands"][n]
        if out["phase"] == "ready_to_restore":
            break
    assert out["phase"] == "ready_to_restore"
    assert max_ideal_delta < 1e-12
    assert out["commands"][LEFT]["tau"] == .5  # Existing P support is 2 Nm.
    assert out["commands"][LEFT]["q"] == .1-.5/40.
    assert out["commands"][LEFT]["q"] != init["state"]["positions"][LEFT]
    assert out["commands"][RIGHT]["tau"] == -.25
    assert out["commands"][RIGHT]["q"] == .1+.25/40.
    ready_commands = out["commands"]
    for _ in range(5):
        out = controller.step(**step_args(controller, init))
        assert out["phase"] == "ready_to_restore"
        assert out["commands"] == ready_commands
    assert not out["execution_allowed"]
    assert not out["entry_history_verified"]
    assert out["required_entry_history_s"] == 3.


def test_explicit_restore_changes_ideal_torque_but_only_recovers_transferred_q():
    init = inputs()
    controller = PartialPrecision(**init)
    ready = finish_transfer(controller, init)
    start = controller.start_restore()
    assert start["phase"] == "restoring"
    assert start["commands"] == ready["commands"]
    for _ in range(200):
        previous = controller.snapshot()
        out = controller.step(**step_args(controller, init))
        assert out["fault"] is None
        for n in UPPER_JOINTS:
            assert abs(out["command_induced_ideal_delta_nm"][n]) <= .2*.02+1e-12
            assert abs(out["commands"][n]["q"]-previous["commands"][n]["q"]) <= .005*.02+1e-12
            assert out["commands"][n]["tau"] == ready["commands"][n]["tau"]
            if n in (LEFT, RIGHT):
                q0, q1 = ready["commands"][n]["q"], init["commands"][n]["q"]
                assert min(q0, q1) <= out["commands"][n]["q"] <= max(q0, q1)
            else:
                assert out["commands"][n] == init["commands"][n]
        if out["phase"] == "restored":
            break
    assert out["phase"] == "restored"
    assert out["restore_command_completed"]
    assert out["restore_ideal_delta_from_partial_endpoint_nm"] == pytest.approx({LEFT: .5, RIGHT: -.25})
    for n in (LEFT, RIGHT):
        assert out["commands"][n]["q"] == init["commands"][n]["q"]
        # Fixed synthetic measured state did not physically improve or move.
        assert out["commands"][n]["q"]-init["state"]["positions"][n] == pytest.approx(.05)
    for flag in ("execution_allowed", "torque_compensation_enabled", "integral_enabled",
                 "full_gravity_compensation_enabled", "measured_arrival_verified",
                 "real_robot_precision_verified", "physical_stop_verified"):
        assert out[flag] is False
    stable = controller.step(**step_args(controller, init))
    assert stable["commands"] == out["commands"]


def test_partial_endpoint_with_existing_tau_does_not_add_full_support():
    init = inputs((LEFT,))
    init["commands"][LEFT]["tau"] = .3
    controller = PartialPrecision(**init)
    ready = finish_transfer(controller, init)
    assert ready["commands"][LEFT]["tau"] == .8
    assert ready["commands"][LEFT]["q"] == .1-(.8-.3)/40.
    controller.start_restore()
    out = controller.step(**step_args(controller, init))
    assert out["fault"] is None
    assert out["commands"][LEFT]["tau"] == .8


def test_position_rate_can_be_tighter_than_torque_rate_on_each_axis():
    init = inputs()
    init["limits"][LEFT]["q_rate_rad_s"] = .001
    controller = PartialPrecision(**init)
    out = controller.step(**step_args(controller, init))
    assert out["commands"][LEFT]["q"] == pytest.approx(.1-.001*.02)
    assert out["commands"][LEFT]["tau"] == pytest.approx(40.*.001*.02)
    assert out["commands"][RIGHT]["tau"] == pytest.approx(-.2*.02)


def test_last_axis_restore_limit_failure_discards_every_proposed_axis():
    init = inputs()
    init["partial_delta_nm"][RIGHT] = .5
    init["limits"][RIGHT]["ideal_torque_cap_nm"] = 2.005
    controller = PartialPrecision(**init)
    finish_transfer(controller, init)
    controller.start_restore()
    before = controller.step(**step_args(controller, init))
    assert before["fault"] is None
    assert before["ideal_torque_after_nm"][RIGHT] == pytest.approx(2.004)
    out = controller.step(**step_args(controller, init))
    assert RIGHT in out["fault"] and "ideal" in out["fault"]
    assert out["commands"] == before["commands"]
    assert out["command_revision"] == before["command_revision"]
    assert out["ideal_torque_after_nm"] == before["ideal_torque_after_nm"]
    assert controller.step(**step_args(controller, init)) == out


@pytest.mark.parametrize("field,value", [("epoch", 4), ("model_revision", "new-model"),
                                         ("payload_revision", "grasped-object")])
def test_context_change_rejects_without_partial_commit(field, value):
    init = inputs()
    controller = PartialPrecision(**init)
    before = controller.step(**step_args(controller, init))
    args = step_args(controller, init)
    args["context"][field] = value
    out = controller.step(**args)
    assert "revision" in out["fault"]
    assert out["commands"] == before["commands"]


@pytest.mark.parametrize("field,value", [("q", .11), ("tau", .1), ("kp", 41.), ("kd", 2.),
                                         ("dq", .001), ("mode", 2), ("mode", True)])
def test_external_full_command_change_is_rejected(field, value):
    init = inputs()
    controller = PartialPrecision(**init)
    args = step_args(controller, init)
    args["commands"][UPPER_JOINTS[0]][field] = value
    out = controller.step(**args)
    assert out["fault"]
    assert out["commands"] == init["commands"]
    assert out["command_revision"] == 0


@pytest.mark.parametrize("failure", ["old", "future", "duplicate", "reverse_now", "long_dt", "nan_time"])
def test_state_age_identity_and_step_bounds(failure):
    init = inputs()
    controller = PartialPrecision(**init)
    args = step_args(controller, init)
    if failure == "old": args["state"]["sample_monotonic"] = 99.9
    if failure == "future": args["state"]["sample_monotonic"] = 101.
    if failure == "duplicate": args["state"]["sample_monotonic"] = 100.
    if failure == "reverse_now": args["state"].update(sample_monotonic=100.001, now_monotonic=100.002)
    if failure == "long_dt": args["state"].update(sample_monotonic=100.2, now_monotonic=100.205)
    if failure == "nan_time": args["state"]["now_monotonic"] = math.nan
    out = controller.step(**args)
    assert out["fault"]
    assert out["commands"] == init["commands"]


@pytest.mark.parametrize("failure", ["raw_speed", "excursion", "missing_axis", "extra_axis",
                                     "nan_q", "bool_dq", "model_bound", "tracking_error"])
def test_all_sixteen_axis_state_guards(failure):
    init = inputs()
    if failure == "tracking_error": init["limits"][UPPER_JOINTS[0]]["max_tracking_error_rad"] = .005
    controller = PartialPrecision(**init)
    args = step_args(controller, init)
    other = UPPER_JOINTS[0]
    if failure == "raw_speed": args["state"]["velocities"][other] = .03001
    if failure == "excursion": args["state"]["positions"][other] += .05001
    if failure == "missing_axis": args["state"]["positions"].pop(other)
    if failure == "extra_axis": args["state"]["velocities"]["not-a-joint"] = 0.
    if failure == "nan_q": args["state"]["positions"][other] = math.nan
    if failure == "bool_dq": args["state"]["velocities"][other] = False
    if failure == "model_bound": args["state"]["positions"][other] = 2.1
    if failure == "tracking_error": args["state"]["positions"][other] += .01
    out = controller.step(**args)
    assert out["fault"]
    assert out["commands"] == init["commands"]


def test_ready_still_requires_stationary_speed_restore_uses_explicit_motion_bound():
    init = inputs((LEFT,))
    controller = PartialPrecision(**init)
    finish_transfer(controller, init)
    ready_args = step_args(controller, init)
    ready_args["state"]["velocities"][LEFT] = .031
    rejected = copy.deepcopy(controller).step(**ready_args)
    assert "speed" in rejected["fault"]
    controller.start_restore()
    allowed = controller.step(**ready_args)
    assert allowed["fault"] is None
    fast_args = step_args(controller, init)
    fast_args["state"]["velocities"][LEFT] = .20001
    rejected = controller.step(**fast_args)
    assert "speed" in rejected["fault"]
    assert rejected["commands"] == allowed["commands"]


@pytest.mark.parametrize("failure", ["endpoint_ff", "endpoint_q", "initial_tracking", "initial_ideal",
                                     "missing_limits", "missing_delta", "extra_delta", "zero_delta",
                                     "nan_delta", "bool_delta", "loose_speed", "loose_tracking",
                                     "nonzero_dq", "nan_limit", "zero_rate", "extra_field"])
def test_invalid_initial_inputs_and_endpoint_are_rejected(failure):
    init = inputs()
    if failure == "endpoint_ff": init["partial_delta_nm"][LEFT] = 3.1
    if failure == "endpoint_q": init["limits"][LEFT]["q_lower"] = .095; init["state"]["positions"][LEFT] = .1
    if failure == "initial_tracking": init["limits"][LEFT]["max_tracking_error_rad"] = .01
    if failure == "initial_ideal": init["limits"][LEFT]["ideal_torque_cap_nm"] = .5
    if failure == "missing_limits": init["limits"][RIGHT].pop("command_torque_rate_nm_s")
    if failure == "missing_delta": init["partial_delta_nm"].pop(RIGHT)
    if failure == "extra_delta": init["partial_delta_nm"][UPPER_JOINTS[0]] = .1
    if failure == "zero_delta": init["partial_delta_nm"][RIGHT] = 0.
    if failure == "nan_delta": init["partial_delta_nm"][RIGHT] = math.nan
    if failure == "bool_delta": init["partial_delta_nm"][RIGHT] = True
    if failure == "loose_speed": init["limits"][RIGHT]["hard_speed_rad_s"] = .2501
    if failure == "loose_tracking": init["limits"][RIGHT]["max_tracking_error_rad"] = .1501
    if failure == "nonzero_dq": init["commands"][UPPER_JOINTS[0]]["dq"] = .001
    if failure == "nan_limit": init["limits"][RIGHT]["max_actual_excursion_rad"] = math.nan
    if failure == "zero_rate": init["limits"][RIGHT]["command_torque_rate_nm_s"] = 0.
    if failure == "extra_field": init["limits"][RIGHT]["gravity"] = math.nan
    with pytest.raises(ValueError): PartialPrecision(**init)


@pytest.mark.parametrize("phase", ["partial_transfer", "ready_to_restore", "restoring"])
def test_cancel_keeps_atomic_support_and_never_restarts(phase):
    init = inputs()
    controller = PartialPrecision(**init)
    controller.step(**step_args(controller, init))
    if phase != "partial_transfer": finish_transfer(controller, init)
    if phase == "restoring": controller.start_restore(); controller.step(**step_args(controller, init))
    before = controller.snapshot()
    out = controller.cancel("operator requested offline stop")
    assert out["phase"] == "cancelled"
    assert out["commands"] == before["commands"]
    assert out["commands"][LEFT]["tau"] > 0.
    assert controller.start_restore() == out
    assert controller.step(**step_args(controller, init)) == out
    assert not out["physical_stop_verified"]


def test_premature_restore_latches_instead_of_auto_finishing_transfer():
    init = inputs()
    controller = PartialPrecision(**init)
    out = controller.start_restore()
    assert out["phase"] == "faulted"
    assert out["commands"] == init["commands"]
    assert controller.step(**step_args(controller, init)) == out


def test_single_axis_and_all_axes_with_deeply_detached_inputs_and_outputs():
    for selected in ((LEFT,), UPPER_JOINTS):
        init = inputs(selected)
        controller = PartialPrecision(**init)
        out = controller.step(**step_args(controller, init))
        assert out["fault"] is None
        assert sum(c["tau"] != 0. for c in out["commands"].values()) == len(selected)
        before = controller.snapshot()
        init["commands"][LEFT]["kp"] = 1.
        init["limits"][LEFT]["ff_cap_nm"] = 9000.
        out["commands"][LEFT]["tau"] = 9000.
        out["partial_end_commands"][LEFT]["q"] = 9000.
        out["stage_events"][0]["phase"] = "tampered"
        assert controller.snapshot() == before


def prepared_refresh_pair(selected=(LEFT, RIGHT), delta=None):
    init = inputs(selected)
    if delta is not None:
        init['partial_delta_nm'] = {n: delta if n == LEFT else -delta for n in selected}
    accepted = PartialPrecision(**init)
    candidate = copy.deepcopy(accepted)
    args = step_args(accepted, init, dt=.01)
    out = candidate.step(**args)
    assert out['fault'] is None
    state = copy.deepcopy(args['state'])
    state['sample_monotonic'] += .02
    state['now_monotonic'] += .02
    return init, accepted, candidate, state


def test_refresh_reuses_real_elapsed_budget_with_opposite_axes_and_no_accepted_mutation():
    init, accepted, candidate, state = prepared_refresh_pair()
    original = copy.deepcopy(accepted.__dict__)
    prepared = candidate.snapshot()
    state['positions'][LEFT] += .0001
    state['velocities'][LEFT] = .02
    phase = candidate.refresh_transfer_budget(accepted=accepted, commands=accepted.commands,
                                              state=state, context=init['context'])
    assert phase == 'partial_transfer'
    assert candidate.commands[LEFT]['tau'] == pytest.approx(.006)
    assert candidate.commands[RIGHT]['tau'] == pytest.approx(-.006)
    assert candidate.commands[LEFT]['tau'] > prepared['commands'][LEFT]['tau']
    assert accepted.snapshot()['commands'] == original['commands']
    assert accepted.revision == original['revision'] and accepted.last_now == original['last_now']
    for n in accepted.selected:
        assert accepted.transfers[n].__dict__ == original['transfers'][n].__dict__
    for n in UPPER_JOINTS:
        assert candidate.command_induced_delta[n] == pytest.approx(0., abs=1e-12)
        if n not in accepted.selected: assert candidate.commands[n] == accepted.commands[n]
    assert candidate.last_sample == state['sample_monotonic']
    assert candidate.last_now == state['now_monotonic']
    assert candidate.revision == accepted.revision+1


def test_refresh_clamps_only_to_existing_partial_endpoint_without_requesting_restore():
    init, accepted, candidate, state = prepared_refresh_pair(delta=.003)
    assert candidate.phase == 'partial_transfer'
    candidate.refresh_transfer_budget(accepted=accepted, commands=accepted.commands,
                                      state=state, context=init['context'])
    assert candidate.phase == 'ready_to_restore'
    for n in accepted.selected: assert candidate.commands[n] == accepted.partial_end_commands[n]
    assert candidate.stage_events[-1]['phase'] == 'ready_to_restore'
    assert 'accepted_monotonic' not in candidate.stage_events[-1]  # Still a proposal.
    assert not candidate.snapshot()['execution_allowed']


@pytest.mark.parametrize('fault', ['sample_regressed', 'clock_regressed', 'max_dt', 'stale',
                                  'speed', 'position', 'external_command', 'context', 'endpoint'])
def test_refresh_rejection_is_atomic_for_candidate_and_accepted_controller(fault):
    init, accepted, candidate, state = prepared_refresh_pair()
    context = copy.deepcopy(init['context'])
    commands = copy.deepcopy(accepted.commands)
    if fault == 'sample_regressed': state['sample_monotonic'] = accepted.last_sample
    elif fault == 'clock_regressed': state['now_monotonic'] = candidate.last_now-.001
    elif fault == 'max_dt':
        state['now_monotonic'] = accepted.last_now+.101
        state['sample_monotonic'] = state['now_monotonic']-.001
    elif fault == 'stale': state['now_monotonic'] = state['sample_monotonic']+.101
    elif fault == 'speed': state['velocities'][RIGHT] = .031
    elif fault == 'position': state['positions'][RIGHT] = 2.01
    elif fault == 'external_command': commands[UPPER_JOINTS[-1]]['q'] += .001
    elif fault == 'context': context['payload_revision'] = 'changed'
    else: candidate.partial_targets[RIGHT] = -.4
    before = copy.deepcopy(candidate.__dict__)
    accepted_before = copy.deepcopy(accepted.__dict__)
    with pytest.raises(ValueError):
        candidate.refresh_transfer_budget(accepted=accepted, commands=commands,
                                          state=state, context=context)
    for obj, previous in ((candidate, before), (accepted, accepted_before)):
        transfers = obj.__dict__['transfers']
        assert {n: t.__dict__ for n, t in transfers.items()} == {
            n: t.__dict__ for n, t in previous['transfers'].items()}
        assert {k: v for k, v in obj.__dict__.items() if k != 'transfers'} == {
            k: v for k, v in previous.items() if k != 'transfers'}


def test_refresh_cannot_restart_A_from_restoration_or_mutate_the_accepted_object():
    init, accepted, candidate, state = prepared_refresh_pair()
    with pytest.raises(ValueError, match='detached'):
        accepted.refresh_transfer_budget(accepted=accepted, commands=accepted.commands,
                                         state=state, context=init['context'])
    finish_transfer(accepted, init)
    accepted.start_restore()
    original = accepted.snapshot()
    with pytest.raises(ValueError, match='prepared A'):
        candidate.refresh_transfer_budget(accepted=accepted, commands=accepted.commands,
                                          state=state, context=init['context'])
    assert accepted.snapshot() == original
