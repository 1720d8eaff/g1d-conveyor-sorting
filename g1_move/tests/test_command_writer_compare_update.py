"""Writer transaction tests use the existing fake backend/publisher, never DDS."""
import copy
import math
import threading

import pytest

from g1_move.joints import MOTOR_INDICES, UPPER_JOINTS
from test_command_writer import make_writer


LEFT = "left_shoulder_roll_joint"
RIGHT = "right_shoulder_roll_joint"


def proposal(snapshot, selected=(LEFT, RIGHT), q=.1, tau=.2):
    commands = copy.deepcopy(snapshot["commands"])
    for name in selected:
        commands[name].update(q=q, tau=tau)
    return commands


def commit(writer, snapshot, commands=None, selected=(LEFT, RIGHT)):
    return writer.compare_and_update_joint_commands(
        expected_snapshot=snapshot, commands=commands or proposal(snapshot, selected),
        selected_joints=list(selected))


def test_read_is_complete_detached_and_does_not_publish_or_advance_generation():
    writer, publisher, _ = make_writer()
    first = writer.get_joint_command_snapshot()
    assert set(first) == {"writer_instance", "generation", "commands"}
    assert first["writer_instance"]
    assert first["generation"] == 0
    assert list(first["commands"]) == UPPER_JOINTS
    assert all(set(c) == {"q", "tau", "kp", "kd", "dq", "mode"} for c in first["commands"].values())
    assert writer.get_joint_command_snapshot() == first
    first["commands"][LEFT]["q"] = 9.
    assert writer.get_joint_command_snapshot()["commands"][LEFT]["q"] == 0.
    assert not publisher.frames and not writer.is_running()


def test_selected_atomic_commit_preserves_inactive_gains_and_old_frame():
    writer, publisher, _ = make_writer()
    before = writer.get_joint_command_snapshot()
    old_frame = writer._send_snapshot
    old_saved = copy.deepcopy(old_frame)
    after = commit(writer, before)
    assert after["writer_instance"] == before["writer_instance"]
    assert after["generation"] == before["generation"]+1
    assert after["commands"] == proposal(before)
    assert old_frame == old_saved
    assert writer._send_snapshot is not old_frame
    for name in UPPER_JOINTS:
        motor = writer._cmd.motor_cmd[MOTOR_INDICES[name]]
        assert motor.q == after["commands"][name]["q"]
        assert motor.tau == after["commands"][name]["tau"]
        assert motor.kp == before["commands"][name]["kp"]
        assert motor.kd == before["commands"][name]["kd"]
        assert motor.dq == before["commands"][name]["dq"]
        assert motor.mode == before["commands"][name]["mode"]
        if name not in (LEFT, RIGHT):
            assert after["commands"][name] == before["commands"][name]
    assert not publisher.frames
    after["commands"][LEFT]["tau"] = 9.
    assert writer.get_joint_command_snapshot()["commands"][LEFT]["tau"] == .2


@pytest.mark.parametrize("method", ["targets", "shoulder", "joint_commands", "compare_update"])
def test_every_real_update_advances_generation_and_noop_does_not(method):
    writer, _, _ = make_writer()
    def update(q):
        if method == "targets": writer.update_targets({16: q})
        elif method == "shoulder": writer.update_shoulder_command(q, 0., expected_kp=40., expected_kd=1.)
        elif method == "joint_commands":
            writer.update_joint_commands({16: dict(q=q, tau=0., expected_kp=40., expected_kd=1.)})
        else:
            snapshot = writer.get_joint_command_snapshot()
            commit(writer, snapshot, proposal(snapshot, (LEFT,), q=q, tau=0.), (LEFT,))
    for expected_generation, q in ((0, 0.), (1, .1), (1, .1), (2, 0.)):
        old_frame = writer._send_snapshot
        old_generation = writer.get_joint_command_snapshot()["generation"]
        update(q)
        assert writer.get_joint_command_snapshot()["generation"] == expected_generation
        if expected_generation == old_generation:
            assert writer._send_snapshot is old_frame


@pytest.mark.parametrize("method", ["targets", "shoulder", "joint_commands"])
def test_legacy_change_and_reversal_cannot_reuse_an_aba_snapshot(method):
    writer, _, _ = make_writer()
    snapshot = writer.get_joint_command_snapshot()
    for q in (.1, 0.):
        if method == "targets": writer.update_targets({16: q})
        if method == "shoulder": writer.update_shoulder_command(q, 0., expected_kp=40., expected_kd=1.)
        if method == "joint_commands":
            writer.update_joint_commands({16: dict(q=q, tau=0., expected_kp=40., expected_kd=1.)})
    current = writer.get_joint_command_snapshot()
    assert current["commands"] == snapshot["commands"]
    assert current["generation"] == 2
    with pytest.raises(ValueError, match="generation"):
        commit(writer, snapshot)
    assert writer.get_joint_command_snapshot() == current


def test_tau_only_update_and_multiple_joint_transaction_advance_once_each():
    writer, _, _ = make_writer()
    writer.update_shoulder_command(0., .1, expected_kp=40., expected_kd=1.)
    assert writer.get_joint_command_snapshot()["generation"] == 1
    writer.update_joint_commands({MOTOR_INDICES[n]: dict(q=.1, tau=.2, expected_kp=40., expected_kd=1.)
                                  for n in UPPER_JOINTS})
    assert writer.get_joint_command_snapshot()["generation"] == 2
    writer.update_targets({MOTOR_INDICES[n]: .2 for n in UPPER_JOINTS})
    assert writer.get_joint_command_snapshot()["generation"] == 3


def test_restart_identity_rejects_old_snapshot_even_with_matching_commands_and_generation():
    old_writer, _, _ = make_writer()
    new_writer, _, _ = make_writer()
    old = old_writer.get_joint_command_snapshot()
    current = new_writer.get_joint_command_snapshot()
    assert old["commands"] == current["commands"] and old["generation"] == current["generation"]
    assert old["writer_instance"] != current["writer_instance"]
    with pytest.raises(ValueError, match="instance"):
        commit(new_writer, old)
    assert new_writer.get_joint_command_snapshot() == current


@pytest.mark.parametrize("bad", [math.nan, math.inf, True, "not-a-number", None])
def test_invalid_later_legacy_target_cannot_partially_mutate_or_fork_snapshot(bad):
    writer, _, _ = make_writer()
    before = writer.get_joint_command_snapshot()
    old_frame = writer._send_snapshot
    with pytest.raises(ValueError): writer.update_targets({15: .1, 16: bad})
    assert writer.get_joint_command_snapshot() == before
    assert writer.get_targets()[15] == 0.
    assert writer._send_snapshot is old_frame
    assert commit(writer, before)["generation"] == 1


@pytest.mark.parametrize("bad_index", [-1, 13, 29, 35, True, 16.])
def test_invalid_later_legacy_index_rejects_entire_target_group(bad_index):
    writer, _, _ = make_writer()
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError): writer.update_targets({15: .1, bad_index: .2})
    assert writer.get_joint_command_snapshot() == before
    assert writer.get_targets()[15] == 0.


@pytest.mark.parametrize("joint", [LEFT, UPPER_JOINTS[0]])
@pytest.mark.parametrize("field,value", [("kp", 41.), ("kd", 2.), ("dq", .01), ("mode", 0), ("mode", True)])
def test_selected_or_inactive_gains_mode_and_velocity_cannot_change(joint, field, value):
    writer, _, _ = make_writer()
    before = writer.get_joint_command_snapshot()
    candidate = proposal(before)
    candidate[joint][field] = value
    with pytest.raises(ValueError): commit(writer, before, candidate)
    assert writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize("field", ["q", "tau"])
def test_inactive_axis_cannot_change(field):
    writer, _, _ = make_writer()
    before = writer.get_joint_command_snapshot()
    candidate = proposal(before)
    candidate[UPPER_JOINTS[0]][field] = .1
    with pytest.raises(ValueError, match="inactive"):
        commit(writer, before, candidate)
    assert writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize("bad", ["missing_axis", "extra_axis", "missing_field", "extra_field",
                                 "nan", "bool", "missing_snapshot_axis", "modified_expected",
                                 "boolean_generation", "extra_snapshot_field"])
def test_complete_proposal_and_expected_snapshot_validate_before_any_write(bad):
    writer, _, _ = make_writer()
    before = writer.get_joint_command_snapshot()
    expected = copy.deepcopy(before)
    candidate = proposal(before, UPPER_JOINTS)
    last = UPPER_JOINTS[-1]
    if bad == "missing_axis": candidate.pop(last)
    if bad == "extra_axis": candidate["not-a-joint"] = copy.deepcopy(candidate[last])
    if bad == "missing_field": candidate[last].pop("tau")
    if bad == "extra_field": candidate[last]["integral"] = 0.
    if bad == "nan": candidate[last]["tau"] = math.nan
    if bad == "bool": candidate[last]["q"] = True
    if bad == "missing_snapshot_axis": expected["commands"].pop(last)
    if bad == "modified_expected": expected["commands"][last]["q"] = .1
    if bad == "boolean_generation": expected["generation"] = False
    if bad == "extra_snapshot_field": expected["force"] = True
    with pytest.raises(ValueError): commit(writer, expected, candidate, UPPER_JOINTS)
    assert writer.get_joint_command_snapshot() == before
    assert all(q == 0. for q in writer.get_targets().values())


@pytest.mark.parametrize("selected", [[], [LEFT, LEFT], ["not-a-joint"], [True], {LEFT}])
def test_selected_subset_must_be_explicit_unique_and_known(selected):
    writer, _, _ = make_writer()
    before = writer.get_joint_command_snapshot()
    with pytest.raises(ValueError):
        writer.compare_and_update_joint_commands(expected_snapshot=before, commands=proposal(before),
                                                 selected_joints=selected)
    assert writer.get_joint_command_snapshot() == before


@pytest.mark.parametrize("field,value", [("q", .1), ("tau", .1), ("kp", 41.), ("kd", 2.),
                                         ("dq", .01), ("mode", 0)])
def test_untracked_private_mutation_is_detected_instead_of_publishing_divergent_command(field, value):
    writer, _, _ = make_writer()
    before = writer.get_joint_command_snapshot()
    setattr(writer._cmd.motor_cmd[16], field, value)  # Simulated misuse outside supported APIs.
    with pytest.raises(ValueError): commit(writer, before)
    assert writer.get_joint_command_snapshot() == before
    assert getattr(writer._cmd.motor_cmd[16], field) == value  # Rejection does not silently repair it.


def test_two_racing_compare_updates_commit_exactly_one_complete_group():
    writer, _, _ = make_writer()
    before = writer.get_joint_command_snapshot()
    barrier = threading.Barrier(3)
    accepted, rejected = [], []
    def worker(q):
        candidate = proposal(before, UPPER_JOINTS, q=q, tau=q)
        barrier.wait(timeout=1.)
        try:
            accepted.append(commit(writer, before, candidate, UPPER_JOINTS))
        except ValueError as exc:
            rejected.append(str(exc))
    threads = [threading.Thread(target=worker, args=(q,)) for q in (.1, .2)]
    for thread in threads: thread.start()
    barrier.wait(timeout=1.)
    for thread in threads:
        thread.join(1.)
        assert not thread.is_alive()
    assert len(accepted) == len(rejected) == 1
    assert "generation" in rejected[0]
    final = writer.get_joint_command_snapshot()
    assert final == accepted[0]
    assert final["generation"] == 1
    assert len({(c["q"], c["tau"]) for c in final["commands"].values()}) == 1


def test_readers_never_observe_partial_multi_axis_commit():
    writer, _, _ = make_writer()
    barrier = threading.Barrier(2)
    finished = threading.Event()
    failures = []
    def update():
        try:
            barrier.wait(timeout=1.)
            for i in range(1, 51):
                before = writer.get_joint_command_snapshot()
                commit(writer, before, proposal(before, UPPER_JOINTS, q=i/1000., tau=i/1000.), UPPER_JOINTS)
        except BaseException as exc:
            failures.append(exc)
        finally:
            finished.set()
    thread = threading.Thread(target=update)
    thread.start()
    barrier.wait(timeout=1.)
    while not finished.is_set():
        snapshot = writer.get_joint_command_snapshot()
        assert len({(c["q"], c["tau"]) for c in snapshot["commands"].values()}) == 1
        assert all(c["q"] == snapshot["generation"]/1000. for c in snapshot["commands"].values())
    thread.join(1.)
    assert not thread.is_alive() and not failures
    assert writer.get_joint_command_snapshot()["generation"] == 50


def test_blocked_publish_does_not_block_cas_and_inflight_full_frame_is_unchanged():
    writer, publisher, _ = make_writer()
    publisher.block = True
    done, errors = threading.Event(), []
    try:
        writer.start()
        assert publisher.entered.wait(1.)
        in_flight = publisher.frames[0]
        saved = copy.deepcopy(in_flight)
        def update():
            try:
                snapshot = writer.get_joint_command_snapshot()
                commit(writer, snapshot, proposal(snapshot, UPPER_JOINTS), UPPER_JOINTS)
            except BaseException as exc:
                errors.append(exc)
            finally:
                done.set()
        thread = threading.Thread(target=update)
        thread.start()
        assert done.wait(.2), "transport blocked the command transaction"
        thread.join(1.)
        assert not errors and not thread.is_alive()
        assert in_flight == saved
        assert writer.get_joint_command_snapshot()["generation"] == 1
    finally:
        publisher.release.set()
        assert writer.stop()
