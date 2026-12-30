"""Path lookahead through the original board limiter; no DDS or device I/O."""
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move.joints import LEFT_JOINTS, WAIST_JOINTS, MOTOR_INDICES
from test_conveyor_stream_bridge import backend_module


def test_lookahead_follows_slowest_signed_joint_and_keeps_zero_delta_joint():
    from g1_move.conveyor_path_progress import bounded_path_waypoint
    origin = np.array([1., -2., 3., 4.])
    waypoint = np.array([1.1, -2.2, 3., 3.6])
    command = np.array([1.03, -2.02, 99., 3.92])
    before = [value.copy() for value in (origin, waypoint, command)]
    result = bounded_path_waypoint(origin, waypoint, command)
    # Negative joint 1 has advanced .02 of its .20 travel. Its .02 allowance
    # limits the common target to 20%, even though the other joints are ahead.
    np.testing.assert_allclose(result, [1.02, -2.04, 3., 3.92])
    for value, saved in zip((origin, waypoint, command), before):
        np.testing.assert_array_equal(value, saved)


@pytest.mark.parametrize('origin,waypoint,command,expected', [
    ([0., 0.], [.1, -.2], [.1, -.2], [.1, -.2]),
    ([0., 0.], [.1, -.2], [-.1, .1], [0., 0.]),
    ([.3, -.4], [.3, -.4], [1., 2.], [.3, -.4]),
])
def test_lookahead_preserves_endpoint_and_segment_bounds(origin, waypoint, command, expected):
    from g1_move.conveyor_path_progress import bounded_path_waypoint
    np.testing.assert_allclose(bounded_path_waypoint(origin, waypoint, command), expected)


@pytest.mark.parametrize('origin,waypoint,command,lookahead', [
    ([0.], [float('nan')], [0.], .02),
    ([0.], [1.], [float('inf')], .02),
    ([float('-inf')], [1.], [0.], .02),
    ([0.], [1., 2.], [0.], .02),
    ([[0.]], [[1.]], [[0.]], .02),
    ([], [], [], .02),
    ([0.], [1.], [0.], 0.),
    ([0.], [1.], [0.], -.02),
    ([0.], [1.], [0.], float('nan')),
    ([0.], [1.], [0.], float('inf')),
    ([0.], [1.], [0.], True),
])
def test_lookahead_rejects_invalid_vectors_or_allowance(origin, waypoint, command, lookahead):
    from g1_move.conveyor_path_progress import bounded_path_waypoint
    with pytest.raises(ValueError):
        bounded_path_waypoint(origin, waypoint, command, max_lookahead_rad=lookahead)


def test_bounded_lookahead_reduces_real_writer_path_error_without_stopping_each_joint():
    from g1_move.conveyor_path_progress import bounded_path_waypoint
    # Saved trial web_grasp_20261027_114731_23b2af39/observation_0001/motion/
    # whole_stage_plan.json, approach_joint_path. Literals keep this regression
    # independent of ignored run artifacts. The last value is held waist pitch.
    origin = np.array([-.5914565277099609, 1.5207982063293457, -.8965585708618165,
        -.47354995369911196, -.027376285269856453, .29691349625587465,
        -.11595361053943634, .07588411122560501, 0.])
    waypoint = np.array([-.4207314794606767, 1.0967713157014627, -1.5041166805994077,
        -.46795409802287324, .8334034935617236, 1.2202890373929447,
        -.1445192700419854, -.43216730882012017, 0.])
    names = LEFT_JOINTS+WAIST_JOINTS
    direction = waypoint-origin
    clock = SimpleNamespace(board=100.)
    backend = backend_module(clock)

    def replay(bounded):
        initial = {MOTOR_INDICES[name]: float(value) for name, value in zip(names, origin)}
        clock.board = 100.
        session = backend.StreamSetpointSession('offline', names, initial, 100., .5, 60.,
                                                'simulation_aligned')
        maximum_error = 0.
        seq = -1
        for step in range(10000):
            clock.board = 100.+step*.002
            writer = session.step(clock.board)
            command = np.array([writer[MOTOR_INDICES[name]] for name in names])
            progress = np.clip((command-origin)@direction/(direction@direction), 0., 1.)
            maximum_error = max(maximum_error,
                float(np.max(np.abs(command-(origin+progress*direction)))))
            assert session.phase == 'tracking'
            if step % 75 == 0:  # Same 150 ms producer cycle in both replays.
                if np.max(np.abs(command-waypoint)) < 1e-5:
                    return maximum_error, step*.002, command
                target = bounded_path_waypoint(origin, waypoint, command) if bounded else waypoint
                delta = target-command
                delta *= min(1., .75*.15/max(1e-12, float(np.max(np.abs(delta)))))
                seq += 1
                session.accept(dict(seq=seq, positions=(command+delta).tolist(),
                    issued_at_monotonic=clock.board, valid_for_s=.45), clock.board)
        pytest.fail('Saved path did not reach its original endpoint within 20 seconds')

    original_error, original_elapsed, original_end = replay(False)
    bounded_error, bounded_elapsed, bounded_end = replay(True)
    assert original_error > .08  # Reproduce substantial per-axis limiter skew.
    assert bounded_error < .01
    assert bounded_error < original_error*.1
    assert original_elapsed < 5.
    assert bounded_elapsed < 10.  # Avoid the >20 s dense stop-at-every-node result.
    np.testing.assert_allclose(original_end, waypoint, atol=1e-5, rtol=0.)
    np.testing.assert_allclose(bounded_end, waypoint, atol=1e-5, rtol=0.)
