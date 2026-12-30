"""Offline OMPL checks; explicitly build the native bridge before running."""
import math
import time

import pytest

from g1_move.conveyor_ompl import LIBRARY_PATH, connect


@pytest.fixture(autouse=True)
def built_bridge():
    if not LIBRARY_PATH.is_file():
        pytest.skip('Run python tools/build_conveyor_ompl.py explicitly to test installed OMPL')


def test_rrtconnect_routes_around_obstacle_that_blocks_direct_interpolation():
    start, goal = [-.8, 0.], [.8, 0.]
    def valid(q):
        return not (-.15 <= q[0] <= .15 and -.55 <= q[1] <= .55)
    assert not valid([0., 0.])  # The direct connection is obstructed.
    result = connect(start, goal, [-1., -1.], [1., 1.], valid, timeout_s=2.)
    assert result['status'] == 'exact', result
    path = result['path']
    assert path[0] == start and path[-1] == goal
    assert all(valid(q) for q in path)
    assert max(abs(q[1]) for q in path) > .55
    for a, b in zip(path, path[1:]):
        assert max(abs(x-y) for x, y in zip(a, b)) <= .02+1e-12
        # Also inspect finer samples of the returned obstacle-bypass route.
        assert all(valid([x+(y-x)*i/10 for x, y in zip(a, b)]) for i in range(11))
    assert result['validity_checks'] > 2 and not result['timed_out']


def test_disconnected_space_returns_no_path_including_approximate_solutions():
    result = connect([-.8, 0.], [.8, 0.], [-1., -1.], [1., 1.],
                     lambda q: abs(q[0]) > .15, timeout_s=.03)
    assert result['status'] == 'no_solution'
    assert result['path'] == [] and result['timed_out']


def test_validity_callback_exception_propagates_from_inside_search():
    calls = []
    failure = LookupError('CAD scene no longer available')
    def valid(q):
        calls.append(q)
        if len(calls) == 5:
            raise failure
        return True
    with pytest.raises(LookupError) as caught:
        connect([-.8, 0.], [.8, 0.], [-1., -1.], [1., 1.], valid)
    assert caught.value is failure
    assert len(calls) == 5


def test_callback_cancellation_is_not_converted_to_no_solution():
    def cancelled(_q):
        raise KeyboardInterrupt('cancel planning')
    with pytest.raises(KeyboardInterrupt, match='cancel planning'):
        connect([0.], [.1], [-1.], [1.], cancelled)


def test_timeout_includes_slow_validity_check_and_never_returns_late_success():
    def slow(_q):
        time.sleep(.025)
        return True
    result = connect([0.], [.1], [-1.], [1.], slow, timeout_s=.01)
    assert result['status'] == 'no_solution' and result['timed_out']
    assert result['path'] == [] and result['elapsed_s'] >= .025


def test_invalid_endpoint_does_not_produce_a_partial_path():
    result = connect([0.], [.8], [-1.], [1.], lambda q: q[0] < .5)
    assert result['status'] == 'no_solution' and not result['timed_out']
    assert result['path'] == [] and 'Start or goal' in result['message']


@pytest.mark.parametrize('options', [dict(start=[math.nan]), dict(goal=[2.]),
                                     dict(max_joint_step=.03), dict(timeout_s=0)])
def test_invalid_input_is_rejected_before_callback(options):
    def unexpected(_q):
        pytest.fail('Invalid arguments must not call the CAD checker')
    kwargs = dict(start=[0.], goal=[.8], lower=[-1.], upper=[1.], is_valid=unexpected)
    kwargs.update(options)
    with pytest.raises(ValueError):
        connect(**kwargs)
