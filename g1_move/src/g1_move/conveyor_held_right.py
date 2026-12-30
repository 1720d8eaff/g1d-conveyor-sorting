"""Narrow, history-backed allowance for passive right-shoulder sag in sorting.

The right arm is not a commanded stream joint. Only a slow, locally stable
right-shoulder roll excursion is considered here; the original preaction
reference remains the absolute bound. This has no effect on grasp approach.
"""

from collections import deque
import math


RIGHT_ROLL = 'right_shoulder_roll_joint'
SORTING_ROLL_LIMIT_RAD = .016
SORTING_ROLL_WINDOW_S = .5
SORTING_ROLL_MIN_SPAN_S = .4
SORTING_ROLL_MAX_RANGE_RAD = .0015


class SortingRightRollWindow:
    def __init__(self):
        self._samples = deque()
        self.confirmed = False

    def observe(self, live, frozen):
        stamp = live.get('sample_monotonic')
        positions = live.get('positions') or {}
        value = positions.get(RIGHT_ROLL)
        baseline = frozen.get(RIGHT_ROLL)
        if (type(stamp) not in (int, float) or not math.isfinite(stamp)
                or type(value) not in (int, float) or not math.isfinite(value)
                or type(baseline) not in (int, float) or not math.isfinite(baseline)):
            raise ValueError('分拣右肩稳定性检查缺少新鲜有限位置和时间戳')
        if self._samples and stamp < self._samples[-1][0]:
            self.confirmed = False
            raise ValueError('分拣右肩稳定性检查收到倒退的反馈')
        if self._samples and stamp == self._samples[-1][0]:
            if value != self._samples[-1][1]:
                raise ValueError('分拣右肩同一反馈时间戳对应不同位置')
            return abs(value-baseline)
        self._samples.append((stamp, value))
        while self._samples and stamp-self._samples[0][0] > SORTING_ROLL_WINDOW_S:
            self._samples.popleft()
        return abs(value-baseline)

    def is_stable(self, live, frozen):
        """Called after observe; never substitutes for the normal live check."""
        deviation = abs(live['positions'][RIGHT_ROLL]-frozen[RIGHT_ROLL])
        if deviation > SORTING_ROLL_LIMIT_RAD:
            return False
        if len(self._samples) < 2 or self._samples[-1][0]-self._samples[0][0] < SORTING_ROLL_MIN_SPAN_S:
            return False
        values = [value for _, value in self._samples]
        return (max(values)-min(values) <= SORTING_ROLL_MAX_RANGE_RAD
                and all(abs(value-frozen[RIGHT_ROLL]) <= SORTING_ROLL_LIMIT_RAD for value in values))
