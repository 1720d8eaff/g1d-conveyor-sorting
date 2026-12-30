"""Pure hand-action timing; no robot I/O, contact claim, or joint-angle mapping.

Legacy RH56H1 command endpoints are provenance. The 0.5 s close and 0.25 s
closed hold are simulation assumptions. MuJoCo joint angles are supplied by
the articulated model independently of these device-domain integers.
"""
from copy import deepcopy
import json
import math
from numbers import Real
from pathlib import Path


class HandAction:
    """Advance a visible close/reopen schedule using elapsed simulation time.

    A caller pauses by not calling :meth:`advance`. Capture must follow a
    completed close and hold; once accepted it latches until :meth:`reset`.
    Merely reaching ``ready_to_capture`` does not assert object contact.
    """

    _EPSILON = 1e-12

    def __init__(self):
        profile_path = Path(__file__).resolve().parents[2] / 'config/conveyor_legacy_hand.json'
        profile = json.loads(profile_path.read_text())
        timing = profile['simulation_timing']
        self._close_duration_s = float(timing['close_duration_s'])
        self._hold_duration_s = float(timing['closed_hold_duration_s'])
        self._reopen_duration_s = float(timing['reopen_duration_s'])
        self._open_width_m = float(profile['commands']['PREOPEN']['target_width_m'])
        self._closed_width_m = float(profile['commands']['CLOSE']['target_width_m'])
        self._legacy_command = {
            'profile': profile['profile'],
            'source': profile['source'],
            'profile_path': str(profile_path),
            'angle_unit': profile['angle_unit'],
            'channel_order': profile['channel_order'],
            'controlled_finger_ids': profile['controlled_finger_ids'],
            'unchanged_finger_ids': profile['unchanged_finger_ids'],
            'null_means': profile['null_means'],
            'preopen_target': profile['commands']['PREOPEN']['six_channel_values'],
            'close_target': profile['commands']['CLOSE']['six_channel_values'],
            'hardware_command_sent': False,
            'measured_device_state': False,
            'model_joint_angles': False,
        }
        self.reset()

    def reset(self) -> dict:
        """Restore preopen, including the capture latch and every timer."""
        self._close_fraction = 0.0
        self._hold_elapsed_s = 0.0
        self._captured = False
        self._phase = 'open'
        return self.snapshot()

    def _ready(self) -> bool:
        return (self._close_fraction == 1.0 and
                self._hold_elapsed_s + self._EPSILON >= self._hold_duration_s)

    def advance(self, dt, closing_allowed: bool, captured: bool = False) -> dict:
        """Integrate one valid interval; reject invalid requests atomically.

        ``captured=True`` acknowledges an external geometric capture only
        after readiness. It cannot force an unclosed hand to jump shut.
        """
        if isinstance(dt, bool) or not isinstance(dt, Real):
            raise TypeError('dt must be a finite positive number of seconds')
        try:
            seconds = float(dt)
        except OverflowError as error:
            raise ValueError('dt must be finite') from error
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('dt must be finite and greater than zero')
        if type(closing_allowed) is not bool or type(captured) is not bool:
            raise TypeError('closing_allowed and captured must be bool values')
        if captured and not (self._captured or self._ready()):
            raise ValueError('capture requires a completed close and hold')

        if captured or self._captured:
            self._captured = True
            self._phase = 'held'
        elif closing_allowed:
            until_closed = (1.0 - self._close_fraction) * self._close_duration_s
            if seconds + self._EPSILON >= until_closed:
                self._close_fraction = 1.0
                remaining = max(0.0, seconds - until_closed)
                if remaining < self._EPSILON:
                    remaining = 0.0
                self._hold_elapsed_s = min(self._hold_duration_s,
                                           self._hold_elapsed_s + remaining)
                if self._hold_elapsed_s + self._EPSILON >= self._hold_duration_s:
                    self._hold_elapsed_s = self._hold_duration_s
                self._phase = 'holding'
            else:
                self._close_fraction += seconds / self._close_duration_s
                self._hold_elapsed_s = 0.0
                self._phase = 'closing'
        else:
            self._hold_elapsed_s = 0.0
            self._close_fraction = max(0.0, self._close_fraction - seconds / self._reopen_duration_s)
            if self._close_fraction < self._EPSILON:
                self._close_fraction = 0.0
            self._phase = 'reopening' if self._close_fraction > 0.0 else 'open'
        return self.snapshot()

    def snapshot(self) -> dict:
        """Read detached JSON-compatible state, without advancing any timer."""
        return {
            'close_fraction': self._close_fraction,
            'target_width_m': self._open_width_m + self._close_fraction *
                              (self._closed_width_m - self._open_width_m),
            'phase': self._phase,
            'hold_elapsed_s': self._hold_elapsed_s,
            'ready_to_capture': self._ready(),
            'timing_source': 'simulation_assumption',
            'close_duration_s': self._close_duration_s,
            'closed_hold_duration_s': self._hold_duration_s,
            'legacy_command': deepcopy(self._legacy_command),
        }
