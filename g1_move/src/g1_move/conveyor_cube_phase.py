"""One bounded along-belt adjustment from fresh cube centers above the belt."""
from collections import deque
import math
from statistics import median

import numpy as np

from .conveyor_cube_localization import CUBE_MODE
from .conveyor_online_visual import LockedVisualCorrection, observe_latest_locked_frame


_MIN_LEAD_M_BY_COLOR = {'yellow': .006, 'green': .004}


class CubePhaseAlignment:
    """Compare observations to the original lock, then hold one constant advance."""

    def __init__(self, locked, *, session, camera_serial, board_clock_id, object_color, locked_seq=-1):
        if not isinstance(board_clock_id, str) or not board_clock_id:
            raise ValueError('The locked board clock is required')
        if not isinstance(object_color, str) or object_color not in _MIN_LEAD_M_BY_COLOR:
            raise ValueError('Cube phase alignment requires a locked yellow or green object')
        self._clock_id = board_clock_id
        self._object_color = object_color
        self._min_lead_m = _MIN_LEAD_M_BY_COLOR[object_color]
        self._visual = LockedVisualCorrection(
            session=session, camera_serial=camera_serial, locked_seq=locked_seq,
            locked_center_agv_m=locked.center_m, locked_velocity_agv_m_s=locked.velocity_m_s,
            locked_source_board_s=locked.origin_s, localization_mode=CUBE_MODE)
        self._last_seq = locked_seq
        self._window = deque()
        self.applied_m = 0.
        self.decision = None

    def consider(self, packet, live, model, mount):
        """Called only at the high approach. Return evidence once, at acceptance."""
        if self.decision is not None:
            return None
        meta = packet.get('metadata') if isinstance(packet, dict) else None
        if (not isinstance(meta, dict) or meta.get('source_session') != self._visual.session
                or meta.get('camera_serial') != self._visual.camera_serial
                or meta.get('board_clock_id', self._clock_id) != self._clock_id
                or not isinstance(live, dict) or live.get('feedback_fresh') is not True
                or live.get('board_clock_id') != self._clock_id):
            self._window.clear()
            return None
        seq = meta.get('seq')
        if type(seq) is not int or seq < 0:
            self._window.clear()
            return None
        if seq <= self._last_seq:
            return None
        now, stamp = live.get('sample_monotonic'), meta.get('board_received_monotonic_s')
        if any(type(t) not in (float, int) or not math.isfinite(t) for t in (now, stamp)):
            self._window.clear()
            return None
        if stamp > now:
            return None  # The corresponding board feedback may arrive on the next poll.
        self._last_seq = seq
        measurement = packet.get('measurement')
        if (now-stamp > .45 or not isinstance(measurement, dict)
                or measurement.get('object_color') != self._object_color):
            self._window.clear()
            return None
        obs = observe_latest_locked_frame(packet, live=live, model=model, mount=mount,
                                          correction=self._visual)
        if not obs['accepted']:
            self._window.clear()
            return None
        along, cross = obs['raw_along_residual_m'], obs['raw_cross_residual_m']
        if not self._min_lead_m <= along <= .020 or abs(cross) > .012:
            self._window.clear()
            return None

        self._window.append((seq, stamp, along))
        while stamp-self._window[0][1] > .8:
            self._window.popleft()
        residuals = [row[2] for row in self._window]
        if (len(residuals) < 3 or stamp-self._window[0][1] < .2-1e-9
                or max(residuals)-min(residuals) > .004):
            return None
        self.applied_m = min(.008, median(residuals))
        self.decision = dict(applied_m=self.applied_m, seqs=[row[0] for row in self._window],
            residuals_m=residuals, source_board_s=stamp, applied_at_board_s=now,
            source_span_s=stamp-self._window[0][1], latest_frame_age_s=now-stamp,
            direction_agv_xy=self._visual.direction.tolist(), object_color=self._object_color,
            time_semantics='board_receipt_not_exposure')
        return self.decision

    def corrected_target(self, target):
        if not self.applied_m:
            return target
        result = dict(target)
        result['position_source'] = 'locked_trajectory_with_cube_phase_advance'
        offset = self._visual.direction*self.applied_m
        for key in ('center_m', 'tcp_m'):
            point = np.array(target[key], dtype=float, copy=True)
            point[:2] += offset
            result[key] = point
        return result
