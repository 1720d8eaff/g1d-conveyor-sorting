"""Short read-only history of the RGB-D frames already consumed by the display.

Only the audit thread asks for shape evidence. A request never fetches a frame,
changes the latest measurement, or reuses an image for a different identity.
"""
from collections import deque
import math
import threading
import time


class ShapeFrameHistory:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._frames = deque()
        self._bytes = 0
        self._changed = threading.Condition()

    def remember(self, frame, packet):
        # Frame arrays belong to this decoded observation and are never mutated.
        # Keep references only, excluding the encoded display and sampled cloud.
        size = frame['color_bgr'].nbytes + frame['depth_raw'].nbytes
        item = (frame, packet['measurement'], packet['observed_local_monotonic_s'], size)
        with self._changed:
            self._frames.append(item)
            self._bytes += size
            while len(self._frames) > 24 or self._bytes > 64 * 1024 * 1024:
                self._bytes -= self._frames.popleft()[3]
            self._changed.notify_all()

    def clear(self):
        with self._changed:
            self._frames.clear()
            self._bytes = 0
            self._changed.notify_all()

    def read(self, query):
        from .conveyor_cube_shape import classify_cube_frame

        seq = query['seq']
        requested = query['missing_seqs']
        ready_at = query['ready_at']
        if (type(seq) is not int or not isinstance(requested, list) or len(requested) > 3
                or any(type(n) is not int or n > seq for n in requested)
                or not math.isfinite(ready_at) or ready_at > self.clock()):
            raise ValueError('invalid_shape_history_request')
        deadline = ready_at + .5
        # Only a background audit may wait here. At most one fresh frame can
        # count, and both its receipt and its visual observation must be timely.
        with self._changed:
            while query['include_next'] and self.clock() < deadline:
                if self._frames and self._frames[-1][0]['metadata']['host_received_monotonic_s'] >= ready_at:
                    break
                self._changed.wait(max(0., deadline - self.clock()))
            frames = list(self._frames)
        result = dict(status='cache_only', by_seq={})
        identity_keys = ('source_session', 'camera_serial', 'host_clock_id')
        previous_center = query.get('center')
        previous_stamp = query.get('reference_stamp')
        if query['include_next'] and (previous_stamp is None or not frames
                or frames[0][0]['metadata']['host_received_monotonic_s'] > previous_stamp):
            return dict(status='window_evidence_unavailable', by_seq={})
        matched = False
        for frame, observation, published, _size in frames:
            meta = frame['metadata']
            n, stamp = meta['seq'], meta['host_received_monotonic_s']
            same_source = all(meta.get(k) == query.get(k) for k in identity_keys)
            same_target = (same_source and observation.get('status') == 'ready'
                           and observation.get('object_color') == query['object_color']
                           and observation.get('recognition_roi') == query['recognition_roi']
                           and observation.get('supported_object_count') == 1)
            if n in requested and same_target:
                result['by_seq'][str(n)] = classify_cube_frame(observation, frame)
            if not query['include_next'] or previous_stamp is None or stamp < previous_stamp:
                continue
            if not same_source or not same_target:
                result['status'] = 'target_continuity_unverified'
                return result
            if n < seq:
                continue
            # Same colour by itself cannot link two different objects. Follow
            # the single visible component continuously from the original frame.
            center = observation.get('target_camera_m')
            if (not previous_center or not center or stamp - previous_stamp > .7
                    or math.dist(previous_center, center) > .5 * query['width_m']):
                result['status'] = 'target_continuity_unverified'
                return result
            previous_center, previous_stamp = center, stamp
            if n <= seq or stamp < ready_at:
                continue
            if stamp <= deadline and published <= deadline:
                result['extra'] = dict(**{k: meta[k] for k in identity_keys}, seq=n,
                    host_received_monotonic_s=stamp, object_color=observation['object_color'],
                    observed_local_monotonic_s=published,
                    shape=classify_cube_frame(observation, frame))
                result['status'] = 'extra_frame'
                return result
            matched = True
            break
        if query['include_next']:
            # No proof of continuous observation means missing audit evidence,
            # including a stopped stream or an evicted history.
            result['status'] = 'window_elapsed' if matched else 'window_evidence_unavailable'
        return result
