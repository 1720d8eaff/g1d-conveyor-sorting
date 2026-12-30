"""Complete raw LowState feedback in the original process/cache (Python 3.8).

No SDK, DDS, sender, authority or command history is created here.  The injected
base supplies its existing lock/event contract; one replacement callback commits
legacy and precision fields together.  Strict raw history is deliberately not
the diagnostic MotionObserver and cannot be relaxed through this interface.
"""
from collections import deque
import math
import numbers
import time
from uuid import uuid4

from .joints import MOTOR_INDICES, UPPER_JOINTS

MOTOR_SLOTS = 35
REQUIRED_STATIC_S = 3.0
RAW_DQ_LIMIT_RAD_S = 0.03
MAX_RAW_GAP_S = 0.05
MAX_SAMPLE_AGE_S = 0.1
RAW_HISTORY_CAPACITY = 4096
RAW_HISTORY_BLOCK_SIZE = 64


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        return None
    return int(value)


def _field(obj, name):
    try:
        return getattr(obj, name)
    except Exception:
        return None



def _interval_piece(sequence, stamp, positions, velocities, valid, reasons):
    q = [positions[name] for name in UPPER_JOINTS]
    dq = [None if velocities[name] is None else abs(velocities[name]) for name in UPPER_JOINTS]
    return dict(first_sequence=sequence, last_sequence=sequence, sample_count=1,
        start_monotonic=stamp, end_monotonic=stamp, q_min=list(q), q_max=list(q),
        max_abs_dq=dq, valid=valid, invalid_samples=int(not valid), reasons=set(reasons))


def _merge_interval(target, source):
    """Aggregate evidence; missing values propagate rather than hide extrema."""
    if target is None:
        return {key: list(value) if isinstance(value, list) else set(value) if isinstance(value, set) else value
                for key, value in source.items()}
    target['last_sequence'] = source['last_sequence']
    target['end_monotonic'] = source['end_monotonic']
    target['sample_count'] += source['sample_count']
    target['valid'] = target['valid'] and source['valid']
    target['invalid_samples'] += source['invalid_samples']
    target['reasons'].update(source['reasons'])
    for index in range(len(UPPER_JOINTS)):
        for key, operation in (('q_min', min), ('q_max', max), ('max_abs_dq', max)):
            left, right = target[key][index], source[key][index]
            target[key][index] = None if left is None or right is None else operation(left, right)
    return target


class _RawIntervalHistory:
    """Fixed ring plus 64-sample summaries; called only under the cache lock.

    Exactly the latest 4096 callbacks fit. At most 65 summaries are retained
    because the oldest block may be partially evicted. Queries aggregate full
    blocks and scan only the partial starting block; reads never consume data.
    """
    def __init__(self):
        self.frames = [None] * RAW_HISTORY_CAPACITY
        self.blocks = deque()
        self.last_sequence = 0
        self.first_sequence = None

    def append(self, sequence, stamp, positions, velocities, valid, reasons):
        frame = _interval_piece(sequence, stamp, positions, velocities, valid, reasons)
        self.frames[(sequence - 1) % RAW_HISTORY_CAPACITY] = frame
        if not self.blocks or self.blocks[-1]['sample_count'] == RAW_HISTORY_BLOCK_SIZE:
            self.blocks.append(_merge_interval(None, frame))
        else:
            _merge_interval(self.blocks[-1], frame)
        self.last_sequence = sequence
        self.first_sequence = max(1, sequence - RAW_HISTORY_CAPACITY + 1)
        while self.blocks and self.blocks[0]['last_sequence'] < self.first_sequence:
            self.blocks.popleft()

    def mark_invalid(self, sequence, reasons):
        # Read-time stale/clock failures attach to the actual sample. Keep all
        # raw values and sequence coverage; later recovery cannot erase them.
        if self.first_sequence is None or not self.first_sequence <= sequence <= self.last_sequence:
            return
        frame = self.frames[(sequence - 1) % RAW_HISTORY_CAPACITY]
        if frame is None or frame['first_sequence'] != sequence:
            return
        newly_invalid = frame['valid']
        frame['valid'] = False
        frame['invalid_samples'] = 1
        frame['reasons'].update(reasons)
        for block in reversed(self.blocks):
            if block['first_sequence'] <= sequence <= block['last_sequence']:
                block['valid'] = False
                block['invalid_samples'] += int(newly_invalid)
                block['reasons'].update(reasons)
                break

    def query(self, since_sequence, expected_instance, actual_instance, latest_valid):
        reasons = []
        since = _integer(since_sequence)
        if since is None or since < 1:
            reasons.append('invalid_since_sequence')
        if not isinstance(expected_instance, str) or expected_instance != actual_instance:
            reasons.append('cache_instance_mismatch')
        if self.first_sequence is None:
            reasons.append('no_raw_history')
        elif since is not None:
            if since < self.first_sequence:
                reasons.append('history_start_evicted')
            if since > self.last_sequence:
                reasons.append('since_sequence_in_future')
        aggregate = None
        if not reasons:
            for block in self.blocks:
                first = max(since, block['first_sequence'])
                last = min(self.last_sequence, block['last_sequence'])
                if first > last:
                    continue
                if first == block['first_sequence'] and last == block['last_sequence']:
                    aggregate = _merge_interval(aggregate, block)
                else:
                    for sequence in range(first, last + 1):
                        frame = self.frames[(sequence - 1) % RAW_HISTORY_CAPACITY]
                        if frame is None or frame['first_sequence'] != sequence:
                            reasons.append('history_sequence_missing')
                            break
                        aggregate = _merge_interval(aggregate, frame)
                    if reasons:
                        break
            if (aggregate is None or aggregate['first_sequence'] != since or
                    aggregate['last_sequence'] != self.last_sequence or
                    aggregate['sample_count'] != self.last_sequence - since + 1):
                reasons.append('history_discontinuity')
        complete = not reasons
        if not latest_valid:
            reasons.append('latest_feedback_invalid')
        if aggregate is not None:
            reasons.extend(sorted(aggregate['reasons']))
        numeric_complete = bool(complete and aggregate is not None and
            all(value is not None for key in ('q_min', 'q_max', 'max_abs_dq') for value in aggregate[key]))
        valid = bool(complete and numeric_complete and latest_valid and aggregate['valid'])
        result = dict(cache_instance=actual_instance,
            requested_cache_instance=expected_instance if isinstance(expected_instance, str) else None,
            requested_since_sequence=since, first_sequence=aggregate['first_sequence'] if complete else None,
            last_sequence=self.last_sequence, complete=complete, valid=valid,
            statistics_complete=numeric_complete, reasons=sorted(set(reasons)),
            sample_count=aggregate['sample_count'] if complete else 0,
            start_monotonic=aggregate['start_monotonic'] if complete else None,
            end_monotonic=aggregate['end_monotonic'] if complete else None,
            invalid_samples=aggregate['invalid_samples'] if complete else None,
            retained_first_sequence=self.first_sequence, retained_last_sequence=self.last_sequence,
            capacity=RAW_HISTORY_CAPACITY, block_size=RAW_HISTORY_BLOCK_SIZE,
            interval_semantics='inclusive_since_through_current',
            physical_stop_verified=False, execution_allowed=False, compensation_enabled=False)
        for key in ('q_min', 'q_max', 'max_abs_dq'):
            result[key] = {name: aggregate[key][index] if complete else None
                           for index, name in enumerate(UPPER_JOINTS)}
        return result


def make_precision_cache_class(base_cache_class, *, clock=time.monotonic):
    """Return a LowStateCache subclass without importing or opening any SDK.

    The base must expose _lock, _received, _q, _dq, _mode_machine, _mode_pr and
    _receive_time, as the original G1-D LowStateCache does.  ``clock`` must be
    the same monotonic domain used by the owner.  A fresh instance is required
    after a raw tick epoch restart; this cache never guesses rollover semantics.
    """
    class PrecisionFeedbackCache(base_cache_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            for name in ('_lock', '_received', '_q', '_dq', '_mode_machine',
                         '_mode_pr', '_receive_time'):
                if not hasattr(self, name):
                    raise TypeError('incompatible LowStateCache: missing ' + name)
            self._precision_clock = clock
            self._precision_instance = str(uuid4())
            self._precision_sequence = 0
            self._precision_sample = None
            self._precision_raw_history = _RawIntervalHistory()
            self._precision_receipt_high_watermark = None
            self._precision_tick_high_watermark = None
            self._precision_tick_regression_latched = False
            self._precision_since = None
            self._precision_static_samples = 0
            self._precision_static_resets = 0
            self._precision_violation_generation = 0
            self._precision_invalid_generation = 0
            self._precision_last_reset_reasons = []
            self._precision_read_invalid = set()
            self._precision_health = dict(callbacks=0, invalid_callbacks=0,
                repeated_tick_callbacks=0, tick_regression_callbacks=0,
                read_invalidations=0, last_invalid_sequence=None,
                last_invalid_reasons=[])

        def _precision_reset_locked(self, reasons, *, invalid=False):
            self._precision_since = None
            self._precision_static_samples = 0
            self._precision_static_resets += 1
            self._precision_violation_generation += 1
            self._precision_last_reset_reasons = list(reasons)
            if invalid:
                self._precision_invalid_generation += 1
                self._precision_health['last_invalid_sequence'] = self._precision_sequence
                self._precision_health['last_invalid_reasons'] = list(reasons)

        def callback(self, msg):
            # Timestamp at callback entry, before waiting for the original lock.
            # Concurrent callbacks committed out of receive order therefore fail.
            try:
                received = _finite(self._precision_clock())
            except Exception:
                received = None
            with self._lock:
                self._precision_sequence += 1
                self._precision_health['callbacks'] += 1
                self._precision_read_invalid.clear()
                reasons = []
                q, dq, flags = [None] * MOTOR_SLOTS, [None] * MOTOR_SLOTS, [None] * MOTOR_SLOTS
                motors = _field(msg, 'motor_state')
                try:
                    count = len(motors)
                except Exception:
                    count = None
                if count != MOTOR_SLOTS:
                    reasons.append('motor_slot_count_not_35')
                for i in range(MOTOR_SLOTS):
                    try:
                        motor = motors[i] if count is not None and i < count else None
                    except Exception:
                        motor = None
                    q[i] = _finite(_field(motor, 'q'))
                    dq[i] = _finite(_field(motor, 'dq'))
                    flags[i] = _integer(_field(motor, 'motorstate'))
                    if flags[i] is not None and flags[i] < 0:
                        flags[i] = None
                    if q[i] is None:
                        reasons.append('invalid_q_slot_' + str(i))
                    if dq[i] is None:
                        reasons.append('invalid_dq_slot_' + str(i))
                    if flags[i] is None:
                        reasons.append('missing_or_invalid_motorstate_slot_' + str(i))
                machine = _integer(_field(msg, 'mode_machine'))
                mode = _integer(_field(msg, 'mode_pr'))
                tick = _integer(_field(msg, 'tick'))
                if machine != 5:
                    reasons.append('mode_machine_not_5')
                if mode != 0:
                    reasons.append('mode_pr_not_0')
                if tick is None or tick < 0:
                    tick = None
                    reasons.append('missing_or_invalid_tick')
                elif self._precision_tick_high_watermark is not None:
                    if tick < self._precision_tick_high_watermark:
                        self._precision_tick_regression_latched = True
                        reasons.append('tick_regression_requires_new_cache_epoch')
                        self._precision_health['tick_regression_callbacks'] += 1
                    elif tick == self._precision_tick_high_watermark:
                        # Never deduplicate: even changed q/dq on repeated ticks
                        # must participate in strict raw checks.
                        self._precision_health['repeated_tick_callbacks'] += 1
                if tick is not None:
                    previous = self._precision_tick_high_watermark
                    self._precision_tick_high_watermark = tick if previous is None else max(previous, tick)
                if (self._precision_tick_regression_latched and
                        'tick_regression_requires_new_cache_epoch' not in reasons):
                    reasons.append('tick_regression_requires_new_cache_epoch')
                if received is None:
                    reasons.append('invalid_receive_monotonic')
                else:
                    previous = self._precision_receipt_high_watermark
                    if previous is not None:
                        dt = received - previous
                        if not math.isfinite(dt) or dt <= 0:
                            reasons.append('receive_time_not_strictly_increasing')
                        elif dt > MAX_RAW_GAP_S:
                            reasons.append('raw_receive_gap')
                    self._precision_receipt_high_watermark = received if previous is None else max(previous, received)
                positions = {n: q[i] for n, i in MOTOR_INDICES.items()}
                velocities = {n: dq[i] for n, i in MOTOR_INDICES.items()}
                motor_flags = {n: flags[i] for n, i in MOTOR_INDICES.items()}
                for name in UPPER_JOINTS:
                    if motor_flags[name] is not None and motor_flags[name] != 0:
                        reasons.append('nonzero_motorstate_' + name)
                valid = not reasons
                static_reasons = list(reasons)
                for name in UPPER_JOINTS:
                    velocity = velocities[name]
                    if velocity is not None and abs(velocity) > RAW_DQ_LIMIT_RAD_S:
                        static_reasons.append('raw_dq_exceeded_' + name)
                if static_reasons:
                    self._precision_reset_locked(static_reasons, invalid=not valid)
                else:
                    if self._precision_since is None:
                        self._precision_since = received
                    self._precision_static_samples += 1
                if not valid:
                    self._precision_health['invalid_callbacks'] += 1
                self._precision_sample = dict(sample_monotonic=received, tick=tick,
                    mode_machine=machine, mode_pr=mode, positions=positions,
                    velocities=velocities, motor_flags=motor_flags,
                    raw_slots=dict(q=q, dq=dq, motorstate=flags),
                    valid=valid, reasons=reasons, static_valid=not static_reasons,
                    static_reasons=static_reasons)
                self._precision_raw_history.append(self._precision_sequence, received,
                    positions, velocities, valid, reasons)
                # Preserve the original tuple contract atomically. A malformed
                # q/dq/mode never leaves a previously good legacy sample behind.
                legacy_complete = (count == MOTOR_SLOTS and None not in q and
                                   None not in dq and machine is not None and mode is not None and
                                   received is not None)
                self._q = list(q) if legacy_complete else []
                self._dq = list(dq) if legacy_complete else []
                self._mode_machine = machine if machine is not None else -1
                self._mode_pr = mode if mode is not None else -1
                self._receive_time = received if received is not None else 0.0
            self._received.set()

        def snapshot(self):
            # Same tuple and copies as the original; use the injected clock so
            # tests/owners cannot accidentally mix monotonic clock domains.
            with self._lock:
                try:
                    now = _finite(self._precision_clock())
                except Exception:
                    now = None
                age = math.inf if now is None else now - self._receive_time
                return (list(self._q), list(self._dq), self._mode_machine,
                        self._mode_pr, age)

        def precision_snapshot(self, now=None, *, since_sequence=None, cache_instance=None):
            with self._lock:
                try:
                    current = _finite(self._precision_clock() if now is None else now)
                except Exception:
                    current = None
                sample = self._precision_sample
                stamp = sample['sample_monotonic'] if sample else None
                age = current - stamp if current is not None and stamp is not None else None
                if age is not None and not math.isfinite(age):
                    age = None
                read_reasons = []
                if sample is None:
                    read_reasons.append('no_raw_sample')
                if current is None:
                    read_reasons.append('invalid_now_monotonic')
                elif stamp is None:
                    read_reasons.append('missing_receive_monotonic')
                elif age is None or age < 0:
                    read_reasons.append('snapshot_clock_before_receipt_or_invalid')
                elif age > MAX_SAMPLE_AGE_S:
                    read_reasons.append('stale_raw_sample')
                new_invalid = set(read_reasons) - self._precision_read_invalid
                if new_invalid:
                    self._precision_read_invalid.update(read_reasons)
                    self._precision_reset_locked(sorted(new_invalid), invalid=True)
                    self._precision_health['read_invalidations'] += 1
                    self._precision_raw_history.mark_invalid(self._precision_sequence, new_invalid)
                # A stale/future read invalidates this sample persistently. Only
                # a subsequent raw callback can begin new evidence.
                reasons = list(sample['reasons']) if sample else []
                reasons.extend(sorted(self._precision_read_invalid))
                valid = bool(sample and sample['valid'] and not self._precision_read_invalid)
                static_valid = bool(valid and sample['static_valid'])
                duration = 0.0
                if static_valid and self._precision_since is not None:
                    duration = max(0.0, stamp - self._precision_since)
                qualified = bool(static_valid and duration >= REQUIRED_STATIC_S)
                empty = {name: None for name in UPPER_JOINTS}
                result = dict(schema_version=1, source='in_process_raw_lowstate_callback',
                    cache_instance=self._precision_instance,
                    sample_sequence=self._precision_sequence,
                    sample_monotonic=stamp, now_monotonic=current, age_s=age,
                    tick=sample['tick'] if sample else None,
                    mode_machine=sample['mode_machine'] if sample else None,
                    mode_pr=sample['mode_pr'] if sample else None,
                    positions=dict(sample['positions']) if sample else dict(empty),
                    velocities=dict(sample['velocities']) if sample else dict(empty),
                    motor_flags=dict(sample['motor_flags']) if sample else dict(empty),
                    raw_slots={key: list(value) for key, value in sample['raw_slots'].items()} if sample else
                        dict(q=[None] * MOTOR_SLOTS, dq=[None] * MOTOR_SLOTS, motorstate=[None] * MOTOR_SLOTS),
                    valid=valid, reasons=reasons,
                    invalid_generation=self._precision_invalid_generation,
                    health={key: list(value) if isinstance(value, list) else value
                            for key, value in self._precision_health.items()},
                    raw_static=dict(valid=static_valid, qualified=qualified,
                        stationary_since_monotonic=self._precision_since,
                        latest_sample_monotonic=stamp, continuous_duration_s=duration,
                        samples=self._precision_static_samples,
                        required_duration_s=REQUIRED_STATIC_S,
                        velocity_limit_rad_s=RAW_DQ_LIMIT_RAD_S,
                        max_gap_s=MAX_RAW_GAP_S,
                        all16_raw_dq_verified=static_valid,
                        current_reasons=(list(sample['static_reasons']) if sample else ['no_raw_sample']) + sorted(self._precision_read_invalid),
                        violation_generation=self._precision_violation_generation,
                        reset_count=self._precision_static_resets,
                        last_reset_reasons=list(self._precision_last_reset_reasons)),
                    max_sample_age_s=MAX_SAMPLE_AGE_S,
                    command_history_verified=False, owner_epoch_verified=False,
                    physical_stop_verified=False, execution_allowed=False,
                    compensation_enabled=False)
                if since_sequence is not None or cache_instance is not None:
                    result['raw_interval'] = self._precision_raw_history.query(
                        since_sequence, cache_instance, self._precision_instance, valid)
                return result

    PrecisionFeedbackCache.__name__ = 'PrecisionFeedbackCache'
    return PrecisionFeedbackCache


# Explicit alias for the board's existing cache-class injection site.
create_precision_feedback_cache_class = make_precision_cache_class
