"""Deterministic file-only scene/execution supervision; no device or clock I/O.

Every action is a replay artifact. In particular, a simulated cancellation is
not a stop command and recorded stop evidence does not verify a physical stop.
"""
from __future__ import annotations

import copy
import math


DEFAULT_POLICY = {
    'max_observation_age_s': 1.,
    'max_observation_gap_s': 1.,
    'stop_timeout_s': 2.,
    'max_stop_evidence_age_s': 1.,
}
_BINDING_IDS = ('scene_id', 'camera_id', 'camera_transform_id', 'target_id')
_DISABLED = {'execution_allowed': False, 'physical_stop_verified': False,
             'hardware_commands_sent': 0}
_ACTIVE = ('waiting_for_observation', 'monitoring')


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _binding(value):
    if not isinstance(value, dict):
        raise ValueError('binding must be an object')
    result = {}
    for key in _BINDING_IDS:
        item = value.get(key)
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f'binding.{key} must be a nonempty string')
        result[key] = item
    matrix = value.get('T_torso_camera_used')
    if (not isinstance(matrix, (list, tuple)) or len(matrix) != 4
            or any(not isinstance(row, (list, tuple)) or len(row) != 4 for row in matrix)
            or any(type(item) not in (int, float) or not math.isfinite(item)
                   for row in matrix for item in row)):
        raise ValueError('binding.T_torso_camera_used must be finite 4x4')
    matrix = [[float(item) for item in row] for row in matrix]
    if any(abs(matrix[3][i] - (1. if i == 3 else 0.)) > 1e-7 for i in range(4)):
        raise ValueError('binding.T_torso_camera_used must be homogeneous')
    rotation = [row[:3] for row in matrix[:3]]
    for i in range(3):
        for j in range(3):
            dot = sum(rotation[k][i] * rotation[k][j] for k in range(3))
            if abs(dot - (1. if i == j else 0.)) > 1e-6:
                raise ValueError('binding.T_torso_camera_used rotation must be orthonormal')
    a, b, c = rotation
    determinant = (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
                   + a[2]*(b[0]*c[1]-b[1]*c[0]))
    if abs(determinant - 1.) > 1e-6:
        raise ValueError('binding.T_torso_camera_used rotation must be proper')
    result['T_torso_camera_used'] = matrix
    return result


def _same_binding(first, second):
    return (all(first[key] == second[key] for key in _BINDING_IDS)
            and all(abs(a-b) <= 1e-9 for first_row, second_row
                    in zip(first['T_torso_camera_used'], second['T_torso_camera_used'])
                    for a, b in zip(first_row, second_row)))


def _policy(value):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - set(DEFAULT_POLICY):
        raise ValueError('policy must contain only documented monitor settings')
    result = dict(DEFAULT_POLICY, **value)
    if any(not _number(item) or item == 0 for item in result.values()):
        raise ValueError('monitor time limits must be finite and positive')
    return result


class SceneExecutionMonitor:
    """Consume records for one simulated active plan and retain a stop latch.

    ``process`` takes its time exclusively from ``receipt_time_s``. Capture
    timestamps must already be expressed in the same recorded local monotonic
    clock; the caller must not substitute an unsynchronised sensor clock.
    """

    def __init__(self, plan, *, policy=None, provenance='synthetic'):
        if not isinstance(plan, dict) or not isinstance(plan.get('plan_id'), str) or not plan['plan_id'].strip():
            raise ValueError('plan.plan_id must be a nonempty string')
        if provenance not in ('synthetic', 'recorded'):
            raise ValueError('provenance must be synthetic or recorded')
        self.plan_id = plan['plan_id']
        self.binding = _binding(plan.get('binding'))
        self.policy = _policy(policy)
        self.provenance = provenance
        self.status = 'waiting_for_observation'
        self.now = None
        self.cancel_at = None
        self.stop_confirmed_at = None
        self.last_observation = None
        self.reobservation = None
        self.observation_sequences = {}
        self.observation_capture = None
        self.stop_sequence = None
        self.stop_capture = None
        self.reasons = []
        self.actions = []
        self.event_log = []

    def _reason(self, reason):
        if reason not in self.reasons:
            self.reasons.append(reason)

    def _action(self, kind, **fields):
        self.actions.append({'kind': kind, 'plan_id': self.plan_id,
                             'at_s': self.now, 'simulated': True, **fields, **_DISABLED})

    def _cancel(self, reason):
        self._reason(reason)
        if self.cancel_at is None and self.status in _ACTIVE:
            self.cancel_at = self.now if self.now is not None else 0.
            self._action('simulated_cancel', reason=reason)
            self.status = 'waiting_for_stop'

    def _fail(self, reason):
        self._cancel(reason)
        self.status = 'failure_latched'

    def _expired(self, event_type):
        if self.status == 'waiting_for_stop' and self.now - self.cancel_at >= self.policy['stop_timeout_s']:
            self._fail('stop_confirmation_timeout')
        if self.status in _ACTIVE:
            if self.last_observation is None:
                if event_type != 'observation':
                    self._cancel('observation_missing')
            else:
                if self.now - self.last_observation['receipt_time_s'] > self.policy['max_observation_gap_s']:
                    self._cancel('observation_gap_exceeded')
                # Expire the previous capture before consuming any new frame.
                # A late fresh arrival cannot undo an interval with no valid
                # scene evidence, even when the separate delivery gap is short.
                if self.now - self.last_observation['captured_time_s'] > self.policy['max_observation_age_s']:
                    self._cancel('observation_stale')

    def _observation(self, event):
        captured = event.get('captured_time_s')
        sequence = event.get('frame_sequence')
        reason = None
        if not _number(captured):
            reason = 'observation_capture_invalid'
        elif captured > self.now:
            reason = 'observation_capture_in_future'
        elif self.now - captured > self.policy['max_observation_age_s']:
            reason = 'observation_stale'
        elif type(sequence) is not int or sequence < 0:
            reason = 'observation_sequence_invalid'
        if reason:
            self._cancel(reason)
            return reason
        try:
            binding = _binding(event.get('binding'))
        except ValueError:
            self._cancel('observation_binding_invalid')
            return 'observation_binding_invalid'
        stream = event.get('stream_id', 'default')
        if not isinstance(stream, str) or not stream.strip():
            self._cancel('observation_stream_invalid')
            return 'observation_stream_invalid'
        source = (binding['camera_id'], stream)
        previous_sequence = self.observation_sequences.get(source)
        if previous_sequence is not None and sequence <= previous_sequence:
            self._cancel('observation_sequence_not_increasing')
            return 'observation_sequence_not_increasing'
        if self.observation_capture is not None and captured <= self.observation_capture:
            self._cancel('observation_capture_not_increasing')
            return 'observation_capture_not_increasing'
        # Sequence numbers belong to a camera/stream, while capture times share
        # the task's recorded local clock. Keep both high water marks while
        # waiting for stop so previously delivered frames cannot be reused.
        self.observation_sequences[source], self.observation_capture = sequence, captured
        comparison = event.get('comparison')
        if comparison is not None:
            try:
                reference = _binding(comparison.get('reference_binding'))
                current = _binding(comparison.get('current_binding'))
                report = comparison.get('report')
                if not _same_binding(reference, self.binding) or not _same_binding(current, binding):
                    raise ValueError('comparison source mismatch')
            except (ValueError, AttributeError):
                self._cancel('comparison_binding_invalid')
                return 'comparison_binding_invalid'
            if (type(comparison.get('current_frame_sequence')) is not int
                    or comparison['current_frame_sequence'] != sequence
                    or not _number(comparison.get('current_captured_time_s'))
                    or comparison['current_captured_time_s'] != captured):
                self._cancel('comparison_frame_mismatch')
                return 'comparison_frame_mismatch'
            if (not isinstance(report, dict) or type(report.get('old_plan_invalidated')) is not bool
                    or report.get('execution_allowed') is not False):
                self._cancel('comparison_report_invalid')
                return 'comparison_report_invalid'
            scene_changed = report['old_plan_invalidated']
            if 'scene_changed' in event and event['scene_changed'] is not scene_changed:
                self._cancel('comparison_change_conflict')
                return 'comparison_change_conflict'
        elif type(event.get('scene_changed')) is bool:
            scene_changed = event['scene_changed']
        else:
            self._cancel('scene_change_evidence_missing')
            return 'scene_change_evidence_missing'
        normalized = {'receipt_time_s': self.now, 'captured_time_s': captured,
                      'frame_sequence': sequence, 'stream_id': stream, 'binding': binding,
                      'scene_changed': scene_changed,
                      'change_evidence': 'bound_comparison' if comparison is not None else 'recorded_change_flag'}
        if self.status == 'waiting_for_stop':
            return 'observation_ignored_until_stop'
        if self.status == 'stopped_reobserve_required':
            if captured <= self.stop_confirmed_at:
                self._reason('reobservation_not_after_stop')
                return 'reobservation_not_after_stop'
            self.reobservation = normalized
            self.status = 'replan_required'
            self._action('request_replan', binding=binding)
            return 'fresh_reobservation_requires_new_plan'
        if not _same_binding(binding, self.binding):
            self._cancel('observation_binding_mismatch')
            return 'observation_binding_mismatch'
        if scene_changed:
            self._cancel('scene_changed')
            return 'scene_changed'
        self.last_observation = normalized
        self.status = 'monitoring'
        return 'observation_accepted'

    def _stop(self, event):
        if self.status != 'waiting_for_stop':
            return 'unsolicited_stop_ignored'
        captured, sequence = event.get('captured_time_s'), event.get('stop_sequence')
        if event.get('plan_id') != self.plan_id:
            reason = 'stop_plan_mismatch'
        elif not _number(captured):
            reason = 'stop_capture_invalid'
        elif captured > self.now:
            reason = 'stop_capture_in_future'
        elif captured <= self.cancel_at:
            reason = 'stop_evidence_predates_cancel'
        elif self.now - captured > self.policy['max_stop_evidence_age_s']:
            reason = 'stop_evidence_stale'
        elif type(sequence) is not int or sequence < 0:
            reason = 'stop_sequence_invalid'
        elif self.stop_sequence is not None and sequence <= self.stop_sequence:
            reason = 'stop_sequence_not_increasing'
        elif self.stop_capture is not None and captured <= self.stop_capture:
            reason = 'stop_capture_not_increasing'
        else:
            self.stop_sequence, self.stop_capture = sequence, captured
            if event.get('stopped') is not True:
                reason = 'stop_not_confirmed'
            else:
                self.stop_confirmed_at = self.now
                self.status = 'stopped_reobserve_required'
                self._action('request_reobservation')
                return 'simulated_stop_confirmed'
        self._reason(reason)
        return reason

    def _ack(self, event):
        if self.status != 'waiting_for_stop':
            return 'unsolicited_cancel_ack_ignored'
        if event.get('plan_id') != self.plan_id:
            self._reason('cancel_ack_plan_mismatch')
            return 'cancel_ack_plan_mismatch'
        if event.get('accepted') is False:
            self._fail('cancel_rejected')
            return 'cancel_rejected'
        if event.get('accepted') is not True:
            self._fail('cancel_ack_invalid')
            return 'cancel_ack_invalid'
        return 'cancel_acknowledged_stop_unconfirmed'

    def process(self, event):
        """Consume one event without reading a clock or performing any action."""
        if not isinstance(event, dict):
            raise ValueError('each monitor event must be an object')
        before, count = self.status, len(self.reasons)
        now = event.get('receipt_time_s')
        kind = event.get('type')
        if not _number(now):
            self._fail('receipt_time_invalid')
            decision = 'receipt_time_invalid'
        elif self.now is not None and now < self.now:
            self._fail('receipt_clock_not_monotonic')
            decision = 'receipt_clock_not_monotonic'
        elif any(event.get(key, 'local_monotonic_recording') != 'local_monotonic_recording'
                 for key in ('clock_source', 'captured_clock_source')):
            self.now = now
            self._fail('event_clock_source_mismatch')
            decision = 'event_clock_source_mismatch'
        else:
            self.now = now
            self._expired(kind)
            if self.status == 'failure_latched':
                decision = 'ignored_after_failure_latched'
            elif kind == 'completion' and self.cancel_at is not None:
                decision = 'completion_ignored_after_cancel'
            elif self.status in ('replan_required', 'completed_simulated'):
                decision = 'terminal_state_no_automatic_resume'
            elif kind == 'observation':
                decision = self._observation(event)
            elif kind == 'stop_evidence':
                decision = self._stop(event)
            elif kind == 'cancel_ack':
                decision = self._ack(event)
            elif kind == 'completion':
                if event.get('plan_id') != self.plan_id:
                    self._reason('completion_plan_mismatch')
                    decision = 'completion_plan_mismatch'
                elif self.status == 'monitoring':
                    self.status = 'completed_simulated'
                    decision = 'simulated_completion_accepted'
                else:
                    decision = 'completion_without_valid_observation_ignored'
            elif kind == 'tick':
                decision = 'recorded_clock_advanced'
            else:
                self._fail('event_type_invalid')
                decision = 'event_type_invalid'
        entry = {'index': len(self.event_log), 'type': kind if isinstance(kind, str) else None,
                 'receipt_time_s': now if _number(now) else None,
                 'status_before': before, 'status_after': self.status, 'decision': decision,
                 'reasons_added': self.reasons[count:]}
        self.event_log.append(entry)
        return copy.deepcopy(entry)

    def result(self):
        """Return an independent JSON-compatible report, including pending gates."""
        blockers = {
            'waiting_for_observation': ['observation_missing'],
            'waiting_for_stop': ['stop_not_confirmed'],
            'stopped_reobserve_required': ['fresh_post_stop_observation_required'],
            'replan_required': ['new_plan_required_no_automatic_resume'],
            'failure_latched': ['monitor_failure_latched'],
        }.get(self.status, [])
        return copy.deepcopy({
            'schema_version': 1, 'provenance': self.provenance,
            'evidence_level': 'offline_event_replay', 'clock_source': 'local_monotonic_recording',
            'plan_id': self.plan_id, 'binding': self.binding, 'policy': self.policy,
            'status': self.status, 'last_receipt_time_s': self.now,
            'old_plan_invalidated': self.cancel_at is not None,
            'simulated_cancel_count': int(self.cancel_at is not None),
            'simulated_stop_confirmed': self.stop_confirmed_at is not None,
            'stop_confirmation_receipt_time_s': self.stop_confirmed_at,
            'last_observation': self.last_observation, 'reobservation': self.reobservation,
            'actions': self.actions, 'event_log': self.event_log,
            'reasons': self.reasons, 'blockers': blockers,
            'hardware_connected': False, 'automatic_resume_allowed': False, **_DISABLED,
        })


def run_monitor_replay(payload):
    """Replay a validated recording. No time is inferred beyond the last event.

    Invalid recording headers raise ValueError. Invalid event evidence cancels
    or latches a failure in the report. A pending stop at end-of-file remains
    unconfirmed; include a later ``tick`` to explicitly exercise its timeout.
    """
    if not isinstance(payload, dict) or type(payload.get('schema_version')) is not int or payload['schema_version'] != 1:
        raise ValueError('monitor recording schema_version must be 1')
    if payload.get('clock_source') != 'local_monotonic_recording':
        raise ValueError('recording requires local_monotonic_recording clock_source')
    if not isinstance(payload.get('events'), list):
        raise ValueError('monitor recording events must be a list')
    monitor = SceneExecutionMonitor(payload.get('plan'), policy=payload.get('policy'),
                                    provenance=payload.get('provenance'))
    for event in payload['events']:
        monitor.process(event)
    return monitor.result()
