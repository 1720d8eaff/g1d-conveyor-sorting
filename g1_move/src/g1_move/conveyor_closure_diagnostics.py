"""Read-only explanation of the existing closure gate; never motion authority."""
import copy
import math


def _finite(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def make_closure_gate_sample(*, time_s, position_error_m, orientation_error_deg,
                             control_relative_speed_m_s, gate, start_ready,
                             requested_close, rearming, relative_speed_source,
                             observation_capture_time_s=None, control_source=None):
    """Copy the inputs and outcome of an already performed gate check.

    The caller still owns all decisions. In particular, this helper must not
    advance/reset the gate or replace its result with recomputed predicates.
    """
    sample = dict(sample_time_s=_finite(time_s),
                  position_error_m=_finite(position_error_m),
                  orientation_error_deg=_finite(orientation_error_deg),
                  control_relative_speed_m_s=_finite(control_relative_speed_m_s),
                  position_threshold_m=_finite(gate['position_threshold_m']),
                  orientation_threshold_deg=_finite(gate['orientation_threshold_deg']),
                  control_relative_speed_threshold_m_s=_finite(gate['relative_speed_threshold_m_s']),
                  continuous_alignment_s=_finite(gate['continuous_gate_time_s']),
                  alignment_hold_s=_finite(gate['alignment_hold_s']),
                  gate_passed=bool(gate['gate_passed']), start_ready=bool(start_ready),
                  requested_close=bool(requested_close), gate_evaluated=not rearming,
                  relative_speed_source=relative_speed_source, control_source=control_source,
                  observation_capture_time_s=_finite(observation_capture_time_s),
                  diagnostic_only=True, execution_allowed=False)
    unmet = []
    for value, threshold, reason in (
            ('position_error_m', 'position_threshold_m', 'position_error'),
            ('orientation_error_deg', 'orientation_threshold_deg', 'orientation_error'),
            ('control_relative_speed_m_s', 'control_relative_speed_threshold_m_s', 'control_relative_speed')):
        if sample[value] is None or sample[threshold] is None:
            unmet.append('invalid_'+reason)
        elif sample[value] > sample[threshold]:
            unmet.append(reason)
    elapsed, required = sample['continuous_alignment_s'], sample['alignment_hold_s']
    if elapsed is None or required is None or elapsed+1e-10 < required:
        unmet.append('alignment_duration')
    if rearming:
        unmet.append('reopening_before_retry')
    sample['unmet_reasons'] = unmet
    return sample


def closure_gate_view(sample, *, now_s, status, stage, approved, captured, closed=False):
    """Retain last values while marking a stopped/lost-sensor sample historical."""
    if sample is None:
        return None
    result = copy.deepcopy(sample)
    stamp = result['sample_time_s']
    age = None if stamp is None or _finite(now_s) is None else float(now_s)-stamp
    current = bool(age is not None and abs(age) <= 1e-9 and status == 'running'
                   and stage in ('tracking', 'closing') and approved and not captured and not closed)
    reason = (None if current else 'closed' if closed else 'captured' if captured else
              status if status != 'running' else 'approval_required' if not approved else
              stage if stage not in ('tracking', 'closing') else 'no_check_this_step')
    result.update(age_s=None if age is None else max(0., age), current_sample=current,
                  historical=not current, history_reason=reason)
    return result
