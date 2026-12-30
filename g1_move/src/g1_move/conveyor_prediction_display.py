"""Read-only long-horizon visualization; never an executable grasp target.

The execution model retains its own horizon/uncertainty limits. This adapter
reuses its fitted motion and covariance solely to show conditional projections.
``T_fixed_display`` maps display/torso coordinates into the fixed tracking frame.
"""
import math

import numpy as np

from .conveyor_target_motion import manual_direction_vector


DISPLAY_HORIZONS_S = (1, 3, 5, 8)


def build_display_predictions(history, *, now_s, T_fixed_display, source_seq=None,
                              source_sample_id=None):
    result = dict(frame_id='torso_link', source_seq=source_seq,
                  source_sample_id=source_sample_id, display_only=True,
                  execution_allowed=False, target_kind='object_center',
                  time_reference='board_now', model='constant_velocity_assumption',
                  uncertainty_scope='model_assumed_not_calibrated', reason=None,
                  points=[dict(horizon_s=h, position_m=None, uncertainty_m=None,
                               status='unavailable', reason=None) for h in DISPLAY_HORIZONS_S])

    def unavailable(reason):
        result['reason'] = reason
        for point in result['points']:
            point['reason'] = reason
        return result

    try:
        now = float(now_s)
        transform = np.asarray(T_fixed_display, dtype=float)
        if isinstance(now_s, bool) or not math.isfinite(now):
            return unavailable('invalid_current_timestamp')
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7)
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-6)):
            return unavailable('invalid_display_transform')
    except (TypeError, ValueError):
        return unavailable('invalid_display_input')
    latest = history.last_observed_timestamp_s
    if latest is None:
        return unavailable('no_reliable_observations')
    age = now-latest
    result.update(source_age_s=age, query_timestamp_s=now, last_observed_timestamp_s=latest)
    if age < -1e-6:
        return unavailable('current_time_precedes_observation')
    if age > 1.:
        return unavailable('stale_observation')
    # These read-only numerical primitives are shared with execution predict().
    # Do not change its config, append synthetic observations, or call observe().
    fit, reason = history._fit()
    if fit is None:
        return unavailable(reason)
    for point in result['points']:
        estimate, covariance = history._estimate(fit, max(0., age)+point['horizon_s'])
        position = transform[:3, :3].T @ (estimate-transform[:3, 3])
        radius = math.sqrt(max(0., float(np.linalg.eigvalsh(covariance)[-1]))
                           * history.config.position_chi2_99)
        point.update(position_m=position.tolist(), uncertainty_m=radius, status='ok',
                     reason='conditional_extrapolation_not_measurement',
                     target_timestamp_s=now+point['horizon_s'])
    return result


def build_motion_preview(history, *, now_s, T_fixed_display, source_seq=None,
                         source_sample_id=None, source_session=None):
    """Independent read-only numeric card; cloud overlays still require identity."""
    forecasts = build_display_predictions(history, now_s=now_s, T_fixed_display=T_fixed_display,
        source_seq=source_seq, source_sample_id=source_sample_id)
    settings = getattr(history, 'motion_settings', {'mode': 'vision', 'manual_speed_cm_s': None})
    age = forecasts.get('source_age_s')
    current = type(age) in (float, int) and math.isfinite(age) and 0 <= age <= 1.
    out = dict(source_session=source_session, sample_id=source_sample_id, source_seq=source_seq,
        frame_id='torso_link', receive_age_s=age, current=current,
        visual_speed_cm_s=None, prediction_speed_cm_s=None, velocity_source=settings['mode'],
        manual_speed_cm_s=settings['manual_speed_cm_s'], direction_status='waiting',
        direction_vector=None, reason=forecasts['reason'], display_predictions=forecasts,
        display_only=True, execution_allowed=False, time_semantics='board_receipt_not_exposure')
    if 'manual_direction' in settings:
        out.update(manual_direction=settings['manual_direction'], direction_reference_frame='AGV_link')
    if not current or forecasts['reason'] in ('invalid_display_input', 'invalid_display_transform'):
        return out
    visual_fit, reason = (history.visual_fit() if hasattr(history, 'visual_fit') else history._fit())
    visual = np.asarray(visual_fit['coefficients'][1]) if visual_fit is not None else None
    speed = float(np.linalg.norm(visual)) if visual is not None else None
    out['visual_speed_cm_s'] = speed*100. if speed is not None else None
    if settings['mode'] == 'manual' and 'manual_direction' in settings:
        if forecasts['reason'] is not None:
            return out
        out['prediction_speed_cm_s'] = settings['manual_speed_cm_s']
        direction = manual_direction_vector(settings['manual_direction'])
        if settings['manual_speed_cm_s'] == 0.:
            out['direction_status'] = 'stationary'
        elif direction is not None:
            rotation = np.asarray(T_fixed_display, dtype=float)[:3, :3]
            out.update(direction_status='manual', direction_vector=(rotation.T@direction).tolist())
        return out
    if visual_fit is None:
        return out
    out['prediction_speed_cm_s'] = (settings['manual_speed_cm_s']
        if settings['mode'] == 'manual' else speed*100.)
    if speed > .003:
        rotation = np.asarray(T_fixed_display, dtype=float)[:3, :3]
        out.update(direction_status='observed', direction_vector=(rotation.T@visual/speed).tolist())
    elif out['prediction_speed_cm_s'] == 0 or settings['mode'] == 'vision':
        out['direction_status'] = 'stationary'
    return out
