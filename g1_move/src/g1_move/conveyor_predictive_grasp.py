"""Three-frame, manually timed conveyor intercept; no hardware side effects.

Positions and times supplied here must share one fixed robot frame and the
board-receipt monotonic clock. Camera exposure time is not inferred.
"""
from collections import deque
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

from .conveyor_dynamic_vision import MAX_AGE_S as VISION_MAX_AGE_S


class GraspControlPeriod:
    """Integrate commands on the same board clock as the moving target.

    The next sample includes the previous proposal/CAD and command-send time.
    Starting a writer must not integrate the earlier planning or entry wait.
    Keep the model's existing 0.2 s step bound after a slow control cycle.
    """
    def __init__(self):
        self.previous_sample_s = None
        self.elapsed_s = None

    def advance(self, board_sample_s):
        if (isinstance(board_sample_s, bool)
                or not isinstance(board_sample_s, (int, float))
                or not math.isfinite(board_sample_s)):
            raise ValueError('Grasp control requires a finite board sample time')
        elapsed = (None if self.previous_sample_s is None else
                   board_sample_s-self.previous_sample_s)
        if elapsed is not None and elapsed <= 0.:
            raise ValueError('Grasp control board sample time did not advance')
        self.previous_sample_s = float(board_sample_s)
        self.elapsed_s = elapsed
        return .05 if elapsed is None else max(.005, min(.2, elapsed))


def predictive_grasp_config(taught_height=False, *, speed_scale=1., moving_target=False,
                            overhead_height_m=.05):
    """Retain legacy early close, or use the explicitly taught final height."""
    from .conveyor_dynamic_grasp import DynamicGraspConfig
    if type(speed_scale) not in (int, float) or speed_scale not in (1., 2., 3., 3.5, 4.):
        raise ValueError('Predictive grasp speed scale must be 1, 2, 3, 3.5 or 4')
    if type(moving_target) is not bool:
        raise ValueError('Moving target selection must be boolean')
    if (type(overhead_height_m) not in (int, float) or not math.isfinite(overhead_height_m)
            or not .05 <= overhead_height_m <= .15):
        raise ValueError('Predictive overhead height must be finite and between .05 and .15 m')
    # Preserve the existing close window: the 2026-10-30 contact replay showed
    # that narrowing its height alone would command another 15 mm downward
    # after reported fingertip contact. Only an explicitly taught pose replaces
    # that legacy endpoint. Taught mode tolerates final height residuals, but
    # a high entry must actually descend before closure, not just finish its
    # reference ramp. Bound its downward reference lead and reject high-air
    # closure without imposing a symmetric exact-height requirement.
    # The taught endpoint is selected before planning. Approach only 1 cm above
    # it, then use the same Z throughout descent and closure, without a low
    # intermediate target followed by a measured-height rebound.
    return DynamicGraspConfig(close_position_tolerance_m=.02,
                              pregrasp_height_m=.01 if taught_height else .04,
                              close_height_m=0. if taught_height else .01,
                              descent_speed_m_s=(.05 if taught_height else .025)*speed_scale,
                              lift_duration_s=2.5/speed_scale,
                              alignment_s=.05 if taught_height else .15,
                              horizontal_alignment_only=taught_height,
                              vertical_approach=taught_height,
                              # Stopping the belt must not silently lower the
                              # configured high alignment by three centimetres.
                              overhead_alignment_height_m=overhead_height_m if taught_height else None,
                              descent_reference_lead_m=.01 if taught_height else None,
                              # The moving taught-height trials that held the cube closed
                              # within 0.3 mm of the fixed endpoint; the missed trial
                              # closed 6 mm high. Wait for measured convergence without
                              # lowering that endpoint. Use the same measured
                              # height band when validating with a stopped belt.
                              max_close_height_above_target_m=.005 if taught_height else None,
                              moving_follow_s=1. if taught_height and moving_target else 0.,
                              # Only the moving taught-height path uses this
                              # measured-lag correction. Keep the 50 ms IK
                              # feedback window unchanged: increasing it
                              # previously amplified real joint oscillation.
                              moving_descent_catchup_gain_s_inv=1.5 if taught_height and moving_target else 0.,
                              moving_descent_catchup_max_m_s=.005 if taught_height and moving_target else 0.,
                              moving_close_along_tolerance_m=.005 if taught_height and moving_target else None,
                              # The 0.25 s measured speed estimate was too noisy
                              # to gate CLOSE: a real run spent 13.7 s at the
                              # final height without one 0.2 s matched interval.
                              # Keep it as telemetry and use a short measured
                              # position/height capture window instead.
                              moving_close_relative_speed_ratio=None,
                              moving_close_alignment_s=.05 if taught_height and moving_target else None,
                              moving_capture_lead_s=.3 if taught_height and moving_target else 0.,
                              moving_capture_lead_max_m=.006 if taught_height and moving_target else 0.,
                              moving_descent_xy_tolerance_m=.02 if taught_height and moving_target else None,
                              moving_descent_cross_tolerance_m=.01 if taught_height and moving_target else None,
                              moving_capture_timeout_s=15. if taught_height and moving_target else None,
                              hold_position_during_close=True,
                              hold_planned_height_during_close=taught_height, hold_s=0.)


def entry_intercept_timing_prior(entry, *, speed_profile, full_validation_reserve_s=0.):
    """Use a checked entry's timing only to seed a new future-path search.

    The entry path was computed before waist watching finished. It is never
    an execution path or a replacement for the current measured-start seam,
    future moving suffix, or start-time recheck. An unavailable prior retains
    the existing current-location seed search.
    """
    if (type(full_validation_reserve_s) not in (int, float)
            or not math.isfinite(full_validation_reserve_s)
            or not 0. <= full_validation_reserve_s <= 3.):
        raise ValueError('Invalid full validation reserve; expected 0–3 seconds')
    if not isinstance(entry, dict) or entry.get('status') != 'entry_found':
        return None
    plan, timing = entry.get('plan'), entry.get('handoff_timing')
    if (not isinstance(plan, dict) or plan.get('status') != 'planned'
            or not isinstance(timing, dict) or timing.get('status') != 'estimated'
            or timing.get('speed_profile') != speed_profile):
        return None
    # A slice may contain multiple failed probes. Only the successful plan's
    # elapsed time estimates one new planning call; search/wait time does not.
    planning_s, handoff_s = plan.get('elapsed_s'), timing.get('estimated_handoff_s')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0.
           for v in (planning_s, handoff_s)):
        return None
    names = plan.get('joint_names')
    try:
        path = np.asarray(plan.get('approach_joint_path'), dtype=float)
    except (TypeError, ValueError):
        return None
    if (not isinstance(names, list) or not names or path.ndim != 2
            or path.shape[0] < 2 or path.shape[1] != len(names)
            or not np.isfinite(path).all()):
        return None
    # Static entry cost omits the moving suffix. A bounded, explicit reserve
    # forecasts a later target; it neither sleeps nor extends the planner's
    # deadline. Early completion still requires a fresh launch-window check.
    guess = (min(12., planning_s+full_validation_reserve_s)
             if full_validation_reserve_s else float(planning_s))
    return dict(source='reachable_entry_timing_only', candidate_id=plan.get('candidate_id'),
                planning_guess_s=guess, approach_guess_s=float(handoff_s),
                entry_planning_elapsed_s=float(planning_s),
                full_validation_reserve_s=float(full_validation_reserve_s),
                execution_allowed=False)


def load_taught_height_profile(path):
    """Read an opt-in saved pose; malformed enabled records never fall back."""
    from .conveyor_taught_height import validate_profile
    path = Path(path)
    if not path.exists():
        return None
    profile = json.loads(path.read_text())
    if not isinstance(profile, dict):
        raise ValueError('Saved taught-height profile must be an object')
    if profile.get('enabled') is False:
        return None
    return validate_profile(profile)


def load_height_teach_hold(path):
    """An absent sidecar is optional; an existing corrupt one is an error."""
    path = Path(path)
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if not isinstance(record, dict):
        raise ValueError('Saved height-teaching hold must be an object')
    return record


def predictive_command_origin(live, record, *, height_hold=None, recovery=None):
    """Prefer the verified final Z-teach writer hold over an older recovery.

    The taught hold may intentionally differ from the original preaction. Its
    exact controller session and nine-axis writer readback must still match.
    """
    from .conveyor_planning_recovery import STREAM_JOINTS, prepared_command_origin, stream_positions
    if height_hold is None:
        return prepared_command_origin(live, record, recovery)
    target = record['nominal_joint_positions']
    stream = live.get('stream') or {}
    if (not isinstance(height_hold, dict) or height_hold.get('source') != 'height_teaching'
            or height_hold.get('preaction_anchor') != target
            or 'control_cycle_stop_id' not in height_hold
            or height_hold['control_cycle_stop_id'] != record.get('control_cycle_stop_id')
            or (live.get('stop_status') or {}).get('request_id') != record.get('control_cycle_stop_id')
            or not isinstance(height_hold.get('stream_session_id'), str)
            or not height_hold['stream_session_id']
            or stream.get('session_id') != height_hold['stream_session_id']
            or stream.get('finished') is not True or stream.get('completed') is not True
            or stream.get('active') is True):
        raise RuntimeError('手动高度保持记录与当前预动作或控制会话不一致')
    origin = stream_positions(stream)
    held = height_hold.get('held_joint_positions')
    if (not isinstance(held, dict) or set(held) != set(STREAM_JOINTS)
            or any(type(held[name]) not in (int, float) or not math.isfinite(held[name]) for name in STREAM_JOINTS)
            or origin != held):
        raise RuntimeError('手动高度保持记录与原控制器九轴保持回读不一致')
    return origin


class ThreeFrameTrack:
    MIN_SPAN_S = .35
    MIN_DIRECTION_DISPLACEMENT_M = .004

    def __init__(self, session, camera_serial, manual_speed_cm_s, *, horizontal_only=False,
                 manual_direction=None, collect_speed_history=False):
        if not isinstance(session, str) or not session or not isinstance(camera_serial, str) or not camera_serial:
            raise ValueError('source identity required')
        if (type(manual_speed_cm_s) not in (int, float) or not math.isfinite(manual_speed_cm_s)
                or not 0 <= manual_speed_cm_s <= 20):
            raise ValueError('manual speed must be 0–20 cm/s')
        if type(collect_speed_history) is not bool:
            raise ValueError('Speed history selection must be boolean')
        self.session, self.camera_serial = session, camera_serial
        self.manual_speed_cm_s = float(manual_speed_cm_s)
        self.collect_speed_history = collect_speed_history
        self.effective_speed_cm_s = self.manual_speed_cm_s
        self.speed_source = 'manual'
        self.speed_selection_invalidated = False
        self._speed_selection = None
        self._speed_history = None
        self._latest_speed_sample_accepted = False
        self._sparse_speed_history = None
        self._latest_sparse_speed_sample_accepted = False
        self._association_generation = 0
        if collect_speed_history:
            from .vision_constant_velocity import StableMotionHistory
            # This separate fixed-AGV history never changes the eight-sample
            # position confirmation or the caller's selected motion axis.
            self._speed_history = StableMotionHistory(window_s=4., min_observations=10,
                min_span_s=2.5, max_fit_rms_m=.002, max_half_velocity_difference_m_s=.003)
            if horizontal_only:
                # Keep the established 4 s / XYZ fit as the first choice.
                # Sparse camera delivery can leave it below ten samples; only
                # then try a longer planar fit, with the same quality gates.
                self._sparse_speed_history = StableMotionHistory(window_s=7., min_observations=10,
                    min_span_s=2.5, max_fit_rms_m=.002, max_half_velocity_difference_m_s=.003)
        self.horizontal_only = horizontal_only
        from .conveyor_target_motion import manual_direction_vector
        self.manual_direction = manual_direction
        self._manual_direction_vector = manual_direction_vector(manual_direction)
        self.samples = deque(maxlen=8)
        self.direction = (self._manual_direction_vector.copy()
                          if self._manual_direction_vector is not None else None)
        self.confirmed = False
        self.confirmation_span_s = None
        self.reason = 'three_valid_locations_required'
        self.last_seq = -1

    @property
    def ready(self):
        return self.confirmed

    @property
    def velocity_m_s(self):
        if self.speed_selection_invalidated:
            raise ValueError('speed_selection_invalidated')
        if not self.ready:
            raise ValueError(self.reason)
        return np.zeros(3) if self.direction is None else self.direction*self.effective_speed_cm_s/100.

    def freeze_prediction_speed(self, now_s):
        """Select once before complete planning; never adapt an existing plan.

        Samples must already be transformed into fixed AGV_link. A rejected
        correction keeps the manual speed, including on later calls. Losing
        the identity after a correction invalidates that selection instead of
        silently giving an already checked plan a different velocity.
        """
        if type(now_s) not in (int, float) or not math.isfinite(now_s):
            raise ValueError('Speed selection requires a finite board time')
        if self._speed_selection is not None:
            return deepcopy(self._speed_selection)
        fit = None
        speed = self.manual_speed_cm_s
        source = 'manual'
        if not self.collect_speed_history:
            reason = 'correction_disabled'
        elif self.manual_speed_cm_s == 0.:
            reason = 'manual_stop'
        elif self._manual_direction_vector is None:
            reason = 'manual_direction_required'
        elif not self.ready:
            reason = 'track_not_confirmed'
        elif now_s < self.samples[-1][1]:
            reason = 'latest_location_from_future'
        elif now_s-self.samples[-1][1] > VISION_MAX_AGE_S:
            reason = 'latest_location_stale'
        elif not self._latest_speed_sample_accepted:
            reason = 'latest_speed_observation_rejected'
        else:
            estimate = self._speed_history.predict(now_s)
            history = self._speed_history
            history_source = 'standard_xyz_4s'
            sparse_fallback = None
            if (estimate['reason'] == 'insufficient_reliable_observations'
                    and history.observation_count < 10
                    and self._sparse_speed_history is not None
                    and self._latest_sparse_speed_sample_accepted):
                sparse_fallback = self._sparse_speed_history.predict(now_s)
                if sparse_fallback['state'] == 'available':
                    estimate = sparse_fallback
                    history = self._sparse_speed_history
                    history_source = 'sparse_planar_7s'
            fit = dict(reference_frame='AGV_link',
                history_source=history_source,
                observation_count=history.observation_count,
                last_observed_timestamp_s=history.last_observed_timestamp_s,
                observation_age_s=now_s-self.samples[-1][1],
                uncertainty_scope=estimate['uncertainty_scope'])
            if sparse_fallback is not None and history is self._speed_history:
                fit['sparse_fallback_reason'] = sparse_fallback['reason']
                fit['sparse_fallback_observation_count'] = self._sparse_speed_history.observation_count
            for name in ('reliable_observations', 'observation_span_s', 'fit_rms_m',
                         'half_velocity_difference_m_s', 'model_position_radius_99_m'):
                if name in estimate:
                    fit[name] = estimate[name]
            if estimate['state'] != 'available':
                reason = estimate['reason']
            else:
                velocity = np.asarray(estimate['velocity_camera_m_s'], dtype=float)
                along = float(np.dot(velocity, self._manual_direction_vector))
                cross = float(np.linalg.norm(velocity-along*self._manual_direction_vector))
                angle = math.degrees(math.atan2(cross, along))
                fit.update(velocity_agv_m_s=velocity.tolist(), along_speed_cm_s=100.*along,
                           cross_speed_cm_s=100.*cross, direction_error_deg=angle)
                if along <= 0.:
                    reason = 'visual_motion_opposes_manual_direction'
                elif cross > .002:
                    reason = 'visual_motion_cross_axis'
                elif angle > 10.:
                    reason = 'visual_motion_direction_mismatch'
                elif along > .20+1e-12:
                    reason = 'visual_speed_outside_supported_range'
                elif not .75*self.manual_speed_cm_s-1e-10 <= 100.*along <= 1.25*self.manual_speed_cm_s+1e-10:
                    reason = 'visual_speed_outside_manual_band'
                else:
                    source, speed = 'stable_visual_once', min(20., 100.*along)
                    reason = 'stable_visual_speed_selected'
        self.effective_speed_cm_s, self.speed_source = speed, source
        self._speed_selection = dict(frozen=True, source=source, reason=reason,
            manual_speed_cm_s=self.manual_speed_cm_s, effective_speed_cm_s=speed,
            selected_at_s=float(now_s), source_seq=self.samples[-1][0] if self.samples else None,
            source_timestamp_s=self.samples[-1][1] if self.samples else None, fit=fit,
            source_center_agv_m=self.samples[-1][2].tolist() if self.samples else None,
            association_generation=self._association_generation,
            selection_generation=1, selection_trigger='initial_plan', previous_selection=None)
        return deepcopy(self._speed_selection)

    def _long_span_visual_speed(self):
        """Corroborate a large manual-speed disagreement with several fixed-frame points.

        The ordinary history intentionally resets after a camera gap. This
        check is only used before a new, fully checked plan; it cannot update
        an already locked target. A single displaced final frame must not be
        enough to override the operator's speed.
        """
        if self.direction is None or len(self.samples) < 6:
            return None
        rows = list(self.samples)
        times = np.asarray([row[1] for row in rows], dtype=float)
        span_s = float(times[-1]-times[0])
        if span_s < 4.:
            return None
        positions = np.asarray([row[2][:2] for row in rows], dtype=float)
        design = np.column_stack((np.ones(len(rows)), times-times[-1]))
        coefficients = np.linalg.lstsq(design, positions, rcond=None)[0]
        rms_m = float(np.sqrt(np.mean(np.sum((positions-design@coefficients)**2, axis=1))))
        if rms_m > .003:
            return None
        velocity = np.array([coefficients[1, 0], coefficients[1, 1], 0.])
        along_cm_s = 100.*float(np.dot(velocity, self.direction))
        cross_cm_s = 100.*float(np.linalg.norm(velocity-along_cm_s/100.*self.direction))
        if not 0. < along_cm_s <= 20. or cross_cm_s > .2:
            return None
        # A smooth whole-window line can still conceal a speed change. Compare
        # its two halves; the 0.30 cm/s limit admits the gradual change seen in
        # the recorded slow-belt run but rejects an abrupt identity jump.
        half_speeds = []
        for segment in (slice(None, len(rows)//2), slice(len(rows)//2, None)):
            local_times = times[segment]
            if local_times[-1]-local_times[0] < .5:
                return None
            local_positions = positions[segment]
            local_design = np.column_stack((np.ones(len(local_times)), local_times-local_times[-1]))
            local_velocity = np.linalg.lstsq(local_design, local_positions, rcond=None)[0][1]
            half_speeds.append(100.*float(np.dot(np.array([*local_velocity, 0.]), self.direction)))
        if min(half_speeds) <= 0. or abs(half_speeds[1]-half_speeds[0]) > .30:
            return None
        return dict(speed_cm_s=along_cm_s, cross_speed_cm_s=cross_cm_s,
                    span_s=span_s, observation_count=len(rows), fit_rms_m=rms_m,
                    early_speed_cm_s=half_speeds[0], late_speed_cm_s=half_speeds[1])

    def launch_speed_drift(self, now_s, closure_horizon_s):
        """Diagnose speed drift across planning without changing a checked plan."""
        result = dict(replan_needed=False, reason='insufficient_gap_evidence')
        if not self.collect_speed_history:
            return dict(result, reason='correction_disabled')
        selection = self._speed_selection
        if (not self.ready or self.speed_selection_invalidated or selection is None
                or selection.get('association_generation') != self._association_generation
                or self.direction is None or not self.samples
                or type(now_s) not in (int, float) or not math.isfinite(now_s)
                or type(closure_horizon_s) not in (int, float)
                or not math.isfinite(closure_horizon_s) or closure_horizon_s <= 0.):
            return result
        anchor = selection.get('source_center_agv_m')
        if anchor is None or selection.get('source_timestamp_s') is None:
            return result
        latest_seq, latest_time, latest_center = self.samples[-1]
        gap_s = latest_time-selection['source_timestamp_s']
        age_s = now_s-latest_time
        if not 2. <= gap_s <= 10. or not 0. <= age_s <= .7 or not self._latest_speed_sample_accepted:
            return result
        displacement = latest_center-np.asarray(anchor, dtype=float)
        if displacement.shape != (3,) or not np.isfinite(displacement).all():
            return result
        displacement[2] = 0.
        along_m = float(np.dot(displacement, self.direction))
        cross_m = float(np.linalg.norm(displacement-along_m*self.direction))
        observed_cm_s = 100.*along_m/gap_s
        if (cross_m > max(.006, .002*gap_s) or observed_cm_s <= 0.
                or observed_cm_s > 20.):
            return dict(result, reason='gap_motion_inconsistent', gap_s=gap_s,
                observed_speed_cm_s=observed_cm_s, cross_displacement_m=cross_m)
        endpoint_speed_cm_s = observed_cm_s
        # The gap endpoint is one measurement, so millimetre-scale localization
        # jitter can look like a new speed after a long planning interval. Use
        # the existing checked multi-point fit inside the manual band as well,
        # but only when it corroborates that same gap endpoint. The endpoint
        # remains the fallback when the fit is sparse or inconsistent.
        visual_fit = self._long_span_visual_speed()
        fit_corroborates_endpoint = (
            visual_fit is not None
            and abs(visual_fit['speed_cm_s']-endpoint_speed_cm_s)
            <= max(.15, .15*endpoint_speed_cm_s))
        speed_drift_estimator = 'gap_endpoint'
        outside_manual_band = not (.75*self.manual_speed_cm_s <= observed_cm_s
                                   <= 1.25*self.manual_speed_cm_s)
        if outside_manual_band:
            if fit_corroborates_endpoint:
                # The long-gap endpoint agrees with a multi-point,
                # low-residual trend outside the manual band.
                observed_cm_s = visual_fit['speed_cm_s']
                speed_drift_estimator = 'quality_checked_multi_frame'
            elif (selection['source'] in ('stable_visual_once', 'visual_gap_recheck')
                    and abs(endpoint_speed_cm_s-selection['effective_speed_cm_s'])
                    <= max(.15, .15*selection['effective_speed_cm_s'])):
                # A previous checked visual speed can corroborate a modest
                # same-target drift even when the manual entry was inaccurate.
                pass
            else:
                return dict(result, reason='visual_manual_speed_conflict_unverified',
                    launch_allowed=False, gap_s=gap_s,
                    observed_speed_cm_s=endpoint_speed_cm_s,
                    selected_speed_cm_s=selection['effective_speed_cm_s'],
                    cross_displacement_m=cross_m, visual_fit=visual_fit)
        elif fit_corroborates_endpoint:
            observed_cm_s = visual_fit['speed_cm_s']
            speed_drift_estimator = 'quality_checked_multi_frame'
        speed_difference_m_s = (observed_cm_s-selection['effective_speed_cm_s'])/100.
        gap_residual_m = speed_difference_m_s*gap_s
        future_drift_m = speed_difference_m_s*closure_horizon_s
        material = abs(gap_residual_m) >= .004 and abs(future_drift_m) >= .008
        return dict(replan_needed=material,
            reason='material_speed_drift' if material else 'within_speed_drift_budget',
            launch_allowed=True, visual_fit=visual_fit,
            gap_endpoint_speed_cm_s=endpoint_speed_cm_s,
            speed_drift_estimator=speed_drift_estimator,
            source_seq=selection['source_seq'], latest_seq=latest_seq,
            association_generation=self._association_generation,
            gap_s=gap_s, latest_age_s=age_s, observed_speed_cm_s=observed_cm_s,
            selected_speed_cm_s=selection['effective_speed_cm_s'],
            cross_displacement_m=cross_m, gap_residual_m=gap_residual_m,
            projected_close_drift_m=future_drift_m, closure_horizon_s=closure_horizon_s)

    def refresh_prediction_speed_for_replan(self, now_s, *, gap_evidence=None):
        """Select again only when the caller will check an entirely new plan.

        Observations never change the speed of an existing plan. The caller
        must discard its old planning result before using this new selection;
        a lost visual identity cannot be recovered through this entry point.
        Already locked trajectories retain their copied positions and velocity.
        """
        if self.speed_selection_invalidated:
            raise ValueError('speed_selection_invalidated')
        if type(now_s) not in (int, float) or not math.isfinite(now_s):
            raise ValueError('Speed selection requires a finite board time')
        previous = self._speed_selection
        if previous is None:
            return self.freeze_prediction_speed(now_s)
        # A long, same-target displacement can remain usable after the short
        # stable-fit window has reset during planning. Measure it against the
        # previous visual selection *before* replacing that selection. This is
        # only evidence for a new fully checked plan, never the old one.
        if gap_evidence is None and previous['source'] in ('stable_visual_once', 'visual_gap_recheck'):
            gap_evidence = self.launch_speed_drift(now_s, 1.)
        self._speed_selection = None
        self.freeze_prediction_speed(now_s)
        if (gap_evidence is not None and self._speed_selection['source'] == 'manual'
                and self._speed_selection['reason'] in (
                    'insufficient_reliable_observations', 'visual_speed_outside_manual_band')
                and (gap_evidence.get('replan_needed') is True
                     or previous['source'] in ('stable_visual_once', 'visual_gap_recheck')
                     and gap_evidence.get('reason') == 'within_speed_drift_budget')
                and gap_evidence.get('source_seq') == previous.get('source_seq')
                and gap_evidence.get('association_generation') == self._association_generation
                and previous.get('association_generation') == self._association_generation
                and type(gap_evidence.get('latest_seq')) is int
                and gap_evidence['latest_seq'] <= self.last_seq):
            speed = float(gap_evidence['observed_speed_cm_s'])
            if (0. < speed <= 20. and gap_evidence.get('launch_allowed') is True):
                self.effective_speed_cm_s = speed
                self.speed_source = 'visual_gap_recheck'
                self._speed_selection.update(source=self.speed_source,
                    reason='consistent_long_gap_displacement', effective_speed_cm_s=speed,
                    gap_recheck=deepcopy(gap_evidence))
        self._speed_selection.update(
            selection_generation=previous['selection_generation']+1,
            selection_trigger='full_replan',
            previous_selection={name: previous[name] for name in (
                'selection_generation', 'source', 'reason', 'manual_speed_cm_s',
                'effective_speed_cm_s', 'selected_at_s', 'source_seq', 'source_timestamp_s')})
        return deepcopy(self._speed_selection)

    @property
    def visual_speed_cm_s(self):
        if len(self.samples) < 2:
            return None
        a, b = self.samples[0], self.samples[-1]
        return float(np.linalg.norm((b[2]-a[2])[:2])/(b[1]-a[1])*100.)

    def invalidate(self, reason='invalid_location'):
        self._association_generation += 1
        if self._speed_history is not None:
            self._speed_history.clear()
        if self._sparse_speed_history is not None:
            self._sparse_speed_history.clear()
        self._latest_speed_sample_accepted = False
        self._latest_sparse_speed_sample_accepted = False
        if self._speed_selection is not None:
            self._speed_selection['fit'] = None
        if self.speed_source in ('stable_visual_once', 'visual_gap_recheck'):
            self.speed_selection_invalidated = True
            self.effective_speed_cm_s = None
            self._speed_selection.update(reason='speed_selection_invalidated',
                invalidated_reason=reason, effective_speed_cm_s=None)
        self.samples.clear()
        self.direction = (self._manual_direction_vector.copy()
                          if self._manual_direction_vector is not None else None)
        self.confirmed = False
        self.confirmation_span_s = None
        self.reason = reason

    def observe(self, session, camera_serial, seq, timestamp_s, position_m):
        if session != self.session or camera_serial != self.camera_serial:
            self.invalidate('camera_identity_changed')
            return False
        p = np.asarray(position_m, dtype=float)
        if (type(seq) is not int or seq < 0 or seq <= self.last_seq
                or type(timestamp_s) not in (int, float) or not math.isfinite(timestamp_s)
                or p.shape != (3,) or not np.isfinite(p).all()
                or self.samples and timestamp_s <= self.samples[-1][1]):
            return False
        self.last_seq = seq
        if self.samples:
            dt = timestamp_s-self.samples[-1][1]
            displacement = p-self.samples[-1][2]
            # On a conveyor with an operator-specified fixed direction, the
            # cube can travel far along the belt between sparse frames, but
            # it cannot jump across the belt or change height. Check these
            # components separately before the existing time-scaled distance
            # limit; that limit alone admits a different cube after a gap.
            transverse_jump = False
            if self.manual_speed_cm_s > 0. and self._manual_direction_vector is not None:
                planar = displacement.copy()
                planar[2] = 0.
                cross = planar-np.dot(planar, self._manual_direction_vector)*self._manual_direction_vector
                transverse_jump = (np.linalg.norm(cross) > .025+1e-12
                                   or abs(displacement[2]) > .012+1e-12)
            if self.horizontal_only:
                displacement = displacement[:2]
            if transverse_jump or np.linalg.norm(displacement) > .04 + .2*dt:
                self.invalidate('object_association_changed')
        self.samples.append((seq, float(timestamp_s), p))
        if self._speed_history is not None:
            self._latest_speed_sample_accepted = self._speed_history.observe(timestamp_s, p)
        if self._sparse_speed_history is not None:
            planar = p.copy()
            planar[2] = 0.
            self._latest_sparse_speed_sample_accepted = self._sparse_speed_history.observe(timestamp_s, planar)
        if len(self.samples) >= 3 and self.samples[-1][1]-self.samples[0][1] >= self.MIN_SPAN_S:
            displacement = (self.samples[-1][2]-self.samples[0][2]).copy()
            displacement[2] = 0.
            magnitude = float(np.linalg.norm(displacement))
            if self.manual_speed_cm_s and self.direction is None:
                if magnitude < self.MIN_DIRECTION_DISPLACEMENT_M:
                    self.reason = 'direction_not_observed'
                else:
                    self.direction = displacement/magnitude
            if self.manual_speed_cm_s == 0. or self.direction is not None:
                self.confirmed = True
                if self.confirmation_span_s is None:
                    self.confirmation_span_s = self.samples[-1][1]-self.samples[0][1]
            if self.ready:
                self.reason = 'confirmed'
        return True

    def predict(self, timestamp_s):
        if not self.ready or type(timestamp_s) not in (int, float) or not math.isfinite(timestamp_s):
            raise ValueError(self.reason if not self.ready else 'invalid_prediction_time')
        last = self.samples[-1]
        return last[2] + self.velocity_m_s*(timestamp_s-last[1])

    def snapshot(self):
        return dict(ready=self.ready, reason=self.reason, observation_count=len(self.samples),
                    observation_span_s=self.confirmation_span_s if self.confirmation_span_s is not None else
                        self.samples[-1][1]-self.samples[0][1] if len(self.samples) > 1 else 0.,
                    source_session=self.session, camera_serial=self.camera_serial,
                    latest_seq=self.samples[-1][0] if self.samples else None,
                    latest_timestamp_s=self.samples[-1][1] if self.samples else None,
                    latest_center_m=self.samples[-1][2].tolist() if self.samples else None,
                    manual_speed_cm_s=self.manual_speed_cm_s,
                    effective_speed_cm_s=self.effective_speed_cm_s,
                    speed_source=self.speed_source,
                    speed_selection=deepcopy(self._speed_selection),
                    speed_selection_invalidated=self.speed_selection_invalidated,
                    manual_direction=self.manual_direction,
                    direction_source='operator_agv' if self.manual_direction else 'visual_displacement',
                    horizontal_only=self.horizontal_only,
                    visual_speed_cm_s=self.visual_speed_cm_s,
                    direction=self.direction.tolist() if self.direction is not None else None)


def path_duration_s(path, joint_speed_caps):
    rows = np.asarray(path, dtype=float)
    caps = np.asarray(joint_speed_caps, dtype=float)
    if (rows.ndim != 2 or rows.shape[0] < 2 or caps.shape != (rows.shape[1],)
            or not np.isfinite(rows).all() or not np.isfinite(caps).all() or np.any(caps <= 0)):
        raise ValueError('invalid checked path or speed caps')
    return float(np.max(np.abs(np.diff(rows, axis=0))/caps, axis=1).sum())


def apply_camera_right_bias(candidates, torso, camera_mount, distance_m, *, upward_m=0.):
    """Shift grasp TCP candidates image-right and vertically in the robot frame."""
    torso = np.asarray(torso, dtype=float)
    camera_mount = np.asarray(camera_mount, dtype=float)
    if (torso.shape != (4, 4) or camera_mount.shape != (4, 4)
            or not np.isfinite(torso).all() or not np.isfinite(camera_mount).all()
            or type(distance_m) not in (int, float) or not math.isfinite(distance_m)
            or type(upward_m) not in (int, float) or not math.isfinite(upward_m)):
        raise ValueError('invalid camera-right grasp bias')
    offset = float(distance_m)*(torso[:3, :3]@camera_mount[:3, 0])+np.array([0., 0., float(upward_m)])
    shifted = [{**row, 'position_m': np.asarray(row['position_m'], dtype=float)+offset}
               for row in candidates]
    return shifted, offset


def wrist_yaw_path_margin(path, joint_names, lower, upper):
    """Smallest distance of a checked path from the left wrist yaw limits."""
    index = list(joint_names).index('left_wrist_yaw_joint')
    rows = np.asarray(path, dtype=float)
    low, high = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] != len(joint_names)
            or low.shape != (len(joint_names),) or high.shape != (len(joint_names),)
            or not np.isfinite(rows).all() or not np.isfinite(low).all()
            or not np.isfinite(high).all()):
        raise ValueError('invalid checked wrist yaw path')
    return float(min(np.min(rows[:, index]-low[index]), np.min(high[index]-rows[:, index])))


def apply_robot_left_bias(candidates, torso, distance_m):
    """Shift AGV-frame TCP targets horizontally toward the measured torso +Y.

    Resolve the direction once before planning; the locked trajectory reuses
    the shifted candidates even if the waist subsequently turns.
    """
    torso = np.asarray(torso, dtype=float)
    if (torso.shape != (4, 4) or not np.isfinite(torso).all()
            or type(distance_m) not in (int, float) or not math.isfinite(distance_m)):
        raise ValueError('invalid robot-left grasp bias')
    direction = torso[:3, 1].copy()
    direction[2] = 0.
    length = float(np.linalg.norm(direction))
    if length < 1e-8:
        raise ValueError('robot-left direction has no horizontal component')
    offset = direction*(float(distance_m)/length)
    return [{**row, 'position_m': np.asarray(row['position_m'], dtype=float)+offset}
            for row in candidates], offset


def apply_robot_forward_bias(candidates, torso, distance_m):
    """Shift TCP targets away from the robot along horizontal measured torso +X.

    Freeze this direction before planning, just like the body-left correction;
    preserve target Z even when the torso is pitched.
    """
    torso = np.asarray(torso, dtype=float)
    if (torso.shape != (4, 4) or not np.isfinite(torso).all()
            or type(distance_m) not in (int, float) or not math.isfinite(distance_m)):
        raise ValueError('invalid robot-forward grasp bias')
    direction = torso[:3, 0].copy()
    direction[2] = 0.
    length = float(np.linalg.norm(direction))
    if length < 1e-8:
        raise ValueError('robot-forward direction has no horizontal component')
    offset = direction*(float(distance_m)/length)
    return [{**row, 'position_m': np.asarray(row['position_m'], dtype=float)+offset}
            for row in candidates], offset


def apply_configured_grasp_bias(candidates, torso, camera_mount, config):
    """Apply one explicit bias frame; legacy snapshots retain capture-torso axes.

    AGV mode stores the complete migrated XY correction, including the old
    camera-right component. Historical scalar fields must not be added again.
    """
    frame = config.get('conveyor_grasp_bias_frame', 'capture_torso')
    if frame not in ('AGV_link', 'capture_torso'):
        raise ValueError('Unknown grasp bias frame')
    def value(key, default=0.):
        number = config.get(key, default)
        if type(number) not in (int, float) or not math.isfinite(number):
            raise ValueError('Invalid grasp bias: '+key)
        return float(number)
    up = value('conveyor_grasp_upward_offset_m')
    if frame == 'AGV_link':
        left = value('conveyor_grasp_base_left_offset_m', None)
        forward = value('conveyor_grasp_base_forward_offset_m', None)
        camera_offset = np.array([0., 0., up])
        left_offset = np.array([0., left, 0.])
        forward_offset = np.array([forward, 0., 0.])
        total = camera_offset+left_offset+forward_offset
        shifted = [{**row, 'position_m': np.asarray(row['position_m'], dtype=float)+total}
                   for row in candidates]
    else:
        left = forward = None
        shifted, camera_offset = apply_camera_right_bias(candidates, torso, camera_mount,
            value('conveyor_grasp_camera_right_offset_m'), upward_m=up)
        shifted, left_offset = apply_robot_left_bias(shifted, torso,
            value('conveyor_grasp_robot_left_offset_m'))
        shifted, forward_offset = apply_robot_forward_bias(shifted, torso,
            value('conveyor_grasp_robot_forward_offset_m'))
        total = camera_offset+left_offset+forward_offset
    return shifted, dict(frame_id=frame, total_offset_agv_m=total.tolist(),
        camera_offset_agv_m=camera_offset.tolist(), left_offset_agv_m=left_offset.tolist(),
        forward_offset_agv_m=forward_offset.tolist(), base_left_m=left, base_forward_m=forward,
        legacy_camera_right_m=config.get('conveyor_grasp_camera_right_offset_m'),
        legacy_robot_left_m=config.get('conveyor_grasp_robot_left_offset_m'),
        legacy_robot_forward_m=config.get('conveyor_grasp_robot_forward_offset_m'))


def _recovery_number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f'invalid {name}')
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f'invalid {name}') from exc
    if not math.isfinite(result):
        raise ValueError(f'invalid {name}')
    return result


def intercept_retry_schedule(intercept, *, planned_arrival_s, planning_elapsed_s,
                             max_planning_s=12.):
    """Suggest a bounded timing retry; this does not authorize execution.

    Position error is deliberately excluded: the next full plan consumes the
    latest observation, so adding it again would compensate that change twice.
    """
    if (not isinstance(intercept, dict) or intercept.get('ready') is not False
            or intercept.get('reason') != 'object_passed_planned_grasp'
            or 'arrival_board_s' not in intercept):
        return None
    arrival = _recovery_number(intercept['arrival_board_s'], 'arrival time')
    planned = _recovery_number(planned_arrival_s, 'planned arrival time')
    elapsed = _recovery_number(planning_elapsed_s, 'planning elapsed time')
    cap = _recovery_number(max_planning_s, 'planning budget')
    if elapsed <= 0. or cap <= 0.:
        raise ValueError('planning elapsed time and budget must be positive')
    lateness = _recovery_number(arrival-planned, 'timing lateness')
    if lateness <= 0.:
        return None
    return dict(source='measured_start_timing_recovery',
                planning_guess_s=min(12., cap, elapsed+lateness),
                previous_planning_s=elapsed, timing_lateness_s=lateness)


def early_intercept_delay_s(intercept, velocity_m_s, *, horizontal_only=False,
                            position_tolerance_m=.01):
    """Time to along-track alignment, only when waiting can resolve the mismatch.

    The caller must keep checking the original start decision and freshness
    gates, and independently bound its wait by a scheduling budget.
    """
    if (not isinstance(intercept, dict) or intercept.get('ready') is not False
            or intercept.get('reason') != 'future_target_mismatch'
            or 'predicted_center_m' not in intercept or 'planned_center_m' not in intercept):
        return 0.
    if type(horizontal_only) is not bool:
        raise ValueError('invalid horizontal_only')
    tolerance = _recovery_number(position_tolerance_m, 'position tolerance')
    if tolerance < 0.:
        raise ValueError('position tolerance must not be negative')

    def vector(value, name):
        values = np.asarray(value, dtype=object)
        if values.shape != (3,):
            raise ValueError(f'invalid {name}')
        return np.array([_recovery_number(v, name) for v in values])

    predicted = vector(intercept['predicted_center_m'], 'predicted center')
    planned = vector(intercept['planned_center_m'], 'planned center')
    velocity = vector(velocity_m_s, 'velocity')
    delta = predicted-planned
    if horizontal_only:
        delta[2] = velocity[2] = 0.
    speed = _recovery_number(math.hypot(*velocity), 'velocity magnitude')
    if speed == 0.:
        return 0.
    direction = velocity/speed
    along = _recovery_number(float(np.dot(delta, direction)), 'along-track error')
    cross = _recovery_number(math.hypot(*(delta-along*direction)), 'cross-track error')
    if along >= 0. or cross > tolerance:
        return 0.
    return _recovery_number(-along/speed, 'intercept delay')


def early_intercept_window_entry_s(intercept, velocity_m_s, *, horizontal_only=False,
                                   position_tolerance_m=.01):
    """Earliest entry into the unchanged start sphere along the current velocity.

    This is only a wait-budget estimate. A new observation and the original
    start decision must still approve the eventual launch.
    """
    alignment_s = early_intercept_delay_s(intercept, velocity_m_s,
        horizontal_only=horizontal_only, position_tolerance_m=position_tolerance_m)
    if alignment_s <= 0.:
        return 0.
    # The existing helper above validates the vectors, tolerance, speed and
    # whether waiting can resolve this mismatch before the square root below.
    delta = (np.asarray(intercept['predicted_center_m'], dtype=float)
             -np.asarray(intercept['planned_center_m'], dtype=float))
    velocity = np.array(velocity_m_s, dtype=float)
    if horizontal_only:
        delta[2] = velocity[2] = 0.
    speed = math.hypot(*velocity)
    direction = velocity/speed
    cross = math.hypot(*(delta-float(np.dot(delta, direction))*direction))
    radius_along = math.sqrt(max(0., position_tolerance_m**2-cross**2))
    return max(0., alignment_s-radius_along/speed)


def early_intercept_window_exit_s(intercept, velocity_m_s, *, horizontal_only=False,
                                  position_tolerance_m=.01):
    """Budget observation through the far edge of the unchanged start sphere.

    Center alignment is only the midpoint of the spatial launch window. A
    transient geometry loss may need three new frames after that midpoint.
    This forecast only budgets polling; fresh confirmation and start_decision
    remain the authority to launch, including when observations shift the ETA.
    """
    alignment_s = early_intercept_delay_s(intercept, velocity_m_s,
        horizontal_only=horizontal_only, position_tolerance_m=position_tolerance_m)
    if alignment_s <= 0.:
        return 0.
    delta = (np.asarray(intercept['predicted_center_m'], dtype=float)
             -np.asarray(intercept['planned_center_m'], dtype=float))
    velocity = np.array(velocity_m_s, dtype=float)
    if horizontal_only:
        delta[2] = velocity[2] = 0.
    speed = math.hypot(*velocity)
    direction = velocity/speed
    cross = math.hypot(*(delta-float(np.dot(delta, direction))*direction))
    radius_along = math.sqrt(max(0., position_tolerance_m**2-cross**2))
    return alignment_s+radius_along/speed


def start_decision(track, *, now_s, arrival_s, planned_center_m, max_age_s=VISION_MAX_AGE_S,
                   position_tolerance_m=.01, horizontal_only=False):
    if not track.ready:
        return dict(ready=False, reason=track.reason)
    age = now_s-track.samples[-1][1]
    if not math.isfinite(now_s) or not math.isfinite(arrival_s) or arrival_s <= now_s:
        return dict(ready=False, reason='arrival_time_passed')
    if age < 0 or age > max_age_s:
        return dict(ready=False, reason='latest_location_stale', observation_age_s=age)
    planned = np.asarray(planned_center_m, dtype=float)
    if planned.shape != (3,) or not np.isfinite(planned).all():
        return dict(ready=False, reason='invalid_planned_center')
    predicted = track.predict(arrival_s)
    delta = predicted-planned
    if horizontal_only:
        delta[2] = 0.
    along = float(np.dot(delta, track.velocity_m_s))
    if along > position_tolerance_m*np.linalg.norm(track.velocity_m_s):
        reason = 'object_passed_planned_grasp'
    elif np.linalg.norm(delta) > position_tolerance_m:
        reason = 'future_target_mismatch'
    else:
        reason = 'ready'
    return dict(ready=reason == 'ready', reason=reason, arrival_board_s=arrival_s,
                predicted_center_m=predicted.tolist(), planned_center_m=planned.tolist(),
                error_m=float(np.linalg.norm(delta)), observation_age_s=age)


class LockedTrajectory:
    """Immutable robot-start target; later camera occlusion cannot change it."""
    def __init__(self, track, tcp_offset_m, *, fixed_tcp_z_m=None):
        if not track.ready:
            raise ValueError('target not confirmed')
        self.origin_s = track.samples[-1][1]
        self.center_m = track.samples[-1][2].copy()
        self.velocity_m_s = track.velocity_m_s.copy()
        source = getattr(track, 'speed_source', 'manual')
        self.position_source = ('locked_stable_visual_trajectory' if source == 'stable_visual_once'
            else 'locked_gap_visual_trajectory' if source == 'visual_gap_recheck'
            else 'locked_manual_trajectory')
        self.tcp_offset_m = np.asarray(tcp_offset_m, dtype=float).copy()
        if self.tcp_offset_m.shape != (3,) or not np.isfinite(self.tcp_offset_m).all():
            raise ValueError('invalid TCP offset')
        if (fixed_tcp_z_m is not None and (type(fixed_tcp_z_m) not in (int, float)
                or not math.isfinite(fixed_tcp_z_m))):
            raise ValueError('invalid fixed TCP height')
        self.fixed_tcp_z_m = fixed_tcp_z_m
        if fixed_tcp_z_m is not None:
            self.velocity_m_s[2] = 0.

    def estimate(self, board_now_s):
        center = self.center_m+self.velocity_m_s*(board_now_s-self.origin_s)
        tcp = center+self.tcp_offset_m
        if self.fixed_tcp_z_m is not None:
            tcp[2] = self.fixed_tcp_z_m
        return dict(ready=True, center_m=center, tcp_m=tcp,
                    velocity_m_s=self.velocity_m_s.copy(), position_source=self.position_source,
                    frame_id='AGV_link', time_semantics='board_receipt_not_exposure',
                    predicted=True, age_s=board_now_s-self.origin_s)
