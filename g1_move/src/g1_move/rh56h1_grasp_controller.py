"""Bounded per-finger closure using actual angle and contact feedback.

This policy changes angle/speed registers only. Existing angle endpoints, force
limits, physics parameters and friction are never expanded. All thresholds are
simulation settings; contact-derived equivalent gf is not a calibrated sensor.
"""
from __future__ import annotations

import copy
import math


class RH56H1GraspController:
    def __init__(self, hand_config, policy):
        self.config = copy.deepcopy(hand_config)
        self.policy = copy.deepcopy(policy)
        self.order = self.config['channel_order']
        self.active = tuple(self.policy['active_channels'])
        self.reset()

    def reset(self):
        self.requested_close = False
        self.captured = False
        self.channels = {i: dict(phase='open', filtered_force_g=0., touch_s=0., lost_s=0.,
                                 has_contact=False, progress=0.) for i in self.active}
        self.stable_s = self.slip_s = self.lost_s = self.recovery_s = 0.
        self.pause_lift_requested = False
        self.relative_speed = 0.
        self.phase = 'open'
        self._plan = dict(angles=list(self.config['default_open_angles']), speeds=list(self.config['default_speeds']))
        return self.plan()

    def request(self, close):
        if not isinstance(close, bool):
            raise ValueError('close must be boolean')
        if close == self.requested_close:
            return self.plan()
        self.reset()
        self.requested_close = close
        if close:
            self.phase = 'fast_approach'
            for channel in self.channels.values():
                channel['phase'] = 'fast_approach'
            self._update_plan()
        return self.plan()

    def mark_captured(self):
        if not self.requested_close:
            raise RuntimeError('Cannot mark capture while hand closure is not requested')
        self.captured = True
        self.slip_s = self.lost_s = self.recovery_s = 0.
        self.pause_lift_requested = False

    def _validate_feedback(self, physical, device):
        if (not all(device.get('feedback_fresh', {}).get(name) is True for name in ('angle_act', 'force_act', 'status', 'error'))
                or device.get('feedback', {}).get('error') != [0] * 6
                or len(device.get('feedback', {}).get('status', [])) != 6
                or any(code not in (0, 1, 2, 3) for code in device['feedback']['status'])):
            raise RuntimeError('Staged hand controller requires fresh fault-free angle/force/status feedback')
        angles, forces = physical.get('angles_actual', []), physical.get('force_g', [])
        speed = physical.get('relative_speed_m_s')
        if len(angles) != 6 or len(forces) != 6:
            raise RuntimeError('Incomplete staged-hand feedback')
        for i in self.active:
            for value in (angles[i], forces[i]):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise RuntimeError('Non-finite or missing active-finger feedback')
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed < 0:
            raise RuntimeError('Invalid relative slip speed')
        return angles, forces, float(speed)

    def advance(self, dt, physical, device):
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or not 0 < dt <= .1:
            raise ValueError('dt must lie in (0, .1] seconds')
        angles, forces, speed = self._validate_feedback(physical, device)
        if not self.requested_close:
            return self.plan()
        self.relative_speed = speed
        contact_names = set(physical.get('contacting_channels', []))
        alpha = 1. - math.exp(-dt / self.policy['force_filter_tau_s'])
        touching = set()
        for i, channel in self.channels.items():
            opening, closing = self.config['default_open_angles'][i], self.config['default_grasp_angles'][i]
            progress = (opening - angles[i]) / (opening - closing)
            channel['progress'] = min(1., max(0., progress))
            channel['filtered_force_g'] += alpha * (forces[i] - channel['filtered_force_g'])
            touch = self.order[i] in contact_names and channel['filtered_force_g'] >= self.policy['touch_force_g']
            channel['touch_s'] = channel['touch_s'] + dt if touch else 0.
            channel['lost_s'] = 0. if touch else channel['lost_s'] + dt
            if touch:
                touching.add(i)
            if channel['touch_s'] + 1e-10 >= self.policy['touch_confirm_s']:
                channel['has_contact'] = True
                channel['phase'] = 'contact_seating'
            elif channel['phase'] == 'fast_approach' and (touch or progress >= self.policy['fast_fraction'] - self.policy['fast_progress_tolerance']):
                channel['phase'] = 'slow_search'
            elif channel['phase'] == 'contact_seating' and channel['lost_s'] >= self.policy['contact_dropout_grace_s']:
                channel['phase'] = 'slow_search'
        opposed = 4 in touching and bool(touching & {2, 3})
        stable = opposed and speed <= self.policy['stable_relative_speed_m_s']
        self.stable_s = self.stable_s + dt if stable else 0.
        if self.captured:
            self.slip_s = self.slip_s + dt if speed > self.policy['stable_relative_speed_m_s'] else 0.
            self.lost_s = 0. if opposed else self.lost_s + dt
            if (self.slip_s + 1e-10 >= self.policy['slip_confirm_s']
                    or self.lost_s + 1e-10 >= self.policy['contact_dropout_grace_s']):
                self.pause_lift_requested = True
            self.recovery_s = self.recovery_s + dt if stable else 0.
            if self.recovery_s + 1e-10 >= self.policy['recovery_clear_s']:
                self.pause_lift_requested = False
        if self.pause_lift_requested:
            self.phase = 'bounded_recovery'
        elif self.stable_s + 1e-10 >= self.policy['stable_contact_s']:
            self.phase = 'holding'
        elif any(channel['phase'] == 'contact_seating' for channel in self.channels.values()):
            self.phase = 'contact_seating'
        elif any(channel['phase'] == 'slow_search' for channel in self.channels.values()):
            self.phase = 'slow_search'
        else:
            self.phase = 'fast_approach'
        self._update_plan()
        return self.plan()

    def _update_plan(self):
        angles = list(self.config['default_open_angles'])
        speeds = list(self.config['default_speeds'])
        if self.requested_close:
            angles[:2] = [-1, -1]
            for i, channel in self.channels.items():
                opening, closing = self.config['default_open_angles'][i], self.config['default_grasp_angles'][i]
                if channel['phase'] == 'fast_approach':
                    angles[i] = round(opening + self.policy['fast_fraction'] * (closing - opening))
                else:
                    angles[i] = closing
                    speed = self.policy['contact_speed'] if channel['phase'] == 'contact_seating' else self.policy['search_speed']
                    if self.pause_lift_requested:
                        speed = self.policy['recovery_speed']
                    speeds[i] = min(speeds[i], speed)
        self._plan = dict(angles=angles, speeds=speeds)

    def plan(self):
        return copy.deepcopy(self._plan)

    def snapshot(self):
        exhausted = self.pause_lift_requested and all(c['progress'] >= .98 for c in self.channels.values())
        return dict(phase=self.phase, requested_close=self.requested_close, captured=self.captured,
                    channels={self.order[i]: copy.deepcopy(channel) for i, channel in self.channels.items()},
                    targets=self.plan(), contact_stable_s=self.stable_s,
                    relative_speed_m_s=self.relative_speed, slip_confirm_elapsed_s=self.slip_s,
                    opposing_contact_loss_s=self.lost_s, slip_detected=self.pause_lift_requested,
                    pause_lift_requested=self.pause_lift_requested, closing_capacity_exhausted=exhausted,
                    recovery_policy='Change speed only within original angle/speed/force bounds; request lift pause, never add attachment or friction',
                    hardware_verified=False, thresholds=copy.deepcopy(self.policy))
