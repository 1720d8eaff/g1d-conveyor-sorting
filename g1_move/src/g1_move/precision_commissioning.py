"""Constructor-registered, one-profile A-only commissioning (Python 3.8).

Loading a local reviewed file never starts a run. The operator still ARM's and
explicitly starts A. No environment variable, HTTP limits, or restored phase is
accepted. The template shipped in config remains a disabled candidate.
"""
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

from .joints import UPPER_JOINTS
from .precision_experiment import ExperimentPolicy


LEFT = 'left_shoulder_roll_joint'
PROFILE_KIND = 'left_roll_partial_transfer_A_v1'
FIELDS = {'schema_version', 'kind', 'profile_id', 'activation', 'review', 'expires_at',
          'model_revision', 'payload_revision', 'delta_tau_nm', 'ff_rate_nm_s',
          'raw_speed_limit_rad_s', 'q_span_budget_rad', 'max_actual_excursion_rad',
          'max_tracking_error_rad', 'max_age_s', 'max_dt_s', 'phase_timeout_s',
          'hold_timeout_s', 'max_total_duration_s'}


def _timestamp(value):
    if not isinstance(value, str): raise ValueError('explicit UTC timestamp required')
    try: result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError: raise ValueError('invalid UTC timestamp')
    if result.tzinfo is None or result.utcoffset().total_seconds() != 0:
        raise ValueError('review timestamps must use UTC')
    return result


class ReviewedTransferPilot(ExperimentPolicy):
    """Small, fully specified A-only policy from a trusted startup file.

    Limits are commissioning budgets, not identified motor ratings. Inactive
    axes remain exactly unchanged through the writer CAS, even though every
    axis still has explicit health, motion and ideal-command guards.
    """
    kind = 'reviewed_A_only_pilot'
    entry_kind = 'bounded_support_transfer'
    execution_allowed = True
    allow_restore = False
    profile_kind = PROFILE_KIND
    profile_fields = FIELDS

    def __init__(self, config, *, use_marker, utcnow=None):
        if not isinstance(config, dict) or set(config) != self.profile_fields:
            raise ValueError('complete explicit A-only profile required')
        cfg = copy.deepcopy(config)
        if type(cfg['schema_version']) is not int or cfg['schema_version'] != 1 or cfg['kind'] != self.profile_kind:
            raise ValueError('unsupported commissioning profile')
        if cfg['activation'] not in ('reviewed_manual_single_run', 'reviewed_manual_session'):
            raise ValueError('candidate profile is disabled; an explicitly reviewed startup file is required')
        for key in ('profile_id', 'model_revision', 'payload_revision'):
            if not isinstance(cfg[key], str) or not cfg[key].strip(): raise ValueError(key + ' required')
        review = cfg['review']
        if not isinstance(review, dict) or set(review) != {'reference', 'reviewed_at'}:
            raise ValueError('a concrete review reference and time are required')
        if not isinstance(review['reference'], str) or not review['reference'].strip():
            raise ValueError('review reference is empty')
        reviewed, expiry = _timestamp(review['reviewed_at']), _timestamp(cfg['expires_at'])
        if not 0 < (expiry-reviewed).total_seconds() <= 12*3600:
            raise ValueError('review validity must be positive and no longer than 12 hours')
        # Fixed first-pilot scope. A later larger/faster profile is a separate
        # implementation review, not a user-provided HTTP parameter adjustment.
        exact = dict(delta_tau_nm=.5, ff_rate_nm_s=.2, raw_speed_limit_rad_s=.075,
                     q_span_budget_rad=.001, max_actual_excursion_rad=math.pi/180,
                     max_tracking_error_rad=.15, max_age_s=.1, max_dt_s=.05,
                     phase_timeout_s=3., hold_timeout_s=20., max_total_duration_s=24.)
        exact.update(self._extra_budgets())
        for key, expected in exact.items():
            if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] != expected:
                raise ValueError('first-pilot budget must match the reviewed profile: ' + key)
        self._repeatable = cfg['activation'] == 'reviewed_manual_session'
        self._config = cfg
        self._use_marker = Path(use_marker).resolve()
        self._reviewed, self._expiry = reviewed, expiry
        self._utcnow = utcnow or (lambda: datetime.now(timezone.utc))
        self._time_valid()

    def _extra_budgets(self):
        return {}

    def _time_valid(self):
        now = self._utcnow()
        if not isinstance(now, datetime) or now.tzinfo is None or not self._reviewed <= now < self._expiry:
            raise ValueError('commissioning review is not currently valid')

    @staticmethod
    def _gains(name):
        return (60., 1.5) if name == 'left_shoulder_pitch_joint' else (60., 1.) if name == 'torso_Joint' else (40., 1.)

    def entry_settings(self):
        self._time_valid()
        self._unused()
        return dict(q_span_budget_rad=self._config['q_span_budget_rad'],
                    raw_speed_limits=dict.fromkeys(UPPER_JOINTS, self._config['raw_speed_limit_rad_s']))

    def describe(self):
        return dict(profile_id=self._config['profile_id'], description=('左肩展开：会话内手动重复 A' if self._repeatable else '左肩展开：单次部分承重切换A'),
                    repeatable=self._repeatable,
                    entry_kind=self.entry_kind, delta_tau_nm=.5, ff_rate_nm_s=.2,
                    q_reference_delta_rad=-.0125, nominal_duration_s=2.5,
                    phase_deadline_s=3., raw_speed_limit_rad_s=.075,
                    max_actual_excursion_deg=1., q_span_budget_rad=.001,
                    allow_restore=False, expires_at=self._config['expires_at'],
                    review_reference=self._config['review']['reference'],
                    consumed=(not self._repeatable and self._use_marker.exists()),
                    physical_precision_verified=False)

    def _unused(self):
        if not self._repeatable and self._use_marker.exists():
            raise ValueError('single-run A profile already consumed; no retry is authorized')

    def claim_run(self, *, spec, board):
        """Durably spend the one-shot permission before any candidate can commit.

        Failure, interruption or process death after this point consumes the run.
        A service restart cannot silently create a second permission.
        """
        self._time_valid()
        if spec != self._expected_spec(board):
            raise ValueError('cannot consume permission for a different experiment')
        marker_path = self._use_marker
        if self._repeatable:
            marker_path = self._use_marker.with_name(
                self._use_marker.stem + '.' + board._writer._writer_instance
                + '.' + str(board._control.epoch) + '.json')
        marker = dict(experiment_id=spec['experiment_id'],
                      profile_id=self._config['profile_id'], epoch=board._control.epoch,
                      consumed_at=self._utcnow().isoformat(),
                      review_reference=self._config['review']['reference'])
        try:
            fd = os.open(str(marker_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise ValueError('single-run A profile already consumed; no retry is authorized')
        with os.fdopen(fd, 'w') as stream:
            json.dump(marker, stream, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(str(self._use_marker.parent), os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)

    def _limits(self, board):
        if set(board._control.axes) != set(UPPER_JOINTS):
            raise ValueError('complete sixteen-axis ARM bounds required')
        result = {}
        for name in UPPER_JOINTS:
            axis = board._control.axes[name]
            kp, kd = self._gains(name)
            result[name] = dict(q_lower=axis['min'], q_upper=axis['max'],
                ff_cap_nm=.5, ff_rate_nm_s=.2, q_rate_rad_s=.005,
                # An envelope of existing PD bounds, not a motor torque rating.
                ideal_torque_cap_nm=kp*.15+kd*.075+(.5 if name == LEFT else 0.),
                hard_speed_rad_s=.075, max_tracking_error_rad=.15,
                command_torque_rate_nm_s=.2, max_actual_excursion_rad=math.pi/180)
        return result

    def _expected_spec(self, board):
        cfg = self._config
        experiment_id = cfg['profile_id']
        if self._repeatable:
            experiment_id += ':' + board._writer._writer_instance + ':' + str(board._control.epoch)
        return dict(experiment_id=experiment_id,
            context=dict(epoch=board._control.epoch, model_revision=cfg['model_revision'],
                         payload_revision=cfg['payload_revision']),
            selected_joints=[LEFT], limits=self._limits(board), partial_delta_nm={LEFT: .5},
            max_age_s=.1, max_dt_s=.05,
            phase_timeouts_s=dict(partial_transfer=3., ready_to_restore=20., restoring=3., restored=3.),
            max_total_duration_s=24.)

    def prepare_spec(self, board):
        """Called only by the explicit begin handler, under the board lock."""
        self._time_valid()
        self._unused()
        snapshot = board._writer.get_joint_command_snapshot()
        if any(command['tau'] != 0. for command in snapshot['commands'].values()):
            raise ValueError('first A pilot requires every initial feedforward command to be zero')
        spec = self._expected_spec(board)
        self.authorize(spec=spec, writer_snapshot=snapshot, board=board, now=board._clock())
        return spec

    def authorize(self, *, spec, writer_snapshot, board, now):
        self._time_valid()
        if spec != self._expected_spec(board):
            raise ValueError('specification differs from the registered A-only profile')
        commands = writer_snapshot.get('commands')
        if not isinstance(commands, dict) or set(commands) != set(UPPER_JOINTS):
            raise ValueError('complete current writer command required')
        for name, command in commands.items():
            if not isinstance(command, dict) or set(command) != {'q', 'dq', 'kp', 'kd', 'tau', 'mode'}:
                raise ValueError('complete actual command required: ' + name)
            if any(type(command[k]) not in (int, float) or not math.isfinite(command[k])
                   for k in ('q', 'dq', 'kp', 'kd', 'tau')) or type(command['mode']) is not int:
                raise ValueError('finite actual numeric command required: ' + name)
            kp, kd = self._gains(name)
            if command['kp'] != kp or command['kd'] != kd or command['dq'] != 0. or command['mode'] != 1:
                raise ValueError('commissioned gains/velocity/mode changed: ' + name)
            tau = command['tau']
            if (name != LEFT and tau != 0.) or name == LEFT and not 0. <= tau <= .5:
                raise ValueError('feedforward outside single-axis A scope: ' + name)


class ReviewedRestorePilot(ReviewedTransferPilot):
    """Separate manual B scope; loading it never starts A or B."""
    kind = 'reviewed_AB_pilot'
    allow_restore = True
    profile_kind = 'left_roll_partial_transfer_AB_v1'
    profile_fields = FIELDS | {'restore_phase_timeout_s', 'restored_hold_timeout_s'}

    def _extra_budgets(self):
        return dict(restore_phase_timeout_s=6., restored_hold_timeout_s=20.,
                    max_total_duration_s=50.)

    def _expected_spec(self, board):
        spec = super()._expected_spec(board)
        spec['phase_timeouts_s'].update(restoring=6., restored=20.)
        spec['max_total_duration_s'] = 50.
        return spec

    def describe(self):
        result = super().describe()
        result.update(description='左肩展开：手动A及独立手动B',
            allow_restore=True, stage_plan='manual_A_then_B',
            restore_delta_rad=.0125, restore_q_rate_rad_s=.005,
            restore_ideal_torque_rate_nm_s=.2, restore_phase_deadline_s=6.,
            restored_hold_s=20., max_total_duration_s=50.)
        return result


def load_transfer_pilot(path):
    """No implicit path and no fallback to a default hardware profile."""
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    cls = ReviewedRestorePilot if isinstance(config, dict) and config.get('kind') == ReviewedRestorePilot.profile_kind else ReviewedTransferPilot
    return cls(config, use_marker=Path(str(path)+'.used.json'))
