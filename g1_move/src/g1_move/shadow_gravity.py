"""Read-only, same-board gravity diagnostics. Never creates motor commands.

The existing HTTP adapter snapshots q/dq/receipt time under the LowState cache
lock. Control metadata is bracketed separately, not claimed to be atomically
sampled with feedback. This module cannot satisfy controller admission.
"""
import copy
import json
import math
from pathlib import Path
import time
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

from .joints import UPPER_JOINTS


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('finite non-boolean number required')
    return float(value)


def vector(value):
    if not isinstance(value, dict) or set(value) != set(UPPER_JOINTS):
        raise ValueError('exact complete 16-joint vector required')
    return {name: number(value[name]) for name in UPPER_JOINTS}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('redirect forbidden for board diagnostics')


class ReadOnlyBoardClient:
    """Only three fixed GET routes on loopback, without proxies or redirects."""
    def __init__(self, token_file, port=8877, timeout=.2):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError('invalid loopback port')
        if not 0 < number(timeout) <= .5:
            raise ValueError('timeout must be at most 0.5 seconds')
        token = Path(token_file).read_text().strip()
        if len(token) < 16 or '\n' in token or '\r' in token:
            raise ValueError('invalid token file')
        self._authorization = 'Bearer ' + token
        self._url = 'http://127.0.0.1:' + str(port)
        self._timeout = timeout
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def get(self, route):
        if route not in ('/state', '/execution/state', '/execution/control'):
            raise ValueError('route is not a read-only diagnostic route')
        request = Request(self._url + route, method='GET',
                          headers={'Authorization': self._authorization})
        with self._opener.open(request, timeout=self._timeout) as response:
            raw = response.read(131073)
        if len(raw) > 131072:
            raise ValueError('oversized response')
        value = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(
            ValueError('nonfinite JSON')))
        if not isinstance(value, dict):
            raise ValueError('response must be an object')
        return value


class ShadowGravitySession:
    """One DISARMED observation interval; any fault permanently ends it.

    Loss of the snapshot contract never leaves an earlier prediction marked
    fresh. Missing flags, command history, contact and calibration are explicit.
    The output is deliberately not an UpperPrecision gravity_packet.
    """
    def __init__(self, client, candidate, *, model_revision, payload_revision,
                 clock=time.monotonic, observer=None, max_age_s=.1):
        if not all(isinstance(v, str) and v.strip() for v in
                   (model_revision, payload_revision)):
            raise ValueError('explicit model and payload revisions required')
        if not 0 < number(max_age_s) <= .1:
            raise ValueError('maximum age cannot exceed 0.1 seconds')
        self.client, self.candidate, self.clock = client, candidate, clock
        self.observer, self.max_age_s = observer, max_age_s
        self.model_revision, self.payload_revision = model_revision, payload_revision
        self.epoch, self.last_sample = None, None
        self.failure = None
        self.failure_reason = None

    def _control(self, value):
        if not isinstance(value, dict):
            raise ValueError('control metadata missing')
        epoch = value.get('epoch')
        if type(epoch) is not int or epoch < 0:
            raise ValueError('invalid control epoch')
        if (value.get('state') != 'DISARMED' or value.get('control_released') is not True
                or value.get('holding') is not False or value.get('lowcmd_active') is not False
                or 'active_goal_id' not in value
                or value.get('active_goal_id') is not None):
            raise ValueError('diagnostic requires released DISARMED state')
        if (type(value.get('mode_machine')) is not int or value['mode_machine'] != 5
                or type(value.get('mode_pr')) is not int or value['mode_pr'] != 0):
            raise ValueError('unexpected robot mode')
        if not 0 <= number(value.get('lowstate_age')) <= self.max_age_s:
            raise ValueError('stale control feedback')
        return epoch

    def observe(self):
        if self.failure is not None:
            raise RuntimeError('shadow session ended; no automatic retry')
        try:
            return self._observe()
        except Exception as exc:
            # No response object, token, request headers or command data in errors.
            self.failure = type(exc).__name__
            self.failure_reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            raise

    def _observe(self):
        started = number(self.clock())
        before = self._control(self.client.get('/execution/control'))
        if self.epoch is not None and before != self.epoch:
            raise ValueError('control epoch changed')
        raw = self.client.get('/execution/state')
        feedback_received = number(self.clock())
        after = self._control(self.client.get('/execution/control'))
        metadata_received = number(self.clock())
        if before != after:
            raise ValueError('control changed across feedback snapshot')
        if (type(raw.get('schema_version')) is not int or raw['schema_version'] != 1
                or raw.get('provenance') != 'live'
                or raw.get('source_verified') is not True or raw.get('age_source') != 'local_receive'
                or raw.get('source') != 'board raw LowState'):
            raise ValueError('unrecognized feedback source')
        for key in ('measured_joints', 'measured_velocity_joints'):
            if raw.get(key) != list(UPPER_JOINTS):
                raise ValueError('measurement coverage/order mismatch')
        # Deployed BoardTrajectoryController uses repr(cache._receive_time).
        # Do not replace it with HTTP arrival or refresh an old sample's age.
        if not isinstance(raw.get('sample_id'), str):
            raise ValueError('raw cache receipt timestamp unavailable')
        sample = number(float(raw['sample_id']))
        if sample <= 0 or not started <= feedback_received <= metadata_received:
            raise ValueError('invalid local monotonic times')
        age = number(raw.get('age_sec'))
        if not 0 <= age <= self.max_age_s or not 0 <= metadata_received-sample <= self.max_age_s:
            raise ValueError('stale or future feedback; same-board clock required')
        # Server's reported age must describe a point during this request.
        if not started-1e-6 <= sample+age <= feedback_received+1e-6:
            raise ValueError('receipt time and reported age disagree')
        if self.last_sample is not None and sample <= self.last_sample:
            raise ValueError('duplicate or reversed LowState receipt')
        positions, velocities = vector(raw.get('joint_positions')), vector(raw.get('joint_velocities'))
        compute_started = number(self.clock())
        gravity = self.candidate.gravity_only(positions)
        computed = number(self.clock())
        if not metadata_received <= compute_started <= computed or computed-sample > self.max_age_s:
            raise ValueError('gravity computation outlived feedback freshness')
        if not isinstance(gravity, (list, tuple)) or len(gravity) != 16:
            raise ValueError('gravity result must have 16 entries')
        gravity = dict(zip(UPPER_JOINTS, [number(v) for v in gravity]))
        context = dict(epoch=before, model_revision=self.model_revision,
                       payload_revision=self.payload_revision)
        observed = None
        if self.observer is not None:
            observed = self.observer.update(dict(sample_monotonic=sample, positions=positions,
                velocities=velocities, commanded_positions=None, motor_flags=None, tick=None,
                context=dict(context, mode_machine=5, mode_pr=0, contact_status='unknown')), computed)
        finished = number(self.clock())
        if not computed <= finished or finished-sample > self.max_age_s:
            raise ValueError('diagnostics outlived feedback freshness')
        self.epoch, self.last_sample = before, sample
        return copy.deepcopy(dict(kind='gravity_shadow_sample', context=context,
            sample_monotonic=sample, computed_monotonic=computed, finished_monotonic=finished,
            raw_sample_id=raw['sample_id'], reported_feedback_age_s=age,
            positions=positions, velocities=velocities, gravity_nm=gravity, gravity_frame='AGV_link',
            backend='Pinocchio', source='board cache snapshot via same-board loopback GET',
            source_clock='board local_receive monotonic, not sensor hardware timestamp',
            timing_ms=dict(http_bracket=(metadata_received-started)*1000,
                           gravity=(computed-compute_started)*1000,
                           age_at_compute=(computed-sample)*1000,
                           age_at_result=(finished-sample)*1000,
                           observation=(finished-started)*1000),
            observation=observed, control_metadata_atomic_with_feedback=False,
            bracket_control=dict(state='DISARMED', epoch=before, control_released=True,
                                 lowcmd_active=False, mode_machine=5, mode_pr=0),
            missing_evidence=['raw tick', 'motor fault flags', 'command history',
                              'independent contact observation', 'calibrated installed payload'],
            execution_allowed=False, entry_history_verified=False, physical_stop_verified=False,
            torque_compensation_enabled=False, robot_control_requests_sent=0))
