"""Hardware UI transport never falls back to the simulation runtime."""
import http.client
import json
import threading

import pytest

from g1_move.conveyor_web import make_server


class UnusedSimulation:
    def snapshot(self):
        raise AssertionError("hardware request must not read simulation state")


class Hardware:
    def __init__(self):
        self.calls = []
        self.failure = None
        self.preaction_modes = []
        self.auto_grasp = None

    def action(self, name):
        self.calls.append(name)
        if self.failure:
            raise self.failure
        return {"accepted": True, "workflow": {"stage": name, "busy": True}}

    def start_preaction(self, preaction_mode='with_waist', *, auto_grasp=None):
        self.preaction_modes.append(preaction_mode)
        self.auto_grasp = auto_grasp
        return self.action("preaction")

    def start_grasp(self, grasp_control_mode=None, target_motion=None):
        self.grasp_control_mode = grasp_control_mode
        self.target_motion = target_motion
        return self.action("grasp")

    def start_static_alignment(self, grasp_control_mode=None, target_motion=None, *,
                               operator_static_confirmed=False):
        self.static_options = dict(grasp_control_mode=grasp_control_mode, target_motion=target_motion,
                                   operator_static_confirmed=operator_static_confirmed)
        return self.action('static_alignment')

    def set_motion_settings(self, value):
        self.target_motion = value
        return {'accepted': True, 'target_motion_settings': value}

    def set_scene_settings(self, value):
        self.scene_settings = value
        return {'accepted': True, 'scene_settings': value, 'hardware_commands_sent': 0}

    def set_grasp_bias_settings(self, value):
        self.bias_settings = value
        return {'accepted': True, 'grasp_bias_display':value, 'hardware_commands_sent':0}

    def stop(self):
        return self.action("stop")

    def start_column_zero(self, *, confirmed_mechanical_bottom=False):
        self.bottom_confirmed = confirmed_mechanical_bottom
        return self.action('column-zero')

    def start_column_raise15(self):
        return self.action('column-raise15')

    def grasp_height_snapshot(self):
        return dict(available=True, busy=False, current_height_m=.8, enabled=False)

    def recording_snapshot(self):
        return dict(available=True, recording=False, recent=[])

    def recording_action(self, payload):
        self.recording_payload = payload
        return dict(self.recording_snapshot(), accepted=True)

    def recording_artifact(self, episode_id, kind):
        if episode_id != 'episode-test':
            raise ValueError('invalid episode')
        return ('time,joint\n1,0.2\n' if kind == 'trajectory.csv' else '{}\n').encode()

    def grasp_height_action(self, payload):
        if set(payload) != {'action'} or payload['action'] not in ('up', 'down', 'record', 'disable'):
            raise ValueError('invalid height action')
        return self.action('height-' + payload['action'])


def test_server_binds_existing_passive_observer_without_starting_it():
    from types import SimpleNamespace
    calls = []
    def read_packet():
        raise AssertionError('server setup must not fetch or start the camera')
    observation = SimpleNamespace(read_target_packet=read_packet)
    adapter = SimpleNamespace(bind_target_observation=calls.append)
    context = SimpleNamespace(workflow=SimpleNamespace(adapter=adapter))
    server = make_server(UnusedSimulation(), port=0, hardware_context=context,
                         hardware_observation=observation)
    try:
        assert calls == [read_packet]
    finally:
        server.server_close()


@pytest.fixture
def hardware_http():
    hardware = Hardware()
    server = make_server(UnusedSimulation(), port=0, hardware_context=hardware)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
        connection.request(method, path, body, headers or {})
        response = connection.getresponse()
        content = response.read()
        result = (response.status, dict(response.getheaders()), content)
        connection.close()
        return result

    token = json.loads(request("GET", "/api/control-token")[2])["token"]
    headers = {"Content-Type": "application/json", "X-Control-Token": token,
               "Origin": f"http://127.0.0.1:{server.server_port}"}
    try:
        yield hardware, request, headers
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_manual_speed_round_trips_without_motion_and_is_bound_to_second_step(hardware_http):
    hardware, request, headers = hardware_http
    setting = {'mode': 'manual', 'manual_speed_cm_s': 6.5}
    status, _, content = request('POST', '/api/hardware-motion-settings', json.dumps(setting), headers)
    assert status == 200
    assert json.loads(content)['target_motion_settings'] == setting
    assert hardware.calls == []
    status, _, _ = request('POST', '/api/hardware-grasp', json.dumps(
        {'grasp_control_mode': 'coordinated', 'target_motion': setting}), headers)
    assert status == 200 and hardware.target_motion == setting
    assert hardware.calls == ['grasp']
    for invalid in [True, -1, 21, '4']:
        status, _, _ = request('POST','/api/hardware-motion-settings',json.dumps(
            {'mode':'manual','manual_speed_cm_s':invalid}),headers)
        assert status == 400


def test_static_alignment_is_separate_authenticated_explicit_stopped_request(hardware_http):
    hardware, request, headers = hardware_http
    path = '/api/hardware-static-alignment'
    payload = dict(grasp_control_mode='fixed', target_motion=dict(mode='manual', manual_speed_cm_s=0.),
                   operator_static_confirmed=True)
    assert request('POST', path, json.dumps(payload), {**headers, 'X-Control-Token':'wrong'})[0] == 403
    assert request('POST', path, json.dumps(payload), {**headers, 'Origin':'http://other'})[0] == 403
    for invalid in [{}, {k:v for k,v in payload.items() if k != 'operator_static_confirmed'},
                    dict(payload, operator_static_confirmed=False), dict(payload, operator_static_confirmed=1),
                    dict(payload, operator_static_confirmed='true'), dict(payload, extra=True),
                    dict(payload, grasp_control_mode='bad'),
                    dict(payload, target_motion={'mode':'manual','manual_speed_cm_s':1.}),
                    dict(payload, target_motion={'mode':'vision','manual_speed_cm_s':0.})]:
        assert request('POST', path, json.dumps(invalid), headers)[0] == 400
    assert hardware.calls == []
    status, _, content = request('POST', path, json.dumps(payload), headers)
    assert status == 200 and json.loads(content)['accepted']
    assert hardware.calls == ['static_alignment']
    assert hardware.static_options == payload
    # The normal second-step route cannot accept the new operation flags.
    assert request('POST','/api/hardware-grasp',json.dumps(payload),headers)[0] == 400


def test_scene_settings_require_token_and_do_not_start_motion(hardware_http):
    hardware, request, headers = hardware_http
    settings = {'shoulder_gap_m': .28, 'lateral_offset_m': -.03, 'belt_height_adjust_m': .056}
    path = '/api/hardware-scene-settings'
    assert request('POST', path, json.dumps(settings), {**headers, 'X-Control-Token': 'wrong'})[0] == 403
    status, _, content = request('POST', path, json.dumps(settings), headers)
    assert status == 200
    assert json.loads(content)['hardware_commands_sent'] == 0
    assert hardware.scene_settings == settings and hardware.calls == []
    for invalid in [dict(settings, shoulder_gap_m=1.), dict(settings, belt_height_adjust_m='0.05'),
                    dict(settings, unknown=1)]:
        assert request('POST', path, json.dumps(invalid), headers)[0] == 400


def test_height_status_is_read_only_and_moves_require_explicit_authenticated_post(hardware_http):
    hardware, request, headers = hardware_http
    path = '/api/hardware-grasp-height'
    status, _, content = request('GET', path)
    assert status == 200 and json.loads(content)['current_height_m'] == .8
    assert hardware.calls == []
    assert request('POST', path, '{"action":"down"}', {**headers, 'X-Control-Token': 'wrong'})[0] == 403
    assert hardware.calls == []
    for action in ('up', 'down', 'record', 'disable'):
        assert request('POST', path, json.dumps({'action': action}), headers)[0] == 200
    assert hardware.calls == ['height-up', 'height-down', 'height-record', 'height-disable']
    assert request('POST', path, '{"action":"down","distance":9}', headers)[0] == 400


def test_recording_notes_and_downloads_never_use_motion_routes(hardware_http):
    hardware, request, headers = hardware_http
    path = '/api/hardware-recording'
    assert request('GET', path)[0] == 200
    payload = {'action': 'annotate', 'episode_id': 'episode-test',
               'label': 'failure', 'note': '指尖碰上表面，未夹住'}
    body = json.dumps(payload)
    assert request('POST', path, body, {**headers, 'X-Control-Token': 'bad'})[0] == 403
    assert request('POST', path, body, headers)[0] == 200
    assert hardware.recording_payload == payload
    status, response_headers, content = request('GET', path+'/download?id=episode-test&kind=trajectory.csv')
    assert status == 200 and content.startswith(b'time,joint')
    assert 'attachment' in response_headers['Content-Disposition']
    for suffix in ('?id=../../config&kind=metadata.json', '?id=episode-test&kind=bad',
                   '?id=episode-test&id=duplicate&kind=trajectory.csv'):
        assert request('GET', path+'/download'+suffix)[0] == 400
    assert hardware.calls == []


def test_post_run_data_save_requires_explicit_same_origin_request(hardware_http):
    hardware, request, headers = hardware_http
    payload = {'action': 'save', 'episode_id': 'episode-test', 'label': 'failure', 'note': '抓空'}
    path = '/api/hardware-recording'
    body = json.dumps(payload)
    assert request('POST', path, body, {**headers, 'X-Control-Token': 'wrong'})[0] == 403
    assert not hasattr(hardware, 'recording_payload')
    assert request('POST', path, body, headers)[0] == 200
    assert hardware.recording_payload == payload
    assert hardware.calls == []


@pytest.mark.parametrize("action", ["preaction", "grasp", "stop"])
def test_hardware_actions_require_same_origin_token_and_empty_object(hardware_http, action):
    hardware, request, headers = hardware_http
    path = f"/api/hardware-{action}"
    assert request("POST", path, "{}", {**headers, "Origin": "http://elsewhere"})[0] == 403
    assert request("POST", path, "{}", {**headers, "X-Control-Token": "incorrect"})[0] == 403
    for body in ['{"action":"start"}', '[]', '{"delay":NaN}']:
        status, _, content = request("POST", path, body, headers)
        assert status == 400
        assert "state" not in json.loads(content)
    assert hardware.calls == []
    status, response_headers, content = request("POST", path, "{}", headers)
    assert status == 200
    assert response_headers["Cache-Control"] == "no-store"
    assert json.loads(content)["workflow"]["stage"] == action
    assert hardware.calls == [action]


@pytest.mark.parametrize("failure,expected", [(ValueError("当前起点不符"), 400),
                                               (RuntimeError("真实执行器故障"), 500)])
def test_hardware_error_keeps_real_reason_without_simulation_state(hardware_http, failure, expected):
    hardware, request, headers = hardware_http
    hardware.failure = failure
    status, _, content = request("POST", "/api/hardware-preaction", "{}", headers)
    assert status == expected
    result = json.loads(content)
    assert str(failure) in result["error"]
    assert "state" not in result
    assert hardware.calls == ["preaction"]


def test_hardware_page_excludes_simulation_controller_only(hardware_http):
    _, request, _ = hardware_http
    for path in ["/hardware", "/hardware/"]:
        status, _, body = request("GET", path)
        assert status == 200
        assert b'<script src="/conveyor.js"' not in body
        assert b'<script src="/conveyor_hardware.js"' in body
        assert b'id="hardware-preaction"' in body
        assert b'id="hardware-grasp"' in body
    for path in ["/simulation", "/simulation/", "/"]:
        assert b'<script src="/conveyor.js"' in request("GET", path)[2]


@pytest.mark.parametrize('mode', ['with_waist', 'without_waist'])
def test_preaction_accepts_only_a_named_version(hardware_http,mode):
    hardware,request,headers=hardware_http
    assert request('POST','/api/hardware-preaction',json.dumps({'preaction_mode':mode}),headers)[0]==200
    assert hardware.preaction_modes==[mode]
    assert hardware.calls==['preaction']
    assert hardware.auto_grasp is None


@pytest.mark.parametrize('payload', [
    {'preaction_mode':None}, {'preaction_mode':False}, {'preaction_mode':[]},
    {'preaction_mode':'invalid'}, {'preaction_mode':'without_waist','waist_angle':0},
])
def test_invalid_preaction_version_never_calls_controller(hardware_http,payload):
    hardware,request,headers=hardware_http
    status,_,body=request('POST','/api/hardware-preaction',json.dumps(payload),headers)
    assert status==400 and 'state' not in json.loads(body)
    assert hardware.calls==[] and hardware.preaction_modes==[]


AUTO_OPTIONS = dict(grasp_control_mode='coordinated', sort_after_lift=True,
                    target_motion=dict(mode='manual', manual_speed_cm_s=2., manual_direction='robot_right'))


def test_preaction_binds_auto_grasp_settings_without_separate_grasp_request(hardware_http):
    hardware, request, headers = hardware_http
    payload = dict(preaction_mode='without_waist', auto_grasp=AUTO_OPTIONS)
    assert request('POST', '/api/hardware-preaction', json.dumps(payload), headers)[0] == 200
    assert hardware.preaction_modes == ['without_waist']
    assert hardware.auto_grasp == AUTO_OPTIONS
    assert hardware.calls == ['preaction']


@pytest.mark.parametrize('options', [
    None, True, [], {},
    {key: value for key, value in AUTO_OPTIONS.items() if key != 'target_motion'},
    dict(AUTO_OPTIONS, extra_field=True),
    dict(AUTO_OPTIONS, sort_after_lift=1),
    dict(AUTO_OPTIONS, grasp_control_mode='unknown'),
    dict(AUTO_OPTIONS, grasp_control_mode='fixed'),
    dict(AUTO_OPTIONS, target_motion=None),
    dict(AUTO_OPTIONS, target_motion=dict(mode='manual', manual_speed_cm_s=21)),
])
def test_invalid_auto_grasp_options_return_400_before_preaction(hardware_http, options):
    hardware, request, headers = hardware_http
    payload = dict(preaction_mode='with_waist', auto_grasp=options)
    status, _, content = request('POST', '/api/hardware-preaction', json.dumps(payload), headers)
    assert status == 400
    assert 'error' in json.loads(content)
    assert hardware.calls == []


def test_same_frame_observation_routes_use_only_read_only_source():
    class Observation:
        def __init__(self): self.calls = []
        def snapshot(self):
            self.calls.append('snapshot')
            return {'sample_id': 'camera:12', 'source': 'real_d435'}
        def image(self, sample):
            self.calls.append(sample)
            return b'frame-specific-jpeg'
    hardware, observation = Hardware(), Observation()
    server = make_server(UnusedSimulation(), port=0, hardware_context=hardware, hardware_observation=observation)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def get(path):
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=2)
        connection.request('GET', path)
        response = connection.getresponse()
        result = (response.status, response.getheader('Content-Type'), response.read())
        connection.close()
        return result
    try:
        status, _, body = get('/api/hardware-observation')
        assert status == 200 and json.loads(body)['sample_id'] == 'camera:12'
        status, mime, body = get('/hardware-observation.jpg?id=camera%3A12')
        assert status == 200 and mime == 'image/jpeg' and body == b'frame-specific-jpeg'
        assert get('/hardware-observation.jpg')[0] == 503
        assert get('/hardware-observation.jpg?id=a&id=b')[0] == 503
        assert observation.calls == ['snapshot', 'camera:12'] and hardware.calls == []
        page = get('/hardware')[2]
        assert b'conveyor_hardware_observation.js' in page
        assert b'id="hardware-observation-cloud"' in page
        assert b'id="hardware-observation-rgb"' in page
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)


@pytest.mark.parametrize('mode', ['coordinated', 'fixed'])
def test_second_step_passes_explicit_control_mode(hardware_http, mode):
    hardware, request, headers = hardware_http
    status, _, _ = request('POST', '/api/hardware-grasp',
                          json.dumps({'grasp_control_mode': mode}), headers)
    assert status == 200 and hardware.grasp_control_mode == mode
    assert hardware.calls == ['grasp']


@pytest.mark.parametrize('payload', [
    {'grasp_control_mode': None}, {'grasp_control_mode': True},
    {'grasp_control_mode': 'with_waist'}, {'grasp_control_mode': 'coordinated', 'waist_angle': 1},
])
def test_second_step_rejects_unknown_control_options(hardware_http, payload):
    hardware, request, headers = hardware_http
    assert request('POST', '/api/hardware-grasp', json.dumps(payload), headers)[0] == 400
    assert hardware.calls == []


def test_column_raise_is_fixed_absolute_target_and_authenticated(hardware_http):
    hardware, request, headers=hardware_http
    path='/api/hardware-column-raise15'
    assert request('POST',path,'{}',{**headers,'X-Control-Token':'wrong'})[0]==403
    for payload in ({'height_cm':30}, {'delta_cm':15}, []):
        status,_,body=request('POST',path,json.dumps(payload),headers)
        assert status==400 and 'state' not in json.loads(body)
    assert hardware.calls==[]
    assert request('POST',path,'{}',headers)[0]==200
    assert hardware.calls==['column-raise15']


def test_column_zero_requires_explicit_bottom_confirmation(hardware_http):
    hardware,request,headers=hardware_http
    path='/api/hardware-column-zero'
    for payload in ({}, {'confirmed_mechanical_bottom':False}, {'confirmed_mechanical_bottom':1},
                    {'confirmed_mechanical_bottom':'true'}, {'confirmed_mechanical_bottom':True,'height_cm':0}):
        status,_,body=request('POST',path,json.dumps(payload),headers)
        assert status==400 and 'state' not in json.loads(body)
    assert hardware.calls==[]
    assert request('POST',path,json.dumps({'confirmed_mechanical_bottom':True}),headers)[0]==200
    assert hardware.calls==['column-zero'] and hardware.bottom_confirmed is True


def test_fixed_base_bias_route_validates_and_never_starts_robot(hardware_http):
    hardware, request, headers = hardware_http
    setting = dict(frame_id='AGV_link', base_left_m=.0185, base_forward_m=-.0455)
    status, _, content = request('POST', '/api/hardware-grasp-bias', json.dumps(setting), headers)
    assert status == 200 and json.loads(content)['hardware_commands_sent'] == 0
    assert hardware.bias_settings == setting and hardware.calls == []
    for invalid in ({**setting, 'frame_id':'torso_link'}, {**setting, 'base_left_m':True}, {**setting, 'base_forward_m':.3}):
        assert request('POST', '/api/hardware-grasp-bias', json.dumps(invalid), headers)[0] == 400
    assert hardware.bias_settings == setting and hardware.calls == []
