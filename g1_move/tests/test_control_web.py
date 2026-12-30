import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import pytest
from g1_move.control import ControlSession
from g1_move.control_web import make_server

class Runtime:
    def __init__(self):
        self.axes=[dict(name='a',label='a',group='left',unit='rad',min=-1.,max=1.,velocity=.25,home=0.)]
        self.control=ControlSession(self.axes, {'a':0.})
        self.metadata={'kind':'kinematic'}
    def snapshot(self): return self.control.snapshot()
    def command(self,payload): return self.control.command(payload)
    def camera(self,payload): return payload
    def frame(self): return b'jpeg'

@pytest.fixture
def http():
    runtime=Runtime(); server=make_server(runtime,port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    boot=json.load(urlopen(base+'/api/bootstrap'))
    yield runtime,base,boot['token']
    server.shutdown();server.server_close();thread.join()

def post(base, token, payload, origin=None):
    req=Request(base+'/api/command', data=json.dumps(payload).encode(), headers={
        'Content-Type':'application/json','Origin':origin or base,'X-Control-Token':token})
    return json.load(urlopen(req))

def test_http_protects_command_authority(http):
    runtime,base,token=http
    for wrong,origin in [('bad',base),(token,'http://example.com')]:
        with pytest.raises(HTTPError) as exc: post(base,wrong,{'action':'enable','client_id':'x','epoch':0},origin)
        assert exc.value.code==403
    assert runtime.snapshot()['status']=='locked'
    assert post(base,token,{'action':'enable','client_id':'x','epoch':0})['status']=='ready'

def test_http_stop_revokes_motion_and_rejects_old_request(http):
    runtime,base,token=http
    s=post(base,token,{'action':'enable','client_id':'x','epoch':0})
    post(base,token,{'action':'stop'})
    with pytest.raises(HTTPError) as exc:
        post(base,token,dict(action='jog',client_id='x',lease=s['lease'],epoch=s['epoch'],seq=1,axis='a',direction=1,speed_scale=1))
    assert exc.value.code==400
    assert runtime.snapshot()['status']=='locked'

def test_http_rejects_nonfinite_and_bad_json_shape(http):
    runtime,base,token=http
    for p in [None,[],{'action':'jog','speed_scale':float('nan')}]:
        with pytest.raises(HTTPError) as exc: post(base,token,p)
        assert exc.value.code==400

def test_host_rebinding_is_rejected(http):
    runtime,base,token=http
    req=Request(base+'/api/bootstrap',headers={'Host':'evil.example'})
    with pytest.raises(HTTPError) as exc: urlopen(req)
    assert exc.value.code==403


def test_incomplete_http_body_is_timed_out(http):
    import socket, time
    from urllib.parse import urlsplit
    runtime,base,token=http
    u=urlsplit(base)
    sock=socket.create_connection((u.hostname,u.port),timeout=4)
    try:
        body=json.dumps({'action':'enable','client_id':'late','epoch':0}).encode()
        head=(f'POST /api/command HTTP/1.0\r\nHost: {u.netloc}\r\nOrigin: {base}\r\n'
              f'X-Control-Token: {token}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n').encode()
        sock.sendall(head+body[:5])
        response=sock.recv(4096)
        assert b'408' in response
        assert runtime.snapshot()['status']=='locked'
    finally: sock.close()


def precision_post(base,token,payload,origin=None):
    req=Request(base+'/api/precision/begin',data=json.dumps(payload).encode(),headers={
        'Content-Type':'application/json','Origin':origin or base,'X-Control-Token':token})
    return json.load(urlopen(req))


def test_precision_route_disabled_without_runtime_method(http):
    runtime,base,token=http
    with pytest.raises(HTTPError) as exc:precision_post(base,token,{'epoch':0,'reviewed_profile_id':'a','physical_ready':True})
    assert exc.value.code==400
    assert runtime.snapshot()['status']=='locked'


def test_precision_route_forwards_only_explicit_same_origin_post(http):
    runtime,base,token=http;calls=[]
    def begin(payload):calls.append(payload);return runtime.snapshot()
    runtime.precision_begin=begin
    payload={'epoch':0,'reviewed_profile_id':'reviewed-a','physical_ready':True}
    for t,origin in [('wrong',base),(token,'http://example.com')]:
        with pytest.raises(HTTPError) as exc:precision_post(base,t,payload,origin)
        assert exc.value.code==403
    assert calls==[]
    json.load(urlopen(base+'/api/state'));assert calls==[]
    precision_post(base,token,payload)
    assert calls==[payload]
    with pytest.raises(HTTPError) as exc:urlopen(base+'/api/precision/begin')
    assert exc.value.code==404 and calls==[payload]


@pytest.mark.parametrize('action', ['prepare', 'tracking'])
def test_upper_routes_require_explicit_authorized_post(http, action):
    runtime, base, token = http
    calls = []
    setattr(runtime, 'precision_' + action,
            lambda payload: (calls.append(payload), runtime.snapshot())[1])
    payload = {'epoch': 0, 'reviewed_profile_id': 'upper'}
    route = base + '/api/precision/' + action
    for auth, origin in [('bad', base), (token, 'http://example.com')]:
        req = Request(route, data=json.dumps(payload).encode(), headers={
            'Content-Type': 'application/json', 'Origin': origin, 'X-Control-Token': auth})
        with pytest.raises(HTTPError) as exc:
            urlopen(req)
        assert exc.value.code == 403
    assert not calls
    req = Request(route, data=json.dumps(payload).encode(), headers={
        'Content-Type': 'application/json', 'Origin': base, 'X-Control-Token': token})
    json.load(urlopen(req))
    assert calls == [payload]
    with pytest.raises(HTTPError) as exc:
        urlopen(route)
    assert exc.value.code == 404
