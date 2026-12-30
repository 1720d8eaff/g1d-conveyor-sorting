import http.client
import json
from pathlib import Path
import threading

import pytest


class Tracker:
    def __init__(self,root):self.root=root;self.records=[]
    def snapshot(self):return {'stages':[],'experiments':[],'execution_allowed':False}
    def start_session(self,payload):self.records.append(('session',payload));return self.snapshot()
    def record(self,payload):self.records.append(('record',payload));return self.snapshot()
    def read_artifact(self,path):raise ValueError('outside allowed report directories')


@pytest.fixture
def service(tmp_path):
    from g1_move.deployment_web import create_server
    tracker=Tracker(tmp_path);server=create_server(tmp_path,port=0,tracker=tracker)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    yield server,tracker,tmp_path
    server.shutdown();server.server_close();thread.join(timeout=2)


def request(service,method,path,payload=None,headers=None):
    server=service[0];connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
    data=json.dumps(payload) if payload is not None else None
    hdr={'Content-Type':'application/json',**(headers or {})}
    connection.request(method,path,data,headers=hdr);response=connection.getresponse()
    body=response.read();status=response.status;connection.close()
    return status,json.loads(body)


def test_new_console_has_no_hardware_endpoints(service):
    status,data=request(service,'GET','/api/deployment')
    assert status==200 and data['csrf_token'] and data['execution_allowed'] is False
    token=data['csrf_token']
    for path in ('/api/execute','/api/arm','/api/cancel'):
        assert request(service,'POST',path,{}, {'X-CSRF-Token':token})[0]==404
    assert service[1].records==[]


def test_cross_site_and_missing_token_cannot_modify_progress(service):
    assert request(service,'POST','/api/deployment/session',{})[0]==403
    token=request(service,'GET','/api/deployment')[1]['csrf_token']
    assert request(service,'POST','/api/deployment/session',{}, {'X-CSRF-Token':token,'Origin':'https://evil.test'})[0]==403
    assert request(service,'GET','/api/deployment',headers={'Host':'evil.test'})[0]==403
    assert service[1].records==[]


def test_valid_same_origin_record_reaches_tracker(service):
    token=request(service,'GET','/api/deployment')[1]['csrf_token']
    data={'stage_id':'single_grasp','result':'failed','note':'没有抓住'}
    status,_=request(service,'POST','/api/deployment/record',data,{'X-CSRF-Token':token})
    assert status==200 and service[1].records==[('record',data)]


def test_import_writes_new_scoped_copy_and_never_uses_filename_as_path(service):
    token=request(service,'GET','/api/deployment')[1]['csrf_token']
    value={'schema_version':1,'provenance':'synthetic','error':'test'}
    status,result=request(service,'POST','/api/deployment/import',{'filename':'../../config/precision.json','content':value},{'X-CSRF-Token':token})
    assert status==200
    path=service[2]/result['path']
    assert path.is_relative_to(service[2]/'runs/deployment_console/imports')
    assert json.loads(path.read_text())==value
    assert not (service[2]/'config/precision.json').exists()


def test_artifact_path_failure_is_visible_json_error(service):
    status,data=request(service,'GET','/api/deployment/artifact?path=../../etc/passwd')
    assert status==400 and data['error']


def test_non_loopback_host_is_refused(tmp_path):
    from g1_move.deployment_web import create_server
    with pytest.raises(ValueError):create_server(tmp_path,host='0.0.0.0',tracker=Tracker(tmp_path))
