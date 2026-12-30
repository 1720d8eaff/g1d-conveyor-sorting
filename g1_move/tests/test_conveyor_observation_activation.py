"""Single camera owner, actual belt detector, fake camera frames and local HTTP."""
import http.client
import json
import threading

import pytest

from g1_move.conveyor_hardware_context import HardwareContext
from g1_move.vision_live import LiveVision
from g1_move.vision_web import create_server
from test_vision_live import project, FakeStream, frame, processor, wait_for


def test_preaction_observation_enable_reuses_stream_and_exposes_actual_belt_result(project):
    stream=FakeStream(); creations=[]
    def factory():
        creations.append('one-owner')
        return stream
    live=LiveVision(*project,stream_factory=factory,processor=processor,target_hz=30)
    server=create_server(*project,port=0,live_runtime=live)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    def request(method,path,payload=None,token=None):
        conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
        headers={'Content-Type':'application/json','X-CSRF-Token':token or ''}
        conn.request(method,path,json.dumps(payload) if payload is not None else None,headers)
        response=conn.getresponse();body=json.loads(response.read());status=response.status;conn.close()
        return status,body
    try:
        live.start();assert stream.ready.wait(3)
        source=frame(1);source['metadata']['color_intrinsics']=dict(fx=600.,fy=600.,ppx=320.,ppy=240.)
        source['color_bgr'][190:290,50:590]=[0,180,0]
        stream.emit(source)
        wait_for(lambda:live.status()['metrics']['processed_frames']==1)
        assert 'green_belt' not in live.status()['last_result']
        _,status=request('GET','/api/live/status')
        token=status['csrf_token']
        assert request('POST','/api/live/start',{'conveyor_observation':True},token)[0]==200
        assert len(creations)==1 and stream.stop_calls==0
        source=frame(2);source['metadata']['color_intrinsics']=dict(fx=600.,fy=600.,ppx=320.,ppy=240.)
        source['color_bgr'][190:290,50:590]=[0,180,0]
        stream.emit(source)
        wait_for(lambda:live.status()['metrics']['processed_frames']==2)
        belt=live.status()['last_result']['green_belt']
        assert belt['status']=='detected' and belt['source_sample_id']=='camera_session:2'
        class Board:
            def request(self,*args):return dict(mode='hardware',hardware_enabled=True,
                feedback_fresh=True,lowstate_age=0.,positions={})
        context=HardwareContext(Board(),live.status,lambda sample:b'fake-image')
        displayed=context.snapshot()['green_belt']
        assert displayed['status']=='detected' and displayed['source_sample_id']=='camera_session:2'
        assert displayed['execution_allowed'] is False
        assert request('POST','/api/live/start',{'conveyor_observation':'true'},token)[0]==400
        assert len(creations)==1
    finally:
        live.stop();server.shutdown();server.server_close();thread.join(timeout=2)
