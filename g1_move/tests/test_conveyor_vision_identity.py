"""Identity-scoped deduplication without hiding real freshness/transport errors."""
import ast
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from g1_move import conveyor_dynamic_vision as module


def packet(seq,stamp,*,session='session',camera='camera',clock='boot'):
    return dict(metadata=dict(host_clock_id=clock,host_received_monotonic_s=stamp,
        board_received_monotonic_s=stamp+100.,source_session=session,camera_serial=camera,seq=seq),
        measurement=dict(status='ready',target_camera_m=[.1,.2,.7],source_session=session,camera_serial=camera,seq=seq),
        error=None,ready=True)


def payload(value):
    stream=BytesIO()
    np.savez_compressed(stream,metadata=json.dumps(value['metadata']),
                        color_bgr=np.zeros((2,3,3),np.uint8),depth_raw=np.ones((2,3),np.uint16))
    return stream.getvalue()


def receiver(layer,now):
    if layer=='observer':
        obj=module.FrameObserver(lambda frame,**kw:dict(status='ready',target_camera_m=[.1,.2,.7]),
                                 clock=lambda:now[0],clock_id='boot')
        return lambda p:obj.process(dict(metadata=p['metadata'])),obj
    if layer=='latest':
        obj=module.LatestVision(clock=lambda:now[0],clock_id='boot')
        return obj._consume,obj
    state=dict(identity=None,seq=-1)
    def consume(p):
        frame=module.decode_frame(payload(p),now=now[0],clock_id='boot',
                                  previous_identity=state['identity'],previous_seq=state['seq'])
        if frame is not None:
            state.update(identity=(p['metadata']['source_session'],p['metadata']['camera_serial']),seq=p['metadata']['seq'])
        return frame
    return consume,state


@pytest.mark.parametrize('layer',['observer','latest','decode'])
def test_old_same_identity_duplicate_is_ignored_before_freshness(layer):
    now=[10.]
    consume,obj=receiver(layer,now)
    consume(packet(10,9.9))
    now[0]=10.5
    consume(packet(11,10.4))
    now[0]=10.65
    assert consume(packet(10,9.9)) is None
    if layer=='latest':
        assert obj.read_latest()['metadata']['seq']==11
        assert obj.read_latest()['ready'] is True


@pytest.mark.parametrize('layer',['observer','latest','decode'])
@pytest.mark.parametrize('identity_change',[dict(session='new-session'),dict(camera='new-camera')])
def test_changed_identity_with_reset_sequence_is_exposed(layer,identity_change):
    now=[10.]
    consume,obj=receiver(layer,now)
    consume(packet(100,9.9))
    changed=packet(1,9.95,**identity_change)
    result=consume(changed)
    if layer=='latest':result=obj.read_latest()
    assert result is not None
    assert result['metadata']==changed['metadata']


@pytest.mark.parametrize('layer',['observer','latest','decode'])
@pytest.mark.parametrize('stamp,error',[(9.0,'source_frame_stale'),(10.2,'source_receipt_time_in_future')])
def test_new_frames_keep_original_time_checks(layer,stamp,error):
    now=[10.]
    consume,_=receiver(layer,now)
    consume(packet(10,9.9))
    with pytest.raises(ValueError,match=error):
        consume(packet(11,stamp))


@pytest.mark.parametrize('layer',['observer','latest','decode'])
def test_dedup_never_hides_host_reboot_or_malformed_identity(layer):
    now=[10.]
    consume,_=receiver(layer,now)
    consume(packet(100,9.9))
    with pytest.raises(ValueError,match='clock_mismatch'):
        consume(packet(1,9.9,clock='other-boot'))
    bad=packet(1,9.9);bad['metadata']['seq']=True
    with pytest.raises(ValueError,match='invalid_source_frame_identity'):
        consume(bad)


def test_old_stale_error_does_not_replace_fresh_target_but_transport_error_does():
    now=[10.]
    client=module.LatestVision(clock=lambda:now[0],clock_id='boot')
    client._consume(packet(10,9.9))
    now[0]=10.5
    client._consume(packet(11,10.4))
    old_error=module.error_packet('source_frame_stale',now=10.65,metadata=packet(10,9.9)['metadata'])
    client._consume(old_error)
    assert client.read_latest()['metadata']['seq']==11 and client.read_latest()['ready']
    client._consume(module.error_packet('HTTP timeout',now=10.65))
    client._consume(packet(11,10.4))
    assert client.read_latest()['error']=='HTTP timeout'
    now[0]=11.2
    client._consume(packet(11,10.4))
    assert client.read_latest()['error']=='HTTP timeout'


def test_reader_retains_identity_on_new_session_stale_error():
    now=[10.]
    client=module.LatestVision(clock=lambda:now[0],clock_id='boot')
    client._consume(packet(100,9.9))
    changed=packet(1,9.0,session='new-session')
    class Pipe:
        def readline(self,size):
            client._ended.set()
            return (json.dumps(changed)+'\n').encode()
    client._process=SimpleNamespace(stdout=Pipe())
    client._read()
    client._ended.clear()
    result=client.read_latest()
    assert result['error']=='source_frame_stale'
    assert result['metadata']['source_session']=='new-session'
    assert result['metadata']['seq']==1


@pytest.mark.parametrize('bad_metadata',['source_session',dict(source_session='new-session',seq=1,
    camera_serial='camera',host_clock_id='boot',host_received_monotonic_s=float('nan'),board_received_monotonic_s=109.)])
def test_rejected_metadata_cannot_break_error_reporting(bad_metadata):
    client=module.LatestVision(clock=lambda:10.,clock_id='boot')
    client._cache_error('invalid_source',metadata=bad_metadata)
    result=client.read_latest()
    assert result['error']=='invalid_source'
    json.dumps(result,allow_nan=False)
    if isinstance(bad_metadata,dict):
        assert result['metadata']['source_session']=='new-session'
        assert 'host_received_monotonic_s' not in result['metadata']


def run_actual_fetch(entries):
    source=ast.parse(Path(module.__file__).read_text())
    fn=next(n for n in ast.walk(source) if isinstance(n,ast.FunctionDef) and n.name=='fetch')
    state=SimpleNamespace(index=0,now=10.)
    class Ended:
        def is_set(self):return state.index>=len(entries)
        def wait(self,timeout):state.index+=1
    class Opener:
        def open(self,url,timeout):
            stamp,value=entries[state.index]
            state.now=stamp
            class Response(BytesIO):
                def geturl(self):return module.DEFAULT_URL
            return Response(payload(value))
    slot=dict(generation=0,frame=None,error=None,error_generation=-1,lifting=False)
    env=dict(ended=Ended(),opener=Opener(),url=module.DEFAULT_URL,validate_url=module.validate_url,
             decode_frame=module.decode_frame,time=SimpleNamespace(monotonic=lambda:state.now),clock_id='boot',
             lock=threading.Lock(),slot=slot,changed=threading.Event())
    exec(compile(ast.fix_missing_locations(ast.Module(body=[deepcopy(fn)],type_ignores=[])),'actual_fetch_ast','exec'),env)
    env['fetch']()
    return slot


def test_worker_fetch_does_not_publish_an_old_duplicate_as_transport_failure():
    slot=run_actual_fetch([(10.,packet(10,9.9)),(10.5,packet(11,10.4)),(10.65,packet(10,9.9))])
    assert slot['generation']==2
    assert slot['error'] is None
    assert slot['frame']['metadata']['seq']==11


def test_worker_fetch_stale_new_identity_error_carries_that_identity():
    slot=run_actual_fetch([(10.,packet(100,9.9)),(10.5,packet(1,9.0,session='new-session'))])
    assert slot['error']=='source_frame_stale'
    assert slot['error_metadata']['source_session']=='new-session'
    assert slot['error_metadata']['seq']==1
