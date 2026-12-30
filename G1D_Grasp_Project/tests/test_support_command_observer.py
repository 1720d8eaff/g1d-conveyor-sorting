import importlib.util
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]

def observer():
    p=ROOT/'tools/observe_shoulder_support.py'
    assert p.exists(), 'paired command observer missing'
    spec=importlib.util.spec_from_file_location('support_observer',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def pair():
    return ({'received':10.,'mode_machine':5,'mode_pr':0,'mode':1,'q':.86,'dq':0.,'kp':40.,'kd':1.,'tau':0.},
            {'received':10.001,'mode_machine':5,'mode_pr':0,'q':.73,'dq':.01,'tau_est':5.2})

def test_reports_total_command_including_damping():
    out=observer().compare_pair(*pair(),now=10.01)
    assert out['ideal_total_nm']==pytest.approx(5.19)
    assert out['command']['q']==.86
    assert out['feedback']['q']==.73
    assert out['command_messages_sent']==0

@pytest.mark.parametrize('side,key,value',[(0,'received',9.),(1,'received',10.05),(0,'kp',float('nan')),(0,'mode',0),(1,'mode_machine',4),(0,'kp',-1.)])
def test_unreliable_pair_rejected(side,key,value):
    p=pair();p[side][key]=value
    with pytest.raises(ValueError):observer().compare_pair(*p,now=10.01)

def test_stationary_flag_uses_feedback_speed():
    p=pair();p[1]['dq']=.1
    assert observer().compare_pair(*p,now=10.01)['stationary'] is False
