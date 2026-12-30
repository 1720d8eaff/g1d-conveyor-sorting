"""Control safety behavior without GPU, ROS or robot access."""
import pytest
from g1_move.control import ControlSession

class Clock:
    def __init__(self): self.now = 100.
    def __call__(self): return self.now
    def advance(self, dt): self.now += dt

@pytest.fixture
def control():
    clock = Clock()
    axes = [dict(name='a',label='臂',group='left',unit='rad',min=-1.,max=1.,velocity=.25,home=0.),
            dict(name='lift',label='升降',group='body',unit='m',min=0.,max=.42,velocity=.04,home=.15)]
    return ControlSession(axes, {'a':.1,'lift':.2}, clock=clock), clock

def enable(s, client='tab1'):
    return s.command({'action':'enable','client_id':client,'epoch':s.snapshot()['epoch']})

def cmd(s, lease, seq, action, **kwargs):
    return s.command(dict(action=action,client_id=lease['owner'],lease=lease['lease'],epoch=lease['epoch'],seq=seq,**kwargs))

def test_motion_is_bounded_and_release_stops(control):
    s,c=control; lease=enable(s)
    cmd(s,lease,1,'jog',axis='a',direction=1,speed_scale=1)
    c.advance(.04); assert s.tick()['positions']['a']==pytest.approx(.11)
    cmd(s,lease,2,'halt'); c.advance(.04)
    assert s.tick()['positions']['a']==pytest.approx(.11)

def test_stop_revokes_delayed_packets_even_after_reenable(control):
    s,c=control; old=enable(s)
    s.command({'action':'stop'}); new=enable(s)
    with pytest.raises(ValueError): cmd(s,old,1,'jog',axis='a',direction=1,speed_scale=1)
    c.advance(.04); assert s.tick()['positions']['a']==.1
    cmd(s,new,1,'jog',axis='a',direction=-1,speed_scale=1)
    c.advance(.04); assert s.tick()['positions']['a']==pytest.approx(.09)

def test_heartbeat_does_not_renew_movement_intent(control):
    s,c=control; lease=enable(s)
    cmd(s,lease,1,'jog',axis='a',direction=1,speed_scale=1)
    for seq in range(2,12):
        c.advance(.04)
        if seq < 10: cmd(s,lease,seq,'heartbeat')
        s.tick()
    assert s.snapshot()['status']=='locked'
    assert s.snapshot()['positions']['a'] < .2

def test_control_loop_stall_locks_without_large_jump(control):
    s,c=control; lease=enable(s)
    cmd(s,lease,1,'jog',axis='a',direction=1,speed_scale=1)
    c.advance(.2); state=s.tick()
    assert state['status']=='locked' and state['positions']['a']==.1

def test_idle_lease_expires_and_other_tab_cannot_steal(control):
    s,c=control; enable(s)
    with pytest.raises(ValueError): enable(s,'tab2')
    c.advance(.7); assert s.tick()['status']=='locked'
    assert enable(s,'tab2')['owner']=='tab2'

def test_home_is_slow_group_scoped_and_interruptible(control):
    s,c=control; lease=enable(s)
    cmd(s,lease,1,'home',group='left',speed_scale=.5)
    c.advance(.04); state=s.tick()
    assert state['positions']==pytest.approx({'a':.095,'lift':.2})
    s.command({'action':'stop'}); c.advance(.04)
    assert s.tick()['positions']['a']==pytest.approx(.095)

@pytest.mark.parametrize('bad', [float('nan'),float('inf'),True,0,1.1,'1'])
def test_invalid_speed_locks_owner(control,bad):
    s,c=control; lease=enable(s)
    with pytest.raises(ValueError): cmd(s,lease,1,'jog',axis='a',direction=1,speed_scale=bad)
    assert s.snapshot()['status']=='locked'

def test_reordered_packet_cannot_overwrite_stop_intent(control):
    s,c=control; lease=enable(s)
    cmd(s,lease,2,'halt')
    with pytest.raises(ValueError): cmd(s,lease,1,'jog',axis='a',direction=1,speed_scale=1)
    c.advance(.02); assert s.tick()['positions']['a']==.1

def test_limit_and_fixed_scope(control):
    s,c=control; lease=enable(s)
    for seq in range(1,160):
        cmd(s,lease,seq,'jog',axis='a',direction=1,speed_scale=1)
        c.advance(.04); s.tick()
    assert s.snapshot()['positions']['a']==1.
    with pytest.raises(ValueError): cmd(s,lease,160,'jog',axis='Right_Wheel_Joint',direction=1,speed_scale=1)
    assert s.snapshot()['status']=='locked'

def test_cannot_enable_hardware_mode(control):
    s,c=control
    with pytest.raises(ValueError): s.command({'action':'enable','client_id':'tab1','mode':'hardware'})
    assert s.snapshot()['hardware_enabled'] is False


def test_delayed_enable_cannot_unlock_after_stop(control):
    s,c=control
    pending={'action':'enable','client_id':'tab1','epoch':s.snapshot()['epoch']}
    s.command({'action':'stop'})
    with pytest.raises(ValueError): s.command(pending)
    assert s.snapshot()['status']=='locked'
