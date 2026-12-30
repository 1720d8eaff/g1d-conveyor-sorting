#!/usr/bin/env python3
"""Receive rt/lowcmd and rt/lowstate only. No publisher or mode-switch client.

Reception-time pairing is not hardware timestamp synchronization. This tool
cannot prove publisher identity/exclusivity or certify a compensation gain.
"""
import argparse
import json
import math
from pathlib import Path
import threading
import time


def compare_pair(command, state, *, now):
    if command is None or state is None:
        raise ValueError('waiting for command and feedback')
    for data in (command, state):
        if not all(math.isfinite(v) for v in data.values()) or not math.isfinite(now):
            raise ValueError('nonfinite data')
        if not 0 <= now-data['received'] <= .1:
            raise ValueError('stale data or invalid timestamp')
        if data['mode_machine'] != 5 or data['mode_pr'] != 0:
            raise ValueError('unexpected robot mode')
    if abs(command['received']-state['received']) > .02:
        raise ValueError('reception times differ by more than 20 ms')
    if command['mode'] != 1 or command['kp'] <= 0 or command['kd'] < 0:
        raise ValueError('unexpected shoulder control mode/gains')
    proportional = command['kp']*(command['q']-state['q'])
    damping = command['kd']*(command['dq']-state['dq'])
    return dict(kind='sample', command=dict(command), feedback=dict(state),
                ideal_proportional_nm=proportional, ideal_damping_nm=damping,
                ideal_total_nm=proportional+damping+command['tau'],
                stationary=abs(state['dq']) <= .03,
                command_messages_sent=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface',default='eth0')
    parser.add_argument('--duration',type=float,default=10.)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not math.isfinite(args.duration) or not 0 < args.duration <= 60:
        parser.error('duration must be greater than zero and at most 60 s')
    # Deferred imports let offline tests inspect parsing without a DDS runtime.
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    output=args.output or Path('/tmp')/('g1d_support_commands_'+time.strftime('%Y%m%d_%H%M%S')+'.jsonl')
    lock=threading.Lock(); latest={'command':None,'state':None}; callbacks={'command':0,'state':0}
    def receive(which, message):
        try:
            motor=(message.motor_cmd if which=='command' else message.motor_state)[16]
            data=dict(received=time.monotonic(),mode_machine=int(message.mode_machine),
                      mode_pr=int(message.mode_pr),q=float(motor.q),dq=float(motor.dq))
            if which=='command':
                data.update(mode=int(motor.mode),kp=float(motor.kp),kd=float(motor.kd),tau=float(motor.tau))
            else:
                data['tau_est']=float(motor.tau_est)
        except (AttributeError,ValueError,IndexError,TypeError):
            data=None
        with lock:
            latest[which]=data;callbacks[which]+=1
    subs=[];accepted=rejected=0
    with output.open('x') as f:
        def emit(record):
            f.write(json.dumps(record,allow_nan=False)+'\n');f.flush()
        emit(dict(kind='metadata',scope='read-only shoulder motor 16',
                  pairing='receive times within 20 ms; not hardware synchronized',
                  publisher_identity_verified=False,command_messages_sent=0))
        print('SUPPORT_LOG='+str(output),flush=True)
        try:
            ChannelFactoryInitialize(0,args.interface)
            for topic,typ,which in [('rt/lowcmd',LowCmd_,'command'),('rt/lowstate',LowState_,'state')]:
                sub=ChannelSubscriber(topic,typ);subs.append(sub)
                sub.Init(lambda msg,w=which:receive(w,msg),10)
            deadline=time.monotonic()+args.duration
            while time.monotonic()<deadline:
                with lock:
                    command=latest['command'];state=latest['state']
                try:
                    record=compare_pair(command,state,now=time.monotonic());accepted+=1
                except ValueError as exc:
                    record=dict(kind='rejected',reason=str(exc),command_messages_sent=0);rejected+=1
                record['unix']=time.time();emit(record)
                time.sleep(.1)
        except KeyboardInterrupt:
            pass
        finally:
            for sub in subs:
                sub.Close()
            summary=dict(kind='summary',accepted=accepted,rejected=rejected,
                         callbacks=dict(callbacks),command_messages_sent=0)
            emit(summary);print(json.dumps(summary),flush=True)
    return 0 if accepted else 2


if __name__=='__main__':
    raise SystemExit(main())
