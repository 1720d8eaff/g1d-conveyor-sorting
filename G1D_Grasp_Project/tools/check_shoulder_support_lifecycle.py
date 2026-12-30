#!/usr/bin/env python3
"""Synthetic lag-release stop sensitivity; not identified robot dynamics.

Offline only. Demonstrates whether a stop strategy depends on accurate support.
Neither a passing nor failing case certifies a real controller.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'onboard/trajectory_bridge'))
from g1_d_trajectory_bridge.shoulder_support_lifecycle import SupportLifecycle


def experiment(inertia, support_error):
    c=SupportLifecycle(kp=40,q_command=.86,tau=0,torque_cap=6,
                       torque_rate=1,reference_rate=.05,lower=-.5,upper=2)
    c.prepare(q_measured=.73,dq=0,age=0,support_nm=5.2)
    for _ in range(60):c.step(dt=.1,q=.73,dq=0,age=0)
    c.track(reference=.93,support_nm=5.2)
    for _ in range(40):c.step(dt=.1,q=.73,dq=0,age=0)
    c.cancel(q=.73,dq=.02,age=0)
    q=.73;v=.02;max_speed=abs(v);states=[]
    for i in range(8001):
        out=c.step(dt=.001,q=q,dq=v,age=0)
        states.append(dict(t=i*.001,q=q,dq=v,phase=out['phase']))
        max_speed=max(max_speed,abs(v))
        if out['phase'] in ('holding','recovery_required'):break
        gravity=5.2-support_error
        acceleration=(40*(out['q_command']-q)-v+out['tau_nm']-gravity)/inertia
        v+=acceleration*.001;q+=v*.001
    return dict(assumed_inertia_kg_m2=inertia,assumed_support_error_nm=support_error,
                final_phase=out['phase'],reason=out['reason'],max_speed_rad_s=max_speed,
                displacement_rad=q-.73,elapsed_s=states[-1]['t'],trace=states)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    cases=[experiment(j,e) for j in (.1,.25,.5,1.) for e in (0.,.36,-.36,.62,-.62)]
    result=dict(scope='Synthetic lag release with illustrative inertia and constant support errors; not calibrated robot dynamics',
                hardware_commands_sent=0,live_deployment_approved=False,
                exact_support_cases_pass=all(c['final_phase']=='holding' for c in cases if c['assumed_support_error_nm']==0),
                failed_cases=sum(c['final_phase']!='holding' for c in cases),cases=cases)
    with args.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
    print(json.dumps([{k:v for k,v in c.items() if k!='trace'} for c in cases],indent=2))


if __name__=='__main__':main()
