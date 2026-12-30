"""The public entry point. Commands never ARM the robot."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from .core import load_json,project_root
from .service import ProjectService


def main(argv=None):
    parser=argparse.ArgumentParser(prog='g1-move',description='G1-D 上半身运动与分拣精度工作台；默认不运动真实机器人')
    parser.add_argument('--root',type=Path,default=project_root())
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('doctor',help='本机环境与验证状态')
    deploy=sub.add_parser('deploy',help='分模块部署与实验向导；本地检查、演练和记录，不连接机器人')
    deploy.add_argument('--port',type=int,default=8772)
    deploy.add_argument('--host',default='127.0.0.1')
    from .grasp_cli import add_arguments,dispatch as grasp_dispatch
    grasp=sub.add_parser('grasp',help='离线多物体抓取、Open3D场景与模型对照；不连接机器人')
    add_arguments(grasp)
    control=sub.add_parser('control',help='MuJoCo 实时模型控制：腰部、升降与双臂；不连接真机')
    control.add_argument('--port',type=int)
    control.add_argument('--hardware',action='store_true',help='连接已部署板端，默认不 ARM')
    conveyor=sub.add_parser('conveyor-sim',help='传送带方块与腰臂协同跟踪仿真；不连接真机')
    conveyor.add_argument('--port',type=int,default=8774)
    state=sub.add_parser('state',help='读取状态'); state.add_argument('--offline',action='store_true')
    plan=sub.add_parser('plan',help='规划并保存，不执行')
    target=plan.add_mutually_exclusive_group(required=True)
    target.add_argument('--position',nargs=3,type=float,metavar=('X','Y','Z'))
    target.add_argument('--joint-goal',type=Path,help='完整关节目标 JSON；用于腰部/上半身分段动作')
    plan.add_argument('--group',choices=['left_arm','right_arm','waist','upper_body'],default='left_arm')
    plan.add_argument('--payload',default='empty',help='已登记负载 ID')
    plan.add_argument('--station',default='default',help='已登记工位 ID')
    plan.add_argument('--quaternion',nargs=4,type=float,metavar=('X','Y','Z','W'))
    plan.add_argument('--offline',action='store_true'); plan.add_argument('--state-file',type=Path)
    plan.add_argument('--scene-file',type=Path)
    view=sub.add_parser('view',help='本地网页预览');view.add_argument('--port',type=int,default=8765)
    view.add_argument('--host',default='127.0.0.1')
    rviz=sub.add_parser('rviz',help='隔离 ROS 域中的轨迹回放');rviz.add_argument('plan_id')
    execute=sub.add_parser('execute',help='明确审阅后请求执行（不会自动 ARM）');execute.add_argument('plan_id')
    execute.add_argument('--reviewed',action='store_true',required=True)
    cancel=sub.add_parser('cancel',help='取消轨迹并查询是否仍保持姿态');cancel.add_argument('goal_id')
    precision=sub.add_parser('precision',help='独立测量、物品登记、离线流程与120次分拣验收；不连接机器人')
    precision.add_argument('action',choices=['status','manifest','measure','report','replay','register','plan-stage'])
    precision.add_argument('--input',type=Path,help='输入 JSON 数据文件')
    precision.add_argument('--output',type=Path,help='另存结果 JSON')
    dynamics=sub.add_parser('dynamics',help='在独立环境中计算离线重力候选；不下发力矩')
    dynamics.add_argument('--state',type=Path,required=True)
    dynamics.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=='deploy':
        from .deployment_web import serve
        try:serve(args.root,host=args.host,port=args.port);return 0
        except (ValueError,OSError) as exc:
            print(str(exc),file=sys.stderr);return 2
    if args.command=='grasp':
        try:return grasp_dispatch(args)
        except (ValueError,KeyError,RuntimeError,OSError,subprocess.TimeoutExpired) as exc:
            print(json.dumps({'error':str(exc),'execution_allowed':False},ensure_ascii=False),file=sys.stderr);return 2
    if args.command=='dynamics':
        python=args.root/'.venv-dynamics/bin/python'
        if not python.is_file():
            print('尚未安装独立动力学环境，请参阅上半身精度说明。',file=sys.stderr);return 2
        env=os.environ.copy();env['PYTHONPATH']=str(args.root/'src')+os.pathsep+env.get('PYTHONPATH','')
        return subprocess.call([str(python),'-m','g1_move.dynamics','--root',str(args.root),
                                '--state',str(args.state),'--output',str(args.output)],env=env)
    if args.command in ('control','conveyor-sim'):
        python=Path(os.environ.get('G1_MOVE_MUJOCO_PYTHON',args.root.parent/'Documents/MuJoCo/.venv/bin/python'))
        if not python.is_file():
            print(f'未找到已有 MuJoCo 环境：{python}；可设置 G1_MOVE_MUJOCO_PYTHON。',file=sys.stderr)
            return 2
        env=os.environ.copy()
        env.setdefault('MUJOCO_GL','egl')
        env['PYTHONPATH']=str(args.root/'src')+os.pathsep+env.get('PYTHONPATH','')
        if args.command=='conveyor-sim':
            command=[str(python),'-m','g1_move.conveyor_web','--root',str(args.root),'--port',str(args.port)]
        else:
            port=args.port if args.port is not None else (8768 if args.hardware else 8767)
            command=[str(python),'-m','g1_move.control_web','--root',str(args.root),'--port',str(port)]
            if args.hardware:command.append('--hardware')
        os.execve(str(python),command,env)
    service=ProjectService(args.root)
    try:
        if args.command=='doctor': result=service.doctor()
        elif args.command=='state':result=service.state(offline=args.offline)
        elif args.command=='plan':
            context={'group':args.group,'payload_id':args.payload,'station_id':args.station}
            goal=load_json(args.joint_goal) if args.joint_goal else {'frame':'torso_link','position':args.position}
            if args.quaternion:goal['quaternion_xyzw']=args.quaternion
            state=load_json(args.state_file) if args.state_file else service.state(offline=args.offline)
            if args.state_file and state.get('provenance')=='live':
                raise ValueError('文件状态只能用于离线规划；实时来源必须由网关读取')
            result=service.plan(goal,state=state,scene=load_json(args.scene_file) if args.scene_file else None,context=context)
            print(json.dumps({'plan_id':result['plan_id'],'artifact':str(args.root/'runs'/result['plan_id']/'plan.json'),
                              'checks':result['checks'],'timing':result['timing']},ensure_ascii=False,indent=2))
            return 0 if result['checks']['passed'] else 2
        elif args.command=='view':
            from .web import serve
            serve(root=args.root,host=args.host,port=args.port);return 0
        elif args.command=='rviz':
            service.load_plan(args.plan_id)
            return subprocess.call([str(args.root/'tools/rviz.sh'),str(args.root/'runs'/args.plan_id/'plan.json')])
        elif args.command=='execute':result=service.execute(args.plan_id,args.reviewed)
        elif args.command=='cancel':result=service.cancel(args.goal_id)
        elif args.command=='precision':
            from .precision_service import precision_action
            if args.action=='status':result=service.precision_status()
            else:
                payload=load_json(args.input) if args.input else {}
                if args.action=='measure' and 'measurement' not in payload:payload={'measurement':payload}
                if args.action=='register' and 'catalog' not in payload:payload={'catalog':payload}
                result=precision_action(args.root,args.action,payload)
            if args.output:
                from .core import save_json
                save_json(args.output,result)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False));return 0
    except (ValueError,RuntimeError,OSError,KeyError) as exc:
        print(json.dumps({'error':str(exc)},ensure_ascii=False),file=sys.stderr);return 2
    finally:
        service.close()

if __name__=='__main__':raise SystemExit(main())
