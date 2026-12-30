"""Loopback realtime model control; deliberately has no ROS/DDS transport."""
from __future__ import annotations
import argparse
import hmac
import json
import mimetypes
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .control import ControlSession, finite
from .core import project_root, save_json, utc_now

STATIC=Path(__file__).with_name('static')


class ControlRuntime:
    def __init__(self, root):
        from .control_model import MujocoScene
        self.scene=MujocoScene(root)
        self.axes,self.metadata=self.scene.axes,self.scene.metadata
        self.control=ControlSession(self.axes,self.scene.initial)
        self.lock=threading.Lock()
        self.done=threading.Event()
        self.jpeg=None; self.frame_at=None; self.render_error=None
        self.camera_state=dict(self.metadata.get('default_camera',{'azimuth':135.,'elevation':-14.,'distance':2.65}))
        self.render_ms=0.; self.frames=0
        self.started_at=utc_now()
        self.events=[]; self.last_status=None
        self.record=Path(root)/'runs'/f'control-{time.strftime("%Y%m%d-%H%M%S")}-{secrets.token_hex(3)}.json'
        self.threads=[threading.Thread(target=self._control_loop,name='control-tick',daemon=True),
                      threading.Thread(target=self._render_loop,name='mujoco-render',daemon=True)]
        for thread in self.threads: thread.start()

    def _control_loop(self):
        try:
            while not self.done.is_set():
                state=self.control.tick()
                with self.lock: frame_at=self.frame_at; error=self.render_error
                if state['status']!='locked' and (error or frame_at is None or time.monotonic()-frame_at>.6):
                    state=self.control.stop('画面更新中断，已停止并锁定')
                if state['status']!=self.last_status:
                    self.events.append({'at':utc_now(),'status':state['status'],'reason':state['reason'],'positions':state['positions']})
                    self.last_status=state['status']
                self.done.wait(.02)
        except Exception as exc:
            with self.lock: self.render_error=f'控制循环异常: {exc}'
            self.control.stop('控制循环异常，已停止并锁定')

    def _set_scene_positions(self,positions):
        self.scene.set_positions(positions)

    def _render_loop(self):
        try:
            while not self.done.is_set():
                start=time.monotonic()
                self._set_scene_positions(self.control.snapshot()['positions'])
                with self.lock: camera=dict(self.camera_state)
                jpeg=self.scene.render(camera)
                with self.lock:
                    self.jpeg=jpeg; self.frame_at=time.monotonic()
                    self.render_ms=(self.frame_at-start)*1000; self.frames+=1
                self.done.wait(max(0,getattr(self,'render_period',.05)-(time.monotonic()-start)))
        except Exception as exc:
            with self.lock: self.render_error=f'{type(exc).__name__}: {exc}'
            self.control.stop('模型渲染异常，已停止并锁定')
        finally:
            self.scene.close()

    def snapshot(self):
        state=self.control.snapshot()
        with self.lock:
            state['render']={'available':self.jpeg is not None,'age_s':None if self.frame_at is None else time.monotonic()-self.frame_at,
                             'error':self.render_error,'render_ms':self.render_ms,'frames':self.frames}
        return state

    def command(self,payload):
        if isinstance(payload,dict) and payload.get('action')=='enable':
            with self.lock:
                if self.render_error or self.frame_at is None or time.monotonic()-self.frame_at>.6:
                    raise ValueError('模型画面尚未就绪，不能启用控制')
        self.control.command(payload)
        return self.snapshot()

    def camera(self,payload):
        ranges={'azimuth':(-360.,360.),'elevation':(-80.,15.),'distance':(1.,5.)}
        if not isinstance(payload,dict) or not payload or set(payload)-set(ranges): raise ValueError('相机参数无效')
        result={}
        for name,value in payload.items():
            value=finite(value,name); lo,hi=ranges[name]
            result[name]=max(lo,min(hi,value))
        with self.lock:
            self.camera_state.update(result)
            return dict(self.camera_state)

    def frame(self):
        with self.lock: return self.jpeg

    def close(self):
        self.control.stop('控制台已关闭')
        self.done.set()
        for thread in self.threads: thread.join(timeout=3.)
        save_json(self.record,{'schema_version':1,'mode':'simulation','hardware_enabled':False,
                              'started_at':self.started_at,'ended_at':utc_now(),'model':self.metadata,
                              'events':self.events,'final_state':self.snapshot()})


def make_server(runtime,port=8767):
    token=secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(1.)
        def log_message(self,*args): pass
        def output(self,status,body,mime='application/json; charset=utf-8'):
            if not isinstance(body,bytes): body=json.dumps(body,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob:; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError): pass
        def host_ok(self):
            return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
        def do_GET(self):
            if not self.host_ok(): return self.output(403,{'error':'Host 不匹配'})
            path=urlsplit(self.path).path
            if path=='/api/bootstrap': return self.output(200,{'token':token,'axes':runtime.axes,'state':runtime.snapshot(),'model':runtime.metadata})
            if path=='/api/state': return self.output(200,runtime.snapshot())
            if path=='/frame.jpg':
                frame=runtime.frame()
                return self.output(200,frame,'image/jpeg') if frame else self.output(503,{'error':'模型画面准备中'})
            files={'/':'control.html','/control.html':'control.html','/control.css':'control.css','/control.js':'control.js'}
            if path not in files: return self.output(404,{'error':'未找到'})
            file=STATIC/files[path]
            try: body=file.read_bytes()
            except OSError: return self.output(404,{'error':'界面尚未安装'})
            self.output(200,body,(mimetypes.guess_type(file.name)[0] or 'application/octet-stream')+'; charset=utf-8')
        def do_POST(self):
            if not self.host_ok() or self.headers.get('Origin')!='http://'+self.headers.get('Host','') or not hmac.compare_digest(self.headers.get('X-Control-Token',''),token):
                return self.output(403,{'error':'控制请求需要本页授权且必须同源'})
            try:
                if self.headers.get('Content-Type','').split(';')[0]!='application/json': raise ValueError('请求需要 JSON')
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=8192: raise ValueError('请求大小无效')
                payload=json.loads(self.rfile.read(size),parse_constant=lambda v: (_ for _ in ()).throw(ValueError('不能使用 NaN 或 Infinity')))
                if not isinstance(payload,dict): raise ValueError('请求必须是对象')
                path=urlsplit(self.path).path
                if path=='/api/command': return self.output(200,runtime.command(payload))
                if path=='/api/camera': return self.output(200,runtime.camera(payload))
                if path in ('/api/precision/prepare','/api/precision/tracking'):
                    method=getattr(runtime,'precision_'+path.rsplit('/',1)[-1],None)
                    if method is None:raise ValueError('当前入口未开放上半身重力试验')
                    return self.output(200,method(payload))
                if path=='/api/precision/begin':
                    method=getattr(runtime,'precision_begin',None)
                    if method is None:raise ValueError('当前入口未开放真机承重试验')
                    return self.output(200,method(payload))
                if path=='/api/precision/restore':
                    method=getattr(runtime,'precision_restore',None)
                    if method is None:raise ValueError('当前入口未开放B')
                    return self.output(200,method(payload))
                if path in ('/api/arm','/api/disarm'):
                    method=getattr(runtime,path.rsplit('/',1)[-1],None)
                    if method is None:raise ValueError('仿真入口不提供真机控制权操作')
                    return self.output(200,method(payload))
                return self.output(404,{'error':'未找到'})
            except TimeoutError:
                return self.output(408,{'error':'请求读取超时，指令未执行'})
            except (ValueError,TypeError,KeyError) as exc:
                return self.output(400,{'error':str(exc),'state':runtime.snapshot()})
            except Exception as exc:
                runtime.control.stop('服务异常，已停止并锁定')
                return self.output(500,{'error':str(exc),'state':runtime.snapshot()})
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def serve(root,port=8767,hardware=False):
    if hardware:
        from .hardware_control import HardwareRuntime
        runtime=HardwareRuntime(root)
    else:
        runtime=ControlRuntime(root)
    server=None
    try:
        server=make_server(runtime,port)
        label='真机控制台（默认不接管，需手动 ARM）' if hardware else '仿真控制台（没有连接真机）'
        print(f'G1-D {label}：http://127.0.0.1:{server.server_port}',flush=True)
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt: pass
    finally:
        if server: server.server_close()
        runtime.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description='G1-D MuJoCo 实时模型控制')
    parser.add_argument('--root',type=Path,default=project_root())
    parser.add_argument('--port',type=int)
    parser.add_argument('--hardware',action='store_true')
    args=parser.parse_args(argv)
    serve(args.root,args.port if args.port is not None else (8768 if args.hardware else 8767),args.hardware)

if __name__=='__main__': main()
