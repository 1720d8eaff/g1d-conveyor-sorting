"""Loopback-only web interface. This module never imports the GPU planner or ROS."""
from __future__ import annotations

import copy
import hmac
import json
import math
import mimetypes
import secrets
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STATIC = Path(__file__).with_name("static")
MAX_REQUEST = 1_048_576


def _goal(value, model=None):
    from .core import validate_goal
    result = validate_goal(value,model=model)
    if result.get('type')!='joint' and "quaternion_xyzw" not in result:
        raise ValueError("网页目标需要明确 xyzw 姿态")
    return result


def _same_goal(a, b):
    if a.get('speed_scale',1.)!=b.get('speed_scale',1.): return False
    if a.get('type')=='joint' or b.get('type')=='joint': return a==b
    return (a.get("frame") == b.get("frame") and a.get("position") == b.get("position")
            and len(a.get("quaternion_xyzw", [])) == len(b.get("quaternion_xyzw", [])) == 4
            and all(math.isclose(x, y, abs_tol=1e-12, rel_tol=0.)
                    for x, y in zip(a["quaternion_xyzw"], b["quaternion_xyzw"])))


class WebController:
    """Shared browser state; service remains the final execution authority."""
    def __init__(self, service):
        self.service = service
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.goal = {"frame": "torso_link", "position": [.30, .25, .10], "quaternion_xyzw": [0, 0, 0, 1]}
        self.offline = True
        self.generation = 0
        self.last_plan = None
        self.plan_generation = None
        self.executing = False
        self.operations = {}
        self.context = {'group':'left_arm','payload_id':'empty','station_id':'default'}

    def set_context(self, context):
        value=self.service.resolve_context(context)
        model=self.service.model_for_context(value) if hasattr(self.service,'model_for_context') else None
        with self.lock:
            if self.executing: raise ValueError('执行期间不能切换手臂、负载或工位')
            if any(op['status']=='running' for op in self.operations.values()):
                raise ValueError('任务进行中，不能切换规划上下文')
            if value!=self.context:
                self.context=value
                self._invalidate()
            return {'context':copy.deepcopy(value),'generation':self.generation,'plan_valid':self.plan_generation is not None,
                    'scene':self.service.scene_for_context(value) if hasattr(self.service,'scene_for_context') else self.service.scene(),
                    'model':{k:model[k] for k in ('base_link','joint_names','joint_limits')} if model else None}

    def _invalidate(self):
        self.generation += 1
        self.plan_generation = None

    def set_target(self, goal):
        if not isinstance(goal,dict): raise ValueError('目标必须是 JSON 对象')
        model=self.service.model_for_context(self.context) if goal.get('type')=='joint' and hasattr(self.service,'model_for_context') else None
        goal = _goal(goal,model=model)
        with self.lock:
            if self.executing:
                raise ValueError("执行期间不能修改目标；请先取消并确认保持状态")
            if goal != self.goal:
                self.goal = goal
                self._invalidate()
            return {"goal": copy.deepcopy(self.goal), "generation": self.generation, "plan_valid": self.plan_generation is not None}

    def set_mode(self, offline):
        if not isinstance(offline, bool):
            raise ValueError("offline 必须是布尔值")
        with self.lock:
            if self.executing:
                raise ValueError("执行期间不能切换状态来源")
            if self.offline != offline:
                self.offline = offline
                self._invalidate()
        return {"offline": self.offline, "generation": self.generation}

    def update_scene(self, scene):
        with self.lock:
            if self.executing:
                raise ValueError("执行期间不能修改障碍；请先取消并确认保持状态")
            # Scene confirmation is never granted by this editor.
            scene = copy.deepcopy(scene)
            scene["onsite_verified"] = False
            result = self.service.update_scene(scene)
            self._invalidate()
            return {"scene": result if isinstance(result, dict) else self.service.scene(), "generation": self.generation}

    def make_plan(self, goal=None, offline=True):
        with self.lock:
            self.set_target(goal or self.goal)
            self.set_mode(offline)
            generation = self.generation
            goal = copy.deepcopy(self.goal)
            context=copy.deepcopy(self.context)
            scene = self.service.scene_for_context(context) if hasattr(self.service,'scene_for_context') else self.service.scene()
        state = self.service.state(offline=offline)
        kwargs={'context':context} if hasattr(self.service,'resolve_context') else {}
        result = self.service.plan(goal, state=state, scene=scene,**kwargs)
        with self.lock:
            self.last_plan = copy.deepcopy(result)
            self.plan_generation = generation if generation == self.generation else None
        return {"artifact": result, "generation": generation, "plan_valid": self.plan_generation is not None}

    def _check_plan_model(self, artifact):
        model = self.service.model_for_context(artifact['context']) if artifact.get('context') and hasattr(self.service,'model_for_context') else getattr(self.service, "model", None)
        if (not model or artifact.get("model_id") != model.get("model_id")
                or not artifact.get("model_signature")
                or artifact["model_signature"] != model.get("model_signature")):
            raise ValueError("模型与规划记录不一致，请重新规划后回放")

    def load_plan(self, plan_id):
        with self.lock:
            if self.executing or any(op["status"] == "running" for op in self.operations.values()):
                raise ValueError("规划或执行进行中，不能切换计划记录")
            artifact = self.service.load_plan(plan_id)
            self._check_plan_model(artifact)
            self.context=copy.deepcopy(artifact.get('context',{'group':'left_arm','payload_id':'empty','station_id':'default'}))
            selected=self.service.model_for_context(self.context) if artifact['goal'].get('type')=='joint' and hasattr(self.service,'model_for_context') else None
            goal = _goal(artifact["goal"],model=selected)
            state = copy.deepcopy(artifact["source_state"])
            state["joint_positions"].update(artifact.get("fixed_joints", {}))
            geometry = self.geometry(state)
            current_scene = self.service.scene_for_context(self.context) if hasattr(self.service,'scene_for_context') else self.service.scene()
            scene_matches = artifact.get('source_scene',artifact["scene"]) == current_scene
            self._invalidate()
            self.goal = goal
            # Loading a recording never opts the user into live hardware queries.
            self.last_plan = copy.deepcopy(artifact)
            self.plan_generation = self.generation if scene_matches else None
            return {"artifact": artifact, "generation": self.generation,
                    "plan_valid": scene_matches, "readonly_history": not scene_matches,
                    "current_scene": current_scene, "preview_scene": copy.deepcopy(artifact["scene"]),
                    "state": state, "geometry": geometry, "goal": goal, "offline": self.offline,'context':copy.deepcopy(self.context)}

    def execute(self, plan_id, reviewed=False):
        with self.lock:
            if reviewed is not True:
                raise ValueError("请先审阅当前计划并明确确认")
            if self.offline and hasattr(self.service,'precision_status'):
                raise ValueError('离线回放模式禁止执行，请明确切换实时状态并重新规划')
            plan = self.last_plan
            if not plan or plan_id != plan.get("plan_id") or self.plan_generation != self.generation:
                raise ValueError("计划已失效或不是当前计划，请重新规划并审阅")
            if plan.get("provenance") != "live":
                raise ValueError("离线计划仅可回放，不能执行真机")
            current_scene=self.service.scene_for_context(self.context) if hasattr(self.service,'scene_for_context') else self.service.scene()
            if not _same_goal(plan.get("goal", {}), self.goal) or plan.get('source_scene',plan.get("scene")) != current_scene or plan.get('context',self.context)!=self.context:
                self._invalidate()
                raise ValueError("目标或场景已改变，请重新规划")
            if self.executing:
                raise ValueError("已有执行请求，禁止重复执行")
            self.executing = True
            # Every attempt consumes review. No retry can reuse this plan.
            self.plan_generation = None
        try:
            return self.service.execute(plan_id, reviewed=True)
        finally:
            with self.lock:
                self.executing = False

    def cancel(self, goal_id):
        if not isinstance(goal_id, str) or not goal_id or len(goal_id) > 128:
            raise ValueError("需要明确的执行 goal_id")
        return self.service.cancel(goal_id)

    def execution(self):
        if self.offline and hasattr(self.service,'precision_status'):
            return {'running':False,'outstanding':False,'gateway_owned_goal_id':None,'activity_known':True,'state':'offline','note':'离线工作台不查询机器人'}
        reader = getattr(self.service, "active_execution", None)
        try:
            return reader() if reader else {"running": self.executing, "activity_known": False, "state": "unknown"}
        except Exception as exc:
            return {"running": self.executing, "activity_known": False, "state": "unknown", "error": str(exc)}

    def geometry(self, state=None, plan_id=None):
        if plan_id is not None:
            with self.lock:
                artifact = self.last_plan
                if not artifact or artifact.get("plan_id") != plan_id:
                    raise ValueError("回放需要当前计划记录")
                try:
                    self._check_plan_model(artifact)
                except ValueError:
                    self._invalidate()
                    raise
        method = getattr(self.service, "geometry", None)
        if method:
            return method(state=state,context=self.context) if hasattr(self.service,'model_for_context') else method(state=state)
        return {"frame": "torso_link", "links": [], "boxes": [], "spheres": [], "segments": []}

    def bootstrap(self):
        report = self.service.doctor()
        state = self.service.state(offline=True)
        geometry = self.geometry(state)
        if geometry.get("tool"):
            with self.lock:
                if self.generation == 0:
                    self.goal = {"frame": "torso_link", **geometry["tool"]}
        return {"token": self.token, "doctor": report, "state": state,
                "scene": self.service.scene(), "geometry": geometry, "goal": self.goal,
                "offline": self.offline, "generation": self.generation, "execution": self.execution(),
                'context':copy.deepcopy(self.context),'precision':self.service.precision_status() if hasattr(self.service,'precision_status') else None}

    def start(self, kind, function):
        op_id = str(uuid.uuid4())
        with self.lock:
            if any(op["status"] == "running" and op["kind"] in ("plan", "execute") for op in self.operations.values()):
                raise ValueError("已有规划或执行任务，请等待完成或取消")
            self.operations[op_id] = {"id": op_id, "kind": kind, "status": "running"}
            completed = [key for key, op in self.operations.items() if op["status"] != "running"]
            for key in completed[:-30]:
                self.operations.pop(key, None)
        def worker():
            try:
                result = function()
                update = {"status": "completed", "result": result}
            except Exception as exc:
                update = {"status": "failed", "error": str(exc), "error_type": type(exc).__name__}
            with self.lock:
                self.operations[op_id].update(update)
        threading.Thread(target=worker, name=f"web-{kind}", daemon=True).start()
        return {"operation_id": op_id}

    def operation(self, op_id):
        with self.lock:
            if op_id not in self.operations:
                raise ValueError("未知任务")
            return copy.deepcopy(self.operations[op_id])


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_server(service, host="127.0.0.1", port=8765):
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("网页仅允许监听 127.0.0.1 / localhost")
    controller = WebController(service)

    class Handler(BaseHTTPRequestHandler):
        server_version = "G1MoveLocal/1"
        def log_message(self, *_):
            pass
        def _json(self, status, value):
            content = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self._send(status, content, "application/json; charset=utf-8")
        def _send(self, status, content, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(content)
        def _guard(self, mutation=False):
            allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            host_header = self.headers.get("Host", "")
            if host_header not in allowed_hosts:
                self._json(403, {"error": "拒绝非本机 Host"}); return False
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{host_header}":
                self._json(403, {"error": "拒绝跨站请求"}); return False
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                self._json(403, {"error": "拒绝跨站请求"}); return False
            if mutation:
                if not hmac.compare_digest(self.headers.get("X-G1-Token", ""), controller.token):
                    self._json(403, {"error": "本机会话凭据无效，请刷新页面"}); return False
                if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                    self._json(415, {"error": "仅接受 application/json"}); return False
            return True
        def do_GET(self):
            if not self._guard(): return
            url = urlparse(self.path)
            try:
                if url.path == "/api/bootstrap": return self._json(200, controller.bootstrap())
                if url.path == "/api/state":
                    mode = parse_qs(url.query,keep_blank_values=True).get("offline", ["1"])
                    if len(mode)!=1 or mode[0] not in ('0','1'): raise ValueError('offline 只能是 0 或 1')
                    offline = mode[0] == "1"
                    state = service.state(offline=offline)
                    return self._json(200, {"state": state, "geometry": controller.geometry(state)})
                if url.path == "/api/scene": return self._json(200, service.scene())
                if url.path == "/api/execution": return self._json(200, controller.execution())
                if url.path == '/api/precision/status': return self._json(200,service.precision_status())
                if url.path.startswith("/api/operations/"):
                    return self._json(200, controller.operation(url.path.rsplit("/", 1)[-1]))
                name = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css",
                        '/precision':'precision.html','/precision.js':'precision.js','/precision.css':'precision.css'}.get(url.path)
                if name:
                    return self._send(200, (STATIC / name).read_bytes(), mimetypes.guess_type(name)[0] + "; charset=utf-8")
                return self._json(404, {"error": "未找到"})
            except (ValueError, FileNotFoundError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:
                self._json(503, {"error": str(exc), "error_type": type(exc).__name__})
        def do_POST(self):
            if not self._guard(mutation=True): return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST:
                    return self._json(413, {"error": "请求体大小无效"})
                payload = json.loads(self.rfile.read(length), parse_constant=lambda value: (_ for _ in ()).throw(ValueError("禁止非有限数值")))
                if not isinstance(payload, dict): raise ValueError("请求体必须为 JSON 对象")
                path = urlparse(self.path).path
                if path == "/api/target": result = controller.set_target(payload["goal"])
                elif path == "/api/mode": result = controller.set_mode(payload["offline"])
                elif path == '/api/context': result=controller.set_context(payload['context'])
                elif path.startswith('/api/precision/'):
                    from .precision_service import precision_action
                    result=precision_action(service.root,path.rsplit('/',1)[-1],payload)
                elif path == "/api/scene": result = controller.update_scene(payload["scene"])
                elif path == "/api/load_plan": result = controller.load_plan(payload["plan_id"])
                elif path == "/api/geometry": result = controller.geometry(payload.get("state"), payload.get("plan_id"))
                elif path == "/api/plan": result = controller.start("plan", lambda: controller.make_plan(payload.get("goal"), payload.get("offline", True)))
                elif path == "/api/execute": result = controller.start("execute", lambda: controller.execute(payload["plan_id"], payload.get("reviewed", False)))
                elif path == "/api/cancel": result = controller.cancel(payload["goal_id"])
                else: return self._json(404, {"error": "未找到"})
                self._json(202 if "operation_id" in result else 200, result)
            except (KeyError, ValueError, TypeError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:
                self._json(503, {"error": str(exc), "error_type": type(exc).__name__})
        def do_OPTIONS(self):
            self._json(403, {"error": "不允许跨域访问"})

    server = LocalServer((host, port), Handler)
    server.controller = controller
    return server


def serve(root=None, host="127.0.0.1", port=8765):
    from g1_move.service import ProjectService
    service = ProjectService(root=root)
    server = create_server(service, host=host, port=port)
    print(f"G1 Move 本地界面：http://127.0.0.1:{server.server_port}（默认离线预览）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="G1 Move 本地网页")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    serve(args.root, args.host, args.port)
