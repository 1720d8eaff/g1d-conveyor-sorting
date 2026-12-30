"""Loopback tutorial UI. Only file checks, offline tools and progress records."""
from __future__ import annotations

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, urlparse

from .deployment_actions import execute_action, save_console_artifact, stage_operations

STATIC = Path(__file__).with_name('static')
MAX_REQUEST = 2_097_152


def create_server(root, host='127.0.0.1', port=8772, *, tracker=None):
    if host not in {'127.0.0.1', 'localhost'}:
        raise ValueError('部署向导仅允许本地回环访问')
    root = Path(root).resolve()
    if tracker is None:
        from .deployment import DeploymentTracker
        tracker = DeploymentTracker(root)
    token = secrets.token_urlsafe(32)
    mutation_lock = threading.Lock()

    def snapshot(value=None):
        value = tracker.snapshot() if value is None else value
        for stage in value.get('stages', []): stage['operations'] = stage_operations(stage['id'])
        return {**value, 'csrf_token': token, 'execution_allowed': False,
                'hardware_connected': False, 'hardware_state_known': False}

    class Handler(BaseHTTPRequestHandler):
        server_version = 'G1DeploymentLocal/1'

        def log_message(self, *_): pass

        def send(self, status, content, mime):
            self.send_response(status)
            for key, value in {'Content-Type': mime, 'Content-Length': str(len(content)),
                    'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
                    'X-Frame-Options': 'DENY', 'Referrer-Policy': 'no-referrer',
                    'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"}.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(content)

        def reply(self, status, value):
            self.send(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8')

        def guard(self, mutation=False):
            host_value = self.headers.get('Host', '')
            allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            if host_value not in allowed or self.headers.get('Sec-Fetch-Site') == 'cross-site':
                self.reply(403, {'error': '拒绝非本地或跨站请求'}); return False
            origin = self.headers.get('Origin')
            if origin is not None and origin != 'http://'+host_value:
                self.reply(403, {'error': '拒绝跨站请求'}); return False
            if mutation:
                if not hmac.compare_digest(self.headers.get('X-CSRF-Token', ''), token):
                    self.reply(403, {'error': '页面会话已失效，请刷新后再操作'}); return False
                if self.headers.get('Content-Type', '').split(';')[0].strip().lower() != 'application/json':
                    self.reply(415, {'error': '仅接受 JSON 数据'}); return False
            return True

        def do_GET(self):
            if not self.guard(): return
            url = urlparse(self.path)
            try:
                if url.path == '/api/deployment': return self.reply(200, snapshot())
                if url.path == '/api/deployment/artifact':
                    values = parse_qs(url.query).get('path', [])
                    if len(values) != 1: raise ValueError('需要唯一的报告路径')
                    return self.reply(200, tracker.read_artifact(values[0]))
                filename = {'/': 'deployment.html', '/deployment': 'deployment.html',
                            '/deployment.js': 'deployment.js', '/deployment.css': 'deployment.css'}.get(url.path)
                if filename:
                    mime = {'html': 'text/html', 'js': 'application/javascript', 'css': 'text/css'}[filename.rsplit('.', 1)[1]]
                    return self.send(200, (STATIC/filename).read_bytes(), mime+'; charset=utf-8')
                self.reply(404, {'error': '未找到此页面或接口'})
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.reply(400, {'error': str(exc), 'execution_allowed': False})
            except Exception as exc:
                self.reply(503, {'error': str(exc), 'error_type': type(exc).__name__, 'execution_allowed': False})

        def do_POST(self):
            if not self.guard(mutation=True): return
            path = urlparse(self.path).path
            if path not in {'/api/deployment/session', '/api/deployment/record', '/api/deployment/action', '/api/deployment/import'}:
                return self.reply(404, {'error': '此向导不提供该操作'})
            locked = False
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_REQUEST: raise ValueError('请求为空或超过 2 MB')
                raw = self.rfile.read(size)
                if len(raw) != size: raise ValueError('请求内容不完整')
                payload = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('JSON 不能包含非有限数值')))
                if not isinstance(payload, dict): raise ValueError('输入必须是 JSON 对象')
                locked = mutation_lock.acquire(blocking=False)
                if not locked: return self.reply(409, {'error': '另一项本地操作仍在进行，请完成后再试'})
                if path.endswith('/session'): result = snapshot(tracker.start_session(payload))
                elif path.endswith('/record'): result = snapshot(tracker.record(payload))
                elif path.endswith('/action'): result = execute_action(root, tracker, payload)
                else:
                    content = payload.get('content')
                    if not isinstance(content, dict): raise ValueError('导入文件必须是 JSON 对象')
                    name = payload.get('filename')
                    if not isinstance(name, str) or not name.lower().endswith('.json'): raise ValueError('请选择 JSON 文件')
                    saved = save_console_artifact(root, 'imports', name, content)
                    result = {'path': saved, 'execution_allowed': False, 'message': '已另存导入副本；原文件未修改'}
                self.reply(200, result)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.reply(400, {'error': str(exc), 'error_type': type(exc).__name__, 'execution_allowed': False})
            except Exception as exc:
                self.reply(503, {'error': str(exc), 'error_type': type(exc).__name__, 'execution_allowed': False})
            finally:
                if locked: mutation_lock.release()

        def do_OPTIONS(self): self.reply(403, {'error': '不允许跨域访问'})

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(15)
            return connection, address

    server = Server((host, port), Handler)
    server.tracker = tracker
    return server


def serve(root, host='127.0.0.1', port=8772):
    server = create_server(root, host, port)
    print(f'G1-D 部署与实验向导：http://127.0.0.1:{server.server_port}（本地检查与记录，不连接机器人）', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
