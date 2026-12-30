"""Offline regression for startup transport jitter and useful UI failures."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import threading
import time

import pytest

from g1_move.hardware_control import BoardHTTPClient
from g1_move.conveyor_hardware_adapter import RealHardwareAdapter


spec = importlib.util.spec_from_file_location('dynamic_runner_transport',
    Path(__file__).resolve().parents[1]/'tools/run_conveyor_dynamic_grasp.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@contextmanager
def delayed_state_server(delay):
    calls = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(self.path)
            time.sleep(delay)
            body = json.dumps(dict(backend_state='ARMED', feedback_fresh=True)).encode()
            try:
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # The active reader correctly times out before this reply.
        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(1)


def test_observed_458ms_jitter_is_allowed_only_before_arm_stream(tmp_path):
    token = tmp_path/'token'
    token.write_text('local-test-token-only')
    events = []
    with delayed_state_server(.458) as (url, requests):
        reader = runner.BoardStateReader(
            BoardHTTPClient(url, token, timeout=runner.WAIT_STATE_TIMEOUT_S),
            BoardHTTPClient(url, token, timeout=runner.ACTIVE_STATE_TIMEOUT_S),
            lambda event, **fields: events.append(dict(event=event, **fields)))
        assert reader.read('waiting')['feedback_fresh'] is True
        with pytest.raises(runner.BoardStateReadError, match='运动中') as caught:
            reader.read('approaching', motion_active=True)
    assert requests == ['/state/live', '/state/live']  # No retry or action request.
    assert events[0]['elapsed_s'] >= .458
    assert caught.value.diagnostic['error_code'] == 'board_state_timeout'
    assert caught.value.diagnostic['timeout_s'] == .3
    assert events[-1]['event'] == 'board_state_error'


def test_cancel_is_not_wrapped_or_retried():
    calls = []
    class Board:
        timeout = .8
        def request(self, path):
            calls.append(path)
            raise KeyboardInterrupt('流程已取消')
    reader = runner.BoardStateReader(Board(), Board(), lambda *_args, **_fields: None)
    with pytest.raises(KeyboardInterrupt, match='流程已取消'):
        reader.read('waiting')
    assert calls == ['/state/live']


def test_http_rejection_remains_distinct_from_network_timeout():
    class Board:
        timeout = .8
        def request(self, path):
            raise ValueError('本次控制周期已停止')
    reader = runner.BoardStateReader(Board(), Board(), lambda *_args, **_fields: None)
    with pytest.raises(runner.BoardStateReadError) as caught:
        reader.read('waiting')
    assert caught.value.diagnostic['error_code'] == 'board_state_rejected'
    assert '本次控制周期已停止' in str(caught.value)


@pytest.mark.parametrize('via_file', [False, True])
def test_executor_error_reaches_ui_with_actual_reason(tmp_path, via_file):
    result = dict(status='error', completed=False,
                  error='启动等待阶段读取机器人状态失败（0.801 秒）：板端连接不可用：timed out')
    payload = json.dumps(result, ensure_ascii=False)
    if via_file:
        script = ('from pathlib import Path; '
                  f'Path("real_grasp_result.json").write_text({payload!r}); '
                  'print("executor exited after recording failure"); raise SystemExit(1)')
    else:
        script = f'print({payload!r}); raise SystemExit(1)'
    adapter = RealHardwareAdapter(tmp_path, None, inference=object())
    with pytest.raises(RuntimeError, match='启动等待阶段读取机器人状态失败') as caught:
        adapter._process([sys.executable, '-c', script], tmp_path,
                         'continuous_grasp', threading.Event())
    assert 'timed out' in str(caught.value)
    assert str(tmp_path/'continuous_grasp.log') in str(caught.value)


def test_old_result_does_not_replace_current_failure(tmp_path):
    stale = tmp_path/'real_grasp_result.json'
    stale.write_text(json.dumps(dict(error='old timeout')))
    os.utime(stale, (1, 1))
    adapter = RealHardwareAdapter(tmp_path, None, inference=object())
    with pytest.raises(RuntimeError, match='continuous_grasp 未完成') as caught:
        adapter._process([sys.executable, '-c', 'raise SystemExit(1)'], tmp_path,
                         'continuous_grasp', threading.Event())
    assert 'old timeout' not in str(caught.value)
