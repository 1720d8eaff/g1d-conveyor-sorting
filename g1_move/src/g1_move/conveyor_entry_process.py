"""Spawn-isolated entry planning; this module owns no hardware connections.

The parent may block in ``advance`` on its search thread while the control
thread continues sending commands. ``close`` can interrupt that wait. Heavy
model imports and construction happen only in the child process.
"""
from copy import deepcopy
import math
import multiprocessing
from numbers import Real
from threading import Event, Lock
import time
import traceback


class EntryProcessError(RuntimeError):
    pass


def _finite(value, name, *, positive=False, maximum=None):
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or positive and value <= 0. or maximum is not None and value > maximum):
        raise ValueError('Invalid '+name)
    return float(value)


def _build_entry_search(payload):
    # Deliberately do not import BoardHTTPClient, ContinuousArmSession, vision
    # transports, SSH helpers, or any device writer into this worker factory.
    from .conveyor_dynamic_model import DynamicRobotModel
    from .conveyor_entry_window import EntryWindowSearch
    model = DynamicRobotModel(payload['root'], payload['prepared'], payload['cfg'])
    try:
        finder = EntryWindowSearch(model, payload['positions'], payload['command_positions'],
                                   payload['candidates'], **payload['finder_options'])
        return finder, model
    except BaseException:
        try:
            model.close()
        except BaseException:
            pass
        raise


def _entry_worker(connection, payload, factory):
    model = None
    request_id = None
    phase = 'initialize'
    try:
        began = time.monotonic()
        finder, model = factory(payload)
        connection.send(dict(kind='ready', initialization_elapsed_s=time.monotonic()-began))
        while True:
            try:
                request = connection.recv()
            except EOFError:
                return
            if request.get('kind') == 'close':
                return
            if request.get('kind') != 'advance':
                raise ValueError('Unknown entry process request')
            phase, request_id = 'advance', request['request_id']
            host_now = time.monotonic()
            delay = max(0., host_now-request['host_sent_s'])
            # Parent and child share the host monotonic timebase. The request
            # may have waited throughout imports and model cold initialization.
            actual_board_now = request['now_s']+delay
            result = finder.advance(actual_board_now, budget_s=request['budget_s'],
                **({'refine': True} if request.get('refine') else {}))
            if not isinstance(result, dict):
                raise TypeError('Entry finder did not return a dictionary')
            host_done = time.monotonic()
            result = dict(result, process_request_delay_s=delay,
                          process_child_pid=multiprocessing.current_process().pid)
            result['board_now_s'] = max(float(result.get('board_now_s', actual_board_now)),
                request['now_s']+max(0., host_done-request['host_sent_s']))
            connection.send(dict(kind='result', request_id=request_id, result=result,
                                 host_sent_s=host_done))
    except BrokenPipeError:
        return
    except BaseException as exc:
        try:
            connection.send(dict(kind='error', request_id=request_id, phase=phase,
                error_type=type(exc).__name__, error=str(exc),
                traceback=traceback.format_exc(limit=12)[-12000:]))
        except (EOFError, OSError):
            pass
    finally:
        if model is not None:
            try:
                model.close()
            except BaseException:
                pass
        connection.close()


class EntryWindowProcess:
    """Synchronous planning proxy with an interruptible, device-free child."""
    close_while_advancing = True

    def __init__(self, root, prepared, cfg, positions, command_positions, candidates,
                 finder_options=None, *, startup_timeout_s=45., response_timeout_s=8.,
                 worker_factory=None):
        self.startup_timeout_s = _finite(startup_timeout_s, 'startup timeout', positive=True)
        self.response_timeout_s = _finite(response_timeout_s, 'response timeout', positive=True)
        self._closed = Event()
        self._state_lock, self._advance_lock = Lock(), Lock()
        self._ready, self._request_id = False, 0
        self._context = multiprocessing.get_context('spawn')
        self._connection, child = self._context.Pipe(duplex=True)
        payload = deepcopy(dict(root=str(root), prepared=prepared, cfg=cfg,
            positions=positions, command_positions=command_positions, candidates=candidates,
            finder_options=finder_options or {}))
        self._process = self._context.Process(target=_entry_worker,
            args=(child, payload, worker_factory or _build_entry_search),
            name='conveyor-entry-planner', daemon=True)
        self._started_s = time.monotonic()
        try:
            self._process.start()
        except BaseException:
            self._connection.close()
            self._closed.set()
            raise
        finally:
            child.close()

    @property
    def is_alive(self):
        try:
            return self._process.is_alive()
        except ValueError:
            return False

    def _exitcode(self):
        try:
            return self._process.exitcode
        except ValueError as exc:
            if self._closed.is_set():
                raise EntryProcessError('entry process closed during advance') from exc
            raise

    def advance(self, now_s, budget_s=3., *, refine=False):
        now_s = _finite(now_s, 'current board time')
        budget_s = _finite(budget_s, 'slice budget', positive=True, maximum=60.)
        if not isinstance(refine, bool):
            raise ValueError('refine must be boolean')
        if self._closed.is_set():
            raise EntryProcessError('entry process closed')
        if not self._advance_lock.acquire(blocking=False):
            raise EntryProcessError('entry advance already in progress')
        try:
            if self._closed.is_set():
                raise EntryProcessError('entry process closed')
            self._request_id += 1
            request_id = self._request_id
            sent = time.monotonic()
            self._connection.send(dict(kind='advance', request_id=request_id,
                now_s=now_s, budget_s=budget_s, refine=refine, host_sent_s=sent))
            deadline = (sent+budget_s+self.response_timeout_s if self._ready else
                        self._started_s+self.startup_timeout_s)
            while True:
                if self._closed.is_set():
                    raise EntryProcessError('entry process closed during advance')
                if self._connection.poll(.02):
                    message = self._connection.recv()
                    if message.get('kind') == 'ready':
                        self._ready = True
                        deadline = time.monotonic()+budget_s+self.response_timeout_s
                        continue
                    if message.get('kind') == 'error':
                        raise EntryProcessError('entry child '+str(message.get('phase'))+' failed: '
                            +str(message.get('error_type'))+': '+str(message.get('error'))
                            +'\n'+str(message.get('traceback', '')))
                    if message.get('kind') != 'result' or message.get('request_id') != request_id:
                        raise EntryProcessError('entry child returned mismatched response')
                    result = message['result']
                    received = time.monotonic()
                    result['process_return_delay_s'] = max(0., received-message['host_sent_s'])
                    result['board_now_s'] = max(result['board_now_s'], now_s+received-sent)
                    if (result.get('status') == 'entry_found'
                            and result.get('entry_board_s', -math.inf) < result['board_now_s']-1e-9):
                        result.update(status='searching', reason='candidate_passed_in_process_transfer',
                                      candidate_not_passed=False, execution_allowed=False)
                        result.pop('plan', None)
                    if self._closed.is_set():
                        raise EntryProcessError('entry process closed during advance')
                    return result
                if not self.is_alive:
                    raise EntryProcessError('entry child exited without result, exitcode='
                                            +str(self._exitcode()))
                if time.monotonic() >= deadline:
                    phase = 'response' if self._ready else 'startup'
                    raise EntryProcessError('entry child '+phase+' timeout')
        except (EOFError, OSError) as exc:
            if self._closed.is_set():
                raise EntryProcessError('entry process closed during advance') from exc
            try:
                self._process.join(timeout=.01)
            except ValueError as closed:
                if self._closed.is_set():
                    raise EntryProcessError('entry process closed during advance') from closed
                raise
            exitcode = self._exitcode()
            self.close()
            raise EntryProcessError(f'entry child connection failed, exitcode={exitcode}: {exc}') from exc
        except EntryProcessError:
            self.close()
            raise
        finally:
            self._advance_lock.release()

    def close(self):
        """Cancel even a cold build or in-flight solve without its request lock."""
        with self._state_lock:
            if self._closed.is_set():
                return
            self._closed.set()
        # No hardware is owned by this process. OS teardown releases model
        # resources even when native initialization cannot run Python cleanup.
        try:
            if self.is_alive:
                self._process.terminate()
                self._process.join(timeout=.15)
                if self.is_alive:
                    self._process.kill()
                    self._process.join(timeout=.15)
        finally:
            self._connection.close()
            if not self.is_alive:
                self._process.close()
