"""Column requests exercise the real state machine with no robot transport."""
import importlib
import json
import threading
import time
from pathlib import Path
import subprocess
import sys

import pytest


BOOT = '56a4be91-2e76-4196-bb40-719183930750'
OTHER_BOOT = '9895e68b-1755-47f6-9690-e17155caee8f'


def column_class():
    spec = importlib.util.find_spec('g1_move.conveyor_column')
    assert spec is not None, 'Column controller has not been implemented'
    return importlib.import_module('g1_move.conveyor_column').ColumnController


def finished(controller):
    deadline = time.monotonic() + 3
    while controller.snapshot()['busy'] and time.monotonic() < deadline:
        time.sleep(.005)
    state = controller.snapshot()
    assert not state['busy'], state
    return state


def valid_result(action='raise15', **changes):
    return dict(action=action, completed=True, boot_id=BOOT, zero_feedback_m=-.0007,
                final_feedback_m=.1493 if action == 'raise15' else -.0007,
                final_height_cm=15. if action == 'raise15' else 0., target_cm=15.,
                stop_confirmed=True, **changes)


def test_constructor_and_snapshot_are_passive_and_raise_is_absolute_not_incremental():
    calls = []
    def run(action, cancel):
        calls.append(action)
        return valid_result()
    column = column_class()(run)
    assert column.snapshot()['zero_valid'] is False and calls == []
    assert column.start_raise()['accepted']
    assert finished(column)['height_m'] == pytest.approx(.15)
    assert column.start_raise()['accepted']
    assert finished(column)['target_cm'] == 15.
    assert calls == ['raise15', 'raise15']


def test_restoring_completed_same_boot_result_never_moves_column():
    calls=[]
    column=column_class()(lambda *args:calls.append(args))
    assert not column.restore_completed(valid_result(),OTHER_BOOT)
    assert not column.snapshot()['current_boot_verified']
    assert column.restore_completed(valid_result(),BOOT)
    assert column.snapshot()['height_m']==pytest.approx(.15)
    assert column.snapshot()['zero_valid']
    assert calls==[]


def test_zero_requires_literal_explicit_mechanical_bottom_confirmation():
    calls = []
    column = column_class()(lambda action, cancel: calls.append(action) or valid_result(action))
    for bad in (False, None, 1, 'true'):
        with pytest.raises(ValueError, match='最低'):
            column.start_zero(confirmed_mechanical_bottom=bad)
    assert calls == []
    assert column.start_zero(confirmed_mechanical_bottom=True)['accepted']
    state = finished(column)
    assert state['zero_valid'] and state['boot_id'] == BOOT
    column.observe_boot(OTHER_BOOT)
    assert column.snapshot()['zero_valid'] is False
    assert column.snapshot()['current_boot_verified'] is False


def test_duplicate_motion_is_idempotent_and_stop_waits_for_remote_ack():
    started, finish_stop = threading.Event(), threading.Event()
    calls = []
    def run(action, cancel):
        calls.append(action); started.set()
        assert cancel.wait(2)
        assert finish_stop.wait(2)
        return dict(action=action, completed=False, cancelled=True, stop_confirmed=True, boot_id=BOOT)
    column = column_class()(run)
    first = column.start_raise()
    assert started.wait(1)
    duplicate = column.start_raise()
    assert duplicate['accepted'] and duplicate['idempotent']
    assert duplicate['request_id'] == first['request_id']
    assert not column.start_zero(confirmed_mechanical_bottom=True)['accepted']
    stopped = column.stop()
    assert stopped['stage'] == 'stopping' and stopped['busy']
    assert not column.start_raise()['accepted']
    finish_stop.set()
    state = finished(column)
    assert state['stage'] == 'stopped' and state['stop_confirmed'] is True
    assert calls == ['raise15']


def test_missing_remote_stop_ack_latches_error_and_blocks_new_writer():
    column = column_class()(lambda action, cancel: dict(
        completed=False, cancelled=True, stop_confirmed=False, error='remote stop unverified'))
    column.start_raise()
    state = finished(column)
    assert state['stage'] == 'error' and state['stop_confirmed'] is False
    assert not state['can_raise'] and not column.start_raise()['accepted']


@pytest.mark.parametrize('change', [
    {'completed':False}, {'boot_id':'invalid'}, {'final_height_cm':30},
    {'final_feedback_m':float('nan')}, {'stop_confirmed':False},
])
def test_unverified_result_never_updates_reference(change):
    writes = []
    result = valid_result(); result.update(change)
    column = column_class()(lambda action, cancel: result, on_success=lambda value: writes.append(value))
    column.start_raise()
    assert finished(column)['stage'] == 'error'
    assert writes == []


def test_cancelled_success_does_not_publish_or_persist_arrival():
    started, release = threading.Event(), threading.Event()
    writes = []
    def run(action, cancel):
        started.set(); assert release.wait(2)
        return valid_result()
    column = column_class()(run, on_success=lambda value: writes.append(value))
    column.start_raise(); assert started.wait(1)
    column.stop(); release.set()
    assert finished(column)['stage'] == 'stopped'
    assert writes == []


@pytest.mark.parametrize('disconnect', [False, True])
def test_remote_supervisor_waits_for_actual_child_cleanup_on_stop_or_ssh_eof(tmp_path, disconnect):
    spec = importlib.util.find_spec('g1_move.conveyor_column_remote')
    assert spec is not None, 'Remote STOP supervisor has not been implemented'
    fake = tmp_path/'run'
    fake.write_text('''#!/usr/bin/python3
import pathlib, signal, time, sys
root=pathlib.Path(__file__).parent
def stop(signum, frame):
    time.sleep(.1)
    (root/'actual-stop').write_text('HeightAdjust(0) and child exit')
    print('操作已中断；若运动已开始，已请求控制器停止。', flush=True)
    sys.exit(130)
signal.signal(signal.SIGINT, stop)
(root/'started').write_text('yes')
while True: time.sleep(.01)
''')
    fake.chmod(0o700)
    (tmp_path/'state').mkdir()
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    (tmp_path/'state/mechanical-bottom.json').write_text(json.dumps(dict(
        schema_version=1, reference='mechanical_bottom', feedback_m=-.0007, boot_id=boot)))
    process = subprocess.Popen([sys.executable, spec.origin, str(tmp_path), 'raise15'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic()+3
        while not (tmp_path/'started').exists() and time.monotonic()<deadline:
            time.sleep(.01)
        assert (tmp_path/'started').exists()
        if disconnect:
            process.stdin.close(); process.stdin = None
        else:
            process.stdin.write('STOP\n'); process.stdin.flush()
        output, error = process.communicate(timeout=5)
        assert (tmp_path/'actual-stop').exists(), (output, error)
        result = json.loads(output.split('COLUMN_RESULT ')[-1])
        assert result['cancelled'] and result['stop_confirmed']
        assert not result['completed']
    finally:
        if process.poll() is None:
            process.kill(); process.wait()


def test_context_refuses_parallel_column_and_arm_owners_and_persists_only_current_boot(tmp_path):
    from g1_move.conveyor_hardware_context import HardwareContext
    started, release = threading.Event(), threading.Event()
    class Board:
        boot = BOOT
        def request(self, path, payload=None):
            assert path == '/state/live' and payload is None
            return dict(mode='hardware', hardware_enabled=True, feedback_fresh=True,
                lowstate_age=.001, control_released=True, backend_state='DISARMED',
                board_clock_id=self.boot)
    class Workflow:
        prepared = None
        def __init__(self): self.calls = []; self.adapter=self
        def snapshot(self): return dict(busy=False, stage='idle', error=None)
        def start_preaction(self, **kwargs): self.calls.append('prepare'); return dict(accepted=True)
        def start_grasp(self, **kwargs): self.calls.append('grasp'); return dict(accepted=True)
        def invalidate_prepared(self, reason): self.calls.append('invalidate'); return dict(accepted=True)
        def stop(self): self.calls.append('stop'); return dict(accepted=True)
    def run(action, cancel):
        started.set(); assert release.wait(2)
        return valid_result()
    config = tmp_path/'hardware.json'
    config.write_text(json.dumps({'lift_reference_m':.149, 'keep': 'existing'}))
    workflow, board = Workflow(), Board()
    context = HardwareContext(board, lambda: {}, lambda _: b'', workflow=workflow,
        column_runner=run, hardware_config_path=config)
    assert context.start_column_raise15()['accepted']; assert started.wait(1)
    assert not context.start_preaction()['accepted']
    assert not context.start_grasp()['accepted']
    release.set()
    state=finished(context.column)
    assert state['stage']=='completed'
    saved=json.loads(config.read_text())
    assert saved['lift_reference_m'] == pytest.approx(.15)
    assert saved['keep']=='existing'
    assert saved['lift_reference_source']['boot_id']==BOOT
    assert saved['lift_reference_source']['zero_confirmed_this_boot'] is True
    assert workflow.calls==['invalidate']
    # A reboot between operation and config publication must not relabel evidence.
    before=json.loads(config.read_text()); board.boot=OTHER_BOOT
    context.start_column_raise15()
    assert finished(context.column)['stage']=='error'
    before['lift_reference_source']['current_boot_verified'] = False
    assert json.loads(config.read_text())==before


def test_column_invalidates_persisted_reference_before_remote_motion_and_keeps_failure_invalid(tmp_path):
    from g1_move.conveyor_hardware_context import HardwareContext
    path = tmp_path/'hardware.json'
    path.write_text(json.dumps(dict(lift_reference_m=.149,
        lift_reference_source=dict(kind='column_motion_result_snapshot', boot_id=BOOT,
                                   current_boot_verified=True))))
    class Board:
        def request(self, path, payload=None):
            return dict(mode='hardware', hardware_enabled=True, feedback_fresh=True,
                lowstate_age=.001, control_released=True, backend_state='DISARMED',
                board_clock_id=BOOT)
    observed = []
    def run(action, cancel):
        observed.append(json.loads(path.read_text())['lift_reference_source']['current_boot_verified'])
        return dict(completed=False, cancelled=True, stop_confirmed=True)
    context = HardwareContext(Board(), lambda:{}, lambda _:b'', column_runner=run,
        hardware_config_path=path, lift_reference_m=.149,
        lift_reference_source=json.loads(path.read_text())['lift_reference_source'])
    assert context.start_column_raise15()['accepted']
    assert finished(context.column)['stage'] == 'stopped'
    assert observed == [False]
    assert json.loads(path.read_text())['lift_reference_source']['current_boot_verified'] is False


def test_fresh_ssh_result_cannot_promote_stale_or_armed_board_state(tmp_path):
    from g1_move.conveyor_hardware_context import HardwareContext
    class Board:
        def request(self, path, payload=None):
            return dict(mode='hardware',hardware_enabled=True,feedback_fresh=True,
                        lowstate_age=.001,control_released=False,backend_state='ARMED',board_clock_id=BOOT)
    calls=[]
    context=HardwareContext(Board(),lambda:{},lambda _:b'',
        column_runner=lambda action,cancel:calls.append(action) or valid_result())
    context.start_column_raise15()
    assert finished(context.column)['stage']=='error'
    assert calls==[]


def test_remote_supervisor_reads_only_this_absolute_motion_result(tmp_path):
    module=importlib.import_module('g1_move.conveyor_column_remote')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    (tmp_path/'state').mkdir()
    (tmp_path/'state/mechanical-bottom.json').write_text(json.dumps(dict(
        schema_version=1,reference='mechanical_bottom',feedback_m=-.149,boot_id=boot)))
    script=tmp_path/'run'
    script.write_text('''#!/usr/bin/python3
import json,pathlib,sys
root=pathlib.Path(__file__).parent
assert sys.argv[1]=='15'
run=root/'runs'/'current'; run.mkdir(parents=True)
boot=pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
(run/'result.json').write_text(json.dumps(dict(target_cm=15.,zero_feedback_m=-.149,
    final_feedback_m=.0003,final_height_cm=14.93,completed=True,boot_id=boot)))
print('记录：'+str(run),flush=True)
''')
    script.chmod(0o700)
    process=subprocess.Popen([sys.executable,module.__file__,str(tmp_path),'raise15'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        process.wait(timeout=3)
        output,error=process.communicate()
        result=json.loads(output.split('COLUMN_RESULT ')[-1])
        assert result['completed'] and result['stop_confirmed'], (result,error)
        assert result['final_height_cm']==14.93 and result['boot_id']==boot
        validated=importlib.import_module('g1_move.conveyor_column').validate_column_result(result,'raise15')
        assert validated['final_feedback_m']==.0003
    finally:
        if process.poll() is None: process.kill(); process.wait()


def test_remote_supervisor_refuses_old_boot_zero_before_starting_any_child(tmp_path):
    module=importlib.import_module('g1_move.conveyor_column_remote')
    (tmp_path/'state').mkdir()
    (tmp_path/'state/mechanical-bottom.json').write_text(json.dumps(dict(
        schema_version=1,reference='mechanical_bottom',feedback_m=0.,boot_id=OTHER_BOOT)))
    result=subprocess.run([sys.executable,module.__file__,str(tmp_path),'raise15'],
        input='',capture_output=True,text=True,timeout=3)
    record=json.loads(result.stdout.split('COLUMN_RESULT ')[-1])
    assert not record['completed'] and record['stop_confirmed']
    assert '重启' in record['error']


def test_context_stop_reaches_both_owners_and_blocks_restart_until_ack():
    from g1_move.conveyor_hardware_context import HardwareContext
    started,finish=threading.Event(),threading.Event()
    class Board:
        def request(self,path,payload=None):
            return dict(mode='hardware',hardware_enabled=True,feedback_fresh=True,lowstate_age=.001,
                control_released=True,backend_state='DISARMED',board_clock_id=BOOT)
    class Workflow:
        def __init__(self): self.stopped=False
        def snapshot(self): return dict(busy=self.stopped,stage='stopping' if self.stopped else 'idle')
        def stop(self): self.stopped=True; return dict(accepted=True)
    def run(action,cancel):
        started.set(); assert cancel.wait(2); assert finish.wait(2)
        return dict(completed=False,cancelled=True,stop_confirmed=True)
    workflow=Workflow()
    context=HardwareContext(Board(),lambda:{},lambda _:b'',workflow=workflow,column_runner=run)
    context.start_column_raise15(); assert started.wait(1)
    stopped=context.stop()
    assert workflow.stopped and stopped['column']['stage']=='stopping'
    assert not context.start_column_raise15()['accepted']
    finish.set()
    assert finished(context.column)['stage']=='stopped'


def test_stop_is_prompt_while_current_boot_result_publication_is_waiting():
    publishing,finish=threading.Event(),threading.Event()
    def publish(result):
        publishing.set(); assert finish.wait(2)
    column=column_class()(lambda action,cancel:valid_result(),on_success=publish)
    column.start_raise(); assert publishing.wait(1)
    stop_finished=threading.Event()
    stopper=threading.Thread(target=lambda:(column.stop(),stop_finished.set()))
    stopper.start()
    try:
        assert stop_finished.wait(.2), 'STOP must not wait for current-boot network verification'
    finally:
        finish.set(); stopper.join(2)
    assert finished(column)['stage']=='stopped'


def test_stop_invalidates_preaction_request_waiting_on_board_read():
    from g1_move.conveyor_hardware_context import HardwareContext
    reading,finish=threading.Event(),threading.Event()
    class Board:
        def request(self,path,payload=None):
            reading.set(); assert finish.wait(2)
            return dict(mode='hardware',hardware_enabled=True,feedback_fresh=True,lowstate_age=.001,
                control_released=True,backend_state='DISARMED',board_clock_id=BOOT)
    class Workflow:
        def __init__(self): self.started=False
        def snapshot(self): return dict(busy=False,stage='idle')
        def start_preaction(self,**kwargs): self.started=True; return dict(accepted=True)
        def stop(self): return dict(accepted=True)
    workflow=Workflow()
    context=HardwareContext(Board(),lambda:{},lambda _:b'',workflow=workflow,
        column_runner=lambda action,cancel:valid_result(),clock=lambda:0.,lift_reference_m=.15,
        lift_reference_source=dict(kind='column_motion_result_snapshot',boot_id=BOOT))
    context.lift_reference_source['current_boot_verified']=True
    replies=[]
    starter=threading.Thread(target=lambda:replies.append(context.start_preaction()))
    starter.start(); assert reading.wait(1)
    assert context.stop()['accepted']
    finish.set(); starter.join(2)
    assert replies and replies[0]['accepted'] is False
    assert not workflow.started


def test_stop_during_final_boot_read_never_persists_result(tmp_path):
    from g1_move.conveyor_hardware_context import HardwareContext
    reading,finish=threading.Event(),threading.Event()
    class Board:
        reads=0
        def request(self,path,payload=None):
            if path=='/conveyor/stop': return dict(accepted=True)
            self.reads+=1
            if self.reads==2:
                reading.set(); assert finish.wait(2)
            return dict(mode='hardware',hardware_enabled=True,feedback_fresh=True,lowstate_age=.001,
                control_released=True,backend_state='DISARMED',board_clock_id=BOOT)
    config=tmp_path/'hardware.json'; config.write_text('{"keep":"original"}')
    context=HardwareContext(Board(),lambda:{},lambda _:b'',column_runner=lambda action,cancel:valid_result(),
        clock=lambda:0.,hardware_config_path=config)
    context.start_column_raise15(); assert reading.wait(1)
    assert context.stop()['accepted']
    finish.set()
    assert finished(context.column)['stage']=='stopped'
    assert json.loads(config.read_text())=={'keep':'original'}


def test_new_motion_withdraws_previous_verified_height_even_if_cancelled():
    started=threading.Event(); calls=[]
    def run(action,cancel):
        calls.append(action)
        if len(calls)==1: return valid_result()
        started.set(); assert cancel.wait(2)
        return dict(completed=False,cancelled=True,stop_confirmed=True)
    column=column_class()(run)
    column.start_raise(); assert finished(column)['current_boot_verified'] is True
    column.start_raise(); assert started.wait(1)
    state=column.snapshot()
    try:
        assert state['current_boot_verified'] is False and state['height_m'] is None
    finally:
        column.stop()
    assert finished(column)['current_boot_verified'] is False
