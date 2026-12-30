"""Recording hooks do not own or alter the robot control lifecycle."""
import json
import threading
import time

from g1_move.conveyor_hardware_workflow import HardwareWorkflow
from g1_move.conveyor_hardware_context import HardwareContext


def until(predicate):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.002)
    assert predicate()


class Adapter:
    def prepare(self, cancel, progress, **kwargs):
        return {'completed': True, 'run_dir': '/tmp/prepared'}

    def grasp(self, cancel, progress, **kwargs):
        return {'completed': True, 'physical_grasp_verified': False}

    def stop(self):
        return {'accepted': True}


class Recorder:
    def __init__(self):
        self.events = []

    def operation_started(self, op, rid):
        self.events.append(('start', op, rid))

    def operation_finished(self, op, rid, snapshot):
        self.events.append(('finish', op, rid, snapshot['stage']))

    def status(self):
        return {'available': True, 'recording': False, 'recent': []}

    def start(self, source='manual'):
        self.events.append(('manual_start', source))
        return self.status()

    def stop(self, reason='manual'):
        self.events.append(('manual_stop', reason))
        return self.status()

    def annotate(self, episode_id, label, note):
        self.events.append(('annotation', episode_id, label, note))
        return self.status()

    def save(self, episode_id, label, note):
        self.events.append(('explicit_save', episode_id, label, note))
        return self.status()

    def discard(self, episode_id):
        self.events.append(('discard_buffer', episode_id))
        return self.status()


def test_hooks_cover_prepare_and_grasp_without_changing_results():
    recorder = Recorder()
    workflow = HardwareWorkflow(Adapter(), recorder=recorder)
    workflow.COUNTDOWN_S = 0
    assert workflow.start_preaction()['accepted']
    until(lambda: not workflow.snapshot()['busy'])
    assert workflow.snapshot()['stage'] == 'prepared'
    assert workflow.start_grasp()['accepted']
    until(lambda: not workflow.snapshot()['busy'])
    assert [e[:2] for e in recorder.events] == [
        ('start', 'prepare'), ('finish', 'prepare'), ('start', 'grasp'), ('finish', 'grasp')]
    assert recorder.events[-1][-1] == 'completed'
    assert workflow.snapshot()['physical_grasp_verified'] is False


def test_stopping_prepared_pose_finishes_recording_after_stop_response():
    recorder = Recorder()
    workflow = HardwareWorkflow(Adapter(), recorder=recorder)
    workflow.start_preaction()
    until(lambda: not workflow.snapshot()['busy'])
    workflow.stop()
    until(lambda: not workflow.snapshot()['busy'])
    assert recorder.events[-1][0] == 'finish'
    assert recorder.events[-1][-1] == 'stopped'


def test_recorder_failure_does_not_cancel_motion_workflow():
    class Broken(Recorder):
        def operation_started(self, *args):
            raise OSError('disk full')
    workflow = HardwareWorkflow(Adapter(), recorder=Broken())
    assert workflow.start_preaction()['accepted']
    until(lambda: not workflow.snapshot()['busy'])
    assert workflow.snapshot()['stage'] == 'prepared'
    assert 'disk full' in workflow.snapshot()['recording_error']


def test_recording_actions_never_call_robot_or_workflow():
    class NoBoard:
        def request(self, *args):
            raise AssertionError('recording management must not command robot')
    context = HardwareContext(NoBoard(), lambda: {}, lambda _: b'')
    context.recorder = Recorder()
    assert context.recording_action({'action': 'start'})['accepted']
    assert context.recording_action({'action': 'stop'})['accepted']
    assert context.recording_action({'action': 'annotate', 'episode_id': 'test',
                                    'label': 'failure', 'note': '碰到方块，没有夹住'})['accepted']
    assert context.recorder.events == [('manual_start', 'manual'), ('manual_stop', 'manual'),
                                      ('annotation', 'test', 'failure', '碰到方块，没有夹住')]


def test_only_explicit_save_commits_buffer_and_discard_is_memory_only():
    context = HardwareContext(None, lambda: {}, lambda _: b'')
    context.recorder = Recorder()
    assert context.recording_action({'action': 'save', 'episode_id': 'test',
                                    'label': 'failure', 'note': '只在点击保存时写入'})['accepted']
    assert context.recording_action({'action': 'discard', 'episode_id': 'other'})['accepted']
    assert context.recorder.events == [('explicit_save', 'test', 'failure', '只在点击保存时写入'),
                                      ('discard_buffer', 'other')]


def test_recording_actions_reject_unexpected_parameters():
    import pytest
    context = HardwareContext(None, lambda: {}, lambda _: b'')
    context.recorder = Recorder()
    for payload in ({'action': 'start', 'trajectory': []}, {'action': 'move'},
                    {'action': 'annotate', 'label': 'failure'}):
        with pytest.raises(ValueError):
            context.recording_action(payload)
    assert context.recorder.events == []


def test_annotation_ack_is_independent_of_earlier_capture_error():
    class PreviousError(Recorder):
        def status(self):
            return dict(super().status(), error='previous recording was interrupted')
    context = HardwareContext(None, lambda: {}, lambda _: b'')
    context.recorder = PreviousError()
    result = context.recording_action({'action': 'annotate', 'episode_id': 'test',
                                       'label': 'failure', 'note': '碰到方块但没夹住'})
    assert result['accepted'] and result['error']
    assert context.recorder.events[-1] == ('annotation', 'test', 'failure', '碰到方块但没夹住')


def test_recorder_uses_requested_data_directory_without_reading_robot(tmp_path, monkeypatch):
    from g1_move import conveyor_recording
    from types import SimpleNamespace
    config = tmp_path/'config'
    config.mkdir()
    (config/'hardware.json').write_text(json.dumps({'forwarded_url': 'http://127.0.0.1:8878',
                                                  'token_file': 'run/token'}))
    target = tmp_path/'sorting/data/robot_trajectories'
    (config/'trajectory_recording.json').write_text(json.dumps({'web_directory': str(target)}))
    class ReadOnly:
        def __init__(self, *args, **kwargs): pass
        def request(self, *args): raise AssertionError('idle recorder must not poll robot')
    monkeypatch.setattr(conveyor_recording, 'BoardHTTPClient', ReadOnly)
    workflow = SimpleNamespace(snapshot=lambda: {}, adapter=SimpleNamespace(prepared=None))
    recorder = conveyor_recording.create_recorder(tmp_path, SimpleNamespace(workflow=workflow, baseline={}))
    try:
        assert recorder.status()['directory'] == str(target)
        assert target.is_dir() and not recorder.status()['recording']
    finally:
        recorder.close()
