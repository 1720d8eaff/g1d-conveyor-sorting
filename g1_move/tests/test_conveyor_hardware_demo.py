import pytest

from g1_move.conveyor_hardware_demo import DemoWorkbench


class Clock:
    now = 100.
    def __call__(self):
        return self.now


def test_demo_column_preaction_recovery_retry_and_stop_are_isolated():
    clock = Clock()
    demo = DemoWorkbench(clock=clock)
    assert demo.snapshot()['demo_mode']
    assert not demo.snapshot()['workflow']['can_prepare']
    with pytest.raises(ValueError, match='15 cm'):
        demo.start_preaction()
    demo.start_column_raise15()
    clock.now += 3
    assert demo.snapshot()['column']['height_m'] == .15
    demo.start_column_raise15()
    clock.now += 3
    assert demo.snapshot()['column']['height_m'] == .15
    demo.start_preaction(preaction_mode='without_waist')
    clock.now += 4
    assert demo.snapshot()['workflow']['can_grasp']
    demo.start_grasp(grasp_control_mode='coordinated')
    clock.now += 7
    assert demo.snapshot()['workflow']['stage'] == 'returning'
    clock.now += 3
    snap = demo.snapshot()
    assert snap['workflow']['result']['status'] == 'planning_failure_recovered'
    assert snap['workflow']['can_grasp'] and not snap['control_released']
    demo.start_grasp()
    clock.now += 13
    assert demo.snapshot()['workflow']['stage'] == 'completed'
    assert not demo.snapshot()['physical_grasp_verified']
    demo.stop()
    assert demo.snapshot()['control_released']
    assert demo.snapshot()['hardware_commands_sent'] == 0


def test_demo_frame_and_forecast_share_identity_and_jpeg():
    demo = DemoWorkbench(clock=Clock())
    snap = demo.snapshot()
    observation = demo.observation_snapshot()
    telemetry = snap['workflow']['telemetry']
    assert observation['sample_id'] == telemetry['sample_id']
    assert telemetry['display_predictions']['source_seq'] == telemetry['source_seq']
    assert telemetry['display_predictions']['frame_id'] == observation['geometry']['frame']
    assert demo.image(observation['sample_id']).startswith(b'\xff\xd8')


def test_demo_cancellation_cannot_complete_old_action():
    clock = Clock()
    demo = DemoWorkbench(clock=clock)
    demo.start_column_raise15()
    clock.now += 3
    demo.start_preaction()
    demo.stop()
    clock.now += 100
    assert demo.snapshot()['workflow']['stage'] == 'stopped'
    demo.start_column_zero(confirmed_mechanical_bottom=True)
    assert not demo.snapshot()['workflow']['can_prepare']
