"""Offline candidate into the real writer primitive with no running publisher."""
import copy
import importlib.util
from pathlib import Path

import pytest

from g1_move.command_writer import create_command_writer_class
from g1_move.joints import UPPER_JOINTS
from g1_move.partial_precision import PartialPrecision


def test_partial_proposal_atomic_commit_and_intervening_manual_target_rejection():
    spec=importlib.util.spec_from_file_location('partial_writer_fixture',
        Path(__file__).resolve().parents[1]/'tools/benchmark_command_writer.py')
    bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)
    class NeverPublish:
        def Write(self, command):pytest.fail('this test must not publish')
        def Crc(self, command):pytest.fail('this test must not start the writer')
    writer=create_command_writer_class(bench.load_writer())(NeverPublish(),NeverPublish(),bench.command())
    initial=writer.get_joint_command_snapshot()
    left='left_shoulder_roll_joint'
    measured={name:command['q'] for name,command in initial['commands'].items()}
    measured[left]-=.05
    limits={name:dict(q_lower=-2.,q_upper=2.,ff_cap_nm=3.,ff_rate_nm_s=.2,
        q_rate_rad_s=.01,ideal_torque_cap_nm=8.,hard_speed_rad_s=.2,
        max_tracking_error_rad=.15,command_torque_rate_nm_s=.2,max_actual_excursion_rad=.05)
        for name in UPPER_JOINTS}
    context=dict(epoch=1,model_revision='synthetic-writer-integration',payload_revision='invented-load')
    def state(t):
        return dict(sample_monotonic=t,now_monotonic=t+.001,positions=copy.deepcopy(measured),
                    velocities=dict.fromkeys(UPPER_JOINTS,0.))
    candidate=PartialPrecision(commands=initial['commands'],selected_joints=[left],limits=limits,
        context=context,state=state(10.),partial_delta_nm={left:.5})
    for i in range(1,201):
        accepted=writer.get_joint_command_snapshot()
        output=candidate.step(commands=accepted['commands'],state=state(10.+i*.02),context=context)
        assert output['fault'] is None
        committed=writer.compare_and_update_joint_commands(expected_snapshot=accepted,
            commands=output['commands'],selected_joints=[left])
        assert committed['commands']==output['commands']
        if output['phase']=='ready_to_restore':break
    assert output['phase']=='ready_to_restore'
    assert committed['commands'][left]['tau']==.5
    assert committed['commands'][left]['q']==pytest.approx(initial['commands'][left]['q']-.5/40.)
    for name in UPPER_JOINTS:
        if name!=left:assert committed['commands'][name]==initial['commands'][name]
    candidate.start_restore()
    stale_snapshot=writer.get_joint_command_snapshot()
    output=candidate.step(commands=stale_snapshot['commands'],state=state(10.+(i+1)*.02),context=context)
    assert output['fault'] is None
    writer.update_targets({16:.01})  # Simulated competing manual update; never published.
    actual=writer.get_joint_command_snapshot()
    with pytest.raises(ValueError,match='generation'):
        writer.compare_and_update_joint_commands(expected_snapshot=stale_snapshot,
            commands=output['commands'],selected_joints=[left])
    assert writer.get_joint_command_snapshot()==actual
    # An eventual experiment owner must cancel on rejection and must NOT submit
    # this offline controller's old diagnostic snapshot over the manual command.
    candidate.cancel('offline simulated owner cancels after CAS rejection')
    assert writer.get_joint_command_snapshot()==actual
    assert candidate.snapshot()['execution_allowed'] is False
