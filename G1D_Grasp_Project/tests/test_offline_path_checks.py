import numpy as np
import pytest
from graspnet_offline.path_checks import require_cartesian_complete, payload_in_tcp, require_start_matches

@pytest.mark.parametrize('code,fraction',[(1,.8),(1,float('nan')),(1,float('inf')),(-1,1),(1,1.1)])
def test_incomplete_cartesian_is_rejected(code,fraction):
    with pytest.raises(ValueError): require_cartesian_complete(code,fraction)

def test_payload_keeps_world_pose_at_attachment():
    tcp=np.eye(4); tcp[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]; tcp[:3,3]=[.4,.2,-.1]
    obj=np.eye(4); obj[:3,3]=[.42,.19,-.1]
    local=payload_in_tcp(tcp,obj)
    np.testing.assert_allclose(tcp@local,obj,atol=1e-12)
    lifted=tcp.copy(); lifted[2,3]+=.05
    np.testing.assert_allclose((lifted@local)[:3,3],obj[:3,3]+[0,0,.05],atol=1e-12)

@pytest.mark.parametrize('names,start,first', [(['a'],[0],[.1]), (['a'],[0],[float('nan')]), (['a','a'],[0,0],[0,0]), (['a'],[0],[])])
def test_discontinuous_or_invalid_start_is_rejected(names,start,first):
    with pytest.raises(ValueError): require_start_matches(names,start,first)

def test_valid_completion_and_start():
    require_cartesian_complete(1,1.)
    require_start_matches(['a','b'],[.1,.2],[.1,.2])


# Message-shaped fixtures keep these tests independent of ROS services.
def taught_fixture():
    from types import SimpleNamespace as Message
    names = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
             'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint']
    points = [Message(positions=[value]*7, velocities=[.2]*7, accelerations=[.4]*7,
                      effort=[], time_from_start=Message(sec=second, nanosec=0))
              for value, second in ((.1, 0), (.2, 1))]
    trajectory = Message(joint_trajectory=Message(joint_names=names, points=points),
                         multi_dof_joint_trajectory=Message(points=[]))
    metadata = dict(artifact_type='g1_left_taught_motion', waist_replay_disabled=True,
                    joint_names=names, point_count=2, taught_start_positions_rad=[.1]*7,
                    taught_end_positions_rad=[.2]*7, relay_time_scale_compensation=5.4)
    return trajectory, metadata


def test_taught_timing_uses_physical_replay_seconds_without_changing_joint_path():
    from graspnet_offline import path_checks
    prepare = getattr(path_checks, 'prepare_taught_trajectory', None)
    assert callable(prepare), 'the isolated prelude needs a validated trajectory loader'
    trajectory, metadata = taught_fixture()
    result = prepare(trajectory, metadata)
    assert result.joint_trajectory.points[-1].time_from_start.sec == 5
    assert result.joint_trajectory.points[-1].time_from_start.nanosec == 400000000
    assert result.joint_trajectory.points[-1].positions == [.2]*7
    np.testing.assert_allclose(result.joint_trajectory.points[-1].velocities, [.2/5.4]*7)
    assert trajectory.joint_trajectory.points[-1].time_from_start.sec == 1


@pytest.mark.parametrize('fault', ['wrong_endpoint', 'waist_replay', 'nonmonotonic', 'nonfinite', 'point_count'])
def test_invalid_taught_asset_is_rejected_before_planning(fault):
    from graspnet_offline import path_checks
    prepare = getattr(path_checks, 'prepare_taught_trajectory', None)
    assert callable(prepare), 'the prelude must reject malformed taught input'
    trajectory, metadata = taught_fixture()
    if fault == 'wrong_endpoint': metadata['taught_end_positions_rad'] = [.3]*7
    elif fault == 'waist_replay': metadata['waist_replay_disabled'] = False
    elif fault == 'nonmonotonic': trajectory.joint_trajectory.points[-1].time_from_start.sec = 0
    elif fault == 'nonfinite': trajectory.joint_trajectory.points[-1].positions[0] = float('nan')
    else: metadata['point_count'] = 245
    with pytest.raises(ValueError): prepare(trajectory, metadata)


def test_prelude_alignment_and_audit_return_the_taught_end_as_next_start():
    import copy
    from types import SimpleNamespace as Message
    from tools.offline import full_plan
    prelude = getattr(full_plan, 'plan_taught_prelude', None)
    assert callable(prelude), 'planning must include alignment before the taught path'
    taught, _ = taught_fixture()
    names = ['other_arm'] + taught.joint_trajectory.joint_names
    initial = Message(joint_state=Message(name=names, position=[.7]+[0.]*7))

    # The external MoveIt boundary is replaced with a deterministic joint path.
    def align(start, goal):
        assert start.joint_state.position == [.7]+[0.]*7
        assert goal == [.1]*7
        trajectory = copy.deepcopy(taught)
        trajectory.joint_trajectory.points[0].positions = [0.]*7
        trajectory.joint_trajectory.points[-1].positions = list(goal)
        return trajectory

    def fk(state):
        return list(state.joint_state.position)

    def audit(trajectory, start, target):
        require_start_matches(taught.joint_trajectory.joint_names,
                              start.joint_state.position[1:], trajectory.joint_trajectory.points[0].positions)
        result = copy.deepcopy(start)
        result.joint_state.position[1:] = trajectory.joint_trajectory.points[-1].positions
        assert fk(result) == target
        return result, dict(checked_states=len(trajectory.joint_trajectory.points))

    end, paths, starts, stages = prelude(initial, taught, align, audit, fk)
    assert end.joint_state.position == [.7]+[.2]*7
    assert starts[1].joint_state.position == [.7]+[.1]*7
    assert initial.joint_state.position == [.7]+[0.]*7
    assert [stage['stage'] for stage in stages] == ['align_to_taught_start', 'taught_motion']
    assert len(paths) == 2


def test_candidate_content_changes_cannot_replace_embedded_source_checks():
    import copy
    from graspnet_offline import path_checks
    require = getattr(path_checks, 'require_candidate_sources', None)
    assert callable(require), 'candidate content must be compared without a new hash layer'
    original = dict(candidates=[dict(candidate_id=1, checks=dict(offline_usable=False))])
    adaptation = dict(candidates=[dict(candidate_id=1, source_candidate=copy.deepcopy(original['candidates'][0]))])
    require(original, adaptation)
    original['candidates'][0]['checks']['offline_usable'] = True
    with pytest.raises(ValueError): require(original, adaptation)
    with pytest.raises(ValueError): require(dict(candidates=[]), adaptation)


def test_review_includes_prelude_and_preserves_legacy_three_stage_reports():
    from graspnet_offline import path_checks
    displays = getattr(path_checks, 'review_display_files', None)
    assert callable(displays), 'review must not silently omit the taught prelude'
    prelude = dict(status='taught_prelude_path_found', display_files=['prelude_display_0.json', 'prelude_display_1.json'])
    report = dict(status='taught_prelude_path_found', prelude=prelude, candidates=[])
    assert displays(report, 0) == ['prelude_display_0.json', 'prelude_display_1.json']
    report['candidates'] = [dict(candidate_id=3, status='three_stage_proxy_path_found')]
    report['status'] = 'completed'
    assert displays(report, 3) == ['prelude_display_0.json', 'prelude_display_1.json',
                                  'candidate_3_display_0.json', 'candidate_3_display_1.json', 'candidate_3_display_2.json']
    del report['prelude']
    assert len(displays(report, 3)) == 3


def test_anygrasp_full_review_requires_and_includes_taught_prefix():
    from graspnet_offline.path_checks import review_display_files
    candidate = dict(candidate_id=0, status='full_path_with_inherited_table_found',
                     display_files=['pregrasp.json', 'descent.json'])
    report = dict(candidates=[candidate], prelude=dict(status='taught_prelude_path_found',
                   display_files=['alignment.json', 'taught.json']))
    assert review_display_files(report, 0) == ['alignment.json', 'taught.json', 'pregrasp.json', 'descent.json']
    del report['prelude']
    with pytest.raises(ValueError): review_display_files(report, 0)
    candidate['status'] = 'two_stage_inherited_table_path_found'
    assert review_display_files(report, 0) == ['pregrasp.json', 'descent.json']
    candidate['status'] = 'final_ik_failed'
    with pytest.raises(ValueError): review_display_files(report, 0)


def test_prelude_only_cli_does_not_require_fake_candidate_calibration(tmp_path):
    from tools.offline import full_plan
    parse = getattr(full_plan, 'parse_args', None)
    assert callable(parse), 'prelude-only must be a supported offline entry point'
    args = parse(['--taught-prelude', '--prelude-only', '--output-dir', str(tmp_path)])
    assert args.prelude_only and args.taught_prelude and not args.adaptation
    with pytest.raises(SystemExit): parse(['--prelude-only', '--output-dir', str(tmp_path)])
    assert parse(['--self-test', '--output-dir', str(tmp_path)]).self_test


def test_real_observation_replacement_preserves_an_unobserved_blocking_box():
    from types import SimpleNamespace as Object
    from graspnet_offline import path_checks
    merge = getattr(path_checks, 'merge_observed_world', None)
    assert callable(merge), 'a new target observation must not delete another collision obstacle'
    original = [Object(id='work_table', position=[.4, 0., -.2]),
                Object(id='blocking_box', position=[.3, .2, .1], size=[.15, .15, .15])]
    observed = [Object(id='work_table', position=[.41, 0., -.2]),
                Object(id='support_table', position=[.4, 0., -.3]),
                Object(id='color_cube_yellow', position=[.45, .1, -.1])]
    merged = merge(original, observed, synthetic=False)
    by_id = {obj.id: obj for obj in merged}
    assert by_id['blocking_box'].position == [.3, .2, .1]
    assert by_id['blocking_box'].size == [.15, .15, .15]
    assert by_id['work_table'].position == [.41, 0., -.2]
    assert len(merged) == 4
    assert original[0].position == [.4, 0., -.2]
    assert [obj.id for obj in merge(original, observed, synthetic=True)] == [
        'work_table', 'support_table', 'color_cube_yellow']
