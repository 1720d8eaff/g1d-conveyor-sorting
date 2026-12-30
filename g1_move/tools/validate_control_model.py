#!/usr/bin/env python3
"""Exercise the real MuJoCo adapter; no robot connection or physics stepping."""
from __future__ import annotations
import importlib.util
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('MUJOCO_GL', 'egl')


def main():
    assert importlib.util.find_spec('g1_move.control_model') is not None, 'MuJoCo control adapter is missing'
    import numpy as np
    from PIL import Image
    from g1_move.control_model import MujocoScene
    checks = []
    scene = MujocoScene(ROOT)
    try:
        assert len(scene.axes) == 17 and len(scene.initial) == 17
        assert abs(scene.initial['lift'] - .15) < 1e-9
        initial_image = scene.render()
        left_id = scene.model.body('left_wrist_yaw_link').id
        right_id = scene.model.body('right_wrist_yaw_link').id
        torso_id = scene.model.body('torso_link').id
        before = scene._data.xpos[[left_id, right_id, torso_id]].copy()
        scene.set_positions({'lift': .25})
        scene.render()
        after = scene._data.xpos[[left_id, right_id, torso_id]].copy()
        np.testing.assert_allclose(after - before, [[0, 0, .1]] * 3, atol=1e-8)
        assert scene._data.qpos[scene.model.joint('LZ_mt_Joint').qposadr[0]] == .125
        assert scene._data.qpos[scene.model.joint('LZ_it_Joint').qposadr[0]] == .125
        checks.append('combined_lift_moves_both_arms_and_torso_by_commanded_total')
        scene.set_positions(scene.initial)
        scene.render()
        before = scene._data.xpos[[left_id, right_id]].copy()
        scene.set_positions({'left_shoulder_pitch_joint': -.35})
        scene.render()
        after = scene._data.xpos[[left_id, right_id]].copy()
        assert np.linalg.norm(after[0] - before[0]) > .01
        np.testing.assert_allclose(after[1], before[1], atol=1e-9)
        checks.append('left_joint_moves_only_left_arm')
        scene.set_positions(scene.initial)
        scene.render()
        before = scene._data.xpos[[left_id, right_id]].copy()
        scene.set_positions({'right_shoulder_pitch_joint': -.35})
        scene.render()
        after = scene._data.xpos[[left_id, right_id]].copy()
        assert np.linalg.norm(after[1] - before[1]) > .01
        np.testing.assert_allclose(after[0], before[0], atol=1e-9)
        checks.append('right_joint_moves_only_right_arm')
        scene.set_positions(scene.initial)
        scene.render()
        original_orientation = scene._data.xmat[torso_id].copy()
        scene.set_positions({'Yaw_Joint': .1, 'torso_Joint': .15})
        scene.render()
        assert np.linalg.norm(scene._data.xmat[torso_id] - original_orientation) > .1
        checks.append('waist_pitch_and_yaw_change_torso_orientation')
        assert callable(getattr(scene, 'set_measured_positions', None)), 'Measured-feedback pose ingestion is missing'
        measured = dict(scene.initial)
        measured['left_shoulder_roll_joint'] = -1.588201
        scene.set_measured_positions(measured)
        scene.render()
        roll_address = scene.model.joint('left_shoulder_roll_joint').qposadr[0]
        assert scene._data.qpos[roll_address] == -1.588201
        checks.append('finite_measured_angle_outside_model_limit_is_displayed_without_clamping')
        for invalid_feedback in (
                {key: value for key, value in measured.items() if key != 'right_wrist_yaw_joint'},
                dict(measured, lift=float('nan')),
                dict(measured, torso_Joint=True),
                dict(measured, Left_Wheel_Joint=0.)):
            before = scene._data.qpos.copy()
            try:
                scene.set_measured_positions(invalid_feedback)
            except (ValueError, TypeError):
                pass
            else:
                raise AssertionError('Invalid or incomplete measured feedback accepted')
            scene.render()
            np.testing.assert_array_equal(scene._data.qpos, before)
        checks.append('missing_or_invalid_feedback_rejected_without_offline_pose_fallback')
        try:
            scene.set_positions(measured)
        except ValueError:
            pass
        else:
            raise AssertionError('Simulation commands lost strict limit validation')
        scene.set_positions(scene.initial)
        scene.render()
        for invalid in ({'lift': .43}, {'lift': float('nan')}, {'left_shoulder_pitch_joint': float('inf')}, {'Left_Wheel_Joint': .1}, {'unknown': 0}, {'lift': True}, {'lift': .2, 'torso_Joint': 10}):
            before = scene._data.qpos.copy()
            try:
                scene.set_positions(invalid)
            except (ValueError, TypeError):
                pass
            else:
                raise AssertionError(f'Invalid command accepted: {invalid}')
            scene.render()
            np.testing.assert_allclose(scene._data.qpos, before)
        checks.append('invalid_positions_rejected_atomically')
        for wheel in ('Left_Wheel_Joint', 'Right_Wheel_Joint'):
            assert scene._data.qpos[scene.model.joint(wheel).qposadr[0]] == 0
        assert scene.model.nu == 0 and scene._data.time == 0
        checks.append('wheels_remain_fixed_and_no_physics_step')
        scene.set_positions(scene.initial)
        warm_times = []
        for _ in range(20):
            start = time.perf_counter()
            image_bytes = scene.render()
            warm_times.append(time.perf_counter() - start)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        assert image.size == (960, 720)
        assert np.asarray(image).std() > 15
        alternate = scene.render({'azimuth': 110, 'elevation': -10, 'distance': 2.8})
        assert alternate != initial_image
        checks.append('render_outputs_nonempty_jpeg_and_camera_changes_view')
        ROOT.joinpath('runs').mkdir(exist_ok=True)
        image.save(ROOT / 'runs/control_model_acceptance.png')
        report = {
            'status': 'passed', 'checks': checks, 'model': scene.metadata,
            'initial': scene.initial, 'frame_size': list(image.size),
            'render_seconds': {'mean': statistics.mean(warm_times), 'min': min(warm_times), 'max': max(warm_times), 'samples': len(warm_times)},
            'artifact': 'runs/control_model_acceptance.png',
            'hardware_connected': False, 'physics_stepped': False,
        }
        (ROOT / 'runs/control_model_acceptance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({'status': report['status'], 'checks': len(checks), 'render_seconds': report['render_seconds']}, indent=2))
    finally:
        scene.close()


if __name__ == '__main__':
    main()
