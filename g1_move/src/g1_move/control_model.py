"""Kinematic control preview using the existing G1-D MuJoCo assembly.

No actuator, physics integration, robot transport, or collision guarantee is
introduced. The renderer owns its data and graphics context on one thread.
"""
from __future__ import annotations

import io
import json
import math
import numbers
import os
from pathlib import Path
import threading
from collections.abc import Mapping
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
from PIL import Image
from .hand_mount import load_mount_correction, correct_transform


_ARM_LABELS = (
    ('shoulder_pitch', '肩部前后'), ('shoulder_roll', '肩部侧摆'),
    ('shoulder_yaw', '上臂旋转'), ('elbow', '肘部'),
    ('wrist_roll', '手腕旋转'), ('wrist_pitch', '手腕俯仰'),
    ('wrist_yaw', '手腕偏转'),
)
_DEFAULT_CAMERA = {'azimuth': 160., 'elevation': -14., 'distance': 2.65}


class MujocoScene:
    """A 17-axis preview: two waist axes, one paired lift, and two arms.

    ``set_positions`` can run on a control thread. ``render`` and ``close``
    must run on the same rendering thread after the first render call.
    Positions are metres or radians. Partial updates are atomic.
    """

    def __init__(self, root):
        self.root = Path(root).resolve()
        source = self.root.parent / 'Documents/MuJoCo/models/g1d/scene_both_hands.xml'
        if not source.is_file():
            raise FileNotFoundError(f'Existing MuJoCo assembly is missing: {source}')
        self.source = source
        self.hand_mount = load_mount_correction(self.root)
        self.model = mujoco.MjModel.from_xml_string(self._scene_xml(source))
        self._data = mujoco.MjData(self.model)
        self._renderer = None
        self._render_thread = None
        self._lock = threading.Lock()
        self._closed = False
        self._camera = dict(_DEFAULT_CAMERA)
        self._addresses = {
            self.model.joint(i).name: int(self.model.jnt_qposadr[i])
            for i in range(self.model.njnt)
        }
        saved = json.loads((self.root / 'config/offline_state.json').read_text())
        joint_positions = saved['joint_positions']
        self.initial = {'lift': float(joint_positions['LZ_mt_Joint'] + joint_positions['LZ_it_Joint'])}
        self.axes = []
        lift_max = 2 * min(float(self.model.joint(name).range[1]) for name in ('LZ_mt_Joint', 'LZ_it_Joint'))
        lift_min = 2 * max(float(self.model.joint(name).range[0]) for name in ('LZ_mt_Joint', 'LZ_it_Joint'))
        self.axes.append({'name': 'lift', 'label': '升降总伸长', 'group': 'body', 'unit': 'm',
                          'min': lift_min, 'max': lift_max, 'velocity': .04, 'home': self.initial['lift']})
        for name, label in (('torso_Joint', '腰部旋转'), ('Yaw_Joint', '腰部俯仰')):
            self._add_axis(name, label, 'body', .15, joint_positions)
        for side, prefix in (('left', '左'), ('right', '右')):
            for suffix, label in _ARM_LABELS:
                self._add_axis(f'{side}_{suffix}_joint', prefix + label, side, .25, joint_positions)
        self._axis_by_name = {axis['name']: axis for axis in self.axes}
        self._positions = {}
        self.set_positions(self.initial)
        self.metadata = {
            'engine': f'MuJoCo {mujoco.__version__}',
            'model_path': str(source),
            'hand_mount_revision': self.hand_mount['revision'],
            'hand_mount_correction': self.hand_mount,
            'source_urdf': str(self.root.parent / 'g1_ws/src/g1_d_description/g1_d.urdf'),
            'mode': 'kinematic_simulation', 'hardware_enabled': False,
            'axis_count': len(self.axes), 'controlled_model_joints': 18,
            'model_joint_count': self.model.njnt, 'actuator_count': self.model.nu,
            'initial_pose': 'config/offline_state.json (offline example, not a measured robot state)',
            'lift_mapping': 'Total extension divided equally between LZ_mt_Joint and LZ_it_Joint; visualization assumption only.',
            'hands': 'Fixed RH56H1 visual meshes; no finger joints, hand collision or hand mass.',
            'collision_verified': False, 'dynamics_verified': False,
            'mount_verified': False, 'physics_stepped': False,
            'frame_size': [960, 720], 'default_camera': dict(_DEFAULT_CAMERA),
            'camera': dict(_DEFAULT_CAMERA),
            'limitations': [
                '只更新运动学姿态，不运行物理积分或真实控制。',
                '原始底盘和轮子碰撞几何存在重叠；本模型未校核碰撞。',
                '手部仅保留外观，安装变换和质量未经实物验证。',
                '升降两级等分是可视化假设，不是实测高度换算。',
                '复位目标是离线示例姿态，不是真机安全姿态。',
            ],
        }

    def _add_axis(self, name, label, group, velocity, positions):
        value = float(positions[name])
        joint = self.model.joint(name)
        self.initial[name] = value
        self.axes.append({'name': name, 'label': label, 'group': group, 'unit': 'rad',
                          'min': float(joint.range[0]), 'max': float(joint.range[1]),
                          'velocity': velocity, 'home': value})

    def _scene_xml(self, source):
        """Resolve assets, correct only fixed hand mounts, and add presentation."""
        tree = ET.parse(source)
        xml = tree.getroot()
        for side in ('left', 'right'):
            parent = xml.find(f".//body[@name='{side}_wrist_yaw_link']")
            hand = parent.find(f"body[@name='{side}_rh56h1_visual']") if parent is not None else None
            if hand is None or any(key in hand.attrib for key in ('euler', 'axisangle', 'xyaxes', 'zaxis')):
                raise ValueError('Unsupported source hand attachment: ' + side)
            matrix = np.eye(4)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, np.array([float(x) for x in hand.get('quat', '1 0 0 0').split()]))
            matrix[:3, :3] = rotation.reshape(3, 3)
            matrix[:3, 3] = [float(x) for x in hand.get('pos', '0 0 0').split()]
            corrected = correct_transform(matrix, self.hand_mount, side)
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, corrected[:3, :3].flatten())
            hand.set('pos', ' '.join(map(str, corrected[:3, 3])))
            hand.set('quat', ' '.join(map(str, quat)))
        compiler = xml.find('compiler')
        meshdir = source.parent / (compiler.get('meshdir', '') if compiler is not None else '')
        for mesh in xml.findall('./asset/mesh'):
            file = Path(mesh.get('file'))
            mesh.set('file', str(file if file.is_absolute() else (meshdir / file).resolve()))
        if compiler is not None:
            compiler.attrib.pop('meshdir', None)
        for geom in xml.findall('.//geom'):
            if geom.get('mesh', '').startswith('rh56h1_'):
                geom.set('group', '1')
        asset = xml.find('asset')
        ET.SubElement(asset, 'texture', name='control_sky', type='skybox', builtin='gradient',
                      rgb1='.90 .93 .97', rgb2='.98 .99 1', width='512', height='512')
        ET.SubElement(asset, 'texture', name='control_floor', type='2d', builtin='checker',
                      rgb1='.64 .69 .75', rgb2='.57 .63 .70', width='512', height='512')
        ET.SubElement(asset, 'material', name='control_floor', texture='control_floor',
                      texrepeat='8 8', reflectance='.05', specular='.1', shininess='.15')
        visual = ET.SubElement(xml, 'visual')
        ET.SubElement(visual, 'global', offwidth='960', offheight='720')
        ET.SubElement(visual, 'quality', shadowsize='2048')
        ET.SubElement(visual, 'headlight', ambient='.25 .25 .25', diffuse='.3 .3 .3', specular='.08 .08 .08')
        ET.SubElement(xml, 'statistic', center='.10 0 .63', extent='1.8')
        world = xml.find('worldbody')
        ET.SubElement(world, 'light', pos='1 -2 3', dir='-.3 .5 -1', diffuse='.45 .45 .45',
                      specular='.2 .2 .2', directional='true', castshadow='true')
        ET.SubElement(world, 'geom', name='control_floor', type='plane', size='3 3 .1',
                      pos='0 0 -.113', material='control_floor', group='2', contype='0', conaffinity='0')
        return ET.tostring(xml, encoding='unicode')

    def set_positions(self, mapping):
        """Apply partial simulation commands, enforcing the model's joint limits."""
        self._update_positions(mapping, measured=False)

    def set_measured_positions(self, mapping):
        """Display complete finite feedback without changing measured angles.

        Measurements can slightly exceed rounded model limits. Rendering them
        must not silently clamp reality or substitute the offline initial pose.
        This method only changes the preview; command limits remain separate.
        The caller supplies all 16 measured waist/arm axes and the explicit lift
        reference, and is responsible for freshness and hardware interlocks.
        """
        self._update_positions(mapping, measured=True)

    def _update_positions(self, mapping, *, measured):
        if not isinstance(mapping, Mapping):
            raise TypeError('Joint positions must be a mapping')
        if measured and set(mapping) != set(self._axis_by_name):
            raise ValueError('Measured feedback must include all 16 waist/arm axes and the explicit lift reference, with no extra axes')
        valid = {}
        for name, value in mapping.items():
            if name not in self._axis_by_name:
                raise ValueError(f'Unknown or fixed control axis: {name}')
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
                raise ValueError(f'Position must be a finite number: {name}')
            axis = self._axis_by_name[name]
            if not measured and (value < axis['min'] - 1e-10 or value > axis['max'] + 1e-10):
                raise ValueError(f'Position outside model limits: {name}')
            valid[name] = float(value) if measured else min(axis['max'], max(axis['min'], float(value)))
        with self._lock:
            if self._closed:
                raise RuntimeError('MuJoCo scene is closed')
            self._positions.update(valid)

    def render(self, camera=None):
        thread_id = threading.get_ident()
        if self._render_thread is not None and self._render_thread != thread_id:
            raise RuntimeError('MuJoCo render context belongs to another thread')
        proposed_camera = dict(self._camera)
        if camera is not None:
            if not isinstance(camera, Mapping) or set(camera) - set(_DEFAULT_CAMERA):
                raise ValueError('Unsupported camera fields')
            limits = {'azimuth': (-360., 360.), 'elevation': (-80., 15.), 'distance': (1., 5.)}
            for key, value in camera.items():
                if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
                    raise ValueError(f'Invalid camera value: {key}')
                lower, upper = limits[key]
                if not lower <= value <= upper:
                    raise ValueError(f'Camera value out of range: {key}')
                proposed_camera[key] = float(value)
        with self._lock:
            if self._closed:
                raise RuntimeError('MuJoCo scene is closed')
            positions = dict(self._positions)
        self._camera = proposed_camera
        if self._renderer is None:
            self._render_thread = thread_id
            self._renderer = mujoco.Renderer(self.model, height=720, width=960)
        self._data.qpos[:] = self.model.qpos0
        for name, value in positions.items():
            if name == 'lift':
                self._data.qpos[self._addresses['LZ_mt_Joint']] = value / 2
                self._data.qpos[self._addresses['LZ_it_Joint']] = value / 2
            else:
                self._data.qpos[self._addresses[name]] = value
        self._data.qvel[:] = 0
        mujoco.mj_forward(self.model, self._data)
        view = mujoco.MjvCamera()
        view.lookat[:] = [.10, 0, .63]
        for key, value in self._camera.items():
            setattr(view, key, value)
        options = mujoco.MjvOption()
        options.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self._renderer.update_scene(self._data, camera=view, scene_option=options)
        frame = self._renderer.render()
        output = io.BytesIO()
        Image.fromarray(frame).save(output, format='JPEG', quality=88)
        return output.getvalue()

    def close(self):
        if self._renderer is not None and threading.get_ident() != self._render_thread:
            raise RuntimeError('Close the MuJoCo renderer on its rendering thread')
        with self._lock:
            self._closed = True
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
