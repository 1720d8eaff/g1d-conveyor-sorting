"""Actual hand-mapper Float32 boundaries, without ROS or hardware I/O."""
import ast
import math
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest


PROJECT = Path(__file__).resolve().parents[2]/'G1D_Grasp_Project'
MAPPERS = [PROJECT/'hand/onboard/rh56h1_virtual_gripper_mapper_v5.py',
           PROJECT/'tracks/predecessor_anygrasp/runtime/hand/onboard/rh56h1_virtual_gripper_mapper_v5.py']


def float32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


@pytest.fixture(params=MAPPERS, ids=['active', 'predecessor'])
def mapper(request):
    # Load the real class while replacing ROS imports and publications with
    # in-memory stubs. Running its callback never starts a node or a driver.
    tree = ast.parse(request.param.read_text())
    tree.body = [item for item in tree.body if isinstance(item, ast.ClassDef)]
    namespace = {'Node': object, 'math': math, 'SetAngle1': SimpleNamespace}
    exec(compile(tree, str(request.param), 'exec'), namespace)
    cls = namespace['RH56H1VirtualGripperMapper']
    instance = cls.__new__(cls)
    published, errors = [], []
    instance.publisher = SimpleNamespace(publish=published.append)
    instance.get_logger = lambda: SimpleNamespace(error=errors.append, info=lambda _: None)
    return SimpleNamespace(node=instance, published=published, errors=errors)


@pytest.mark.parametrize('width, expected', [(.025, 1194), (.045, 1307),
    (.060, 1392), (.070, 1491), (.078, 1570)])
@pytest.mark.parametrize('serialize', [lambda value: value, float32], ids=['exact', 'float32'])
def test_calibrated_widths_keep_original_angles_after_ros_serialization(mapper, width, expected, serialize):
    mapper.node.width_callback(SimpleNamespace(data=serialize(width)))
    assert not mapper.errors
    assert len(mapper.published) == 1
    command = mapper.published[0]
    assert command.finger_ids == [3, 4, 5, 6]
    assert command.angles == [expected, expected, 1350, 880]


@pytest.mark.parametrize('width, expected', [(.025-5e-9, 1194), (.078+5e-9, 1570)])
def test_serialization_rounding_is_clamped_back_to_calibrated_width(mapper, width, expected):
    observed = []
    original = mapper.node.interp_piecewise

    def record_width(value, xs, ys):
        observed.append(value)
        return original(value, xs, ys)

    mapper.node.interp_piecewise = record_width
    mapper.node.width_callback(SimpleNamespace(data=width))
    assert not mapper.errors
    assert mapper.published[0].angles == [expected, expected, 1350, 880]
    bound = .025 if width < .025 else .078
    assert observed == [bound, bound]


@pytest.mark.parametrize('width', [.025-2e-8, .078+2e-8, .024, .079,
                                   float('nan'), float('inf'), -float('inf')])
def test_real_out_of_range_widths_still_do_not_publish_hand_commands(mapper, width):
    mapper.node.width_callback(SimpleNamespace(data=width))
    assert mapper.published == []
    assert len(mapper.errors) == 1


def test_release_float32_has_the_previously_rejected_rounding_direction():
    assert float32(.078) > .078
    assert float32(.078)-.078 < 1e-8
