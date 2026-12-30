"""SDK boundary tests with fakes: no license, model, socket, ROS, or hardware."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ADAPTER = Path(__file__).resolve().parents[1] / "laptop/anygrasp/sdk_adapter.py"


def load_adapter():
    assert ADAPTER.is_file(), "The AnyGrasp SDK adapter has not been implemented"
    spec = importlib.util.spec_from_file_location("anygrasp_sdk_adapter", ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AnyGraspSDKAdapter


@pytest.fixture
def adapter_class():
    return load_adapter()


@pytest.fixture
def config(tmp_path):
    checkpoint = tmp_path / "test_checkpoint.tar"
    checkpoint.write_bytes(b"test-only placeholder, never loaded")
    return SimpleNamespace(checkpoint_path=str(checkpoint), max_gripper_width=.15,
                           gripper_height=.03, top_down_grasp=False, debug=False)


class Detector2026:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def get_grasp(self, points, optional_params):
        self.calls.append((points.copy(), optional_params.copy()))
        return self.result


def modern_sdk(detector):
    configurations = []

    def create_detector(config):
        configurations.append(config)
        return detector

    return SimpleNamespace(create_detector=create_detector), configurations


def test_new_api_is_preferred_and_width_limit_is_explicit(config):
    adapter_class = load_adapter()
    sdk, configurations = modern_sdk(Detector2026(None))
    sdk.AnyGrasp = lambda _: pytest.fail("Do not select legacy when create_detector exists")
    messages = []
    adapter_class(sdk, config, log=messages.append)
    assert configurations[0].max_gripper_width == .10
    assert configurations[0].gripper_height == .03
    assert configurations[0].checkpoint_path == config.checkpoint_path
    assert config.max_gripper_width == .15
    assert any("0.15" in message and "0.10" in message for message in messages)
    assert any("voxel_size" in message for message in messages)


def test_workspace_mask_preserves_full_cloud_for_collision_check(adapter_class, config):
    expected = object()
    detector = Detector2026(expected)
    sdk, _ = modern_sdk(detector)
    adapter = adapter_class(sdk, config, log=lambda _: None)
    points = np.array([[0., 0., .5], [2., 0., .5], [-.8, .8, 1.8]], dtype=np.float64)
    result = adapter.get_grasp(points, np.ones((3, 3)),
                               lims=[-.8, .8, -.8, .8, 0., 1.8],
                               voxel_size=.004, apply_object_mask=False,
                               dense_grasp=False, collision_detection=True)
    assert result is expected
    sent_points, settings = detector.calls[0]
    np.testing.assert_array_equal(sent_points, points.astype(np.float32))
    assert sent_points.dtype == np.float32 and sent_points.flags.c_contiguous
    assert set(settings) == {"region_steering", "dense_grasp", "collision_detection"}
    np.testing.assert_array_equal(settings["region_steering"], [True, False, True])
    assert settings["region_steering"].dtype == np.bool_
    assert settings["dense_grasp"] is False
    assert settings["collision_detection"] is True


@pytest.mark.parametrize("points", [np.empty((0, 3)), np.array([[2., 0., .5]])])
def test_no_workspace_points_never_disables_region_steering(adapter_class, config, points):
    detector = Detector2026(object())
    sdk, _ = modern_sdk(detector)
    adapter = adapter_class(sdk, config, log=lambda _: None)
    assert adapter.get_grasp(points, None, lims=[-.8, .8, -.8, .8, 0., 1.8]) is None
    assert detector.calls == []


def test_no_candidates_is_returned_without_fabrication(adapter_class, config):
    detector = Detector2026(None)
    sdk, _ = modern_sdk(detector)
    adapter = adapter_class(sdk, config, log=lambda _: None)
    assert adapter.get_grasp([[0., 0., .5]], None) is None
    assert len(detector.calls) == 1
    assert detector.calls[0][1]["region_steering"] is None


def test_license_refusal_does_not_fall_back_to_legacy(adapter_class, config):
    sdk, _ = modern_sdk(None)
    sdk.AnyGrasp = lambda _: pytest.fail("A license refusal must not trigger legacy fallback")
    with pytest.raises(RuntimeError, match="(?i)license"):
        adapter_class(sdk, config, log=lambda _: None)


def test_detector_initialization_error_is_reported_before_use(adapter_class, config):
    def fail(_):
        raise RuntimeError("checkpoint tensor mismatch")

    with pytest.raises(RuntimeError, match="checkpoint tensor mismatch"):
        adapter_class(SimpleNamespace(create_detector=fail), config, log=lambda _: None)


def test_missing_checkpoint_fails_before_sdk_initialization(adapter_class, config):
    Path(config.checkpoint_path).unlink()
    sdk = SimpleNamespace(create_detector=lambda _: pytest.fail("Do not initialize without weights"))
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        adapter_class(sdk, config, log=lambda _: None)


def test_legacy_api_keeps_original_parameters_and_unwraps_result(adapter_class, config):
    expected = object()
    calls = []

    class LegacyDetector:
        def __init__(self, cfg):
            assert cfg.max_gripper_width == .15
            self.loaded = False

        def load_net(self):
            self.loaded = True

        def get_grasp(self, points, colors, **kwargs):
            assert self.loaded
            calls.append((points, colors, kwargs))
            return expected, object()

    adapter = adapter_class(SimpleNamespace(AnyGrasp=LegacyDetector), config, log=lambda _: None)
    lims = [-.8, .8, -.8, .8, 0., 1.8]
    assert adapter.get_grasp([[0., 0., .5]], [[.1, .2, .3]], lims=lims,
                             voxel_size=.004, apply_object_mask=False,
                             dense_grasp=False, collision_detection=True) is expected
    points, colors, kwargs = calls[0]
    assert points.dtype == colors.dtype == np.float32
    np.testing.assert_allclose(colors, [[.1, .2, .3]])
    assert kwargs == dict(lims=lims, voxel_size=.004, apply_object_mask=False,
                          dense_grasp=False, collision_detection=True)


@pytest.mark.parametrize("points", [
    [1., 2., 3.], [[1., 2.]], [[np.nan, 0., .5]], [[0., np.inf, .5]],
])
def test_invalid_points_are_rejected_before_sdk_call(adapter_class, config, points):
    detector = Detector2026(object())
    sdk, _ = modern_sdk(detector)
    adapter = adapter_class(sdk, config, log=lambda _: None)
    with pytest.raises(ValueError, match="points"):
        adapter.get_grasp(points, None)
    assert detector.calls == []


@pytest.mark.parametrize("colors", [[[1., 1.]], [[1., 1., np.nan]], [[255., 0., 0.]]])
def test_invalid_colors_are_rejected_before_sdk_call(adapter_class, config, colors):
    detector = Detector2026(object())
    sdk, _ = modern_sdk(detector)
    adapter = adapter_class(sdk, config, log=lambda _: None)
    with pytest.raises(ValueError, match="colors"):
        adapter.get_grasp([[0., 0., .5]], colors)
    assert detector.calls == []


@pytest.mark.parametrize("lims", [[0., 1.], [1., -1., -1., 1., 0., 1.],
                                  [-1., 1., -1., 1., 0., np.inf]])
def test_invalid_workspace_is_rejected_before_sdk_call(adapter_class, config, lims):
    detector = Detector2026(object())
    sdk, _ = modern_sdk(detector)
    adapter = adapter_class(sdk, config, log=lambda _: None)
    with pytest.raises(ValueError, match="lims"):
        adapter.get_grasp([[0., 0., .5]], None, lims=lims)
    assert detector.calls == []


def test_new_api_does_not_silently_enable_unsupported_object_mask(adapter_class, config):
    detector = Detector2026(object())
    sdk, _ = modern_sdk(detector)
    adapter = adapter_class(sdk, config, log=lambda _: None)
    with pytest.raises(ValueError, match="apply_object_mask"):
        adapter.get_grasp([[0., 0., .5]], None, apply_object_mask=True)
    assert detector.calls == []
