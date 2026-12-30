"""Image-only sensor perturbation tests; no MuJoCo, GPU or camera access."""
import copy
import json

import numpy as np
import pytest

from g1_move.conveyor_depth_sensor import DEFAULT_CONFIG, DepthSensorModel


def inputs(shape=(80, 100), value=1.):
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    rgb[..., 0] = np.arange(shape[1], dtype=np.uint8)
    return rgb, np.full(shape, value, dtype=np.float32)


def test_ideal_preserves_valid_depth_rgb_and_does_not_mutate_inputs():
    rgb, depth = inputs()
    depth[:, 40:] = 1.23567
    original_rgb, original_depth = rgb.copy(), depth.copy()
    image, output, meta = DepthSensorModel('ideal', seed=7).apply(rgb, depth, 1.)
    np.testing.assert_array_equal(image, rgb)
    np.testing.assert_array_equal(output, depth)
    image[:] = 2
    output[:] = 3
    np.testing.assert_array_equal(rgb, original_rgb)
    np.testing.assert_array_equal(depth, original_depth)
    assert meta['missing_ratio'] == 0.
    assert meta['no_ground_truth_used'] and not meta['calibrated']


@pytest.mark.parametrize('profile', ['ideal', 'stereo_mild', 'reflection_stress'])
def test_invalid_pixels_remain_missing_and_rgb_is_unchanged(profile):
    rgb, depth = inputs()
    depth[0, :4] = [0., np.nan, np.inf, -1.]
    image, output, meta = DepthSensorModel(profile, seed=7).apply(rgb, depth, 1.)
    assert np.all(output[0, :4] == 0.)
    assert np.isfinite(output).all()
    np.testing.assert_array_equal(image, rgb)
    assert np.isnan(depth[0, 1])
    assert meta['input_missing_ratio'] == 4/depth.size
    assert not meta['surface_completion']


def test_seed_and_reset_reproduce_frame_sequence_and_metadata():
    rgb, depth = inputs()
    first = DepthSensorModel('reflection_stress', seed=123)
    second = DepthSensorModel('reflection_stress', seed=123)
    recorded = []
    for timestamp in (0., 1., 2., 3., 4., 7., 8.):
        a = first.apply(rgb, depth, timestamp)
        b = second.apply(rgb, depth, timestamp)
        np.testing.assert_array_equal(a[1], b[1])
        assert a[2] == b[2]
        recorded.append(a)
    first.reset()
    for timestamp, expected in zip((0., 1., 2., 3., 4., 7., 8.), recorded):
        actual = first.apply(rgb, depth, timestamp)
        np.testing.assert_array_equal(actual[1], expected[1])
        assert actual[2] == expected[2]
    first.reset(seed=124)
    assert first.seed == 124
    assert not np.array_equal(first.apply(rgb, depth, 0.)[1], recorded[0][1])


def test_mild_noise_and_holes_use_depth_not_rgb_identity():
    rgb, depth = inputs((200, 240))
    a = DepthSensorModel(seed=42).apply(rgb, depth, 0.)
    b = DepthSensorModel(seed=42).apply(255-rgb, depth, 0.)
    np.testing.assert_array_equal(a[1], b[1])
    assert 0 < a[2]['random_hole_pixels'] < depth.size*.02
    valid = a[1] > 0
    assert .0008 < float(np.std(a[1][valid]-1.)) < .0012
    np.testing.assert_allclose(a[1][valid]/.001, np.round(a[1][valid]/.001), atol=.0002)
    assert not a[2]['centroid_statistics_used_as_pixel_noise']


def test_noise_amplitude_scales_with_squared_depth_before_quantization():
    config = json.loads(DEFAULT_CONFIG.read_text())
    config['profiles']['stereo_mild'].update(quantization_m=0., random_hole_probability=0., edge_hole_probability=0.)
    rgb, one = inputs((200, 200), 1.)
    two = one*2.
    result1 = DepthSensorModel(seed=12, config=config).apply(rgb, one, 0.)[1]-one
    result2 = DepthSensorModel(seed=12, config=config).apply(rgb, two, 0.)[1]-two
    np.testing.assert_allclose(result2, 4*result1, atol=1e-6)


def test_depth_discontinuities_create_extra_holes_without_geometry_ids():
    config = json.loads(DEFAULT_CONFIG.read_text())
    config['profiles']['stereo_mild'].update(noise_std_at_1m_m=0., quantization_m=0.,
        random_hole_probability=0., edge_hole_probability=1.)
    rgb, depth = inputs()
    depth[:, 50:] = 1.2
    output = DepthSensorModel(seed=1, config=config).apply(rgb, depth, 0.)[1]
    assert np.all(output[:, 49:51] == 0.)
    np.testing.assert_array_equal(output[:, :49], depth[:, :49])
    np.testing.assert_array_equal(output[:, 51:], depth[:, 51:])


def test_reflection_bursts_last_one_to_two_seconds_and_patch_stays_fixed():
    rgb, depth = inputs()
    model = DepthSensorModel('reflection_stress', seed=9)
    active = []
    for timestamp in np.arange(0., 6., .05):
        _, _, meta = model.apply(rgb, depth, float(timestamp))
        if meta['burst_active']:
            active.append(meta)
    assert active
    burst = active[0]['burst']
    assert 1. <= burst['duration_s'] <= 2.
    assert active[-1]['capture_time_s']-active[0]['capture_time_s'] <= 2.
    assert all(item['burst'] == burst for item in active)
    assert all(item['reflection_hole_pixels'] > 0 for item in active)
    assert sum(item['reflection_outlier_pixels'] for item in active) > 0
    # Rendering or skipping intervening captures does not shift the burst.
    direct = DepthSensorModel('reflection_stress', seed=9)
    _, _, direct_meta = direct.apply(rgb, depth, active[4]['capture_time_s'])
    assert direct_meta['burst'] == burst
    assert not direct.apply(rgb, depth, burst['end_time_s'])[2]['burst_active']


def test_patch_is_independent_of_color_and_scene_depth_contents():
    rgb, depth = inputs()
    first, second = DepthSensorModel('reflection_stress', seed=9), DepthSensorModel('reflection_stress', seed=9)
    for timestamp in (1., 2., 3., 4.):
        a = first.apply(rgb, depth, timestamp)[2]
        b = second.apply(255-rgb, depth*1.7, timestamp)[2]
        assert a['burst'] == b['burst']


@pytest.mark.parametrize('change', [dict(rgb=np.zeros((10, 10, 3))),
    dict(depth=np.ones((10, 10), dtype=np.int32)), dict(depth=np.ones((2, 3))),
    dict(capture_time_s=-1.), dict(capture_time_s=float('nan')), dict(capture_time_s=True)])
def test_invalid_inputs_are_rejected(change):
    rgb, depth = inputs()
    values=dict(rgb=rgb, depth=depth, capture_time_s=0.)
    values.update(change)
    with pytest.raises(ValueError):
        DepthSensorModel(seed=1).apply(**values)


def test_time_rewind_requires_reset():
    rgb, depth = inputs()
    model = DepthSensorModel(seed=1)
    model.apply(rgb, depth, 2.)
    with pytest.raises(ValueError, match='monotonic'):
        model.apply(rgb, depth, 1.)
    model.reset()
    model.apply(rgb, depth, 0.)


def test_bad_profiles_and_parameters_are_rejected():
    with pytest.raises(ValueError):
        DepthSensorModel('unknown')
    with pytest.raises(ValueError):
        DepthSensorModel(seed=True)
    for key,value in [('random_hole_probability',1.1),('noise_std_at_1m_m',float('nan'))]:
        config=json.loads(DEFAULT_CONFIG.read_text())
        config['profiles']['stereo_mild'][key]=value
        with pytest.raises(ValueError):
            DepthSensorModel(config=config)
    config=json.loads(DEFAULT_CONFIG.read_text())
    config['profiles']['reflection_stress']['burst_duration_range_s']=[1.,3.]
    with pytest.raises(ValueError):
        DepthSensorModel('reflection_stress',config=config)


def test_configuration_is_copied_and_metadata_is_json_serializable():
    config=json.loads(DEFAULT_CONFIG.read_text())
    original=copy.deepcopy(config)
    model=DepthSensorModel(config=config,seed=5)
    model.apply(*inputs(),0.)
    assert config==original
    meta=model.apply(*inputs(),1.)[2]
    json.dumps(meta,allow_nan=False)
    assert meta['parameter_basis']=='engineering_assumptions_not_fitted_to_real_camera'
    assert meta['execution_allowed'] is False
