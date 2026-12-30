"""Offline candidate checks; no robot, network, SDK or synthetic plant."""
import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools/prepare_shoulder_compensation.py'


def load_tool():
    assert TOOL.exists(), 'offline compensation preparation tool is not implemented'
    spec = importlib.util.spec_from_file_location('prepare_compensation', TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def preparation():
    tool = load_tool()
    cfg = json.loads((ROOT / 'config/examples/shoulder_compensation.candidate.json').read_text())
    return tool, cfg, tool.prepare_report(cfg, ROOT)


def test_current_capture_never_authorizes_execution_or_claims_arrival(preparation):
    _, _, report = preparation
    assert report['execution_allowed'] is False
    assert report['model_verified'] is False
    assert report['offline_checks_passed'] is True
    assert report['hardware_entry_gate']['passed'] is False
    assert report['hardware_entry_gate']['capture_velocity_exceedance_samples'] == 3
    assert 'fresh_stationary_hold_required' in report['hardware_entry_gate']['blocker_codes']
    assert report['reference_path']['delta_deg'] == pytest.approx(1.)
    assert report['reference_path']['plant_simulated'] is False
    assert report['reference_path']['actual_target_reached'] is None
    assert report['nonresponsive_input_check']['final_phase'] == 'tracking'
    assert report['nonresponsive_input_check']['position_error_deg'] == pytest.approx(1.)


def test_transfer_conserves_support_and_stays_within_candidate_slew(preparation):
    _, _, report = preparation
    transfer = report['full_transfer_algebra']
    assert transfer['initial_proportional_support_nm'] == pytest.approx(2.7262926102)
    assert transfer['max_ideal_torque_discontinuity_nm'] < 1e-10
    assert transfer['max_feedforward_rate_nm_s'] <= .2 + 1e-10
    assert transfer['final_q_cmd_deg'] == pytest.approx(16.3510903824)
    assert transfer['cancel_retained_pair'] is True
    assert report['partial_transfer_algebra']['final_tau_nm'] == pytest.approx(.5)
    assert report['partial_transfer_algebra']['final_q_cmd_deg'] == pytest.approx(19.5400196455)


def test_local_curve_rejects_extrapolation_and_missing_upstream_pose(preparation):
    tool, cfg, report = preparation
    model = tool.load_local_gravity(cfg, ROOT)
    anchor = report['local_model']['anchor_shoulder_rad']
    assert model(anchor) == pytest.approx(2.20216, abs=2e-4)
    assert report['local_model']['finite_difference_error_nm'] < 1e-6
    with pytest.raises(ValueError, match='local domain'):
        model(math.radians(48.6))
    incomplete = dict(model.positions)
    incomplete.pop('Yaw_Joint')
    with pytest.raises(ValueError, match='upstream'):
        model.gravity_in_torso(incomplete)


@pytest.mark.parametrize('flag', ['execution_allowed', 'model_verified', 'gravity_frame_verified'])
def test_configuration_cannot_promote_a_candidate_to_verified_or_enabled(preparation, flag):
    tool, cfg, _ = preparation
    enabled = copy.deepcopy(cfg)
    enabled[flag] = True
    with pytest.raises(ValueError, match='offline|unverified'):
        tool.prepare_report(enabled, ROOT)


def test_source_velocity_peaks_are_replayed_without_filtering(preparation):
    _, _, report = preparation
    replay = report['raw_transfer_gate_replay']
    assert replay['fault'] == 'stationary transfer speed exceeded'
    assert 2.5 < replay['fault_at_s'] < 3.5
    assert replay['max_ideal_torque_discontinuity_nm_before_fault'] < 1e-10
    assert replay['fault_retained_pair'] is True
    assert replay['sample_filtering_applied'] is False


def test_guards_latch_and_do_not_move_after_rejection(preparation):
    _, _, report = preparation
    checks = report['guard_rejections']
    assert set(checks) >= {'speed', 'state_age', 'local_domain', 'posture', 'interval', 'residual'}
    assert all(case['rejected'] and case['pair_retained_after_rejection'] for case in checks.values())


@pytest.mark.parametrize('limit', ['ff_cap_nm', 'torque_cap_nm'])
def test_existing_support_must_fit_both_candidate_torque_budgets(preparation, limit):
    tool, cfg, _ = preparation
    too_small = copy.deepcopy(cfg)
    too_small['limits'][limit] = 2.5
    with pytest.raises(ValueError, match='candidate rejected'):
        tool.prepare_report(too_small, ROOT)
