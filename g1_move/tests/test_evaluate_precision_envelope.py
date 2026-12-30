"""Directed checks for the file-only envelope experiment, not robot evidence."""
import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "precision_envelope", ROOT / "tools/evaluate_precision_envelope.py")
envelope = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = envelope
SPEC.loader.exec_module(envelope)


def test_pd_fixture_starts_in_equilibrium_even_when_load_scale_changes():
    # A target chosen independently of load silently makes the baseline drift.
    scenario = envelope.Scenario("heavier", actual_base_nm=2.4)
    run = envelope.run_case(scenario, "pd", duration_s=1.)
    assert run["initial_net_torque_nm"] == pytest.approx(0., abs=1e-12)
    assert run["metrics"]["terminal_error_rad"] == pytest.approx(.06, abs=1e-12)
    assert run["metrics"]["peak_speed_rad_s"] < 1e-12
    assert run["status"] == "not_settled"


def test_settling_uses_final_continuous_window_and_not_first_band_crossing():
    # A temporary band crossing followed by a rebound must not count as settled.
    samples = [dict(time_s=t, position_rad=q, velocity_rad_s=0., reference_rad=.15)
               for t, q in [(0., .1), (.5, .15), (1., .145),
                            (1.5, .15), (2., .15), (2.5, .15)]]
    metrics = envelope.compute_metrics(samples, target_rad=.15, initial_rad=.1)
    assert metrics["settling_entry_s"] == pytest.approx(1.5)
    assert metrics["settling_confirmed_s"] == pytest.approx(2.)
    samples[-1]["position_rad"] = .14
    assert envelope.compute_metrics(samples, target_rad=.15, initial_rad=.1)["settling_confirmed_s"] is None


def test_pending_reference_and_fault_never_report_settled():
    samples = [dict(time_s=t, position_rad=.15, velocity_rad_s=0., reference_rad=.14)
               for t in (0., .5, 1.)]
    assert envelope.compute_metrics(samples, target_rad=.15, initial_rad=.1)["settling_confirmed_s"] is None
    for sample in samples:
        sample["reference_rad"] = .15
    metrics = envelope.compute_metrics(samples, target_rad=.15, initial_rad=.1, fault="late update")
    assert metrics["settling_confirmed_s"] is None


def test_overlong_synthetic_update_interval_is_a_failed_partial_run():
    scenario = envelope.Scenario("delay", control_period_s=.12)
    run = envelope.run_case(scenario, "bounded_residual", duration_s=1.)
    assert run["status"] == "faulted"
    assert "update interval exceeds limit" in run["fault"]
    assert run["simulated_until_s"] == pytest.approx(.12)
    assert run["metrics"]["settling_confirmed_s"] is None
    assert run["completed_horizon"] is False


def test_methods_share_initial_equilibrium_and_transfer_cannot_fake_recovery():
    scenario = envelope.Scenario("same_start")
    runs = [envelope.run_case(scenario, method, duration_s=.2)
            for method in envelope.METHODS]
    assert all(run["initial_position_rad"] == .1 for run in runs)
    assert all(run["target_rad"] == pytest.approx(.15) for run in runs)
    assert all(abs(run["initial_net_torque_nm"]) < 1e-12 for run in runs)
    assert all(run["metrics"]["terminal_error_rad"] == pytest.approx(.05) for run in runs)
    assert all(run["status"] != "settled" for run in runs)
