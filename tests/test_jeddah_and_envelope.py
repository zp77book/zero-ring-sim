"""Trajectory-level regression checks for chapters 93–98 and the operating map."""

import numpy as np
import pytest

from zero_ring_sim.jeddah_storm import (
    FAULT_TIME, LANE_HALF_WIDTH, navigation_sensitivity, simulate_jeddah,
    simulate_navigation, simulate_storm_batch,
)


@pytest.fixture(scope="module")
def storm():
    return simulate_jeddah()


def test_jeddah_recovery_against_same_gust_and_impact(storm):
    baseline = simulate_jeddah(zero_ring_enabled=False)
    np.testing.assert_array_equal(storm.wind_y, baseline.wind_y)
    np.testing.assert_array_equal(storm.impact_moment, baseline.impact_moment)
    fault = storm.t >= FAULT_TIME
    assert storm.impact_moment[fault][0] < 0
    assert baseline.lane_departed and baseline.max_abs_y > LANE_HALF_WIDTH
    assert not storm.lane_departed and not storm.boundary_alarm_triggered
    assert storm.max_abs_y < .2 and storm.final_abs_y < .03
    assert storm.final_abs_yaw_rate < .005
    assert storm.max_healthy_rho == pytest.approx(storm.rho[fault].max())
    assert storm.max_healthy_rho < 1
    assert np.all(storm.energy >= 0)
    assert storm.energy[-1] < .05 * storm.energy.max()
    # Opposing signs at the same instant after isolation, not merely coasting.
    torque = storm.t_motor[fault]
    assert np.any((torque[:, 0] < -100) & (torque[:, 3] > 100))


def test_jeddah_over_limit_alarm_requires_sustained_saturation():
    run = simulate_jeddah(wind_ms=60.)
    assert run.lane_departed and run.boundary_alarm_triggered
    assert "EARLY_DECEL_REQUEST" in run.boundary_alarm_label
    at = np.searchsorted(run.t, run.boundary_alarm_time)
    assert np.all(run.rho[at-39:at+1].max(axis=1) >= .95)
    assert run.final_speed_kph < run.v0_kph


def test_jeddah_batch_matches_trace_and_rng_is_reproducible(storm):
    again = simulate_jeddah(seed=storm.seed)
    for signal in ("wind_y", "y_pos", "r", "t_motor", "energy"):
        np.testing.assert_array_equal(getattr(again, signal), getattr(storm, signal))
    batch = simulate_storm_batch(storm.v0_kph, storm.mu, [0., storm.wind_ms])
    for field in vars(batch):
        np.testing.assert_allclose(getattr(batch, field)[1], getattr(storm, field), atol=1e-11)


def test_jeddah_gate_reduces_drift_and_both_uncertainties(storm):
    nav = simulate_navigation(storm=storm)
    gate = nav.anchor_index
    assert nav.distance_m[gate] == 14200
    assert 3.5 < nav.drift_per_100m < 4.5
    np.testing.assert_array_equal(nav.aided_error[:gate], nav.unanchored_error[:gate])
    np.testing.assert_array_equal(nav.aided_sigma[:gate], nav.unanchored_sigma[:gate])
    assert np.all(nav.aided_sigma[gate] > 0)
    assert np.all(nav.aided_sigma[gate] <= [2.5, 1.5])
    assert np.all(nav.aided_sigma[-1] < nav.unanchored_sigma[-1])
    assert np.all(nav.aided_sigma[-1] > nav.aided_sigma[gate])
    metrics = nav.metrics()
    assert metrics["aided_rms_m"] < .3 * metrics["pure_rms_m"]
    assert metrics["aided_final_error_m"] < .2 * metrics["unanchored_final_error_m"]


def test_jeddah_storm_replay_is_local_and_repeatable(storm):
    synthetic = simulate_navigation()
    coupled = simulate_navigation(storm=storm)
    np.testing.assert_array_equal(coupled.aided_error, simulate_navigation(storm=storm).aided_error)
    assert synthetic.storm_replay is None
    window = coupled.storm_replay
    assert window["start_m"] == 29400
    assert window["end_m"] - window["start_m"] == pytest.approx(
        window["duration_s"] * window["mean_vx_ms"]
    )
    # All increments outside the replay window use the same random record.
    inside = ((coupled.distance_m[1:] > window["start_m"]) &
              (coupled.distance_m[1:] <= window["end_m"]))
    delta = np.diff(coupled.aided_error - synthetic.aided_error, axis=0)
    np.testing.assert_allclose(delta[~inside], 0, atol=1e-12)
    assert np.any(np.abs(delta[inside, 1]) > 1e-5)
    with pytest.raises(ValueError, match="must match"):
        simulate_navigation(storm=storm, wind_ms=12.)


def test_pair_can_lose_energy_margin_despite_remaining_in_lane():
    # At the edge, a brake request is not a certificate of recovery.
    from zero_ring_sim.operating_envelope import MAX_ENERGY_RATIO, Region, scan_operating_envelope

    trial = scan_operating_envelope([120.0], [.42], [34.0])
    raw, braking = trial.raw, trial.controlled
    assert raw.boundary_alarm_triggered.item() and braking.boundary_alarm_triggered.item()
    assert braking.final_speed_kph.item() < raw.final_speed_kph.item()
    assert not braking.lane_departed.item()
    assert (raw.final_energy / raw.peak_energy).item() <= MAX_ENERGY_RATIO
    assert (braking.final_energy / braking.peak_energy).item() > MAX_ENERGY_RATIO
    assert trial.regions.item() == Region.OUTSIDE
    assert trial.metrics()["recovered_only_without_decel"] == 1


def test_navigation_noise_sweep_recomputes_every_trial(storm):
    summary = navigation_sensitivity(storm, trials=4)
    runs = [simulate_navigation(storm=storm, seed=i) for i in range(4)]
    drifts = [n.drift_per_100m for n in runs]
    assert summary["mean_unanchored_rms_per_100m_m"] == pytest.approx(np.mean(drifts))
    assert summary["std_unanchored_rms_per_100m_m"] == pytest.approx(np.std(drifts, ddof=1))
    assert summary["median_aided_final_error_m"] < summary["median_pure_final_error_m"]
    assert 3.5 < np.mean(drifts) < 4.5 and np.std(drifts) > 0
    with pytest.raises(ValueError):
        navigation_sensitivity(storm, trials=1)


def test_seed_changes_wind_and_navigation(storm):
    other = simulate_jeddah(seed=9)
    assert not np.array_equal(storm.wind_y, other.wind_y)
    assert not np.array_equal(storm.y_pos, other.y_pos)
    assert not np.array_equal(simulate_navigation(storm=storm).pure_error,
                              simulate_navigation(storm=other).pure_error)
