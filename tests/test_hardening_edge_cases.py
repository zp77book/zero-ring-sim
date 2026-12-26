"""Hardening tests: FFI non-abort input validation, extreme boundaries, and cross-layer parity.

Verifies across `backend="python"`, `backend="rust"`, and direct `zero_ring_sim._rust_core.*`:
1. All non-finite (`NaN`, `+Inf`, `-Inf`) and invalid structural/physical inputs raise
   `ValueError` cleanly without panicking or aborting (`panic = "abort"`) the Python process.
2. Edge regimes (all 4 `fault_wheel` corners, `fault_time = 0.0` and `fault_time > duration`,
   zero wind & crawl speeds, multi-substep RK4 `n_substeps = 4`, 20k–25k step horizons) remain
   strictly finite and obey combined-slip friction circles.
3. Custom `ScenarioConfig` and custom `Cup37Parameters` (including non-default `fs` and 64-bit
   seeds) execute natively in Rust when `backend="rust"` is requested (no silent Python fallback)
   and match pure Python within cross-architecture tolerances.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from zero_ring_sim import (
    HAS_RUST_CORE,
    Cup37Parameters,
    ScenarioConfig,
    VehicleParams,
    ZeroRingControllerParams,
    allocate_wheel_torques,
    build_vehicle_telemetry,
    make_jiading_160kph_scenario,
    run_cup37_signal_probe,
    scan_operating_envelope,
    simulate_cup37,
    simulate_jeddah,
    simulate_navigation,
    simulate_storm_batch,
    simulate_vehicle,
    simulate_with_custom_controller,
    validate_telemetry_payload,
)
from zero_ring_sim._backend import BackendName, rust_core
from zero_ring_sim.cup37_control import _cup37_params_payload
from zero_ring_sim.vehicle_dynamics import DriverParams

BACKENDS: list[BackendName] = ["python", "rust"] if HAS_RUST_CORE else ["python"]
needs_rust = pytest.mark.skipif(
    not HAS_RUST_CORE,
    reason="Native Rust PyO3 extension `zero_ring_sim._rust_core` is not built in this environment",
)


def _max_rel_err(a: np.ndarray, b: np.ndarray, floor: float = 1e-6) -> float:
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)
    return float(np.max(np.abs(a - b) / denom))


# ---------------------------------------------------------------------------
# 1. Non-finite & invalid input rejection across Python, backend="rust", & direct _rust_core
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_vehicle_rejects_non_finite_parameters(backend: BackendName, bad: float) -> None:
    base = make_jiading_160kph_scenario(True)
    bad_configs = [
        replace(base, v0_kph=bad),
        replace(base, mu=bad),
        replace(base, duration=bad),
        replace(base, dt=bad),
        replace(base, fault_time=bad),
        replace(base, crosswind_base_mps=bad),
        replace(base, vehicle=replace(base.vehicle, mass=bad)),
        replace(base, driver=replace(base.driver, max_steer=bad)),
        replace(base, controller=replace(base.controller, mz_cmd_max=bad)),
    ]
    for cfg in bad_configs:
        with pytest.raises(ValueError):
            simulate_vehicle(cfg, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_vehicle_rejects_invalid_structural_and_physical_bounds(backend: BackendName) -> None:
    base = make_jiading_160kph_scenario(True)
    bad_configs = [
        replace(base, v0_kph=0.0),
        replace(base, v0_kph=-20.0),
        replace(base, mu=0.0),
        replace(base, mu=-0.2),
        replace(base, duration=0.0),
        replace(base, duration=-1.0),
        replace(base, dt=0.0),
        replace(base, dt=-0.001),
        replace(base, duration=1e4, dt=1e-4),  # > MAX_SIM_STEPS
        replace(base, n_substeps=0),
        replace(base, n_substeps=-1),
        replace(base, n_substeps=5000),
        replace(base, n_substeps=True),  # type: ignore[arg-type]
        replace(base, fault_wheel=-1),
        replace(base, fault_wheel=4),
        replace(base, fault_wheel=99),
        replace(base, fault_wheel=True),  # type: ignore[arg-type]
        replace(base, lane_half_width=0.0),
        replace(base, vehicle=replace(base.vehicle, mass=0.0)),
        replace(base, vehicle=replace(base.vehicle, iz=0.0)),
        replace(base, vehicle=replace(base.vehicle, lf=0.0)),
        replace(base, vehicle=replace(base.vehicle, rw=0.0)),
        replace(base, vehicle=replace(base.vehicle, jw=0.0)),
        replace(base, vehicle=replace(base.vehicle, t_motor_max=-10.0)),
        replace(base, vehicle=replace(base.vehicle, kappa_peak=0.0)),
        replace(base, vehicle=replace(base.vehicle, alpha_peak=1.6)),
        replace(base, driver=replace(base.driver, reaction_delay=-0.1)),
        replace(base, driver=replace(base.driver, reaction_delay=5000.0)),
        replace(base, driver=replace(base.driver, max_steer=-0.1)),
        replace(base, driver=replace(base.driver, max_steer_rate=-0.1)),
        replace(base, controller=replace(base.controller, mz_cmd_max=-50.0)),
        replace(base, controller=replace(base.controller, alloc_margin=0.0)),
    ]
    for cfg in bad_configs:
        with pytest.raises(ValueError):
            simulate_vehicle(cfg, backend=backend)


@needs_rust
@pytest.mark.parametrize(
    "bad_dict",
    [
        {"v0_kph": float("nan")},
        {"v0_kph": float("inf")},
        {"v0_kph": 0.0},
        {"mu": 0.0},
        {"mu": float("-inf")},
        {"dt": 0.0},
        {"dt": -0.001},
        {"duration": 0.0},
        {"duration": -1.0},
        {"duration": 1e5, "dt": 1e-5},
        {"n_substeps": 0},
        {"n_substeps": -2},
        {"n_substeps": True},
        {"fault_wheel": -1},
        {"fault_wheel": 4},
        {"fault_wheel": 100},
        {"fault_wheel": True},
        {"max_steer": -0.2},
        {"max_steer_rate": -0.5},
        {"mz_cmd_max": -100.0},
        {"t_motor_max": -100.0},
        {"reaction_delay": -0.1},
        {"reaction_delay": 5000.0},
        {"mass": 0.0},
        {"rw": 0.0},
        {"jw": 0.0},
        {"alpha_peak": 2.0},
    ],
)
def test_direct_rust_core_simulate_vehicle_rs_rejects_bad_dicts_without_abort(bad_dict: dict) -> None:
    with pytest.raises(ValueError):
        rust_core.simulate_vehicle_rs(bad_dict)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "v0,mu,wind,seed",
    [
        (float("nan"), 0.48, 34.0, 77),
        (120.0, float("inf"), 34.0, 77),
        (120.0, 0.48, float("-inf"), 77),
        (0.0, 0.48, 34.0, 77),
        (-10.0, 0.48, 34.0, 77),
        (120.0, 0.0, 34.0, 77),
        (120.0, -0.2, 34.0, 77),
        (120.0, 0.48, -1.0, 77),
        (120.0, 0.48, 34.0, -1),
        (120.0, 0.48, 34.0, 1 << 65),
        (120.0, 0.48, 34.0, True),
    ],
)
def test_storm_and_custom_controller_reject_invalid_inputs(
    backend: BackendName, v0: float, mu: float, wind: float, seed: object
) -> None:
    with pytest.raises(ValueError):
        simulate_jeddah(v0_kph=v0, mu=mu, wind_ms=wind, seed=seed, backend=backend)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        simulate_storm_batch([v0], [mu], [wind], seed=seed, backend=backend)
    if backend == "python":
        with pytest.raises(ValueError):
            simulate_with_custom_controller(
                allocate_wheel_torques, v0_kph=v0, mu=mu, wind_ms=wind, seed=seed  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_envelope_and_navigation_reject_invalid_seeds_and_axes(backend: BackendName) -> None:
    with pytest.raises(ValueError):
        scan_operating_envelope([100.0], [0.4], [10.0], seed=-1, backend=backend)
    with pytest.raises(ValueError):
        scan_operating_envelope([100.0], [0.4], [10.0], seed=1 << 65, backend=backend)
    with pytest.raises(ValueError):
        scan_operating_envelope([100.0, float("inf")], [0.4], [10.0], backend=backend)
    if backend == "python":
        with pytest.raises(ValueError):
            simulate_navigation(seed=-1)
        with pytest.raises(ValueError):
            simulate_navigation(v0_kph=float("nan"))


@needs_rust
def test_direct_rust_core_storm_and_envelope_reject_invalid_inputs_without_abort() -> None:
    # simulate_jeddah_rs
    for args in [
        (float("nan"), 0.48, 34.0, 77),
        (120.0, 0.0, 34.0, 77),
        (0.0, 0.48, 34.0, 77),
        (120.0, 0.48, -1.0, 77),
        (120.0, 0.48, 34.0, -1),
        (120.0, 0.48, 34.0, 1 << 65),
    ]:
        with pytest.raises(ValueError):
            rust_core.simulate_jeddah_rs(*args)

    # simulate_storm_batch_rs: empty, length mismatches, non-finite, bad seed
    for batch_args in [
        ([], [], [], [], 77),
        ([120.0, 130.0], [0.48], [34.0, 34.0], [True, True], 77),
        ([120.0], [0.48, 0.50], [34.0], [True], 77),
        ([120.0], [0.48], [34.0], [True, False], 77),
        ([120.0], [float("nan")], [34.0], [True], 77),
        ([120.0], [0.0], [34.0], [True], 77),
        ([120.0], [0.48], [-5.0], [True], 77),
        ([120.0], [0.48], [34.0], [True], -5),
    ]:
        with pytest.raises(ValueError):
            rust_core.simulate_storm_batch_rs(*batch_args)

    # scan_operating_envelope_rs: empty, unsorted, duplicates, negative wind, zero grip, bad seed
    for env_args in [
        ([], [0.3], [0.0], 77),
        ([100.0], [], [0.0], 77),
        ([100.0], [0.3], [], 77),
        ([120.0, 100.0], [0.3], [0.0], 77),
        ([100.0, 100.0], [0.3], [0.0], 77),
        ([0.0, 100.0], [0.3], [0.0], 77),
        ([100.0], [0.0, 0.3], [0.0], 77),
        ([100.0], [0.3], [-1.0, 0.0], 77),
        ([100.0, float("nan")], [0.3], [0.0], 77),
        ([100.0], [0.3], [0.0], -1),
    ]:
        with pytest.raises(ValueError):
            rust_core.scan_operating_envelope_rs(*env_args)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cup37_and_probe_reject_non_finite_and_invalid_parameters(backend: BackendName) -> None:
    base = Cup37Parameters()
    bad_params = [
        replace(base, duration=float("nan")),
        replace(base, duration=float("inf")),
        replace(base, duration=0.0),
        replace(base, duration=-1.0),
        replace(base, duration=1.0),  # <= t_lift_start (1.30)
        replace(base, fs=0.0),
        replace(base, fs=800.0),  # Nyquist == 400 Hz violates 20-400 Hz bandpass
        replace(base, fs=-1000.0),
        replace(base, seed=-1),
        replace(base, seed=1 << 65),
        replace(base, seed=True),  # type: ignore[arg-type]
        replace(base, cup_radius=0.0),
        replace(base, cup_height=0.0),
        replace(base, fill_ratio=-0.1),
        replace(base, fill_ratio=1.1),
        replace(base, mu_finger=0.0),
        replace(base, f_buckle=0.0),
        replace(base, delta_crit=0.0),
        replace(base, f_target=0.0),
        replace(base, t_ramp_end=0.20),  # <= t_contact_start (0.35)
        replace(base, t_lift_end=1.20),  # <= t_lift_start (1.30)
        replace(base, sensor_noise_std=-0.001),
        replace(base, max_finger_vel=-0.01),
        replace(base, m_d=0.0),
    ]
    for p in bad_params:
        with pytest.raises(ValueError):
            simulate_cup37(closed_loop=True, params=p, backend=backend)
        with pytest.raises(ValueError):
            run_cup37_signal_probe(p, pulse_uv=180.0, backend=backend)

    for bad_pulse in [0.0, -10.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            run_cup37_signal_probe(base, pulse_uv=bad_pulse, backend=backend)

    with pytest.raises(ValueError):
        run_cup37_signal_probe(replace(base, jolt1_time=7.0), pulse_uv=180.0, backend=backend)

    bad_semg = np.zeros(6001, dtype=float)
    bad_semg[100] = float("nan")
    with pytest.raises(ValueError):
        simulate_cup37(params=base, semg_uv=bad_semg, backend=backend)


@needs_rust
def test_direct_rust_core_cup37_and_probe_reject_bad_inputs_without_abort() -> None:
    # Short / long / NaN semg_uv in both closed-loop and open-loop modes
    for cl in [True, False]:
        with pytest.raises(ValueError):
            rust_core.simulate_cup37_rs(cl, 77, [0.0] * 10)
        with pytest.raises(ValueError):
            rust_core.simulate_cup37_rs(cl, 77, [float("nan")] * 6001)
        with pytest.raises(ValueError):
            rust_core.simulate_cup37_rs(cl, -1, None)

    for bad_p in [
        {"duration": 0.0},
        {"duration": 1.0},  # < t_lift_start
        {"duration": float("nan")},
        {"fs": 500.0},
        {"fs": 800.0},
        {"sensor_noise_std": -0.01},
        {"max_finger_vel": -0.05},
        {"delta_crit": 0.0},
        {"m_d": 0.0},
        {"fill_ratio": 1.5},
        {"seed": -1},
    ]:
        with pytest.raises(ValueError):
            rust_core.simulate_cup37_rs(True, 77, None, bad_p)
        with pytest.raises(ValueError):
            rust_core.run_cup37_signal_probe_rs(77, 180.0, bad_p)

    for bad_pulse in [0.0, -5.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            rust_core.run_cup37_signal_probe_rs(77, bad_pulse)
    with pytest.raises(ValueError):
        rust_core.run_cup37_signal_probe_rs(-1, 180.0)


def test_telemetry_validator_rejects_non_finite_series() -> None:
    cfg = make_jiading_160kph_scenario(True)
    cfg.duration = 0.5
    res = simulate_vehicle(cfg)
    payload = build_vehicle_telemetry(cfg, res)
    validate_telemetry_payload(payload)

    bad_series = {**payload, "vx": [float("nan"), *payload["vx"][1:]]}
    with pytest.raises(ValueError):
        validate_telemetry_payload(bad_series)

    bad_wheels = {
        **payload,
        "wheels": {
            **payload["wheels"],
            "rho": [[float("inf"), 0.0, 0.0, 0.0], *payload["wheels"]["rho"][1:]],
        },
    }
    with pytest.raises(ValueError):
        validate_telemetry_payload(bad_wheels)


# ---------------------------------------------------------------------------
# 2. Boundary regimes & large step counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_vehicle_boundary_regimes_fault_after_horizon_zero_wind_and_crawl(backend: BackendName) -> None:
    # fault_time > duration: no fault occurs during run (previously crashed Python np.max on empty slice)
    cfg_nf = replace(
        make_jiading_160kph_scenario(True),
        duration=0.45,
        fault_time=5.0,
        crosswind_base_mps=0.0,
        crosswind_gust_mps=0.0,
    )
    res_nf = simulate_vehicle(cfg_nf, backend=backend)
    assert np.isfinite(res_nf.y_pos).all()
    assert res_nf.max_healthy_rho == 0.0
    assert res_nf.min_residual_margin == 1.0
    assert res_nf.max_friction_violation <= 1e-5

    # Crawl speed + fault at t = 0.0 + zero driver reaction delay
    cfg_crawl = replace(
        make_jiading_160kph_scenario(True),
        v0_kph=3.6,
        mu=0.80,
        duration=0.45,
        fault_time=0.0,
        crosswind_base_mps=0.0,
        driver=DriverParams(reaction_delay=0.0),
    )
    res_crawl = simulate_vehicle(cfg_crawl, backend=backend)
    assert np.isfinite(res_crawl.vx).all() and np.isfinite(res_crawl.rho).all()
    assert res_crawl.max_friction_violation <= 1e-5
    assert not res_crawl.lane_departed


@needs_rust
def test_vehicle_25001_steps_long_horizon_finite_and_stable_rust() -> None:
    cfg_long = replace(make_jiading_160kph_scenario(True), duration=25.0, dt=0.001)
    res = simulate_vehicle(cfg_long, backend="rust")
    assert res.t.shape == (25_001,)
    assert np.isfinite(res.y_pos).all() and np.isfinite(res.vx).all() and np.isfinite(res.rho).all()
    assert res.max_friction_violation <= 1e-5
    assert not res.lane_departed and res.final_abs_y < 0.25


@pytest.mark.parametrize("backend", BACKENDS)
def test_cup37_long_hold_20001_steps_stability(backend: BackendName) -> None:
    p_long = Cup37Parameters(duration=20.0, seed=77)
    res = simulate_cup37(closed_loop=True, params=p_long, backend=backend)
    assert res.t.shape == (20_001,)
    assert np.isfinite(res.f_contact).all() and np.isfinite(res.water_rise_mm).all()
    assert not res.buckled and not res.slipped and not res.spilled
    assert res.steady_force_p2p < 0.10


# ---------------------------------------------------------------------------
# 3. Cross-layer Rust vs Python parity on custom ScenarioConfig & custom Cup37Parameters
# ---------------------------------------------------------------------------


@needs_rust
@pytest.mark.parametrize("fault_wheel", [0, 1, 2, 3])
def test_custom_scenario_config_rust_python_parity_across_all_wheels(fault_wheel: int) -> None:
    sign = 1.0 if (fault_wheel % 2 == 0) else -1.0
    cfg = ScenarioConfig(
        name=f"Custom Hardening Wheel {fault_wheel}",
        v0_kph=132.0,
        mu=0.38,
        duration=0.85,
        dt=0.001,
        n_substeps=4 if fault_wheel == 0 else 1,
        fault_time=0.20,
        fault_wheel=fault_wheel,
        fault_steer_kick_rad=0.014 * sign,
        crosswind_base_mps=4.2 * sign,
        crosswind_gust_mps=3.0 * sign,
        crosswind_gust_start=0.15,
        crosswind_gust_ramp=0.30,
        vehicle=VehicleParams(mass=1480.0, iz=2260.0, t_motor_max=820.0),
        driver=DriverParams(reaction_delay=0.22, kp_psi=0.50),
        controller=ZeroRingControllerParams(enabled=True, k_r=11000.0, alloc_margin=0.92),
    )
    rs = simulate_vehicle(cfg, backend="rust")
    py = simulate_vehicle(cfg, backend="python")

    assert _max_rel_err(rs.y_pos, py.y_pos, floor=1e-5) < 2e-4
    assert _max_rel_err(rs.r, py.r, floor=1e-5) < 2e-4
    assert _max_rel_err(rs.vx, py.vx, floor=1e-3) < 1e-4
    assert _max_rel_err(rs.rho, py.rho, floor=1e-5) < 2e-4
    assert _max_rel_err(rs.t_motor, py.t_motor, floor=1e-2) < 2e-4
    assert rs.max_abs_y == pytest.approx(py.max_abs_y, rel=2e-4, abs=1e-6)
    assert rs.lane_departed == py.lane_departed
    assert rs.boundary_alarm_triggered == py.boundary_alarm_triggered


@needs_rust
def test_fault_time_after_duration_rust_python_parity() -> None:
    cfg = replace(make_jiading_160kph_scenario(True), duration=0.50, fault_time=8.0)
    rs = simulate_vehicle(cfg, backend="rust")
    py = simulate_vehicle(cfg, backend="python")

    assert rs.max_healthy_rho == py.max_healthy_rho == 0.0
    assert rs.min_residual_margin == py.min_residual_margin == 1.0
    np.testing.assert_allclose(rs.residual_margin, py.residual_margin, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(rs.y_pos, py.y_pos, rtol=1e-4, atol=1e-7)


@needs_rust
@pytest.mark.parametrize("closed_loop", [True, False], ids=["custom-closed", "custom-open"])
@pytest.mark.parametrize(
    "custom_params",
    [
        Cup37Parameters(
            duration=4.5,
            fs=1000.0,
            seed=109,
            water_mass=0.205,
            fill_ratio=0.84,
            f_buckle=2.85,
            f_target=2.36,
            tremor_amp_m=0.00019,
            jolt1_time=2.80,
            jolt2_time=3.90,
            kp_force=1.60,
            ki_force=85.0,
        ),
        Cup37Parameters(
            duration=3.6,
            fs=1250.0,
            seed=(1 << 33) + 77,
            fill_ratio=0.88,
            f_target=2.40,
            jolt1_time=2.20,
            jolt2_time=3.00,
        ),
    ],
    ids=["custom-1000hz", "custom-1250hz-seed64"],
)
def test_custom_cup37_executes_in_rust_and_matches_python(
    closed_loop: bool, custom_params: Cup37Parameters
) -> None:
    rs = simulate_cup37(closed_loop=closed_loop, params=custom_params, backend="rust")
    py = simulate_cup37(closed_loop=closed_loop, params=custom_params, backend="python")
    direct = rust_core.simulate_cup37_rs(
        closed_loop, int(custom_params.seed), None, _cup37_params_payload(custom_params)
    )

    # Prove backend="rust" truly executed in `_rust_core` (zero silent Python fallback)
    np.testing.assert_array_equal(rs.f_contact, np.asarray(direct["f_contact"], dtype=float))
    np.testing.assert_array_equal(rs.water_rise_mm, np.asarray(direct["water_rise_mm"], dtype=float))

    # Cross-layer numerical parity against pure-Python reference solver
    assert _max_rel_err(rs.semg_raw, py.semg_raw, floor=1e-3) < 1e-4
    assert _max_rel_err(rs.f_contact, py.f_contact, floor=1e-3) < 1e-4
    assert _max_rel_err(rs.delta_wall_mm, py.delta_wall_mm, floor=1e-3) < 1e-4
    assert _max_rel_err(rs.water_rise_mm, py.water_rise_mm, floor=1e-3) < 1e-4
    assert rs.steady_force_p2p == pytest.approx(py.steady_force_p2p, rel=2e-4, abs=1e-6)
    assert rs.buckled == py.buckled
    assert rs.slipped == py.slipped
    assert rs.spilled == py.spilled


@needs_rust
def test_custom_cup37_signal_probe_executes_in_rust_and_matches_python() -> None:
    custom = Cup37Parameters(
        duration=4.0,
        fs=1250.0,
        seed=(1 << 33) + 42,
        jolt1_time=2.50,
        jolt2_time=3.30,
        f_target=2.38,
    )
    rs = run_cup37_signal_probe(custom, pulse_uv=155.0, backend="rust")
    py = run_cup37_signal_probe(custom, pulse_uv=155.0, backend="python")
    direct = rust_core.run_cup37_signal_probe_rs(
        int(custom.seed), 155.0, _cup37_params_payload(custom)
    )

    # Prove backend="rust" executed natively in `_rust_core`
    np.testing.assert_array_equal(rs.corrected_uv, np.asarray(direct["corrected_uv"], dtype=float))

    assert _max_rel_err(rs.baseline_uv, py.baseline_uv, floor=1.0) < 1e-4
    assert _max_rel_err(rs.corrected_uv, py.corrected_uv, floor=1.0) < 1e-4
    assert rs.fast_filter_delay_ms == pytest.approx(py.fast_filter_delay_ms, rel=1e-4)
    assert rs.envelope_delay_ms == pytest.approx(py.envelope_delay_ms, rel=1e-4)
    assert rs.metrics()["attenuation_db"] == pytest.approx(py.metrics()["attenuation_db"], rel=1e-3)
