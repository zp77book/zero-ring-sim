"""Cross-backend bit/high-precision parity tests: Rust (`_rust_core`) vs pure Python.

Jingxing Zero-Point Racing (#77) | https://zp77book.github.io/

Asserts that the Rust single-source-of-truth kernel matches the pure-Python
reference solvers to well below 1e-4 relative error across Jiading, Finland,
Jeddah, Operating Envelope, and Cup #37, and validates the mod-friendly
controller template and `zptel/v1.0` black-box telemetry export.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from zero_ring_sim import (
    HAS_RUST_CORE,
    Cup37Parameters,
    allocate_wheel_torques,
    build_storm_telemetry,
    make_finland_140kph_scenario,
    make_jiading_160kph_scenario,
    run_cup37_signal_probe,
    save_telemetry,
    scan_operating_envelope,
    simulate_cup37,
    simulate_jeddah,
    simulate_vehicle,
    simulate_with_custom_controller,
    validate_telemetry_payload,
)
from zero_ring_sim.cli import main as cli_main

pytestmark = pytest.mark.skipif(
    not HAS_RUST_CORE,
    reason="Native Rust PyO3 extension `zero_ring_sim._rust_core` is not installed in this environment",
)


def _max_rel_err(a: np.ndarray, b: np.ndarray, floor: float = 1e-6) -> float:
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)
    return float(np.max(np.abs(a - b) / denom))


@pytest.mark.parametrize("enabled", [True, False], ids=["jiading-zr", "jiading-base"])
def test_jiading_rust_python_parity(enabled: bool) -> None:
    cfg = make_jiading_160kph_scenario(zero_ring_enabled=enabled)
    rs = simulate_vehicle(cfg, backend="rust")
    py = simulate_vehicle(cfg, backend="python")

    assert _max_rel_err(rs.y_pos, py.y_pos) < 1e-4
    assert _max_rel_err(rs.r, py.r) < 1e-4
    assert _max_rel_err(rs.vx, py.vx) < 1e-4
    assert _max_rel_err(rs.rho, py.rho) < 1e-4
    assert _max_rel_err(rs.t_motor, py.t_motor) < 1e-4
    assert rs.max_abs_y == pytest.approx(py.max_abs_y, rel=1e-4)
    assert rs.final_speed_kph == pytest.approx(py.final_speed_kph, rel=1e-4)
    assert rs.lane_departed == py.lane_departed
    assert rs.boundary_alarm_triggered == py.boundary_alarm_triggered


def test_finland_rust_python_parity() -> None:
    cfg = make_finland_140kph_scenario()
    rs = simulate_vehicle(cfg, backend="rust")
    py = simulate_vehicle(cfg, backend="python")

    assert _max_rel_err(rs.y_pos, py.y_pos) < 1e-4
    assert _max_rel_err(rs.rho, py.rho) < 1e-4
    assert _max_rel_err(rs.mz_deficit, py.mz_deficit, floor=1.0) < 1e-4
    assert rs.boundary_alarm_triggered == py.boundary_alarm_triggered is True
    assert rs.boundary_alarm_time == pytest.approx(py.boundary_alarm_time, abs=1e-6)
    assert rs.max_abs_y == pytest.approx(py.max_abs_y, rel=1e-4)


@pytest.mark.parametrize("wind,enabled", [(34.0, True), (34.0, False), (60.0, True)])
def test_jeddah_rust_python_parity(wind: float, enabled: bool) -> None:
    rs = simulate_jeddah(wind_ms=wind, zero_ring_enabled=enabled, backend="rust")
    py = simulate_jeddah(wind_ms=wind, zero_ring_enabled=enabled, backend="python")

    assert _max_rel_err(rs.wind_y, py.wind_y) < 1e-10
    assert _max_rel_err(rs.y_pos, py.y_pos) < 1e-4
    assert _max_rel_err(rs.r, py.r) < 1e-4
    assert _max_rel_err(rs.energy, py.energy, floor=1e-4) < 1e-4
    assert _max_rel_err(rs.rho, py.rho) < 1e-4
    assert _max_rel_err(rs.t_motor, py.t_motor, floor=1e-2) < 1e-4
    assert rs.max_abs_y == pytest.approx(py.max_abs_y, rel=1e-4)
    assert rs.boundary_alarm_triggered == py.boundary_alarm_triggered
    if py.boundary_alarm_time is not None:
        assert rs.boundary_alarm_time == pytest.approx(py.boundary_alarm_time, abs=1e-6)


def test_operating_envelope_rust_python_parity() -> None:
    speeds = [80.0, 100.0, 120.0, 140.0, 160.0, 180.0]
    mus = [0.10, 0.18, 0.30, 0.42, 0.48, 0.60]
    winds = [0.0, 18.0, 34.0]
    rs = scan_operating_envelope(speeds, mus, winds, seed=77, backend="rust")
    py = scan_operating_envelope(speeds, mus, winds, seed=77, backend="python")

    np.testing.assert_array_equal(rs.regions, py.regions)
    np.testing.assert_allclose(rs.controlled.max_abs_y, py.controlled.max_abs_y, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(rs.controlled.max_healthy_rho, py.controlled.max_healthy_rho, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("closed_loop", [True, False], ids=["cup37-closed", "cup37-open"])
def test_cup37_rust_python_parity(closed_loop: bool) -> None:
    params = Cup37Parameters(seed=77)
    rs = simulate_cup37(closed_loop=closed_loop, params=params, backend="rust")
    py = simulate_cup37(closed_loop=closed_loop, params=params, backend="python")

    assert _max_rel_err(rs.f_contact, py.f_contact, floor=1e-3) < 1e-4
    assert _max_rel_err(rs.delta_wall_mm, py.delta_wall_mm, floor=1e-3) < 1e-4
    assert _max_rel_err(rs.water_rise_mm, py.water_rise_mm, floor=1e-3) < 1e-4
    assert rs.steady_force_p2p == pytest.approx(py.steady_force_p2p, rel=1e-4)
    assert rs.buckled == py.buckled
    assert rs.spilled == py.spilled


def test_cup37_signal_probe_rust_python_parity() -> None:
    params = Cup37Parameters(seed=77)
    rs = run_cup37_signal_probe(params, pulse_uv=180.0, backend="rust")
    py = run_cup37_signal_probe(params, pulse_uv=180.0, backend="python")

    assert _max_rel_err(rs.corrected_uv, py.corrected_uv, floor=1.0) < 1e-4
    assert rs.fast_filter_delay_ms == pytest.approx(py.fast_filter_delay_ms, rel=1e-4)
    assert rs.envelope_delay_ms == pytest.approx(py.envelope_delay_ms, rel=1e-4)
    assert rs.metrics()["attenuation_db"] == pytest.approx(py.metrics()["attenuation_db"], rel=1e-3)


def test_controller_template_and_zptel_cli_export(tmp_path: Path) -> None:
    ref = simulate_jeddah(backend="rust")
    custom = simulate_with_custom_controller(allocate_wheel_torques)
    assert custom.max_abs_y == pytest.approx(ref.max_abs_y, rel=1e-3)
    assert not custom.lane_departed

    payload = build_storm_telemetry(custom, scenario="jeddah")
    validate_telemetry_payload(payload)
    out = tmp_path / "run.zptel.json"
    save_telemetry(payload, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["schema"] == "zptel/v1.0"
    assert 200 <= len(loaded["t"]) <= 320
    assert 15_000 <= out.stat().st_size <= 90_000

    # Verify CLI --v0 --mu --wind --export-telemetry path end-to-end
    cli_out = tmp_path / "cli_40ms.zptel.json"
    cli_main([
        "--scenario", "jeddah",
        "--v0", "120",
        "--mu", "0.48",
        "--wind", "40",
        "--export-telemetry", str(cli_out),
    ])
    cli_data = json.loads(cli_out.read_text(encoding="utf-8"))
    validate_telemetry_payload(cli_data)
    assert cli_data["wind_ms"] == 40.0
