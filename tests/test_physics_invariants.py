"""Sample-wise laws independent of the summary numbers printed by the CLI."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from zero_ring_sim.jeddah_storm import FAULT_TIME, simulate_jeddah
from zero_ring_sim.vehicle_dynamics import (
    make_finland_140kph_scenario, make_jiading_160kph_scenario, simulate_vehicle,
)


def check_circles(run, mu):
    load = mu * run.fz
    assert np.all(load > 0)
    force = np.hypot(run.fx_tire, run.fy_tire)
    assert np.all(np.isfinite(force))
    assert np.all(force <= load + 1e-8)  # N, includes the damaged corner
    np.testing.assert_allclose(force / load, run.rho, atol=1e-12)
    return force / load


@pytest.mark.parametrize("config", [
    make_jiading_160kph_scenario(zero_ring_enabled=True),
    make_jiading_160kph_scenario(zero_ring_enabled=False),
    make_finland_140kph_scenario(),
], ids=["jiading", "jiading-driver", "finland"])
def test_v1_force_and_headroom_at_every_sample(config):
    run = simulate_vehicle(config)
    post = run.t >= config.fault_time
    rho = check_circles(run, config.mu)[post][:, [0, 2, 3]]
    np.testing.assert_allclose(run.residual_margin[post], (1 - rho).mean(axis=1))
    assert run.min_avg_margin == pytest.approx((1 - rho).mean(axis=1).min())
    assert run.min_single_wheel_margin == pytest.approx(1 - rho.max())
    assert run.min_single_wheel_margin <= run.min_avg_margin
    assert np.all(run.t_motor[post, config.fault_wheel] == 0)


@pytest.mark.parametrize("wind,enabled", [(34, False), (34, True), (60, True)])
def test_storm_contact_forces_and_disconnected_shaft(wind, enabled):
    run = simulate_jeddah(wind_ms=wind, zero_ring_enabled=enabled)
    check_circles(run, run.mu)
    for signal in (run.fx_tire, run.fy_tire, run.t_motor):
        assert np.all(signal[run.t >= FAULT_TIME, 1] == 0)
    np.testing.assert_allclose(run.aero_moment, .24 * run.aero_force, atol=1e-10)
    post = run.t >= FAULT_TIME
    mean_margin = 1 - run.rho[post][:, [0, 2, 3]].mean(axis=1)
    assert run.min_avg_margin == pytest.approx(mean_margin.min())
    np.testing.assert_allclose(run.t_motor, .33 * run.fx_tire, atol=1e-10)
    assert np.max(np.abs(run.t_motor)) <= 850.0 + 1e-9
    if wind == 60:
        assert run.peak_lateral_deficit > 0 and run.lane_departed
    else:
        assert run.peak_lateral_deficit == 0


def test_script_end_to_end_and_selective_update(tmp_path):
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, str(root / "scripts/run_all.py"), "--output-dir", str(tmp_path)]
    subprocess.run(command, check=True, cwd=tmp_path, timeout=360)
    summary = tmp_path / "simulation_metrics.json"
    metrics = json.loads(summary.read_text(encoding="utf-8"))
    pngs = sorted(tmp_path.glob("fig*.png"))
    assert len(pngs) == 6
    for index, path in enumerate(pngs, 1):
        assert path.name.startswith(f"fig{index:02}_")
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert metrics["finland_over_limit"]["lane_departed"]
    assert not metrics["jeddah_zero_ring"]["lane_departed"]
    assert metrics["jeddah_over_limit"]["boundary_alarm_triggered"]
    forensics = metrics["suran_signal_forensics"]
    assert forensics["ch84_expansion_joint"]["steel_false_triggers_aligned"] == 0
    assert forensics["ch89_kumtag_blind_classification"]["wheel_plus_suspension"]["correct"] >= 9
    envelope = metrics["operating_envelope"]
    assert envelope["max_friction_violation_N"] < 1e-8
    assert envelope["integrated_trials"] == 2 * envelope["total_cells"]
    assert len(envelope["counterexamples"]) == envelope["recovered_only_without_decel"]
    cells = np.array([[[int(x) for x in row] for row in s["region_rows"]]
                      for s in envelope["slices"]])
    assert cells.shape == (3, 56, 21)
    assert np.all(np.diff(cells, axis=2) >= 0)
    assert np.all(np.diff(cells, axis=1) <= 0)
    assert np.all(np.diff(cells, axis=0) >= 0)
    red = envelope["outside_region"]
    assert red["lane_departures"] + red["in_lane_but_unsettled"] == np.count_nonzero(cells == 2)
    assert 0 < red["lateral_force_shortfall"] <= np.count_nonzero(cells == 2)
    cup = metrics["cup37_open_loop_baseline"]
    assert cup["theoretical_unconstrained_water_rise_mm"] > cup["rim_height_mm"] == 9.0
    assert cup["spilled"]
    for key in ("jiading_zero_ring", "finland_over_limit"):
        data = metrics[key]
        assert data["min_single_wheel_margin"] == pytest.approx(1 - data["max_healthy_rho"])
    times = [p.stat().st_mtime_ns for p in pngs if "cup37" not in p.name]
    summary.write_text(json.dumps({k: v for k, v in metrics.items() if "cup37" not in k}),
                       encoding="utf-8")
    subprocess.run(command + ["--scenario", "cup37"], check=True, cwd=tmp_path, timeout=90)
    assert [p.stat().st_mtime_ns for p in pngs if "cup37" not in p.name] == times
    assert json.loads(summary.read_text(encoding="utf-8")) == metrics
