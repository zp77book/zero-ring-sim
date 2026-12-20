#!/usr/bin/env python3
"""One-click reproduction script for zero-ring-sim (《零点（ZERO-POINT）》).

Jingxing Zero-Point Racing (#77) | https://zp77book.github.io/

Runs all three benchmark simulations and generates publication-grade dark-theme
figures into ./figures/:
    1. figures/fig01_jiading_160kph_comparison.png
    2. figures/fig02_finland_140kph_friction_circle.png
    3. figures/fig03_cup37_force_control.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Support running directly via `python scripts/run_all.py` without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np

from zero_ring_sim.cup37_control import Cup37Parameters, run_cup37_benchmark
from zero_ring_sim.plotting import (
    plot_cup37_force_control,
    plot_finland_140kph_friction_circle,
    plot_jiading_160kph_comparison,
)
from zero_ring_sim.vehicle_dynamics import (
    make_finland_140kph_scenario,
    make_jiading_160kph_scenario,
    simulate_vehicle,
)


def main() -> None:
    t0 = time.perf_counter()
    fig_dir = REPO_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("  ZERO-RING-SIM v1.0.0 | Jingxing Zero-Point Racing (#77)")
    print("  Official Companion Simulation Suite for ZERO-POINT (《零点》)")
    print("  Homepage: https://zp77book.github.io/")
    print("=" * 78)

    # 1. Chapter 87 — Jiading 160 km/h Wet Oil-Film + Crushed Ice (mu = 0.32)
    print("\n[1/3] Running Scenario 1: Jiading 160 km/h (mu = 0.32, FR Fault @ 0.50 s)...")
    cfg_jd_zr = make_jiading_160kph_scenario(zero_ring_enabled=True)
    cfg_jd_base = make_jiading_160kph_scenario(zero_ring_enabled=False)
    res_jd_zr = simulate_vehicle(cfg_jd_zr)
    res_jd_base = simulate_vehicle(cfg_jd_base)
    fig1 = plot_jiading_160kph_comparison(
        res_jd_zr,
        res_jd_base,
        fig_dir / "fig01_jiading_160kph_comparison.png",
        fault_time=cfg_jd_zr.fault_time,
        lane_half_width=cfg_jd_zr.lane_half_width,
    )
    print(f"      Zero-Ring 1.0  -> max|Y| = {res_jd_zr.max_abs_y:.4f} m, final|Y| = {res_jd_zr.final_abs_y:.4f} m, "
          f"max|r| = {res_jd_zr.max_abs_yaw_rate:.4f} rad/s, max_rho = {res_jd_zr.max_healthy_rho:.3f}, "
          f"lane_departed = {res_jd_zr.lane_departed}")
    print(f"      No Zero-Ring   -> max|Y| = {res_jd_base.max_abs_y:.4f} m, final|Y| = {res_jd_base.final_abs_y:.4f} m, "
          f"max|r| = {res_jd_base.max_abs_yaw_rate:.4f} rad/s, lane_departed = {res_jd_base.lane_departed}")
    print(f"      Saved: {fig1}")

    # 2. Chapter 80 — Finland 140 km/h Beyond-Boundary Stress Test (mu = 0.14 + Gale)
    print("\n[2/3] Running Scenario 2: Finland 140 km/h Over-Limit Stress Test (mu = 0.14)...")
    cfg_fin = make_finland_140kph_scenario()
    res_fin = simulate_vehicle(cfg_fin)
    fig2 = plot_finland_140kph_friction_circle(
        res_fin,
        fig_dir / "fig02_finland_140kph_friction_circle.png",
        mu=cfg_fin.mu,
        fault_time=cfg_fin.fault_time,
    )
    post_f = res_fin.t >= cfg_fin.fault_time
    pk_wheels = np.max(res_fin.rho[post_f], axis=0)
    print(f"      Boundary State -> {res_fin.boundary_alarm_label} (triggered @ t = {res_fin.boundary_alarm_time:.3f} s)")
    print(f"      Peak 3-Wheel ρ -> FL={pk_wheels[0]:.3f}, RL={pk_wheels[2]:.3f}, RR={pk_wheels[3]:.3f} "
          f"(min residual margin = {res_fin.min_residual_margin*100:.2f}%)")
    print(f"      Early Decel    -> 140.0 km/h -> {res_fin.final_speed_kph:.2f} km/h | "
          f"max yaw deficit = {float(np.max(res_fin.mz_deficit)):.1f} N·m")
    print(f"      Saved: {fig2}")

    # 3. Volume IV — Cup #37 Thin-Wall Paper Cup (9/10 Warm Water)
    print("\n[3/3] Running Scenario 3: Cup #37 5-Finger sEMG-Impedance Control...")
    cup_params = Cup37Parameters()
    res_cl, res_ol = run_cup37_benchmark(cup_params)
    fig3 = plot_cup37_force_control(
        res_cl,
        res_ol,
        fig_dir / "fig03_cup37_force_control.png",
        delta_crit_mm=cup_params.delta_crit * 1000.0,
    )
    print(f"      Closed-Loop    -> mean F = {res_cl.steady_force_mean:.4f} N, P2P = {res_cl.steady_force_p2p:.4f} N (< 0.1 N), "
          f"max|err| = {res_cl.steady_force_max_err:.4f} N, RMS = {res_cl.steady_force_rms_err:.4f} N")
    print(f"                        indent = {res_cl.steady_indentation_mm:.2f} mm (< {cup_params.delta_crit*1000:.2f} mm), "
          f"water rise = {res_cl.max_water_rise_mm:.2f}/{res_cl.freeboard_mm:.1f} mm, spilled = {res_cl.spilled}")
    print(f"      Open-Loop Base -> max F = {res_ol.max_contact_force:.4f} N (> {cup_params.f_buckle:.2f} N), "
          f"buckled = {res_ol.buckled}, spilled = {res_ol.spilled}")
    print(f"      Saved: {fig3}")

    # Save machine-readable summary for auditability
    summary = {
        "jiading_zero_ring": {
            "max_abs_y_m": round(res_jd_zr.max_abs_y, 4),
            "final_abs_y_m": round(res_jd_zr.final_abs_y, 4),
            "max_abs_yaw_rate_rad_s": round(res_jd_zr.max_abs_yaw_rate, 4),
            "max_abs_beta_deg": round(res_jd_zr.max_abs_beta_deg, 3),
            "max_healthy_rho": round(res_jd_zr.max_healthy_rho, 4),
            "min_residual_margin": round(res_jd_zr.min_residual_margin, 4),
            "lane_departed": res_jd_zr.lane_departed,
            "boundary_alarm_triggered": res_jd_zr.boundary_alarm_triggered,
            "max_friction_violation_N": float(f"{res_jd_zr.max_friction_violation:.3e}"),
        },
        "jiading_no_zero_ring_baseline": {
            "max_abs_y_m": round(res_jd_base.max_abs_y, 4),
            "final_abs_y_m": round(res_jd_base.final_abs_y, 4),
            "max_abs_yaw_rate_rad_s": round(res_jd_base.max_abs_yaw_rate, 4),
            "max_abs_beta_deg": round(res_jd_base.max_abs_beta_deg, 3),
            "lane_departed": res_jd_base.lane_departed,
        },
        "finland_over_limit": {
            "boundary_alarm_triggered": res_fin.boundary_alarm_triggered,
            "boundary_alarm_time_s": round(res_fin.boundary_alarm_time, 4) if res_fin.boundary_alarm_time is not None else None,
            "boundary_alarm_label": res_fin.boundary_alarm_label,
            "peak_rho_fl": round(float(pk_wheels[0]), 4),
            "peak_rho_rl": round(float(pk_wheels[2]), 4),
            "peak_rho_rr": round(float(pk_wheels[3]), 4),
            "min_residual_margin": round(res_fin.min_residual_margin, 4),
            "max_mz_deficit_Nm": round(float(np.max(res_fin.mz_deficit)), 2),
            "final_speed_kph": round(res_fin.final_speed_kph, 2),
            "max_friction_violation_N": float(f"{res_fin.max_friction_violation:.3e}"),
        },
        "cup37_closed_loop": {
            "steady_force_mean_N": round(res_cl.steady_force_mean, 4),
            "steady_force_p2p_N": round(res_cl.steady_force_p2p, 4),
            "steady_force_max_err_N": round(res_cl.steady_force_max_err, 4),
            "steady_force_rms_err_N": round(res_cl.steady_force_rms_err, 4),
            "steady_indentation_mm": round(res_cl.steady_indentation_mm, 3),
            "max_indentation_mm": round(res_cl.max_indentation_mm, 3),
            "max_water_rise_mm": round(res_cl.max_water_rise_mm, 3),
            "freeboard_mm": round(res_cl.freeboard_mm, 2),
            "buckled": res_cl.buckled,
            "slipped": res_cl.slipped,
            "spilled": res_cl.spilled,
        },
        "cup37_open_loop_baseline": {
            "max_contact_force_N": round(res_ol.max_contact_force, 4),
            "max_indentation_mm": round(res_ol.max_indentation_mm, 3),
            "max_water_rise_mm": round(res_ol.max_water_rise_mm, 3),
            "buckled": res_ol.buckled,
            "slipped": res_ol.slipped,
            "spilled": res_ol.spilled,
        },
    }
    summary_path = fig_dir / "simulation_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"  All simulations & figures completed in {time.perf_counter() - t0:.2f} s")
    print(f"  Metrics archive saved to: {summary_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
