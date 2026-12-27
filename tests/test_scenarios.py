"""Automated pytest verification suite for zero-ring-sim (《零点（ZERO-POINT）》).

Jingxing Zero-Point Racing (#77) | https://zp77book.github.io/

Asserts all physical invariants and engineering benchmarks documented in ZP-TR-01:
    1. Jiading 160 km/h (mu=0.32): Zero-Ring 1.0 converges with max |Y| < 0.25 m
       (~0.18 m), zero lane departure, and strict tire friction-circle compliance.
    2. Jiading 160 km/h (mu=0.32): No-Zero-Ring baseline inevitably departs the
       3.5 m test lane under delayed human counter-steer.
    3. Finland 140 km/h (mu=0.14 + strong crosswind): Remaining 3 healthy wheels
       saturate their combined-slip friction circles and deterministically trigger
       FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST (Ch. 79/81 '*' Applicable
       Boundary: Professor Lin's ward inquiry & folded page; Academician Zhou's
       Page 1 abstract directive).
    4. Cup #37 (9/10 warm water): Closed-loop sEMG-impedance control holds contact
       force fluctuation strictly < 0.1 N inside the narrow [F_slip_min, F_buckle]
       window, halts wall dimple safely below buckling, and achieves zero spill.
    5. Cup #37 open-loop sEMG baseline inevitably buckles the cup wall and spills.
"""

from __future__ import annotations

import numpy as np
import pytest

from zero_ring_sim.cup37_control import Cup37Parameters, run_cup37_benchmark, simulate_cup37
from zero_ring_sim.vehicle_dynamics import (
    BoundaryState,
    ZeroRingControllerParams,
    allocate_three_wheel_torques,
    make_finland_140kph_scenario,
    make_jiading_160kph_scenario,
    simulate_vehicle,
)


def test_jiading_160kph_zero_ring_converges_and_respects_friction_circle() -> None:
    """Chapter 87 Jiading 160 km/h (mu=0.32): Zero-Ring 1.0 converges < 0.25 m (~0.18 m)."""
    cfg = make_jiading_160kph_scenario(zero_ring_enabled=True)
    res = simulate_vehicle(cfg)

    assert res.max_abs_y < 0.25, f"Expected lateral deviation < 0.25 m, got {res.max_abs_y:.4f} m"
    assert 0.12 <= res.max_abs_y <= 0.23, f"Expected peak |Y| near ~0.18 m, got {res.max_abs_y:.4f} m"
    assert res.final_abs_y < res.max_abs_y, "Lateral deviation should converge after peak"
    assert not res.lane_departed, "Zero-Ring 1.0 must remain inside the 3.5 m test lane"
    assert not res.boundary_alarm_triggered, "Jiading nominal envelope should not trigger saturation alarm"
    assert res.max_healthy_rho < 0.90, f"Healthy tires should retain headroom, got rho={res.max_healthy_rho:.3f}"
    assert res.max_friction_violation <= 1.0e-3, (
        f"Physical friction circle violated by {res.max_friction_violation:.4e} N"
    )
    # Failed FR motor torque must be identically cut after fault
    post_fault = res.t >= (cfg.fault_time + 0.005)
    assert np.allclose(res.t_motor[post_fault, cfg.fault_wheel], 0.0, atol=1e-6)


def test_jiading_160kph_no_zero_ring_baseline_departs_lane() -> None:
    """Chapter 87 Jiading baseline: delayed human counter-steer without Zero-Ring departs lane."""
    cfg_base = make_jiading_160kph_scenario(zero_ring_enabled=False)
    res_base = simulate_vehicle(cfg_base)

    assert res_base.lane_departed, "Baseline without Zero-Ring must depart the 3.5 m lane"
    assert res_base.max_abs_y > cfg_base.lane_half_width, (
        f"Expected |Y| > {cfg_base.lane_half_width} m, got {res_base.max_abs_y:.4f} m"
    )
    assert res_base.max_abs_yaw_rate > 0.12, (
        f"Expected severe yaw excursion without Zero-Ring, got {res_base.max_abs_yaw_rate:.4f} rad/s"
    )
    assert res_base.max_friction_violation <= 1.0e-3


def test_finland_140kph_triggers_friction_circle_boundary_alarm() -> None:
    """Chapter 80 Finland over-limit test: saturates 3-wheel friction circles & triggers alarm."""
    cfg_fin = make_finland_140kph_scenario()
    res_fin = simulate_vehicle(cfg_fin)

    assert res_fin.boundary_alarm_triggered, (
        "Finland ultra-low mu + strong crosswind must trigger friction-circle boundary alarm"
    )
    assert res_fin.boundary_alarm_label == BoundaryState.FRICTION_CIRCLE_SATURATED.value
    assert res_fin.boundary_alarm_label == "FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST"
    assert res_fin.boundary_alarm_time is not None
    assert cfg_fin.fault_time < res_fin.boundary_alarm_time < 2.0
    assert res_fin.max_healthy_rho >= 0.93, (
        f"Expected remaining healthy wheels to saturate friction circle, got rho={res_fin.max_healthy_rho:.3f}"
    )
    assert res_fin.min_residual_margin < 0.15, (
        f"Expected residual friction margin collapse, got {res_fin.min_residual_margin:.3f}"
    )
    assert float(np.max(res_fin.mz_deficit)) > 200.0, "Expected non-zero yaw-moment physical authority deficit"
    assert res_fin.final_speed_kph < 130.0, (
        f"EARLY_DECEL_REQUEST must shed speed meaningfully, got {res_fin.final_speed_kph:.2f} km/h"
    )
    # Crucial physical honesty check: even at saturation, no wheel exceeds mu * Fz
    assert res_fin.max_friction_violation <= 1.0e-3, (
        f"Physical friction circle violated in Finland test by {res_fin.max_friction_violation:.4e} N"
    )


def test_three_wheel_allocator_respects_box_limits_and_fault_mask() -> None:
    """Direct unit test on the 1000 Hz constrained 3-wheel control allocator."""
    ctrl = ZeroRingControllerParams()
    wy = np.array([0.82, -0.82, 0.82, -0.82], dtype=float)
    active_mask = np.array([True, False, True, True], dtype=bool)
    fx_lim = np.array([450.0, 0.0, 480.0, 420.0], dtype=float)

    # Demand exceeding physical 3-wheel yaw authority: must saturate cleanly inside box
    fx_alloc, mz_avail = allocate_three_wheel_torques(
        mz_cmd=3500.0,
        fx_cmd=0.0,
        fx_lim=fx_lim,
        active_mask=active_mask,
        wy=wy,
        ctrl=ctrl,
    )
    assert fx_alloc[1] == 0.0, "Faulted FR wheel must always receive zero allocated force"
    assert np.all(np.abs(fx_alloc) <= fx_lim + 1e-9), "Allocated forces must strictly obey friction-circle box"
    expected_mz_avail = 0.82 * (450.0 + 480.0 + 420.0)
    assert np.isclose(mz_avail, expected_mz_avail, rtol=1e-6)
    # Left wheels should brake (<0) and RR should drive (>0) for +Mz
    assert fx_alloc[0] < 0.0 and fx_alloc[2] < 0.0 and fx_alloc[3] > 0.0


def test_cup37_closed_loop_force_under_0_1N_and_zero_spill() -> None:
    """Volume IV Cup #37: closed-loop sEMG-impedance keeps ripple < 0.1 N, no crush, no spill."""
    params = Cup37Parameters()
    res_cl, res_ol = run_cup37_benchmark(params)

    # Strict < 0.1 N fluctuation check under every definition (P2P, max error, RMS)
    assert res_cl.steady_force_p2p < 0.10, (
        f"Expected peak-to-peak force ripple < 0.1 N, got {res_cl.steady_force_p2p:.4f} N"
    )
    assert res_cl.steady_force_max_err < 0.10, (
        f"Expected max force tracking error < 0.1 N, got {res_cl.steady_force_max_err:.4f} N"
    )
    assert res_cl.steady_force_rms_err < 0.03

    # Must stay strictly inside narrow [F_slip_min, F_buckle] safe corridor
    assert not res_cl.buckled, "Paper cup wall must not buckle under closed-loop control"
    assert not res_cl.slipped, "Paper cup must not slip during vertical lift"
    assert not res_cl.spilled, "9/10 full warm water must not spill"
    assert res_cl.max_contact_force < params.f_buckle
    assert res_cl.min_hold_force > float(np.max(res_cl.f_slip_min))

    # Wall slightly dimples and halts cleanly below buckling crease
    assert 1.0 < res_cl.steady_indentation_mm < params.delta_crit * 1000.0
    assert res_cl.max_water_rise_mm < res_cl.freeboard_mm

    # Open-loop sEMG baseline must fail (demonstrating why closed-loop impedance is essential)
    assert res_ol.buckled, "Open-loop sEMG baseline should buckle thin cup wall"
    assert res_ol.spilled, "Open-loop sEMG baseline should spill water upon buckling"


@pytest.mark.parametrize("seed", [7, 42, 77])
def test_cup37_multi_seed_robustness(seed: int) -> None:
    """Closed-loop Cup #37 controller must maintain < 0.1 N ripple across independent sEMG seeds."""
    params = Cup37Parameters(seed=seed)
    res = simulate_cup37(closed_loop=True, params=params)
    assert res.steady_force_p2p < 0.10
    assert not res.buckled
    assert not res.slipped
    assert not res.spilled
