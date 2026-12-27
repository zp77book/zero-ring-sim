"""Standalone Zero-Ring 1.0 custom controller example (stdlib-only).

Jingxing Zero-Point Racing (#77) | https://zp77book.github.io/

Copy this file to any directory outside the repository, tune the gains in
`allocate_wheel_torques(state, params)`, and run:

    zero-ring-sim --scenario jeddah --wind 34 --controller custom_controller.py --export-telemetry my_run.zptel.json
    python -m zero_ring_sim.cli --scenario jeddah --wind 34 --controller custom_controller.py --export-telemetry my_run.zptel.json
"""

from __future__ import annotations

import math
from typing import Any


def allocate_wheel_torques(
    state: dict[str, Any], params: dict[str, Any]
) -> tuple[float, float, float, float]:
    """Compute 1000 Hz wheel-side motor torque commands (T_FL, T_FR, T_RL, T_RR) [N*m].

    Uses Python's standard `math` module only so it runs cleanly from any external path.
    """
    mass = params["mass"]
    iz = params["iz"]
    lf = params["lf"]
    lr = params["lr"]
    h = params["half_track"]
    rw = params["rw"]
    mu = params["mu"]
    c_gain = params["cornering_gain"]
    max_fx_motor = params["t_motor_max"] / rw

    cap = state["cap"]
    fy = state["fy"]
    budget = state["fx_budget"]
    total_cap = cap[0] + cap[1] + cap[2] + cap[3]

    # 1. Desired lateral crab angle to counter crosswind + lane-keeping error
    required_lat = -state["lateral_load"] - mass * (2.3 * state["y"] + 2.6 * state["ydot"])
    ratio = max(-0.94, min(0.94, required_lat / max(total_cap, 1e-6)))
    phi = math.atanh(ratio) / c_gain - state["delta"] * (cap[0] + cap[1]) / max(total_cap, 1e-6)

    # 2. High-level direct yaw-moment target Mz_cmd [N*m]
    beta = math.atan2(state["vy"], max(1.0, state["vx"]))
    yaw_ref = iz * (84.0 * (beta + phi) - 16.0 * state["r"])
    cd = math.cos(state["delta"])
    natural_mz = state["aero_moment"] + lf * cd * (fy[0] + fy[1]) - lr * (fy[2] + fy[3])
    mz_cmd = yaw_ref - natural_mz

    # 3. Longitudinal force target (Ch. 79/81 '*' Applicable Boundary early decel if saturated)
    if state["alarm_active"] and params.get("enable_decel", True):
        fx_net = -mass * 0.40 * params["gravity"] * mu
    else:
        fx_net = state["fx_hold"]

    # 4. Friction-circle-respecting asymmetric 3-wheel allocation (keep 12% margin)
    lim = [min(0.88 * budget[i], max_fx_motor) for i in range(4)]
    left = lim[0] + lim[2]
    right = lim[1] + lim[3]
    d_force = max(-right - left, min(right + left, mz_cmd / h))
    lo = max(-left, -right - d_force)
    hi = min(left, right - d_force)
    fx_left = min(hi, max(lo, 0.5 * (fx_net - d_force)))
    frac_l = fx_left / max(left, 1e-9)
    frac_r = (fx_left + d_force) / max(right, 1e-9)

    return (
        rw * lim[0] * frac_l,
        rw * lim[1] * frac_r,
        rw * lim[2] * frac_l,
        rw * lim[3] * frac_r,
    )
