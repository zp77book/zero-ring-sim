"""Mod-friendly Zero-Ring 1.0 controller template (《零点》开源控制律魔改模板).

Jingxing Zero-Point Racing (#77) | https://zp77book.github.io/

Copy this file anywhere (or start from `examples/custom_controller.py`), edit
`allocate_wheel_torques(state, params)` below (~40 lines), and run:
    zero-ring-sim --scenario jeddah --wind 40 --controller my_controller.py --export-telemetry run.zptel.json
    # or:
    python -m zero_ring_sim.cli --scenario jeddah --wind 40 --controller my_controller.py --export-telemetry run.zptel.json

Then drag `run.zptel.json` into https://zp77book.github.io/#lab to race your
algorithm head-to-head against the official Rust/WASM Zero-Ring 1.0 ghost car!
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from zero_ring_sim.jeddah_storm import StormResult


def allocate_wheel_torques(
    state: dict[str, Any], params: dict[str, Any]
) -> tuple[float, float, float, float]:
    """Compute 1000 Hz wheel-side motor torque commands (T_FL, T_FR, T_RL, T_RR) [N*m].

    Physical coordinate system (ISO 8855, Z-up):
        +x forward, +y left, +psi/+r counter-clockwise (left turn).
        Wheel order: 0=FL, 1=FR (faulted after t >= 0.5 s), 2=RL, 3=RR.

    Parameters
    ----------
    state : dict
        Instantaneous vehicle & tire state (SI units):
        t, vx, vy, y, ydot, psi, r, delta, wind_y, lateral_load, aero_moment,
        fx_hold, fy[4], fx_budget[4], cap[4], fault_active, alarm_active.
    params : dict
        Vehicle physical constants:
        mass, iz, lf, lr, half_track, rw, t_motor_max, mu, gravity,
        cornering_gain, enable_decel.

    Returns
    -------
    tuple[float, float, float, float]
        Motor torque requests (T_FL, T_FR, T_RL, T_RR) in N*m.
        Note: physical tire friction circles and FR shaft disconnect are always
        enforced by the 1000 Hz plant downstream — no algorithm can fabricate grip.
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
    #    (Try tuning KP_Y=2.3, KD_Y=2.6, K_BETA=84.0, K_R=16.0, MARGIN=0.88!)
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


ControllerFn = Callable[[dict[str, Any], dict[str, Any]], tuple[float, float, float, float]]


def load_controller_from_file(path: str | Path) -> ControllerFn:
    """Dynamically load `allocate_wheel_torques(state, params)` from a user `.py` file."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Controller script not found: {p}")
    spec = importlib.util.spec_from_file_location("zero_ring_custom_controller", p)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Python module from {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "allocate_wheel_torques", None)
    if not callable(fn):
        raise AttributeError(
            f"{p.name} must define callable `allocate_wheel_torques(state, params) -> (t_fl, t_fr, t_rl, t_rr)`"
        )
    return fn


def simulate_with_custom_controller(
    controller: ControllerFn,
    *,
    v0_kph: float | None = None,
    mu: float | None = None,
    wind_ms: float | None = None,
    seed: int = 77,
    enable_decel: bool = True,
    enforce_plant_friction_circle: bool = True,
) -> StormResult:
    """Run any custom `allocate_wheel_torques(state, params)` in the 1000 Hz nonlinear plant.

    Uses the exact same seeded gust history, aerodynamics, steering lag, and
    Pacejka/brush tire friction circles as `simulate_jeddah(...)`.
    """
    import numpy as np

    from zero_ring_sim.jeddah_storm import (
        CORNERING_GAIN,
        CURRENT_TAU,
        DEFAULT_MU,
        DEFAULT_SPEED_KPH,
        DEFAULT_WIND_MS,
        DT,
        DURATION,
        FAULT_TIME,
        IMPACT_MASS,
        IMPACT_TAU,
        LANE_HALF_WIDTH,
        StormResult,
        _gust,
        _validate_seed,
        _validate_storm_inputs,
    )
    from zero_ring_sim.vehicle_dynamics import (
        AIR_DENSITY,
        GRAVITY,
        BoundaryState,
        DriverParams,
        VehicleParams,
    )

    v0_kph = DEFAULT_SPEED_KPH if v0_kph is None else v0_kph
    mu = DEFAULT_MU if mu is None else mu
    wind_ms = DEFAULT_WIND_MS if wind_ms is None else wind_ms
    seed = _validate_seed(seed)
    _validate_storm_inputs(v0_kph, mu, wind_ms, enable_decel)
    v = VehicleParams(cy_max=1.10)
    driver = DriverParams()
    t = np.arange(round(DURATION / DT) + 1) * DT
    n_steps = len(t)
    packet = np.sin(np.pi * t / DURATION) ** 2
    wind_factor = -(1.0 + 0.11 * _gust(n_steps, DT, seed) * packet)
    camber = packet * 0.019 * np.sin(4.1 * t)
    grade = packet * 0.027 * np.sin(3.4 * t)
    elapsed = np.maximum(0.0, t - FAULT_TIME)
    impact = np.where(t >= FAULT_TIME, np.exp(-elapsed / IMPACT_TAU) / IMPACT_TAU, 0.0)
    kick = -0.017 * (1.0 - np.exp(-elapsed / 0.02)) * np.exp(-elapsed / 0.35)

    mass = v.mass
    h = v.tf / 2.0
    wx, wy = v.wheel_positions()
    aero = AIR_DENSITY * v.af_side_ref * v.cy_max
    c_gain = CORNERING_GAIN
    wb = v.wheelbase

    vx = float(v0_kph) / 3.6
    force0 = aero * vx * float(wind_ms)
    down0 = 0.5 * AIR_DENSITY * v.cl_a * vx * vx
    front0 = mass * GRAVITY * v.lr / wb + v.downforce_front_frac * down0
    rear0 = mass * GRAVITY + down0 - front0
    frac = (v.lr + v.x_cp) / wb
    psi0 = float(np.arctanh(min(0.90, (1.0 - frac) * force0 / (mu * rear0))) / c_gain)
    delta0 = float(np.arctanh(min(0.90, frac * force0 / (mu * front0))) / c_gain - psi0)

    psi = psi0
    vy = -vx * math.tan(psi)
    delta = delta0
    y = 0.0
    r = 0.0

    delay = round(driver.reaction_delay / DT)
    delayed = np.zeros(delay, dtype=float)
    torque = np.zeros(4, dtype=float)
    current_gain = float(-np.expm1(-DT / CURRENT_TAU))

    alarm = False
    first_alarm: float | None = None
    counter = 0
    alarm_steps = round(0.04 / DT)

    max_y = 0.0
    max_r = 0.0
    peak_energy = 0.0
    max_rho = 0.0
    min_avg_margin = 1.0
    excess = 0.0
    deficit = 0.0

    vx_arr = np.empty(n_steps)
    vy_arr = np.empty(n_steps)
    psi_arr = np.empty(n_steps)
    r_arr = np.empty(n_steps)
    y_arr = np.empty(n_steps)
    wind_arr = np.empty(n_steps)
    fa_arr = np.empty(n_steps)
    ma_arr = np.empty(n_steps)
    imp_arr = np.empty(n_steps)
    eng_arr = np.empty(n_steps)
    fz_arr = np.empty((n_steps, 4))
    fx_arr = np.empty((n_steps, 4))
    fy_arr = np.empty((n_steps, 4))
    tmot_arr = np.empty((n_steps, 4))
    rho_arr = np.empty((n_steps, 4))

    params_dict = {
        "mass": mass,
        "iz": v.iz,
        "lf": v.lf,
        "lr": v.lr,
        "half_track": h,
        "rw": v.rw,
        "t_motor_max": v.t_motor_max,
        "mu": float(mu),
        "gravity": GRAVITY,
        "cornering_gain": c_gain,
        "enable_decel": bool(enable_decel),
    }

    v0_mps = float(v0_kph) / 3.6
    for i in range(n_steps):
        now = float(t[i])
        failed = now >= FAULT_TIME
        wind_y = float(wind_ms) * float(wind_factor[i])
        sn = math.sin(psi)
        cs = math.cos(psi)
        ydot = vx * sn + vy * cs
        ua = vx - wind_y * sn
        va = vy - wind_y * cs
        fa = -aero * abs(ua) * va
        ma = v.x_cp * fa
        drag = 0.5 * AIR_DENSITY * v.cd_a * ua * math.hypot(ua, va)
        down = 0.5 * AIR_DENSITY * v.cl_a * max(ua, 0.0) ** 2
        weight = mass * GRAVITY * math.cos(float(camber[i])) * math.cos(float(grade[i]))
        front = 0.5 * (weight * v.lr / wb + v.downforce_front_frac * down)
        rear = 0.5 * (weight + down) - front
        fz = np.array([front, front, rear, rear], dtype=float)
        cap = fz * float(mu)
        if failed:
            cap[1] = 0.0

        j = i % delay
        cmd = float(np.clip(delta0 + delayed[j] + float(kick[i]), -driver.max_steer, driver.max_steer))
        delayed[j] = -driver.kp_y * y - driver.kp_psi * (psi - psi0) - driver.kd_r * r
        delta += DT * float(
            np.clip((cmd - delta) / driver.tau_steer, -driver.max_steer_rate, driver.max_steer_rate)
        )

        sd = math.sin(delta)
        cd = math.cos(delta)
        alpha = -np.arctan2(vy + wx * r, np.maximum(vx - wy * r, 1.0))
        alpha[:2] += delta
        fy = cap * np.tanh(c_gain * alpha)
        budget = np.sqrt(np.maximum(0.0, cap * cap - fy * fy))
        grade_load = mass * GRAVITY * math.sin(float(grade[i]))
        fx_hold = drag + v.c_roll * weight + grade_load
        lateral_load = fa + mass * GRAVITY * math.sin(float(camber[i]))
        impact_mz = -h * IMPACT_MASS * v0_mps * float(impact[i])
        total = float(cap.sum())
        external_y = lateral_load * cs - fx_hold * sn
        deficit = max(deficit, abs(external_y) - total)

        state_dict = {
            "t": now,
            "vx": vx,
            "vy": vy,
            "y": y,
            "ydot": ydot,
            "psi": psi,
            "r": r,
            "delta": delta,
            "wind_y": wind_y,
            "aero_force": fa,
            "aero_moment": ma,
            "lateral_load": lateral_load,
            "fx_hold": fx_hold,
            "fz": (float(fz[0]), float(fz[1]), float(fz[2]), float(fz[3])),
            "fy": (float(fy[0]), float(fy[1]), float(fy[2]), float(fy[3])),
            "fx_budget": (float(budget[0]), float(budget[1]), float(budget[2]), float(budget[3])),
            "cap": (float(cap[0]), float(cap[1]), float(cap[2]), float(cap[3])),
            "fault_active": failed,
            "alarm_active": alarm,
        }
        t_cmd = controller(state_dict, params_dict)
        if len(t_cmd) != 4:
            raise ValueError("allocate_wheel_torques must return a 4-tuple (t_fl, t_fr, t_rl, t_rr)")
        t_req = np.array([float(x) for x in t_cmd], dtype=float)
        if not np.isfinite(t_req).all():
            raise ValueError("allocate_wheel_torques returned non-finite torque values")
        t_req = np.clip(t_req, -v.t_motor_max, v.t_motor_max)
        if failed:
            t_req[1] = 0.0

        # Physical tire contact patch saturation (when motor over-drives tire, combined slip clips force & drops lateral grip!)
        fx_raw = torque / v.rw
        if enforce_plant_friction_circle:
            f_mag_req = np.hypot(fx_raw, fy)
            over_mask = (f_mag_req > cap) & (cap > 1e-9)
            fx = fx_raw.copy()
            fy_eff = fy.copy()
            # When requested torque violates friction circle, combined-slip tire loses lateral grip proportionally
            if np.any(over_mask):
                scale = cap[over_mask] / f_mag_req[over_mask]
                fx[over_mask] *= scale
                fy_eff[over_mask] *= scale
            fx = np.where(cap <= 1e-9, 0.0, fx)
            fy_eff = np.where(cap <= 1e-9, 0.0, fy_eff)
        else:
            fx = np.clip(fx_raw, -budget, budget)
            fy_eff = fy

        rho = np.hypot(fx, fy_eff) / (float(mu) * fz)
        peak = float(rho.max())
        if failed:
            max_rho = max(max_rho, peak)
            min_avg_margin = min(min_avg_margin, 1.0 - float(rho.sum()) / 3.0)
        excess = max(excess, float((np.hypot(fx, fy_eff) - float(mu) * fz).max()))

        if peak >= 0.95:
            counter += 1
        else:
            counter = 0
        if counter >= alarm_steps:
            alarm = True
            if first_alarm is None:
                first_alarm = now

        energy = 0.5 * (mass * (ydot * ydot + (1.4 * y) ** 2) + v.iz * r * r)
        max_y = max(max_y, abs(y))
        max_r = max(max_r, abs(r))
        peak_energy = max(peak_energy, energy)

        vx_arr[i] = vx
        vy_arr[i] = vy
        psi_arr[i] = psi
        r_arr[i] = r
        y_arr[i] = y
        wind_arr[i] = wind_y
        fa_arr[i] = fa
        ma_arr[i] = ma
        imp_arr[i] = impact_mz
        eng_arr[i] = energy
        fz_arr[i] = fz
        fx_arr[i] = fx
        fy_arr[i] = fy_eff
        tmot_arr[i] = v.rw * fx
        rho_arr[i] = rho

        bx = fx.copy()
        by = fy_eff.copy()
        bx[:2] = cd * fx[:2] - sd * fy_eff[:2]
        by[:2] = sd * fx[:2] + cd * fy_eff[:2]
        ax = (float(bx.sum()) - fx_hold) / mass
        ay = (float(by.sum()) + lateral_load) / mass
        dr = (float((wx * by - wy * bx).sum()) + ma + impact_mz) / v.iz

        if i + 1 < n_steps:
            vx_n = max(0.5, vx + DT * (ax + r * vy))
            vy_n = vy + DT * (ay - r * vx)
            vx, vy = vx_n, vy_n
            y += DT * ydot
            psi += DT * r
            r += DT * dr
            torque += current_gain * (t_req - torque)
            if failed:
                torque[1] = 0.0

    label = (
        BoundaryState.FRICTION_CIRCLE_SATURATED.value
        if alarm
        else BoundaryState.FAULT_ISOLATED_3WD.value
    )
    return StormResult(
        max_abs_y=max_y,
        final_abs_y=abs(y),
        max_abs_yaw_rate=max_r,
        final_abs_yaw_rate=abs(r),
        peak_energy=peak_energy,
        final_energy=float(eng_arr[-1]),
        max_healthy_rho=max_rho,
        final_healthy_rho=float(rho_arr[-1].max()),
        min_avg_margin=min_avg_margin,
        max_friction_violation=excess,
        peak_lateral_deficit=deficit,
        lane_departed=max_y > LANE_HALF_WIDTH,
        boundary_alarm_triggered=alarm,
        final_speed_kph=vx * 3.6,
        t=t,
        vx=vx_arr,
        vy=vy_arr,
        psi=psi_arr,
        r=r_arr,
        y_pos=y_arr,
        wind_y=wind_arr,
        aero_force=fa_arr,
        aero_moment=ma_arr,
        impact_moment=imp_arr,
        energy=eng_arr,
        fz=fz_arr,
        fx_tire=fx_arr,
        fy_tire=fy_arr,
        rho=rho_arr,
        t_motor=tmot_arr,
        boundary_alarm_time=first_alarm,
        boundary_alarm_label=label,
        v0_kph=float(v0_kph),
        mu=float(mu),
        wind_ms=float(wind_ms),
        seed=int(seed),
    )
