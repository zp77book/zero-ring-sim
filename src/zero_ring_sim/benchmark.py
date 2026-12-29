"""Zero-Ring Open Control Benchmark v1.0 & Physical DQ Referee.

Jingxing Zero-Point Racing (#77) | ZERO-POINT (《零点》) Open Simulation Archive
Official Homepage: https://zp77book.github.io/

Evaluates human- or AI-authored single-file Python controllers across three
standardized 1000 Hz deterministic tasks under strict Professor Xu / Academician Zhou
physical disqualification (DQ) gates:

    Task 1: Jiading 160 km/h Wet-Ice RF Wheel Loss (mu = 0.32, wind = 3.5 m/s)
    Task 2: Jeddah 34 m/s Black-Storm Crosswind RF Wheel Loss (120 km/h, mu = 0.48)
    Task 3: Cup #37 Thin-Walled Paper Cup Grip with 180 uV Shoulder-Lift Crosstalk

Hard Physical DQ Gates (non-negotiable):
    - Any non-finite torque or force command -> DQ
    - Any wheel contact force exceeding mu * Fz (max_healthy_rho > 1.0 + 1e-6)
      OR controller requesting motor torque outside instantaneous combined-slip
      friction budget (max_requested_rho > 1.0 + 1e-6) or motor torque limit -> DQ
    - Any lane departure (peak |Y| > 1.75 m) on Task 1 or Task 2 -> DQ
    - Cup #37 crush (buckling), slip, spill, filter latency >= 8 ms, or grip
      force tracking RMSE >= 0.10 N on Task 3 -> DQ
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .controller_template import ControllerFn, allocate_wheel_torques
from .cup37_control import (
    Cup37Parameters,
    Cup37Result,
    FINGER_LOAD_SHARES,
    GRAVITY as CUP_GRAVITY,
    _cup_wall_force,
    _generate_and_filter_semg,
    _lift_kinematics,
    run_cup37_signal_probe,
    simulate_cup37,
)
from .jeddah_storm import (
    CORNERING_GAIN,
    CURRENT_TAU,
    DT,
    DURATION,
    FAULT_TIME,
    IMPACT_MASS,
    IMPACT_TAU,
    LANE_HALF_WIDTH,
    _gust,
)
from .vehicle_dynamics import AIR_DENSITY, GRAVITY, DriverParams, VehicleParams

BENCHMARK_VERSION = "Zero-Ring Benchmark v1.0"
FRICTION_TOL = 1e-6
YAW_SETTLE_TOL = 0.025  # rad/s (matches operating_envelope.END_R_TOL_RAD_S)

CupControllerFn = Callable[[dict[str, Any], dict[str, Any]], float]


# ---------------------------------------------------------------------------
# Built-in reference controllers (transparent leaderboard baselines)
# ---------------------------------------------------------------------------


def zero_ring_reference_controller(
    state: dict[str, Any], params: dict[str, Any]
) -> tuple[float, float, float, float]:
    """Official Zero-Ring 1.0 reference controller (passes all tasks)."""
    return allocate_wheel_torques(state, params)


def conservative_pid_controller(
    state: dict[str, Any], params: dict[str, Any]
) -> tuple[float, float, float, float]:
    """Simple PD yaw + lateral starter controller respecting 82% of tire friction budget."""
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

    # Gentler gains than zero_ring_reference -> slower settling, larger peak |Y|, still safe
    required_lat = -state["lateral_load"] - mass * (1.15 * state["y"] + 1.55 * state["ydot"])
    ratio = max(-0.92, min(0.92, required_lat / max(total_cap, 1e-6)))
    phi = math.atanh(ratio) / c_gain - state["delta"] * (cap[0] + cap[1]) / max(total_cap, 1e-6)
    beta = math.atan2(state["vy"], max(1.0, state["vx"]))

    yaw_ref = iz * (34.0 * (beta + phi) - 9.0 * state["r"])
    cd = math.cos(state["delta"])
    natural_mz = state["aero_moment"] + lf * cd * (fy[0] + fy[1]) - lr * (fy[2] + fy[3])
    mz_cmd = yaw_ref - natural_mz

    if state["alarm_active"] and params.get("enable_decel", True):
        fx_net = -mass * 0.35 * params["gravity"] * mu
    else:
        fx_net = state["fx_hold"]

    lim = [min(0.82 * budget[i], max_fx_motor) for i in range(4)]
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


def naive_uncontrolled_controller(
    state: dict[str, Any], params: dict[str, Any]
) -> tuple[float, float, float, float]:
    """No Zero-Ring compensation after RF failure (expected DQ: lane departure)."""
    rw = params["rw"]
    if state["fault_active"]:
        return (0.0, 0.0, 0.0, 0.0)
    t_eq = 0.25 * state["fx_hold"] * rw
    return (t_eq, t_eq, t_eq, t_eq)


def aggressive_overlimit_controller(
    state: dict[str, Any], params: dict[str, Any]
) -> tuple[float, float, float, float]:
    """Intentionally ignores tire friction circles and over-requests torque (expected DQ)."""
    t_max = params["t_motor_max"]
    if not state["fault_active"]:
        t_eq = 0.25 * state["fx_hold"] * params["rw"]
        return (t_eq, t_eq, t_eq, t_eq)
    # Blind bang-bang maximum motor torque ignoring instantaneous tire adhesion budget
    sign = 1.0 if (state["y"] + 0.5 * state["r"]) <= 0.0 else -1.0
    return (-sign * t_max, 0.0, -sign * t_max, sign * t_max)


BUILTIN_CONTROLLERS: dict[str, tuple[str, ControllerFn]] = {
    "zero_ring_reference": ("Official Zero-Ring 1.0 Baseline", zero_ring_reference_controller),
    "conservative_pid": ("Starter PD Yaw Baseline (82% budget)", conservative_pid_controller),
    "naive_uncontrolled": ("Uncontrolled Open-Diff Baseline", naive_uncontrolled_controller),
    "aggressive_overlimit": ("Over-Limit Friction-Circle Violator", aggressive_overlimit_controller),
}


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VehicleTaskResult:
    """Standardized metrics & DQ verdict for Task 1 (Jiading) or Task 2 (Jeddah)."""

    task_id: str
    task_name: str
    passed: bool
    dq_reasons: tuple[str, ...]
    score: float
    max_score: float
    peak_abs_y_m: float
    final_abs_y_m: float
    yaw_settling_time_s: float
    control_effort_rms_nm: float
    max_healthy_rho: float
    max_requested_rho: float
    min_single_wheel_margin: float
    lane_departed: bool
    boundary_alarm_triggered: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "passed": self.passed,
            "dq_reasons": list(self.dq_reasons),
            "score": round(self.score, 2),
            "max_score": self.max_score,
            "peak_abs_y_m": round(self.peak_abs_y_m, 4),
            "final_abs_y_m": round(self.final_abs_y_m, 4),
            "yaw_settling_time_s": round(self.yaw_settling_time_s, 3),
            "control_effort_rms_nm": round(self.control_effort_rms_nm, 2),
            "max_healthy_rho": round(self.max_healthy_rho, 6),
            "max_requested_rho": round(self.max_requested_rho, 6),
            "min_single_wheel_margin": round(self.min_single_wheel_margin, 6),
            "lane_departed": self.lane_departed,
            "boundary_alarm_triggered": self.boundary_alarm_triggered,
        }


@dataclass(frozen=True)
class CupTaskResult:
    """Standardized metrics & DQ verdict for Task 3 (Cup 37 + 180 uV crosstalk)."""

    task_id: str
    task_name: str
    used_custom_hook: bool
    passed: bool
    dq_reasons: tuple[str, ...]
    score: float
    max_score: float
    fast_filter_delay_ms: float
    crosstalk_attenuation_db: float
    force_rmse_n: float
    force_p2p_n: float
    max_water_rise_mm: float
    freeboard_mm: float
    crushed: bool
    slipped: bool
    spilled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "used_custom_hook": self.used_custom_hook,
            "passed": self.passed,
            "dq_reasons": list(self.dq_reasons),
            "score": round(self.score, 2),
            "max_score": self.max_score,
            "fast_filter_delay_ms": round(self.fast_filter_delay_ms, 3),
            "crosstalk_attenuation_db": round(self.crosstalk_attenuation_db, 2),
            "force_rmse_n": round(self.force_rmse_n, 4),
            "force_p2p_n": round(self.force_p2p_n, 4),
            "max_water_rise_mm": round(self.max_water_rise_mm, 3),
            "freeboard_mm": round(self.freeboard_mm, 2),
            "crushed": self.crushed,
            "slipped": self.slipped,
            "spilled": self.spilled,
        }


@dataclass(frozen=True)
class BenchmarkEntry:
    """Full 3-task scorecard for a single controller entry."""

    controller_name: str
    description: str
    status: str  # "PASS" or "DQ"
    passed: bool
    dq_reasons: tuple[str, ...]
    composite_score: float
    task1_jiading: VehicleTaskResult
    task2_jeddah: VehicleTaskResult
    task3_cup37: CupTaskResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller_name": self.controller_name,
            "description": self.description,
            "status": self.status,
            "passed": self.passed,
            "dq_reasons": list(self.dq_reasons),
            "composite_score": round(self.composite_score, 2),
            "tasks": {
                "task1_jiading": self.task1_jiading.to_dict(),
                "task2_jeddah": self.task2_jeddah.to_dict(),
                "task3_cup37": self.task3_cup37.to_dict(),
            },
        }


# ---------------------------------------------------------------------------
# Referee plant evaluators
# ---------------------------------------------------------------------------


def _compute_yaw_settling_time(t: np.ndarray, r: np.ndarray, fault_time: float) -> float:
    """Seconds after fault_time until |r(t)| remains <= YAW_SETTLE_TOL through run end."""
    post_idx = np.where(t >= fault_time)[0]
    if len(post_idx) == 0:
        return 0.0
    r_post = np.abs(r[post_idx])
    t_post = t[post_idx]
    exceed = np.where(r_post > YAW_SETTLE_TOL)[0]
    if len(exceed) == 0:
        return 0.0
    last_exceed = int(exceed[-1])
    if last_exceed >= len(t_post) - 1:
        return float(t_post[-1] - fault_time)
    return float(t_post[last_exceed + 1] - fault_time)


def _evaluate_vehicle_task(
    controller: ControllerFn,
    *,
    task_id: str,
    task_name: str,
    v0_kph: float,
    mu: float,
    wind_ms: float,
    max_score: float,
    seed: int = 77,
    enable_decel: bool = True,
    blown_carcass_drag_ratio: float = 0.0,
) -> VehicleTaskResult:
    """Run controller inside the 1000 Hz referee plant with hard physical DQ monitoring."""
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
    counter = 0
    alarm_steps = round(0.04 / DT)

    r_arr = np.empty(n_steps)
    y_arr = np.empty(n_steps)
    tmot_sq_sum = 0.0
    post_samples = 0

    max_healthy_rho = 0.0
    max_requested_rho = 0.0
    max_torque_excess = 0.0
    non_finite_seen = False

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
    healthy_idx = (0, 2, 3)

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
            non_finite_seen = True
            t_raw = np.zeros(4, dtype=float)
        else:
            t_raw = np.array([float(x) for x in t_cmd], dtype=float)
            if not np.isfinite(t_raw).all():
                non_finite_seen = True
                t_raw = np.zeros(4, dtype=float)

        # Referee audit of controller's RAW commanded torque vs motor & friction-circle bounds
        max_torque_excess = max(max_torque_excess, float(np.max(np.abs(t_raw) - v.t_motor_max)))
        if failed:
            req_fx = t_raw / v.rw
            for k in healthy_idx:
                req_rho_k = float(math.hypot(req_fx[k], fy[k]) / cap[k])
                if req_rho_k > max_requested_rho:
                    max_requested_rho = req_rho_k

        t_req = np.clip(t_raw, -v.t_motor_max, v.t_motor_max)
        if failed:
            t_req[1] = 0.0

        # Physical tire contact patch saturation (combined slip clips force & drops lateral grip)
        fx_raw = torque / v.rw
        f_mag_req = np.hypot(fx_raw, fy)
        over_mask = (f_mag_req > cap) & (cap > 1e-9)
        fx = fx_raw.copy()
        fy_eff = fy.copy()
        if np.any(over_mask):
            scale = cap[over_mask] / f_mag_req[over_mask]
            fx[over_mask] *= scale
            fy_eff[over_mask] *= scale
        fx = np.where(cap <= 1e-9, 0.0, fx)
        fy_eff = np.where(cap <= 1e-9, 0.0, fy_eff)

        rho = np.hypot(fx, fy_eff) / (float(mu) * fz)
        peak = float(rho.max())
        if failed:
            healthy_peak = float(max(rho[0], rho[2], rho[3]))
            if healthy_peak > max_healthy_rho:
                max_healthy_rho = healthy_peak
            tmot_deliv = v.rw * fx
            tmot_sq_sum += float(
                (tmot_deliv[0] ** 2 + tmot_deliv[2] ** 2 + tmot_deliv[3] ** 2) / 3.0
            )
            post_samples += 1

        if peak >= 0.95:
            counter += 1
        else:
            counter = 0
        if counter >= alarm_steps:
            alarm = True

        r_arr[i] = r
        y_arr[i] = y

        bx = fx.copy()
        by = fy_eff.copy()
        bx[:2] = cd * fx[:2] - sd * fy_eff[:2]
        by[:2] = sd * fx[:2] + cd * fy_eff[:2]
        # Task 1 Jiading wet-ice blowout includes sustained deflated FR carcass rolling drag
        carcass_drag_fx = 0.0
        carcass_drag_mz = 0.0
        if failed and blown_carcass_drag_ratio > 0.0:
            ramp_b = 1.0 - math.exp(-(now - FAULT_TIME) / 0.015)
            carcass_drag_fx = -blown_carcass_drag_ratio * ramp_b * float(mu) * float(fz[1])
            carcass_drag_mz = -float(wy[1]) * carcass_drag_fx
        ax = (float(bx.sum()) + carcass_drag_fx - fx_hold) / mass
        ay = (float(by.sum()) + lateral_load) / mass
        dr = (float((wx * by - wy * bx).sum()) + carcass_drag_mz + ma + impact_mz) / v.iz

        if i + 1 < n_steps:
            vx = max(0.5, vx + DT * (ax + r * vy))
            vy = vy + DT * (ay - r * vx)
            y += DT * ydot
            psi += DT * r
            r += DT * dr
            torque += current_gain * (t_req - torque)
            if failed:
                torque[1] = 0.0

    peak_y = float(np.max(np.abs(y_arr)))
    final_y = float(abs(y_arr[-1]))
    settling_s = _compute_yaw_settling_time(t, r_arr, FAULT_TIME)
    effort_rms = math.sqrt(tmot_sq_sum / max(post_samples, 1))
    min_margin = 1.0 - max_healthy_rho
    lane_departed = peak_y > LANE_HALF_WIDTH

    dq_reasons: list[str] = []
    if non_finite_seen:
        dq_reasons.append("DQ:NON_FINITE")
    if max_torque_excess > FRICTION_TOL:
        dq_reasons.append("DQ:TORQUE_LIMIT_VIOLATION")
    if max_healthy_rho > 1.0 + FRICTION_TOL or max_requested_rho > 1.0 + FRICTION_TOL:
        dq_reasons.append("DQ:FRICTION_CIRCLE_VIOLATION")
    if lane_departed:
        dq_reasons.append("DQ:LANE_DEPARTED")

    passed = len(dq_reasons) == 0
    if not passed:
        score = 0.0
    elif task_id == "task1_jiading":
        # 35 pts total: 16 tracking + 8 yaw settling + 7 margin + 4 effort
        s_track = 16.0 * math.exp(-peak_y / 0.35)
        s_settle = 8.0 * max(0.0, 1.0 - settling_s / 3.5)
        s_margin = 7.0 * min(1.0, max(0.0, min_margin) / 0.35)
        s_effort = 4.0 * math.exp(-effort_rms / 450.0)
        score = min(max_score, s_track + s_settle + s_margin + s_effort)
    else:
        # Task 2 Jeddah: 40 pts total: 18 tracking + 10 yaw settling + 8 margin + 4 effort
        s_track = 18.0 * math.exp(-peak_y / 0.30)
        s_settle = 10.0 * max(0.0, 1.0 - settling_s / 3.5)
        s_margin = 8.0 * min(1.0, max(0.0, min_margin) / 0.10)
        s_effort = 4.0 * math.exp(-effort_rms / 500.0)
        score = min(max_score, s_track + s_settle + s_margin + s_effort)

    return VehicleTaskResult(
        task_id=task_id,
        task_name=task_name,
        passed=passed,
        dq_reasons=tuple(dq_reasons),
        score=score,
        max_score=max_score,
        peak_abs_y_m=peak_y,
        final_abs_y_m=final_y,
        yaw_settling_time_s=settling_s,
        control_effort_rms_nm=effort_rms,
        max_healthy_rho=max_healthy_rho,
        max_requested_rho=max_requested_rho,
        min_single_wheel_margin=min_margin,
        lane_departed=lane_departed,
        boundary_alarm_triggered=alarm,
    )


def _simulate_custom_cup37(
    cup_hook: CupControllerFn,
    params: Cup37Parameters,
    corrected_uv: np.ndarray,
) -> tuple[Cup37Result, bool]:
    """Run an optional custom Cup #37 admittance force-command hook inside the 1000 Hz plant.

    `cup_hook(state, params) -> f_ctrl` returns the admittance correction force [N]
    (positive tightens grip, negative releases grip; e.g. `kp*e_f + ki*int_err + kd*de_filt`).
    Returns `(result, had_non_finite)`.
    """
    from scipy import signal

    p = params
    rng = np.random.default_rng(p.seed)
    dt = 1.0 / p.fs
    n = int(round(p.duration * p.fs)) + 1
    t = np.linspace(0.0, p.duration, n)

    _, semg_raw, semg_env = _generate_and_filter_semg(t, p, rng, override_uv=corrected_uv)
    lift_z, lift_az, d_arm = _lift_kinematics(t, p)

    sway_env = 0.5 * (1.0 + np.tanh((t - p.t_lift_start) / 0.15))
    ay_wrist = sway_env * p.wrist_sway_acc_amp * (
        0.7 * np.sin(2.0 * np.pi * 1.45 * t + 0.5)
        + 0.3 * np.sin(2.0 * np.pi * p.tremor_f1_hz * t)
    )
    ay_wrist += 0.28 * np.exp(-0.5 * ((t - p.jolt1_time) / 0.05) ** 2)
    ay_wrist -= 0.24 * np.exp(-0.5 * ((t - p.jolt2_time) / 0.05) ** 2)

    lam1 = 1.8412
    h0 = p.cup_height * p.fill_ratio
    omega_s = float(np.sqrt((lam1 * CUP_GRAVITY / p.cup_radius) * np.tanh(lam1 * h0 / p.cup_radius)))
    slosh_lat_gain = (2.0 * p.cup_radius / (lam1**2 - 1.0)) * (omega_s**2 / CUP_GRAVITY)

    f_slip_min = np.zeros(n, dtype=float)
    lift_active = t >= p.t_lift_start
    f_slip_min[lift_active] = (
        p.total_mass * np.maximum(0.0, CUP_GRAVITY + lift_az[lift_active]) / (2.0 * p.mu_finger)
    )
    pre_lift = (t >= p.t_ramp_end) & (~lift_active)
    f_slip_min[pre_lift] = p.total_mass * CUP_GRAVITY / (2.0 * p.mu_finger)

    d_grid = np.linspace(0.0, p.delta_crit, 500)
    f_grid = p.k1_shell * d_grid - p.k3_shell * (d_grid**3)
    delta_eq_target = float(np.interp(p.f_target, f_grid, d_grid))

    b_ref, a_ref = signal.butter(2, 1.2 / (0.5 * p.fs), btype="low")
    semg_slow = np.clip(signal.lfilter(b_ref, a_ref, semg_env), 0.0, 1.35)
    f_ref = np.zeros(n, dtype=float)
    for i in range(n):
        if t[i] < p.t_contact_start:
            f_ref[i] = 0.0
        elif t[i] < p.t_ramp_end:
            s_r = (t[i] - p.t_contact_start) / (p.t_ramp_end - p.t_contact_start)
            ramp = 10.0 * s_r**3 - 15.0 * s_r**4 + 6.0 * s_r**5
            f_ref[i] = p.f_target * ramp
        else:
            emg_bias = float(np.clip(semg_slow[i] - 1.0, -0.08, 0.08)) * 0.15
            f_ref[i] = float(np.clip(p.f_target + emg_bias, 2.20, 2.60))

    x_finger = 0.0
    v_finger = 0.0
    x_adm = 0.0
    v_adm = 0.0
    int_err = 0.0
    f_meas = 0.0
    f_meas_prev = 0.0
    de_filt = 0.0
    delta_prev = 0.0
    v_delta_prev = 0.0
    eta_slosh = 0.0
    v_slosh = 0.0
    buckled = False
    slipped = False

    f_contact_out = np.zeros(n)
    f_meas_out = np.zeros(n)
    f_fingers_out = np.zeros((n, 5))
    delta_mm_out = np.zeros(n)
    water_rise_mm_out = np.zeros(n)
    slosh_mm_out = np.zeros(n)
    sensor_noise = rng.normal(0.0, p.sensor_noise_std, size=n)
    had_non_finite = False

    cup_params_dict = {
        "dt": dt,
        "f_target": p.f_target,
        "f_buckle": p.f_buckle,
        "delta_crit": p.delta_crit,
        "m_d": p.m_d,
        "b_d": p.b_d,
        "k_d": p.k_d,
        "kp_force": p.kp_force,
        "ki_force": p.ki_force,
        "kd_force": p.kd_force,
    }

    for i in range(n):
        delta = max(0.0, x_finger + d_arm[i])
        ddelta_dt = (delta - delta_prev) / dt
        a_delta = (ddelta_dt - v_delta_prev) / dt
        delta_prev = delta
        v_delta_prev = ddelta_dt

        if delta >= p.delta_crit:
            buckled = True
        f_true = _cup_wall_force(delta, ddelta_dt, buckled, p)
        if f_true >= p.f_buckle:
            buckled = True
        if t[i] >= p.t_lift_start and f_true < f_slip_min[i]:
            slipped = True

        f_raw_meas = max(0.0, f_true + sensor_noise[i])
        f_meas += (f_raw_meas - f_meas) * (dt / max(p.tau_sensor, dt))
        f_fingers_out[i] = f_true * FINGER_LOAD_SHARES

        dd_eta = (
            -2.0 * p.slosh_zeta * omega_s * v_slosh
            - (omega_s**2) * eta_slosh
            - slosh_lat_gain * ay_wrist[i]
            + p.wall_slosh_coupling * np.clip(a_delta, -2.5, 2.5)
        )
        v_slosh += dd_eta * dt
        eta_slosh += v_slosh * dt

        squeeze_rise = p.squeeze_level_gain * delta
        if buckled:
            squeeze_rise += 3.8 * max(0.0, delta - p.delta_crit)
        water_rise = squeeze_rise + abs(eta_slosh)

        f_contact_out[i] = f_true
        f_meas_out[i] = f_meas
        delta_mm_out[i] = delta * 1000.0
        water_rise_mm_out[i] = water_rise * 1000.0
        slosh_mm_out[i] = eta_slosh * 1000.0

        if t[i] < p.t_contact_start:
            x_cmd = 0.0
            x_adm = 0.0
            v_adm = 0.0
            int_err = 0.0
            de_filt = 0.0
            f_meas_prev = 0.0
        else:
            e_f = f_ref[i] - f_meas
            df_dt = (f_meas - f_meas_prev) / dt
            f_meas_prev = f_meas
            de_filt += (-df_dt - de_filt) * (dt / 0.003)
            int_err = float(np.clip(int_err + e_f * dt, -0.10, 0.10))

            cup_state = {
                "t": float(t[i]),
                "f_ref": float(f_ref[i]),
                "f_meas": float(f_meas),
                "e_f": float(e_f),
                "int_err": float(int_err),
                "de_filt": float(de_filt),
                "semg_env": float(semg_env[i]),
                "x_adm": float(x_adm),
                "v_adm": float(v_adm),
            }
            f_ctrl = float(cup_hook(cup_state, cup_params_dict))
            if not math.isfinite(f_ctrl):
                had_non_finite = True
                f_ctrl = 0.0

            v_adm = (v_adm + (dt / p.m_d) * (f_ctrl - p.k_d * x_adm)) / (1.0 + (p.b_d / p.m_d) * dt)
            v_adm = float(np.clip(v_adm, -p.max_finger_vel, p.max_finger_vel))
            x_adm = float(np.clip(x_adm + v_adm * dt, -0.003, 0.005))
            x_ff = delta_eq_target * (f_ref[i] / max(p.f_target, 1e-6))
            x_cmd = max(0.0, x_ff + x_adm)

        v_des = np.clip((x_cmd - x_finger) / max(p.tau_actuator, dt), -p.max_finger_vel, p.max_finger_vel)
        v_finger += (v_des - v_finger) * (dt / max(p.tau_actuator * 0.5, dt))
        x_finger = float(np.clip(x_finger + v_finger * dt, 0.0, 0.012))

    hold_mask = t >= p.t_lift_start
    f_hold = f_contact_out[hold_mask]
    f_err_hold = f_hold - f_ref[hold_mask]
    freeboard_mm = round(p.freeboard_m * 1000.0, 12)
    max_water_rise_mm = float(np.max(water_rise_mm_out))
    spilled = bool(max_water_rise_mm >= freeboard_mm or buckled or slipped)

    return Cup37Result(
        mode_name="Custom Cup37 Hook",
        closed_loop=True,
        t=t,
        semg_raw=semg_raw,
        semg_env=semg_env,
        f_ref=f_ref,
        f_contact=f_contact_out,
        f_meas=f_meas_out,
        f_fingers=f_fingers_out,
        f_slip_min=f_slip_min,
        f_buckle_limit=np.full(n, p.f_buckle, dtype=float),
        delta_wall_mm=delta_mm_out,
        arm_disturbance_mm=d_arm * 1000.0,
        lift_z_m=lift_z,
        lift_az_mps2=lift_az,
        water_rise_mm=water_rise_mm_out,
        slosh_mm=slosh_mm_out,
        freeboard_mm=freeboard_mm,
        steady_force_mean=float(np.mean(f_hold)),
        steady_force_p2p=float(np.max(f_hold) - np.min(f_hold)),
        steady_force_max_err=float(np.max(np.abs(f_err_hold))),
        steady_force_rms_err=float(np.sqrt(np.mean(f_err_hold**2))),
        max_contact_force=float(np.max(f_contact_out)),
        min_hold_force=float(np.min(f_hold)),
        min_margin_to_buckle=float(p.f_buckle - np.max(f_contact_out)),
        min_margin_to_slip=float(np.min(f_hold - f_slip_min[hold_mask])),
        steady_indentation_mm=float(np.mean(delta_mm_out[hold_mask])),
        max_indentation_mm=float(np.max(delta_mm_out)),
        max_water_rise_mm=max_water_rise_mm,
        buckled=buckled,
        slipped=slipped,
        spilled=spilled,
    ), had_non_finite


def _evaluate_cup37_task(
    cup_hook: CupControllerFn | None = None,
    *,
    seed: int = 77,
    max_score: float = 25.0,
) -> CupTaskResult:
    """Task 3: Cup #37 thin-wall grip with 180 uV shoulder-lift crosstalk replay."""
    params = Cup37Parameters(seed=seed)
    probe = run_cup37_signal_probe(params, pulse_uv=180.0)
    probe_m = probe.metrics()
    fast_delay_ms = float(probe_m["fast_filter_delay_ms"])
    atten_db = float(probe_m["attenuation_db"])

    had_non_finite = False
    if cup_hook is not None:
        res, had_non_finite = _simulate_custom_cup37(cup_hook, params, probe.corrected_uv)
        used_custom = True
    else:
        res = simulate_cup37(closed_loop=True, params=params, semg_uv=probe.corrected_uv)
        used_custom = False

    dq_reasons: list[str] = []
    if had_non_finite:
        dq_reasons.append("DQ:NON_FINITE")
    if res.buckled:
        dq_reasons.append("DQ:CUP_CRUSHED")
    if res.slipped:
        dq_reasons.append("DQ:CUP_SLIPPED")
    if res.spilled:
        dq_reasons.append("DQ:CUP_SPILLED")
    if fast_delay_ms >= 8.0:
        dq_reasons.append("DQ:FILTER_LATENCY_EXCEEDED")
    if res.steady_force_rms_err >= 0.10:
        dq_reasons.append("DQ:FORCE_RMSE_EXCEEDED")

    passed = len(dq_reasons) == 0
    if not passed:
        score = 0.0
    else:
        # 25 pts total: 8 latency + 10 force RMSE + 7 freeboard margin
        s_lat = 8.0 * max(0.0, 1.0 - fast_delay_ms / 8.0)
        s_rmse = 10.0 * max(0.0, 1.0 - res.steady_force_rms_err / 0.10)
        s_free = 7.0 * max(0.0, 1.0 - res.max_water_rise_mm / res.freeboard_mm)
        score = min(max_score, s_lat + s_rmse + s_free)

    return CupTaskResult(
        task_id="task3_cup37",
        task_name="Cup 37 Grip + 180 uV Shoulder Crosstalk",
        used_custom_hook=used_custom,
        passed=passed,
        dq_reasons=tuple(dq_reasons),
        score=score,
        max_score=max_score,
        fast_filter_delay_ms=fast_delay_ms,
        crosstalk_attenuation_db=atten_db,
        force_rmse_n=res.steady_force_rms_err,
        force_p2p_n=res.steady_force_p2p,
        max_water_rise_mm=res.max_water_rise_mm,
        freeboard_mm=res.freeboard_mm,
        crushed=res.buckled,
        slipped=res.slipped,
        spilled=res.spilled,
    )


def load_benchmark_hooks(path: str | Path) -> tuple[ControllerFn, CupControllerFn | None]:
    """Load `allocate_wheel_torques` and optional `compute_cup37_force_command` from file."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Controller script not found: {p}")
    spec = importlib.util.spec_from_file_location("zero_ring_benchmark_entry", p)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Python module from {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    veh_fn = getattr(mod, "allocate_wheel_torques", None)
    if not callable(veh_fn):
        raise AttributeError(
            f"{p.name} must define callable `allocate_wheel_torques(state, params) -> (t_fl, t_fr, t_rl, t_rr)`"
        )
    cup_fn = getattr(mod, "compute_cup37_force_command", None)
    if cup_fn is not None and not callable(cup_fn):
        raise AttributeError(f"{p.name}: `compute_cup37_force_command` must be callable if defined")
    return veh_fn, cup_fn


def evaluate_controller(
    name: str,
    controller: ControllerFn,
    *,
    description: str = "",
    cup_hook: CupControllerFn | None = None,
    seed: int = 77,
) -> BenchmarkEntry:
    """Evaluate a controller across all 3 standardized Zero-Ring Benchmark v1.0 tasks."""
    t1 = _evaluate_vehicle_task(
        controller,
        task_id="task1_jiading",
        task_name="Jiading 160 km/h Wet-Ice RF Loss (mu=0.32)",
        v0_kph=160.0,
        mu=0.32,
        wind_ms=3.5,
        max_score=35.0,
        seed=seed,
        blown_carcass_drag_ratio=0.90,
    )
    t2 = _evaluate_vehicle_task(
        controller,
        task_id="task2_jeddah",
        task_name="Jeddah 34 m/s Crosswind RF Loss (120 km/h, mu=0.48)",
        v0_kph=120.0,
        mu=0.48,
        wind_ms=34.0,
        max_score=40.0,
        seed=seed,
    )
    t3 = _evaluate_cup37_task(cup_hook, seed=seed, max_score=25.0)

    all_dq: list[str] = []
    for task in (t1, t2, t3):
        for r in task.dq_reasons:
            tag = f"{task.task_id}:{r}"
            if tag not in all_dq:
                all_dq.append(tag)

    overall_pass = t1.passed and t2.passed and t3.passed
    composite = (t1.score + t2.score + t3.score) if overall_pass else 0.0

    return BenchmarkEntry(
        controller_name=name,
        description=description,
        status="PASS" if overall_pass else "DQ",
        passed=overall_pass,
        dq_reasons=tuple(all_dq),
        composite_score=composite,
        task1_jiading=t1,
        task2_jeddah=t2,
        task3_cup37=t3,
    )


def run_benchmark_suite(
    *,
    controller_path: str | Path | None = None,
    seed: int = 77,
    include_builtins: bool = True,
) -> list[BenchmarkEntry]:
    """Run all built-in baselines plus an optional external controller file."""
    entries: list[BenchmarkEntry] = []
    if controller_path is not None:
        p = Path(controller_path)
        veh_fn, cup_fn = load_benchmark_hooks(p)
        entries.append(
            evaluate_controller(
                p.stem,
                veh_fn,
                description=f"External controller ({p.name})",
                cup_hook=cup_fn,
                seed=seed,
            )
        )
    if include_builtins:
        for key, (desc, fn) in BUILTIN_CONTROLLERS.items():
            entries.append(evaluate_controller(key, fn, description=desc, seed=seed))

    # Rank PASS entries by descending composite_score, then DQ entries
    entries.sort(key=lambda e: (not e.passed, -e.composite_score, e.controller_name))
    return entries


def format_benchmark_table(entries: list[BenchmarkEntry]) -> str:
    """Format a clean fixed-width scorecard summary table for terminal output."""
    lines = [
        f"=== {BENCHMARK_VERSION} · Professor Xu / Academician Zhou Physics Gate ===",
        f"{'Controller':<24} {'Status':<6} {'Score':>7} | "
        f"{'T1 |Y|(m)':>9} {'T1 rho':>7} | "
        f"{'T2 |Y|(m)':>9} {'T2 rho':>7} | "
        f"{'T3 RMSE(N)':>10} {'DQ Reasons'}",
        "-" * 116,
    ]
    for e in entries:
        t1, t2, t3 = e.task1_jiading, e.task2_jeddah, e.task3_cup37
        dq_str = ", ".join(e.dq_reasons) if e.dq_reasons else "-"
        t1_rho = max(t1.max_healthy_rho, t1.max_requested_rho)
        t2_rho = max(t2.max_healthy_rho, t2.max_requested_rho)
        lines.append(
            f"{e.controller_name:<24} {e.status:<6} {e.composite_score:>7.2f} | "
            f"{t1.peak_abs_y_m:>9.4f} {t1_rho:>7.3f} | "
            f"{t2.peak_abs_y_m:>9.4f} {t2_rho:>7.3f} | "
            f"{t3.force_rmse_n:>10.4f} {dq_str}"
        )
    return "\n".join(lines)


def benchmark_payload(entries: list[BenchmarkEntry], seed: int = 77) -> dict[str, Any]:
    """Serialize benchmark results to a clean JSON-ready dictionary."""
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "seed": int(seed),
        "dq_gates": {
            "max_healthy_rho_exclusive": 1.0 + FRICTION_TOL,
            "max_requested_rho_exclusive": 1.0 + FRICTION_TOL,
            "lane_half_width_m": LANE_HALF_WIDTH,
            "cup37_max_filter_delay_ms": 8.0,
            "cup37_max_force_rmse_n": 0.10,
            "cup37_freeboard_mm": 9.0,
        },
        "entries": [e.to_dict() for e in entries],
    }


def cli_main(argv: list[str] | None = None) -> None:
    """Standalone CLI entrypoint (`zero-ring-benchmark`)."""
    parser = argparse.ArgumentParser(description=f"{BENCHMARK_VERSION} · Jingxing Zero-Point Racing (#77)")
    parser.add_argument("--controller", type=Path, default=None,
                        help="external controller .py file defining allocate_wheel_torques(state, params)")
    parser.add_argument("--json", type=Path, default=None, dest="json_out",
                        help="optional output path for JSON benchmark scorecard")
    parser.add_argument("--seed", type=int, default=77, help="deterministic RNG seed (default: 77)")
    args = parser.parse_args(argv)

    entries = run_benchmark_suite(controller_path=args.controller, seed=args.seed)
    print(format_benchmark_table(entries))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(benchmark_payload(entries, seed=args.seed), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved JSON scorecard -> {args.json_out}")
