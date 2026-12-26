"""Black-box telemetry interchange protocol `zptel/v1.0`.

Jingxing Zero-Point Racing (#77) | https://zp77book.github.io/

Exports 1000 Hz Python / Rust simulation runs downsampled cleanly to 60 Hz
(~30–50 KB JSON) for drag-and-drop ghost-car comparison in the online
Zero-Ring 1.0 F1 SIL Lab (`https://zp77book.github.io/#lab`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .jeddah_storm import DURATION, FAULT_TIME, StormResult
from .vehicle_dynamics import ScenarioConfig, SimulationResult

ZPTEL_SCHEMA = "zptel/v1.0"


def _sample_indices(n: int, duration: float, sample_hz: int = 60) -> list[int]:
    if n <= 1:
        return [0]
    hz = max(10, min(250, int(sample_hz)))
    total = round(duration * hz)
    idxs: list[int] = []
    for k in range(total + 1):
        idx = min(n - 1, round(k * (n - 1) / max(1, total)))
        if not idxs or idxs[-1] != idx:
            idxs.append(idx)
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    return idxs


def _r4(v: float) -> float:
    return round(float(v), 4)


def _r4_vec(arr: np.ndarray, idxs: list[int]) -> list[float]:
    return [round(float(arr[i]), 4) for i in idxs]


def _r4_wheels(arr: np.ndarray, idxs: list[int]) -> list[list[float]]:
    return [[round(float(x), 4) for x in arr[i]] for i in idxs]


def build_storm_telemetry(
    res: StormResult,
    *,
    scenario: str = "jeddah",
    label: str | None = None,
    controller_name: str = "zero-ring-1.0",
    engine: str = "zero-ring-sim/python",
    zero_ring_enabled: bool = True,
    sample_hz: int = 60,
) -> dict[str, Any]:
    """Serialize a `StormResult` to a validated `zptel/v1.0` dictionary."""
    idxs = _sample_indices(len(res.t), DURATION, sample_hz)
    delta_arr = getattr(res, "delta", None)
    if delta_arr is None:
        delta_arr = np.zeros_like(res.t)

    return {
        "schema": ZPTEL_SCHEMA,
        "engine": engine,
        "model": "storm",
        "scenario": scenario,
        "label": label or f"Jeddah {res.v0_kph:.0f} km/h · mu={res.mu:.2f} · wind={res.wind_ms:.0f} m/s",
        "v0_kph": float(res.v0_kph),
        "mu": float(res.mu),
        "wind_ms": float(res.wind_ms),
        "seed": int(res.seed),
        "fault_time_s": FAULT_TIME,
        "duration_s": DURATION,
        "sample_hz": int(sample_hz),
        "zero_ring_enabled": bool(zero_ring_enabled),
        "controller": controller_name,
        "metrics": {
            "max_abs_y_m": float(res.max_abs_y),
            "final_abs_y_m": float(res.final_abs_y),
            "max_abs_yaw_rate_rad_s": float(res.max_abs_yaw_rate),
            "final_abs_yaw_rate_rad_s": float(res.final_abs_yaw_rate),
            "max_healthy_rho": float(res.max_healthy_rho),
            "min_single_wheel_margin": float(1.0 - res.max_healthy_rho),
            "min_avg_margin": float(res.min_avg_margin),
            "max_friction_violation_n": max(0.0, float(res.max_friction_violation)),
            "peak_energy_j": float(res.peak_energy),
            "final_energy_j": float(res.final_energy),
            "final_speed_kph": float(res.final_speed_kph),
            "lane_departed": bool(res.lane_departed),
            "boundary_alarm_triggered": bool(res.boundary_alarm_triggered),
            "boundary_alarm_time_s": (
                None if res.boundary_alarm_time is None else float(res.boundary_alarm_time)
            ),
            "boundary_alarm_label": str(res.boundary_alarm_label),
        },
        "t": _r4_vec(res.t, idxs),
        "vx": _r4_vec(res.vx, idxs),
        "vy": _r4_vec(res.vy, idxs),
        "y": _r4_vec(res.y_pos, idxs),
        "psi": _r4_vec(res.psi, idxs),
        "r": _r4_vec(res.r, idxs),
        "delta": _r4_vec(delta_arr, idxs),
        "wind_y": _r4_vec(res.wind_y, idxs),
        "v_lyap": _r4_vec(res.energy, idxs),
        "wheels": {
            "fx": _r4_wheels(res.fx_tire, idxs),
            "fy": _r4_wheels(res.fy_tire, idxs),
            "fz": _r4_wheels(res.fz, idxs),
            "rho": _r4_wheels(res.rho, idxs),
            "torque": _r4_wheels(res.t_motor, idxs),
        },
    }


def build_vehicle_telemetry(
    cfg: ScenarioConfig,
    res: SimulationResult,
    *,
    scenario: str = "jiading",
    controller_name: str = "zero-ring-1.0",
    engine: str = "zero-ring-sim/python",
    sample_hz: int = 60,
) -> dict[str, Any]:
    """Serialize a `SimulationResult` to a validated `zptel/v1.0` dictionary."""
    idxs = _sample_indices(len(res.t), cfg.duration, sample_hz)
    ydot = res.vx * np.sin(res.psi) + res.vy * np.cos(res.psi)
    v_lyap = 0.5 * (cfg.vehicle.mass * (ydot**2 + (1.4 * res.y_pos) ** 2) + cfg.vehicle.iz * res.r**2)

    return {
        "schema": ZPTEL_SCHEMA,
        "engine": engine,
        "model": "vehicle",
        "scenario": scenario,
        "label": res.scenario_name,
        "v0_kph": float(cfg.v0_kph),
        "mu": float(cfg.mu),
        "wind_ms": float(abs(cfg.crosswind_base_mps + cfg.crosswind_gust_mps)),
        "seed": 77,
        "fault_time_s": float(cfg.fault_time),
        "duration_s": float(cfg.duration),
        "sample_hz": int(sample_hz),
        "zero_ring_enabled": bool(cfg.controller.enabled),
        "controller": controller_name if cfg.controller.enabled else "human-baseline",
        "metrics": {
            "max_abs_y_m": float(res.max_abs_y),
            "final_abs_y_m": float(res.final_abs_y),
            "max_abs_yaw_rate_rad_s": float(res.max_abs_yaw_rate),
            "final_abs_yaw_rate_rad_s": float(abs(res.r[-1])),
            "max_healthy_rho": float(res.max_healthy_rho),
            "min_single_wheel_margin": float(res.min_single_wheel_margin),
            "min_avg_margin": float(res.min_avg_margin),
            "max_friction_violation_n": max(0.0, float(res.max_friction_violation)),
            "peak_energy_j": float(np.max(v_lyap)),
            "final_energy_j": float(v_lyap[-1]),
            "final_speed_kph": float(res.final_speed_kph),
            "lane_departed": bool(res.lane_departed),
            "boundary_alarm_triggered": bool(res.boundary_alarm_triggered),
            "boundary_alarm_time_s": (
                None if res.boundary_alarm_time is None else float(res.boundary_alarm_time)
            ),
            "boundary_alarm_label": str(res.boundary_alarm_label),
        },
        "t": _r4_vec(res.t, idxs),
        "vx": _r4_vec(res.vx, idxs),
        "vy": _r4_vec(res.vy, idxs),
        "y": _r4_vec(res.y_pos, idxs),
        "psi": _r4_vec(res.psi, idxs),
        "r": _r4_vec(res.r, idxs),
        "delta": _r4_vec(res.delta, idxs),
        "wind_y": _r4_vec(res.wind_y, idxs),
        "v_lyap": _r4_vec(v_lyap, idxs),
        "wheels": {
            "fx": _r4_wheels(res.fx_tire, idxs),
            "fy": _r4_wheels(res.fy_tire, idxs),
            "fz": _r4_wheels(res.fz, idxs),
            "rho": _r4_wheels(res.rho, idxs),
            "torque": _r4_wheels(res.t_motor, idxs),
        },
    }


def _is_finite_real(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return bool(np.isfinite(float(val)))


def validate_telemetry_payload(data: dict[str, Any]) -> None:
    """Validate a `zptel/v1.0` black-box telemetry JSON payload."""
    if not isinstance(data, dict) or data.get("schema") != ZPTEL_SCHEMA:
        raise ValueError(f"Unsupported telemetry schema (expected {ZPTEL_SCHEMA})")
    required_series = ("t", "vx", "vy", "y", "psi", "r", "v_lyap")
    n = None
    for key in required_series:
        arr = data.get(key)
        if not isinstance(arr, list) or len(arr) < 2 or not all(_is_finite_real(x) for x in arr):
            raise ValueError(f"Missing or invalid series `{key}`")
        if n is None:
            n = len(arr)
        elif len(arr) != n:
            raise ValueError(f"Series `{key}` length {len(arr)} != {n}")
    wheels = data.get("wheels")
    if not isinstance(wheels, dict):
        raise ValueError("Missing `wheels` telemetry block")
    for key in ("fx", "fy", "fz", "rho", "torque"):
        mat = wheels.get(key)
        if (
            not isinstance(mat, list)
            or len(mat) != n
            or any(
                not isinstance(row, list) or len(row) != 4 or not all(_is_finite_real(x) for x in row)
                for row in mat
            )
        ):
            raise ValueError(f"Invalid wheel channel `wheels.{key}`")


def save_telemetry(payload: dict[str, Any], path: str | Path) -> Path:
    validate_telemetry_payload(payload)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    return out
