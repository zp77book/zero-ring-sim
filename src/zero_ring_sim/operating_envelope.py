"""Chapters 79 & 81 | * Operating Envelope (适用边界*).

Grounded in Professor Lin's (林教授) Ch. 79 ward-corner inquiry and Ch. 81 folded
asymmetric-convergence boundary page, together with Academician Zhou's (周院士)
Ch. 81 closed-review directive moving the out-of-bounds curve onto Page 1 of the
abstract where Lin Yue hand-wrote "适用边界*".

The map is a sampled, finite-horizon experiment with the Jeddah vehicle model.
Every point includes the FR fault. Pair two policies on the same wind history:
keep vectoring without acting on the deceleration request, or honour it.
Region colours are outcomes of forward integrations. No smoothing, interpolation
or hand-drawn limits are used to manufacture a monotone frontier.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike

from ._backend import BackendName, rust_core, use_rust
from .jeddah_storm import (
    DEFAULT_MU,
    DEFAULT_SPEED_KPH,
    DEFAULT_WIND_MS,
    DT,
    DURATION,
    FAULT_TIME,
    LANE_HALF_WIDTH,
    StormSummary,
    _summary_from_rust_dict,
    _validate_seed,
    simulate_storm_batch,
)
from .vehicle_dynamics import make_finland_140kph_scenario, make_jiading_160kph_scenario


class Region(IntEnum):
    """Increasing severity. OUTSIDE applies to this model and recovery horizon."""

    STABLE = 0
    EARLY_DECEL_REQUEST = 1
    OUTSIDE = 2


# Recovery criteria, in addition to remaining inside the lane throughout.
END_Y_TOL_M = 0.25
END_R_TOL_RAD_S = 0.025
MAX_ENERGY_RATIO = 0.10
RHO_EPS = 1e-8
SPEED_EPS_KPH = 1e-6


def reference_points() -> dict[str, tuple[float, float, float]]:
    """Return (entry km/h, friction coefficient, crosswind magnitude m/s).

    The first two are v1 references with their own forcing histories. A marker
    on a nearby wind panel is a speed-adhesion projection, not a rerun of v1.
    """
    jd = make_jiading_160kph_scenario()
    fi = make_finland_140kph_scenario()
    return {
        "jiading": (jd.v0_kph, jd.mu, abs(jd.crosswind_base_mps)),
        "finland": (fi.v0_kph, fi.mu, abs(fi.crosswind_base_mps + fi.crosswind_gust_mps)),
        "jeddah": (DEFAULT_SPEED_KPH, DEFAULT_MU, DEFAULT_WIND_MS),
    }


def _recovered(run: StormSummary) -> np.ndarray:
    """A small terminal error cannot erase an earlier lane departure."""
    return (
        ~run.lane_departed
        & (run.final_abs_y < END_Y_TOL_M)
        & (run.final_abs_yaw_rate < END_R_TOL_RAD_S)
        & (run.final_healthy_rho < 1.0 - RHO_EPS)
        # A yaw-rate zero crossing alone can look settled in a large oscillation.
        & (run.final_energy <= MAX_ENERGY_RATIO * run.peak_energy)
    )


def _counts(regions: np.ndarray) -> dict[str, int]:
    return {r.name: int(np.count_nonzero(regions == r)) for r in Region}


@dataclass(frozen=True)
class EnvelopeResult:
    """All grids use (wind index, adhesion index, speed index) in that order."""

    speeds_kph: np.ndarray
    mus: np.ndarray
    winds_ms: np.ndarray
    seed: int
    regions: np.ndarray
    raw: StormSummary
    controlled: StormSummary

    def metrics(self) -> dict:
        """JSON-compatible counts and reference coordinates computed for this scan."""
        # Track gains and losses separately. Slowing can trade yaw authority
        # for braking, and meeting the envelope alone cannot establish causality.
        decel = self.regions == Region.EARLY_DECEL_REQUEST
        raw_ok = _recovered(self.raw)
        gained = decel & ~raw_ok
        lost = raw_ok & ~_recovered(self.controlled)
        outside = self.regions == Region.OUTSIDE
        force_short = self.controlled.peak_lateral_deficit > 1e-8
        dv = (self.raw.final_speed_kph - self.controlled.final_speed_kph)[decel]
        dm = (self.raw.final_healthy_rho - self.controlled.final_healthy_rho)[decel]
        exceedance = max(
            0.0,
            float(np.max(self.raw.max_friction_violation)),
            float(np.max(self.controlled.max_friction_violation)),
        )
        return {
            "seed": self.seed,
            "grid_shape_wind_mu_speed": list(self.regions.shape),
            "speeds_kph": self.speeds_kph.tolist(),
            "mus": self.mus.tolist(),
            "winds_ms": self.winds_ms.tolist(),
            "total_cells": int(self.regions.size),
            "integrated_trials": int(2 * self.regions.size),
            "region_counts": _counts(self.regions),
            "region_codes": {r.name: int(r) for r in Region},
            "recovered_only_with_decel": int(gained.sum()),
            "recovered_only_without_decel": int(lost.sum()),
            "counterexamples": [
                {
                    "wind_ms": float(self.winds_ms[i]), "mu": float(self.mus[j]),
                    "v0_kph": float(self.speeds_kph[k]),
                    "final_abs_y_m_with_decel": float(self.controlled.final_abs_y[i, j, k]),
                    "final_abs_y_m_without_decel": float(self.raw.final_abs_y[i, j, k]),
                    "lane_departed_with_decel": bool(self.controlled.lane_departed[i, j, k]),
                    "terminal_energy_fraction_with_decel": float(
                        self.controlled.final_energy[i, j, k] / self.controlled.peak_energy[i, j, k]
                    ),
                    "terminal_energy_fraction_without_decel": float(
                        self.raw.final_energy[i, j, k] / self.raw.peak_energy[i, j, k]
                    ),
                }
                for i, j, k in np.argwhere(lost)
            ],
            "outside_region": {
                "lane_departures": int(np.count_nonzero(outside & self.controlled.lane_departed)),
                "in_lane_but_unsettled": int(np.count_nonzero(outside & ~self.controlled.lane_departed)),
                "lateral_force_shortfall": int(np.count_nonzero(outside & force_short)),
                "peak_lateral_deficit_N": float(
                    np.max(self.controlled.peak_lateral_deficit, where=outside, initial=0.)
                ),
            },
            "decel_region": {
                "also_recovered_without_decel": int((decel & raw_ok).sum()),
                "improved_terminal_margin": int(np.count_nonzero(dm > RHO_EPS)),
                "median_terminal_margin_change": float(np.median(dm)) if dm.size else None,
                "median_extra_speed_loss_kph": float(np.median(dv)) if dv.size else None,
            },
            "dt_s": DT,
            "duration_s": DURATION,
            "fault_time_s": FAULT_TIME,
            "lane_half_width_m": LANE_HALF_WIDTH,
            "max_friction_violation_N": exceedance,
            "max_terminal_abs_y_m_exclusive": END_Y_TOL_M,
            "max_terminal_abs_r_rad_s_exclusive": END_R_TOL_RAD_S,
            "max_terminal_energy_fraction": MAX_ENERGY_RATIO,
            "minimum_friction_margin_exclusive": RHO_EPS,
            "slices": [
                {
                    "wind_ms": float(wind),
                    "region_counts": _counts(self.regions[i]),
                    "lateral_force_shortfall": int(np.count_nonzero(force_short[i])),
                    "alarms": int(np.count_nonzero(self.controlled.boundary_alarm_triggered[i])),
                    "lane_departures": int(np.count_nonzero(self.controlled.lane_departed[i])),
                    "recovered_only_with_decel": int(gained[i].sum()),
                    "recovered_only_without_decel": int(lost[i].sum()),
                    # Exact grid cells in increasing mu (rows) and speed (columns).
                    "region_rows": ["".join(map(str, row)) for row in self.regions[i]],
                }
                for i, wind in enumerate(self.winds_ms)
            ],
            "reference_points": {
                name: {
                    "v0_kph": speed, "mu": mu, "wind_magnitude_ms": wind,
                    "wind_kind": "peak" if name == "finland" else "base",
                    "model": "jeddah_storm" if name == "jeddah" else "vehicle_dynamics",
                }
                for name, (speed, mu, wind) in reference_points().items()
            },
        }


def _axis(values: ArrayLike, name: str, *, allow_zero: bool = False) -> np.ndarray:
    a = np.array(values, dtype=float, copy=True)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or (np.diff(a) <= 0).any():
        raise ValueError(f"{name} must be a finite, strictly increasing, non-empty vector")
    if a[0] < 0 or (not allow_zero and a[0] == 0):
        raise ValueError(f"Invalid {name} minimum: {a[0]}")
    return a


def scan_operating_envelope(
    speeds_kph: ArrayLike | None = None,
    mus: ArrayLike | None = None,
    winds_ms: ArrayLike | None = None,
    *,
    seed: int = 77,
    backend: BackendName = "auto",
) -> EnvelopeResult:
    """Integrate all grid points with and without the speed intervention.

    At each point, the controller can only use the grip left at the three
    healthy wheels. A request alone never earns a recovery classification.
    The intervention must actually slow the car and finish within tolerances.
    The paired raw run distinguishes precautionary requests from rescues
    which demonstrably change a failed outcome in this finite window.
    """
    seed_i = _validate_seed(seed)
    speeds = _axis(np.arange(80, 181, 5) if speeds_kph is None else speeds_kph, "speeds_kph")
    adhesion = _axis(np.arange(10, 66) / 100 if mus is None else mus, "mus")
    wind = _axis([0, 18, 34] if winds_ms is None else winds_ms, "winds_ms", allow_zero=True)
    grid_shape = (wind.size, adhesion.size, speeds.size)
    if use_rust(backend):
        res = rust_core.scan_operating_envelope_rs(
            speeds.tolist(), adhesion.tolist(), wind.tolist(), seed_i
        )
        regions = np.frombuffer(res["regions"], dtype=np.int8).copy().reshape(grid_shape)
        raw = _summary_from_rust_dict(res["raw"], grid_shape)
        controlled = _summary_from_rust_dict(res["controlled"], grid_shape)
        if not np.array_equal(raw.boundary_alarm_triggered, controlled.boundary_alarm_triggered):
            raise RuntimeError("The paired trials diverged before the first brake request")
        return EnvelopeResult(speeds, adhesion, wind, seed_i, regions, raw, controlled)
    # The leading axis indexes the policy, keeping the physical inputs identical.
    policies, w, mu, v = np.broadcast_arrays(
        np.array([False, True])[:, None, None, None],
        wind[:, None, None], adhesion[:, None], speeds,
    )
    paired = simulate_storm_batch(
        v.ravel(), mu.ravel(), w.ravel(), seed=seed_i, enable_decel=policies.ravel(), backend="python"
    )

    def policy(i: int) -> StormSummary:
        return StormSummary(**{
            field.name: getattr(paired, field.name).reshape(v.shape)[i]
            for field in fields(paired)
        })

    raw, controlled = policy(0), policy(1)
    if not np.array_equal(raw.boundary_alarm_triggered, controlled.boundary_alarm_triggered):
        raise RuntimeError("The paired trials diverged before the first brake request")
    stable = (
        ~raw.boundary_alarm_triggered
        & _recovered(raw)
        & (raw.max_healthy_rho < 1.0 - RHO_EPS)
    )
    decel = (
        controlled.boundary_alarm_triggered
        & (controlled.final_speed_kph < speeds - SPEED_EPS_KPH)
        # Rule out a speed loss that can be explained by passive drag alone.
        & (controlled.final_speed_kph < raw.final_speed_kph - SPEED_EPS_KPH)
        & _recovered(controlled)
    )
    regions = np.full(stable.shape, Region.OUTSIDE, dtype=np.int8)
    regions[stable] = Region.STABLE
    regions[decel] = Region.EARLY_DECEL_REQUEST
    return EnvelopeResult(speeds, adhesion, wind, seed_i, regions, raw, controlled)
