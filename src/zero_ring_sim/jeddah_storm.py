"""Chapters 93–98: 1 kHz wind recovery and route-frame dead reckoning.

Jingxing Zero-Point Racing (#77) | https://zp77book.github.io/

The storm benchmark is a local, straight road slice, not a replay of the
entire stage. It shares v1's coordinates, geometry and driver delay. Here an
ideal traction servo realizes the longitudinal force within the remaining
friction circle; longitudinal wheel spin is not a state. The damaged corner
carries passive vertical load on the rim but no controlled or lateral force.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import cumulative_trapezoid
from scipy.signal import lfilter

from ._backend import BackendName, rust_core, use_rust
from .vehicle_dynamics import AIR_DENSITY, GRAVITY, BoundaryState, DriverParams, VehicleParams

DEFAULT_SPEED_KPH = 120.0
DEFAULT_MU = 0.48
DEFAULT_WIND_MS = 34.0
DT = 0.001
FAULT_TIME = 0.5
DURATION = 4.5
LANE_HALF_WIDTH = 1.75
CURRENT_TAU = 0.00045
# Scenario assumption for stride estimates. With the biases below the nominal
# fused position drift, before process noise, is about 4 m per 100 m.
ODOMETRY_WEIGHT = 0.55
CORNERING_GAIN = 25.0  # normalized initial lateral force slope [1/rad]
IMPACT_MASS = 10.0  # effective mass coupled to the rim strike [kg]
IMPACT_TAU = 0.045  # decay time of the external yaw impulse [s]


@dataclass(frozen=True)
class StormSummary:
    """One value per broadcast case. Single traces expose native scalars."""

    max_abs_y: np.ndarray
    final_abs_y: np.ndarray
    max_abs_yaw_rate: np.ndarray
    final_abs_yaw_rate: np.ndarray
    peak_energy: np.ndarray
    final_energy: np.ndarray
    max_healthy_rho: np.ndarray
    final_healthy_rho: np.ndarray
    min_avg_margin: np.ndarray
    max_friction_violation: np.ndarray
    peak_lateral_deficit: np.ndarray
    lane_departed: np.ndarray
    boundary_alarm_triggered: np.ndarray
    final_speed_kph: np.ndarray


@dataclass(frozen=True)
class StormResult(StormSummary):
    """Scalar benchmark with full time series. Wheel axis is FL, FR, RL, RR."""

    t: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    psi: np.ndarray
    r: np.ndarray
    y_pos: np.ndarray
    wind_y: np.ndarray
    aero_force: np.ndarray
    aero_moment: np.ndarray
    impact_moment: np.ndarray
    energy: np.ndarray
    fz: np.ndarray
    fx_tire: np.ndarray
    fy_tire: np.ndarray
    rho: np.ndarray
    t_motor: np.ndarray
    boundary_alarm_time: float | None
    boundary_alarm_label: str
    v0_kph: float
    mu: float
    wind_ms: float
    seed: int

    def metrics(self) -> dict:
        return {
            "v0_kph": self.v0_kph,
            "mu": self.mu,
            "wind_ms": self.wind_ms,
            "seed": self.seed,
            "fault_time_s": FAULT_TIME,
            "peak_wind_ms": float(np.max(np.abs(self.wind_y))),
            "peak_aero_side_force_N": float(np.max(np.abs(self.aero_force))),
            "peak_aero_yaw_moment_Nm": float(np.max(np.abs(self.aero_moment))),
            "max_abs_y_m": self.max_abs_y,
            "final_abs_y_m": self.final_abs_y,
            "max_abs_yaw_rate_rad_s": self.max_abs_yaw_rate,
            "final_abs_yaw_rate_rad_s": self.final_abs_yaw_rate,
            "peak_energy_J": self.peak_energy,
            "final_energy_J": self.final_energy,
            "max_healthy_rho": self.max_healthy_rho,
            "min_single_wheel_margin": 1.0 - self.max_healthy_rho,
            "min_avg_margin": self.min_avg_margin,
            "max_friction_violation_N": self.max_friction_violation,
            "peak_lateral_deficit_N": self.peak_lateral_deficit,
            "final_healthy_rho": self.final_healthy_rho,
            "wheel_torque_range_Nm": {
                name: [float(t.min()), float(t.max())]
                for name, t in zip(("FL", "FR", "RL", "RR"), self.t_motor[self.t >= FAULT_TIME].T)
            },
            "lane_departed": self.lane_departed,
            "boundary_alarm_triggered": self.boundary_alarm_triggered,
            "boundary_alarm_time_s": self.boundary_alarm_time,
            "boundary_alarm_label": self.boundary_alarm_label,
            "final_speed_kph": self.final_speed_kph,
        }


def _gust(n: int, dt: float, seed: int) -> np.ndarray:
    """OU gusts from zero initial disturbance, with asymptotic unit variance."""
    decay = np.exp(-dt / .18)
    z = np.random.default_rng(seed).standard_normal(n)
    return lfilter([np.sqrt(1.0 - decay**2)], [1., -decay], z)


def _allocate(limit, net, moment, half_track):
    """Yaw first, then net Fx. Share each side in proportion to tire headroom.

    Required side difference D = Fx_right - Fx_left = M/h. With D fixed,
    Fx_left must be in both [-L,L] and [-R-D,R-D]. Project the target there.
    The small steering-angle lever correction is handled in the plant.
    """
    left = limit[0] + limit[2]
    right = limit[1] + limit[3]
    d = np.clip(moment / half_track, -right - left, right + left)
    fl = np.clip(.5 * (net - d), np.maximum(-left, -right-d), np.minimum(left, right-d))
    fraction_l = fl / np.maximum(left, 1e-9)
    fraction_r = (fl + d) / np.maximum(right, 1e-9)
    return limit * np.array([fraction_l, fraction_r, fraction_l, fraction_r])


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer in [0, 2^64 - 1]")
    val = int(seed)
    if val < 0 or val > 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError("seed must be an integer in [0, 2^64 - 1]")
    return val


def _integrate(speed, grip, wind, seed, enabled, decel, trace):
    """Vectorized across cases, sampled-data forward integration across time."""
    seed = _validate_seed(seed)
    v, driver = VehicleParams(cy_max=1.10), DriverParams()
    speed, grip, wind, decel = np.broadcast_arrays(
        *[np.asarray(x, dtype=float) for x in (speed, grip, wind)], np.asarray(decel, dtype=bool)
    )
    shape = speed.shape
    speed, grip, wind, decel = (x.ravel() for x in (speed, grip, wind, decel))
    n = speed.size
    if not n or not (np.isfinite(speed + grip + wind).all() and
                     (speed > 0).all() and (grip > 0).all() and (wind >= 0).all()):
        raise ValueError("Expected positive speed and grip, nonnegative wind and finite inputs.")
    t = np.arange(round(DURATION / DT) + 1) * DT
    # Gust packet riding on a persistent crosswind. Camber and grade are angles.
    packet = np.sin(np.pi * t / DURATION)**2
    wind_factor = -(1 + .11 * _gust(len(t), DT, seed) * packet)
    camber = packet * .019 * np.sin(4.1*t)
    grade = packet * .027 * np.sin(3.4*t)
    elapsed = np.maximum(0., t - FAULT_TIME)
    impact = np.where(t >= FAULT_TIME, np.exp(-elapsed / IMPACT_TAU) / IMPACT_TAU, 0.)
    kick = -.017 * (1 - np.exp(-elapsed / .02)) * np.exp(-elapsed / .35)
    mass, h = v.mass, v.tf / 2
    wx, wy = (a[:, None] for a in v.wheel_positions())
    # q C_y A with C_y = C_y,max sin(2 beta_air) reduces to -rho A C_y,max |u_a| v_a.
    aero = AIR_DENSITY * v.af_side_ref * v.cy_max
    C = CORNERING_GAIN
    vx = speed / 3.6
    # Linearized four-wheel crab trim balances the incoming steady wind.
    force0 = aero * vx * wind
    down0 = .5 * AIR_DENSITY * v.cl_a * vx**2
    front0 = mass * GRAVITY * v.lr / v.wheelbase + v.downforce_front_frac * down0
    rear0 = mass * GRAVITY + down0 - front0
    frac = (v.lr + v.x_cp) / v.wheelbase
    psi0 = np.arctanh(np.minimum(.90, (1-frac) * force0 / (grip*rear0))) / C
    delta0 = np.arctanh(np.minimum(.90, frac * force0 / (grip*front0))) / C - psi0
    psi = psi0.copy()
    vy = -vx * np.tan(psi)
    delta = delta0.copy()
    y, r = np.zeros((2, n))
    delay = round(driver.reaction_delay / DT)
    delayed = np.zeros((delay, n))
    torque = np.zeros((4, n))
    current_gain = -np.expm1(-DT / CURRENT_TAU)
    alarm = np.zeros(n, bool)
    first_alarm = np.full(n, np.nan)
    counter = np.zeros(n, int)
    max_y, max_r, peak_energy, max_rho, excess, deficit = np.zeros((6, n))
    min_avg_margin = np.ones(n)
    history = {}
    if trace:
        for name in ("vx", "vy", "psi", "r", "y_pos", "wind_y", "aero_force",
                     "aero_moment", "impact_moment", "energy"):
            history[name] = np.empty(len(t))
        for name in ("fz", "fx_tire", "fy_tire", "t_motor", "rho"):
            history[name] = np.empty((len(t), 4))

    for i, now in enumerate(t):
        failed = now >= FAULT_TIME
        wind_y = wind * wind_factor[i]
        sn, cs = np.sin(psi), np.cos(psi)
        ydot = vx * sn + vy * cs
        ua, va = vx - wind_y*sn, vy - wind_y*cs
        fa = -aero * np.abs(ua) * va
        ma = v.x_cp * fa
        drag = .5 * AIR_DENSITY * v.cd_a * ua * np.hypot(ua, va)
        down = .5 * AIR_DENSITY * v.cl_a * np.maximum(ua, 0.)**2
        weight = mass * GRAVITY * np.cos(camber[i]) * np.cos(grade[i])
        front = .5 * (weight * v.lr/v.wheelbase + v.downforce_front_frac*down)
        rear = .5 * (weight + down) - front
        fz = np.array([front, front, rear, rear])
        cap = fz * grip
        if failed:
            cap[1] = 0.
        # Both runs have the same delayed, rate-limited human steering dynamics.
        j = i % delay
        cmd = np.clip(delta0 + delayed[j] + kick[i], -driver.max_steer, driver.max_steer)
        delayed[j] = -driver.kp_y*y - driver.kp_psi*(psi-psi0) - driver.kd_r*r
        delta += DT*np.clip((cmd-delta)/driver.tau_steer, -driver.max_steer_rate,
                            driver.max_steer_rate)
        sd, cd = np.sin(delta), np.cos(delta)
        alpha = -np.arctan2(vy + wx*r, np.maximum(vx - wy*r, 1.0))
        alpha[:2] += delta
        fy = cap * np.tanh(C * alpha)
        budget = np.sqrt(np.maximum(0., cap**2 - fy**2))
        grade_load = mass * GRAVITY * np.sin(grade[i])
        fx_hold = drag + v.c_roll * weight + grade_load
        lateral_load = fa + mass*GRAVITY*np.sin(camber[i])
        impact_mz = -h * IMPACT_MASS * (speed / 3.6) * impact[i]
        total = cap.sum(axis=0)
        # Even an ideal allocator cannot cancel this much inertial lateral load.
        # A nonpositive gap alone gives no guarantee of yaw or lane stability.
        external_y = lateral_load * cs - fx_hold * sn
        deficit = np.maximum(deficit, np.abs(external_y) - total)
        if enabled:
            # Invert normalized lateral brush slope for desired body crab angle.
            required = -lateral_load - mass*(2.3*y + 2.6*ydot)
            phi = np.arctanh(np.clip(required / total, -.94, .94))/C
            phi -= delta * (cap[0]+cap[1]) / total
            beta = np.arctan2(vy, np.maximum(1., vx))
            yaw_ref = v.iz * (84.*(beta+phi) - 16.*r)
            natural = ma + v.lf*cd*(fy[0]+fy[1]) - v.lr*(fy[2]+fy[3])
            net = np.where(alarm & decel, -mass*.40*GRAVITY*grip, fx_hold)
            limits = np.minimum(.88*budget, v.t_motor_max/v.rw)
            request = _allocate(limits, net, yaw_ref-natural, h)
        else:
            request = np.zeros_like(cap) if failed else np.broadcast_to(fx_hold/4, cap.shape)

        # Strict combined-force projection occurs after the actuator lag too.
        fx = np.clip(torque/v.rw, -budget, budget)
        rho = np.hypot(fx, fy) / (grip*fz)
        peak = rho.max(axis=0)
        if failed:
            max_rho = np.maximum(max_rho, peak)
            min_avg_margin = np.minimum(min_avg_margin, 1. - rho.sum(axis=0)/3.)  # FR = 0
        excess = np.maximum(excess, (np.hypot(fx, fy) - grip*fz).max(axis=0))
        if enabled:
            counter = np.where(peak >= .95, counter+1, 0)
            alarm |= counter >= round(.04/DT)
            first_alarm = np.where(alarm & np.isnan(first_alarm), now, first_alarm)
        energy = .5 * (mass*(ydot**2 + (1.4*y)**2) + v.iz*r**2)
        max_y = np.maximum(max_y, np.abs(y))
        max_r = np.maximum(max_r, np.abs(r))
        peak_energy = np.maximum(energy, peak_energy)
        if trace:
            for k, a in zip(history, (vx, vy, psi, r, y, wind_y, fa, ma, impact_mz,
                                      energy, fz, fx, fy, v.rw*fx, rho)):
                history[k][i] = a[..., 0]

        # Rotate wheel forces to the body frame and integrate planar Newton–Euler.
        bx, by = fx.copy(), fy.copy()
        bx[:2] = cd*fx[:2] - sd*fy[:2]
        by[:2] = sd*fx[:2] + cd*fy[:2]
        ax = (bx.sum(axis=0) - fx_hold) / mass
        ay = (by.sum(axis=0) + lateral_load) / mass
        dr = ((wx*by - wy*bx).sum(axis=0) + ma + impact_mz) / v.iz
        if i < len(t)-1:
            vx, vy = vx + DT*(ax+r*vy), vy + DT*(ay-r*vx)
            y += DT*ydot
            psi += DT*r
            r += DT*dr
            torque += current_gain*(v.rw*request - torque)

    summary = StormSummary(*[a.reshape(shape) for a in (
        max_y, np.abs(y), max_r, np.abs(r), peak_energy, energy, max_rho, peak,
        min_avg_margin, excess, deficit, max_y > LANE_HALF_WIDTH, alarm, vx*3.6
    )])
    if not trace:
        return summary
    label = BoundaryState.FRICTION_CIRCLE_SATURATED if alarm.item() else BoundaryState.FAULT_ISOLATED_3WD
    return StormResult(**{k: v.item() for k, v in vars(summary).items()}, **history, t=t,
                       boundary_alarm_time=float(first_alarm[0]) if alarm.item() else None,
                       boundary_alarm_label=label.value if enabled else "NO_ZERO_RING_BASELINE",
                       v0_kph=speed.item(), mu=grip.item(), wind_ms=wind.item(), seed=seed)


def _validate_storm_inputs(speed, grip, wind, decel):
    speed, grip, wind, decel = np.broadcast_arrays(
        *[np.asarray(x, dtype=float) for x in (speed, grip, wind)], np.asarray(decel, dtype=bool)
    )
    shape = speed.shape
    speed, grip, wind, decel = (x.ravel() for x in (speed, grip, wind, decel))
    if not speed.size or not (
        np.isfinite(speed + grip + wind).all()
        and (speed > 0).all()
        and (grip > 0).all()
        and (wind >= 0).all()
    ):
        raise ValueError("Expected positive speed and grip, nonnegative wind and finite inputs.")
    return shape, speed, grip, wind, decel


def _summary_from_rust_dict(raw: dict, shape: tuple[int, ...]) -> StormSummary:
    return StormSummary(
        max_abs_y=np.asarray(raw["max_abs_y"], dtype=float).reshape(shape),
        final_abs_y=np.asarray(raw["final_abs_y"], dtype=float).reshape(shape),
        max_abs_yaw_rate=np.asarray(raw["max_abs_yaw_rate"], dtype=float).reshape(shape),
        final_abs_yaw_rate=np.asarray(raw["final_abs_yaw_rate"], dtype=float).reshape(shape),
        peak_energy=np.asarray(raw["peak_energy"], dtype=float).reshape(shape),
        final_energy=np.asarray(raw["final_energy"], dtype=float).reshape(shape),
        max_healthy_rho=np.asarray(raw["max_healthy_rho"], dtype=float).reshape(shape),
        final_healthy_rho=np.asarray(raw["final_healthy_rho"], dtype=float).reshape(shape),
        min_avg_margin=np.asarray(raw["min_avg_margin"], dtype=float).reshape(shape),
        max_friction_violation=np.asarray(raw["max_friction_violation"], dtype=float).reshape(shape),
        peak_lateral_deficit=np.asarray(raw["peak_lateral_deficit"], dtype=float).reshape(shape),
        lane_departed=np.asarray(raw["lane_departed"], dtype=bool).reshape(shape),
        boundary_alarm_triggered=np.asarray(raw["boundary_alarm_triggered"], dtype=bool).reshape(shape),
        final_speed_kph=np.asarray(raw["final_speed_kph"], dtype=float).reshape(shape),
    )


def simulate_storm_batch(v0_kph: ArrayLike, mu: ArrayLike, wind_ms: ArrayLike, *, seed=77,
                         zero_ring_enabled=True, enable_decel=True,
                         backend: BackendName = "auto") -> StormSummary:
    """Broadcast speed, grip, wind and deceleration switch over a common gust record."""
    seed_i = _validate_seed(seed)
    if use_rust(backend):
        shape, speed, grip, wind, decel = _validate_storm_inputs(v0_kph, mu, wind_ms, enable_decel)
        raw = rust_core.simulate_storm_batch_rs(
            speed.tolist(), grip.tolist(), wind.tolist(), decel.tolist(),
            seed_i, bool(zero_ring_enabled),
        )
        return _summary_from_rust_dict(raw, shape)
    return _integrate(v0_kph, mu, wind_ms, seed_i, zero_ring_enabled, enable_decel, False)


def simulate_jeddah(v0_kph: float = DEFAULT_SPEED_KPH, mu: float = DEFAULT_MU,
                    wind_ms: float = DEFAULT_WIND_MS, *, seed: int = 77,
                    zero_ring_enabled: bool = True, enable_decel: bool = True,
                    backend: BackendName = "auto") -> StormResult:
    """Single 4.5 s fault window. Positive wind input denotes a rightward crosswind."""
    seed_i = _validate_seed(seed)
    if use_rust(backend):
        _validate_storm_inputs(v0_kph, mu, wind_ms, enable_decel)
        raw = rust_core.simulate_jeddah_rs(
            float(v0_kph), float(mu), float(wind_ms), seed_i,
            bool(zero_ring_enabled), bool(enable_decel),
        )
        return StormResult(
            max_abs_y=float(raw["max_abs_y"]),
            final_abs_y=float(raw["final_abs_y"]),
            max_abs_yaw_rate=float(raw["max_abs_yaw_rate"]),
            final_abs_yaw_rate=float(raw["final_abs_yaw_rate"]),
            peak_energy=float(raw["peak_energy"]),
            final_energy=float(raw["final_energy"]),
            max_healthy_rho=float(raw["max_healthy_rho"]),
            final_healthy_rho=float(raw["final_healthy_rho"]),
            min_avg_margin=float(raw["min_avg_margin"]),
            max_friction_violation=float(raw["max_friction_violation"]),
            peak_lateral_deficit=float(raw["peak_lateral_deficit"]),
            lane_departed=bool(raw["lane_departed"]),
            boundary_alarm_triggered=bool(raw["boundary_alarm_triggered"]),
            final_speed_kph=float(raw["final_speed_kph"]),
            t=np.asarray(raw["t"], dtype=float),
            vx=np.asarray(raw["vx"], dtype=float),
            vy=np.asarray(raw["vy"], dtype=float),
            psi=np.asarray(raw["psi"], dtype=float),
            r=np.asarray(raw["r"], dtype=float),
            y_pos=np.asarray(raw["y_pos"], dtype=float),
            wind_y=np.asarray(raw["wind_y"], dtype=float),
            aero_force=np.asarray(raw["aero_force"], dtype=float),
            aero_moment=np.asarray(raw["aero_moment"], dtype=float),
            impact_moment=np.asarray(raw["impact_moment"], dtype=float),
            energy=np.asarray(raw["energy"], dtype=float),
            fz=np.asarray(raw["fz"], dtype=float),
            fx_tire=np.asarray(raw["fx_tire"], dtype=float),
            fy_tire=np.asarray(raw["fy_tire"], dtype=float),
            rho=np.asarray(raw["rho"], dtype=float),
            t_motor=np.asarray(raw["t_motor"], dtype=float),
            boundary_alarm_time=raw["boundary_alarm_time"],
            boundary_alarm_label=str(raw["boundary_alarm_label"]),
            v0_kph=float(raw["v0_kph"]),
            mu=float(raw["mu"]),
            wind_ms=float(raw["wind_ms"]),
            seed=int(raw["seed"]),
        )
    return _integrate(v0_kph, mu, wind_ms, seed_i, zero_ring_enabled, enable_decel, True)


@dataclass(frozen=True)
class NavigationResult:
    """Position errors and one-sigma uncertainties in local along/cross-track axes [m]."""

    distance_m: np.ndarray
    pure_error: np.ndarray
    aided_error: np.ndarray
    unanchored_error: np.ndarray
    pure_sigma: np.ndarray
    aided_sigma: np.ndarray
    unanchored_sigma: np.ndarray
    anchor_index: int
    drift_per_100m: float
    seed: int
    wind_ms: float
    v0_kph: float
    storm_replay: dict[str, float] | None

    def metrics(self) -> dict:
        result = {
            "seed": self.seed,
            "wind_ms": self.wind_ms,
            "v0_kph": self.v0_kph,
            "stage_m": float(self.distance_m[-1]),
            "odometry_weight": ODOMETRY_WEIGHT,
            "cadence_weight": round(1.0 - ODOMETRY_WEIGHT, 10),
            "anchor_m": float(self.distance_m[self.anchor_index]),
            "unanchored_rms_per_100m_m": self.drift_per_100m,
            "storm_replay": self.storm_replay,
        }
        for prefix in ("pure", "unanchored", "aided"):
            err = getattr(self, prefix + "_error")
            sig = getattr(self, prefix + "_sigma")
            result[prefix + "_final_error_m"] = float(np.linalg.norm(err[-1]))
            result[prefix + "_rms_m"] = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
            result[prefix + "_final_xy_m"] = err[-1].tolist()
            result[prefix + "_sigma_at_anchor_m"] = sig[self.anchor_index].tolist()
            result[prefix + "_sigma_final_m"] = sig[-1].tolist()
        return result


def _storm_strides(storm: StormResult, ds: float, vehicle: VehicleParams):
    """Replace synthetic gusts on complete strides after the strike at km 29.4.

    The estimator compensates steady crosswind at the local speed. For each
    stride with terminal time T, the unmodelled lateral displacement is the
    integral of (T-t) times the residual side acceleration. Longitudinal speed
    comes from the sampled vehicle, not the nominal stride time.
    """
    use = storm.t >= FAULT_TIME
    t = storm.t[use] - FAULT_TIME
    vx = storm.vx[use]
    if np.any(vx <= 0):
        raise ValueError("Storm replay requires forward travel throughout the fault window.")
    s = cumulative_trapezoid(vx, t, initial=0.)
    strides = min(int(s[-1] / ds), int(2600 / ds))
    if not strides:
        raise ValueError("The fault window is too short for one navigation stride.")
    edges = np.interp(ds*np.arange(strides + 1), s, t)
    air = AIR_DENSITY * vehicle.af_side_ref * vehicle.cy_max
    residual = (storm.aero_force[use] + air*vx*storm.wind_ms) / vehicle.mass

    def integrals(signal):
        return np.diff(np.interp(edges, t, cumulative_trapezoid(signal, t, initial=0.)))

    shifts = edges[1:] * integrals(residual) - integrals(t*residual)
    start = 32000. - 2600.
    report = {
        "start_m": start,
        "end_m": start + strides * ds,
        "duration_s": float(edges[-1]),
        "mean_vx_ms": float(strides * ds / edges[-1]),
        "cross_track_increment_m": float(shifts.sum()),
    }
    return int(start / ds), np.diff(edges), shifts, report


def simulate_navigation(*, seed: int | None = None, wind_ms: float | None = None,
                        v0_kph: float | None = None,
                        storm: StormResult | None = None) -> NavigationResult:
    """Propagate route-frame error and covariance every 10 m along a synthetic 32 km stage.

    State [e_along, e_cross, wheel-scale bias, heading bias, gust]. Small-angle
    heading and reduced effective wheel radius create errors per metre travelled.
    The gear-pitch/roadbook cue supplies an imperfect independent stride and heading
    estimate. A single timestamped warning at the surveyed 14.2 km gate is paired
    with recognition of the mapped gate. A weather packet alone gives no position.
    Optional storm telemetry replaces the random gust contribution for the
    corresponding fault-window strides only. Noise seed defaults to its seed.
    """
    if seed is None:
        seed = 77 if storm is None else storm.seed
    seed = _validate_seed(seed)
    if wind_ms is None:
        wind_ms = DEFAULT_WIND_MS if storm is None else storm.wind_ms
    if v0_kph is None:
        v0_kph = DEFAULT_SPEED_KPH if storm is None else storm.v0_kph
    if storm is not None and (wind_ms != storm.wind_ms or v0_kph != storm.v0_kph):
        raise ValueError("Navigation speed and crosswind must match the storm replay.")
    if not (np.isfinite(v0_kph + wind_ms) and v0_kph > 0 and wind_ms >= 0):
        raise ValueError("Speed must be positive and wind nonnegative.")
    # The vehicle gust uses the parent seed. Separate streams prevent the fix
    # from accidentally reusing either vehicle gusts or inertial noise.
    sensors, landmark, weather = np.random.SeedSequence(seed).spawn(3)
    rng = np.random.default_rng(sensors)
    ds = 10.
    distance = np.arange(0., 32000. + ds, ds)
    gate = int(14200 / ds)
    speed = v0_kph/3.6
    dt = ds/speed
    # Same wind law as the recovery experiment. Only the unmodelled fluctuating
    # part contributes to the local inertial dead-reckoning error (a dt²/2).
    v = VehicleParams(cy_max=1.10)
    gust_coeff = -.5*AIR_DENSITY*v.af_side_ref*v.cy_max*speed*.11*wind_ms*dt**2/v.mass
    decay = np.exp(-dt/.18)
    transition = np.eye(5)
    transition[0, 2] = transition[1, 3] = ds
    transition[1, 4] = gust_coeff
    transition[4, 4] = decay
    obs = np.eye(2, 5)
    measurement_std = np.array([2.5, 1.5])
    obs_cov = np.diag(measurement_std**2)
    measurement_noise = measurement_std * np.random.default_rng(landmark).standard_normal(2)
    # Two channels: wheel/IMU and transmission pitch + map cadence. Values
    # are scenario assumptions, expressed as residual scale and yaw biases.
    truth_bias = np.array([[.070, .016], [.001, -.001]])
    prior_std = np.array([[.080, .022], [.020, .009]])
    step_std = np.array([[.31, .15, .00014, .00008], [.16, .08, .00006, .00004]])
    observed_noise = rng.standard_normal((len(distance), 2, 4)) * step_std
    gust_noise = np.random.default_rng(weather).standard_normal(len(distance))*np.sqrt(1-decay**2)
    replay = None
    if storm is not None:
        start, durations, shifts, replay = _storm_strides(storm, ds, v)

    def propagate(weight, anchor):
        mix = np.array([weight, 1-weight])
        err = np.zeros(5)
        err[2:4] = mix @ truth_bias
        covariance = np.diag([0., 0., *(mix**2 @ prior_std**2), 0.])
        q = np.diag([*(mix**2 @ step_std**2), 1-decay**2])
        positions = np.zeros((len(distance), 2))
        sigmas = np.zeros_like(positions)
        for i in range(1, len(distance)):
            f = transition
            correction = 0.
            if replay is not None and start < i <= start + len(shifts):
                j = i - start - 1
                f = transition.copy()
                # At fixed ds, the wind uncertainty coefficient v*dt² scales
                # with dt. Keep the gust prior in P; use the measured residual
                # instead of adding another random acceleration to the sample.
                f[1, 4] *= durations[j]/dt
                correction = shifts[j] - f[1, 4]*err[4]
            err = f @ err
            err[1] += correction
            err[:4] += mix @ observed_noise[i]
            err[4] += gust_noise[i]
            covariance = f @ covariance @ f.T + q
            if anchor and i == gate:
                innovation_cov = obs @ covariance @ obs.T + obs_cov
                gain = np.linalg.solve(innovation_cov, obs @ covariance).T
                err += gain @ (measurement_noise - obs @ err)
                residual = np.eye(5) - gain @ obs
                # Joseph form preserves positive semidefinite covariance.
                covariance = residual @ covariance @ residual.T + gain @ obs_cov @ gain.T
            positions[i] = err[:2]
            sigmas[i] = np.sqrt(np.diag(covariance)[:2])
        return positions, sigmas

    pure, pure_sigma = propagate(1., False)
    unanchored, unanchored_sigma = propagate(ODOMETRY_WEIGHT, False)
    aided, aided_sigma = propagate(ODOMETRY_WEIGHT, True)
    increments = np.diff(unanchored[::int(100/ds)], axis=0)
    drift = float(np.sqrt(np.mean(np.sum(increments**2, axis=1))))
    return NavigationResult(distance, pure, aided, unanchored, pure_sigma, aided_sigma,
                            unanchored_sigma, gate, drift, seed, wind_ms, v0_kph, replay)


def navigation_sensitivity(storm: StormResult, *, trials: int = 16) -> dict:
    """Vary navigation noise while holding the 1 kHz fault-window replay fixed."""
    if trials < 2:
        raise ValueError("At least two trials are required for a sample standard deviation")
    drift, anchored, pure = [], [], []
    for seed in range(trials):
        nav = simulate_navigation(seed=seed, storm=storm)
        drift.append(nav.drift_per_100m)
        anchored.append(np.linalg.norm(nav.aided_error[-1]))
        pure.append(np.linalg.norm(nav.pure_error[-1]))
    return {
        "first_seed": 0,
        "last_seed": trials - 1,
        "fixed_storm_seed": storm.seed,
        "mean_unanchored_rms_per_100m_m": float(np.mean(drift)),
        "std_unanchored_rms_per_100m_m": float(np.std(drift, ddof=1)),
        "median_pure_final_error_m": float(np.median(pure)),
        "median_aided_final_error_m": float(np.median(anchored)),
        "lower_final_error_than_pure_count": int(np.sum(np.less(anchored, pure))),
    }
