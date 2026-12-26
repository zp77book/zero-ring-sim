"""Nonlinear 3-DOF + 4-wheel vehicle dynamics and Zero-Ring 1.0 fault-tolerant control.

Jingxing Zero-Point Racing (#77) | ZERO-POINT (《零点》) Open Simulation Archive
Official Homepage: https://zp77book.github.io/

Physical Coordinate Convention (ISO 8855, Z-up):
    +x : vehicle forward
    +y : vehicle left
    +z : upward
    +psi, +r : counter-clockwise (left turn) yaw angle & yaw rate
    +delta   : counter-clockwise (left turn) front road-wheel steering angle

Wheel ordering:
    0: FL (Front-Left,  +l_f, +t_f/2)
    1: FR (Front-Right, +l_f, -t_f/2)
    2: RL (Rear-Left,   -l_r, +t_r/2)
    3: RR (Rear-Right,  -l_r, -t_r/2)

Engineering Principle:
    Every tire contact patch strictly obeys the combined-slip Pacejka Magic Formula
    friction-circle constraint:
        sqrt(F_tx^2 + F_ty^2) <= mu * F_z
    Zero-Ring 1.0 never fabricates grip beyond physical adhesion limits. When
    remaining healthy wheels saturate their combined-slip friction circles under
    extreme low-mu + crosswind disturbances, the boundary supervisor in
    the tribute to Professor Lin (林教授) transitions to FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

import numpy as np

from ._backend import BackendName, rust_core, use_rust

WHEEL_NAMES: tuple[str, str, str, str] = ("FL", "FR", "RL", "RR")
GRAVITY: float = 9.81
AIR_DENSITY: float = 1.225
MAX_SIM_STEPS: int = 5_000_000
MAX_SUBSTEPS: int = 1_000
MAX_DELAY_STEPS: int = 1_000_000


def _is_finite_num(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return bool(np.isfinite(float(val)))


def _is_strict_int(val: object) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _validate_scenario_config(cfg: ScenarioConfig) -> None:
    vp = cfg.vehicle
    dp = cfg.driver
    cp = cfg.controller

    scen_floats = (
        cfg.v0_kph,
        cfg.mu,
        cfg.duration,
        cfg.dt,
        cfg.fault_time,
        cfg.fault_burst_tau,
        cfg.fault_drag_mu_ratio,
        cfg.fault_lat_mu_ratio,
        cfg.fault_steer_kick_rad,
        cfg.fault_steer_kick_decay,
        cfg.lane_half_width,
        cfg.crosswind_base_mps,
        cfg.crosswind_gust_mps,
        cfg.crosswind_gust_start,
        cfg.crosswind_gust_ramp,
    )
    if not all(_is_finite_num(v) for v in scen_floats):
        raise ValueError("ScenarioConfig contains non-finite numeric parameter")
    if cfg.v0_kph <= 0.0:
        raise ValueError("v0_kph must be finite and positive")
    if cfg.mu <= 0.0:
        raise ValueError("mu must be finite and positive")
    if cfg.duration <= 0.0 or cfg.dt <= 0.0:
        raise ValueError("duration and dt must be finite and positive")
    steps_f = round(float(cfg.duration) / float(cfg.dt))
    if steps_f < 1 or steps_f > MAX_SIM_STEPS:
        raise ValueError(f"duration / dt step count must be in [1, {MAX_SIM_STEPS}]")
    if not _is_strict_int(cfg.n_substeps) or int(cfg.n_substeps) < 1 or int(cfg.n_substeps) > MAX_SUBSTEPS:
        raise ValueError(f"n_substeps must be an integer in [1, {MAX_SUBSTEPS}]")
    if not _is_strict_int(cfg.fault_wheel) or not (0 <= int(cfg.fault_wheel) < 4):
        raise ValueError("fault_wheel must be an integer in 0..3")
    if cfg.lane_half_width <= 0.0:
        raise ValueError("lane_half_width must be positive")
    if (
        cfg.fault_burst_tau < 0.0
        or cfg.fault_drag_mu_ratio < 0.0
        or cfg.fault_lat_mu_ratio < 0.0
        or cfg.fault_steer_kick_decay < 0.0
        or cfg.crosswind_gust_ramp < 0.0
    ):
        raise ValueError("ScenarioConfig time constants and friction ratios must be non-negative")

    vp_floats = (
        vp.mass,
        vp.iz,
        vp.lf,
        vp.lr,
        vp.tf,
        vp.tr,
        vp.h_cg,
        vp.rw,
        vp.jw,
        vp.roll_stiff_front,
        vp.cd_a,
        vp.cl_a,
        vp.downforce_front_frac,
        vp.af_side_ref,
        vp.cy_max,
        vp.x_cp,
        vp.pacejka_b,
        vp.pacejka_c,
        vp.pacejka_e,
        vp.kappa_peak,
        vp.alpha_peak,
        vp.c_roll,
        vp.t_motor_max,
        vp.tau_motor,
        vp.tau_load_transfer,
    )
    if not all(_is_finite_num(v) for v in vp_floats):
        raise ValueError("VehicleParams contains non-finite numeric parameter")
    if (
        vp.mass <= 0.0
        or vp.iz <= 0.0
        or vp.lf <= 0.0
        or vp.lr <= 0.0
        or vp.tf <= 0.0
        or vp.tr <= 0.0
        or vp.rw <= 0.0
        or vp.jw <= 0.0
    ):
        raise ValueError("VehicleParams inertia and geometry dimensions must be positive")
    if (
        vp.h_cg < 0.0
        or not (0.0 <= vp.roll_stiff_front <= 1.0)
        or vp.cd_a < 0.0
        or not (0.0 <= vp.downforce_front_frac <= 1.0)
        or vp.af_side_ref < 0.0
        or vp.cy_max < 0.0
        or vp.c_roll < 0.0
        or vp.t_motor_max < 0.0
        or vp.tau_motor < 0.0
        or vp.tau_load_transfer < 0.0
    ):
        raise ValueError("VehicleParams physical magnitudes and fractions out of bounds")
    if (
        vp.pacejka_b <= 0.0
        or vp.pacejka_c <= 0.0
        or vp.kappa_peak <= 0.0
        or vp.alpha_peak <= 0.0
        or vp.alpha_peak >= 0.5 * np.pi
    ):
        raise ValueError("VehicleParams Pacejka tire parameters out of bounds")

    dp_floats = (
        dp.reaction_delay,
        dp.kp_y,
        dp.kp_psi,
        dp.kd_r,
        dp.max_steer,
        dp.max_steer_rate,
        dp.tau_steer,
    )
    if not all(_is_finite_num(v) for v in dp_floats):
        raise ValueError("DriverParams contains non-finite numeric parameter")
    if dp.reaction_delay < 0.0 or dp.max_steer < 0.0 or dp.max_steer_rate < 0.0 or dp.tau_steer < 0.0:
        raise ValueError("DriverParams delay, steering limits, and time constant must be non-negative")
    if round(float(dp.reaction_delay) / float(cfg.dt)) > MAX_DELAY_STEPS:
        raise ValueError("DriverParams reaction_delay exceeds maximum step buffer")

    cp_floats = (
        cp.control_dt,
        cp.fault_detect_delay,
        cp.k_r,
        cp.k_psi,
        cp.k_beta,
        cp.k_y,
        cp.k_ydot,
        cp.mz_cmd_max,
        cp.tau_dob,
        cp.alloc_margin,
        cp.w_mz,
        cp.w_fx,
        cp.w_balance,
        cp.slip_guard_start,
        cp.slip_guard_gain,
        cp.sat_rho_thresh,
        cp.sat_margin_thresh,
        cp.sat_deficit_thresh,
        cp.sat_hold_time,
        cp.early_decel_mu_frac,
    )
    if not all(_is_finite_num(v) for v in cp_floats):
        raise ValueError("ZeroRingControllerParams contains non-finite numeric parameter")
    if (
        cp.control_dt <= 0.0
        or cp.fault_detect_delay < 0.0
        or cp.mz_cmd_max < 0.0
        or cp.tau_dob < 0.0
        or cp.alloc_margin <= 0.0
        or cp.w_mz < 0.0
        or cp.w_fx < 0.0
        or cp.w_balance < 0.0
        or cp.sat_hold_time < 0.0
        or cp.early_decel_mu_frac < 0.0
    ):
        raise ValueError("ZeroRingControllerParams bounds violated")


class BoundaryState(str, Enum):
    """Supervisor state machine for Zero-Ring 1.0 physical adhesion monitoring."""

    NOMINAL = "NOMINAL"
    FAULT_ISOLATED_3WD = "FAULT_ISOLATED_3WD"
    FRICTION_CIRCLE_SATURATED = "FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST"


@dataclass(frozen=True)
class VehicleParams:
    """Physical parameters of the Jingxing Zero-Point Racing (#77) 4WD EV prototype.

    Four inboard sprung-mass independent electric motors drive each wheel via
    half-shafts, minimizing unsprung mass while providing
    independent positive/negative torque vectoring.
    """

    mass: float = 1420.0          # Total mass [kg]
    iz: float = 2180.0            # Yaw moment of inertia [kg*m^2]
    lf: float = 1.32              # CG to front axle [m]
    lr: float = 1.43              # CG to rear axle [m]
    tf: float = 1.64              # Front track width [m]
    tr: float = 1.64              # Rear track width [m]
    h_cg: float = 0.44            # CG height [m]
    rw: float = 0.33              # Effective rolling radius [m]
    jw: float = 1.25              # Wheel + half-shaft rotational inertia [kg*m^2]
    roll_stiff_front: float = 0.52  # Front roll stiffness distribution [-]

    # Aerodynamics (frontal-area referenced, SAE J1594 style)
    cd_a: float = 0.68            # Drag area C_d * A [m^2]
    cl_a: float = 1.25            # Downforce area C_L * A [m^2]
    downforce_front_frac: float = 0.45
    af_side_ref: float = 2.05     # Reference frontal area for crosswind C_Y [m^2]
    cy_max: float = 1.28          # Peak side-force coefficient in C_Y = cy_max * sin(2*beta_a)
    x_cp: float = 0.24            # Aerodynamic center-of-pressure offset ahead of CG [m]

    # Combined-slip Pacejka Magic Formula (normalized slip s = sqrt((k/kp)^2 + (tan(a)/tan(ap))^2))
    pacejka_b: float = 2.65       # Stiffness factor (peaks at s = 1.0 with C=1.40, E=0.40)
    pacejka_c: float = 1.40       # Shape factor
    pacejka_e: float = 0.40       # Curvature factor
    kappa_peak: float = 0.10      # Longitudinal slip ratio at friction peak [-]
    alpha_peak: float = 0.10      # Slip angle at friction peak [rad]
    c_roll: float = 0.012         # Baseline rolling resistance coefficient [-]

    # Inboard independent electric drive motors (per corner)
    t_motor_max: float = 850.0    # Max wheel-side torque (drive or regen) [N*m]
    tau_motor: float = 0.003      # Equivalent inverter + torque response lag [s]
    tau_load_transfer: float = 0.020  # Suspension load-transfer filter time constant [s]

    @property
    def wheelbase(self) -> float:
        return self.lf + self.lr

    def wheel_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Return body-frame (x_i, y_i) coordinates for FL, FR, RL, RR."""
        wx = np.array([self.lf, self.lf, -self.lr, -self.lr], dtype=float)
        wy = np.array([self.tf * 0.5, -self.tf * 0.5, self.tr * 0.5, -self.tr * 0.5], dtype=float)
        return wx, wy


@dataclass(frozen=True)
class DriverParams:
    """Human driver lane-keeping steering model with realistic neuromuscular lag.

    The exact same driver parameters are used in both Baseline (No Zero-Ring)
    and Zero-Ring 1.0 runs so the comparison is strictly controlled.
    """

    reaction_delay: float = 0.28  # Human visual-vestibular reaction delay [s]
    kp_y: float = 0.016           # Lateral offset feedback gain [rad/m]
    kp_psi: float = 0.55          # Heading angle feedback gain [rad/rad]
    kd_r: float = 0.09            # Yaw rate damping gain [rad/(rad/s)]
    max_steer: float = 0.22       # Maximum road-wheel steering angle [rad]
    max_steer_rate: float = 0.45  # Maximum road-wheel steering rate [rad/s]
    tau_steer: float = 0.045      # Steering column actuator lag [s]


@dataclass(frozen=True)
class ZeroRingControllerParams:
    """Zero-Ring 1.0 (1000 Hz) fault-tolerant torque-vectoring & boundary monitor."""

    enabled: bool = True
    control_dt: float = 0.001         # 1000 Hz control loop [s]
    fault_detect_delay: float = 0.003 # Three-millisecond observer confirmation [s]

    # High-level direct yaw-moment stabilization gains
    k_r: float = 10500.0              # Yaw rate damping [N*m/(rad/s)]
    k_psi: float = 31000.0            # Heading restoration [N*m/rad]
    k_beta: float = 8200.0            # Sideslip suppression [N*m/rad]
    k_y: float = 4000.0               # Lateral lane-keeping trim [N*m/m]
    k_ydot: float = 1900.0            # Lateral velocity damping [N*m/(m/s)]
    mz_cmd_max: float = 4500.0        # Physical yaw-moment command saturation [N*m]
    tau_dob: float = 0.012            # Yaw disturbance-observer filter constant [s]

    # Friction-circle control allocation parameters
    alloc_margin: float = 0.94        # Keep allocated F_x inside 94% of physical friction circle
    w_mz: float = 1.0                 # Priority weight on yaw-moment tracking
    w_fx: float = 0.04                # Secondary weight on net longitudinal force
    w_balance: float = 8.0e4          # Minimum-utilization balancing weight across healthy wheels

    # Wheel-level 1000 Hz electric slip-ratio guard (prevents lockup / wheelspin on ice)
    slip_guard_start: float = 0.80    # Fraction of kappa_peak where slip guard activates
    slip_guard_gain: float = 4200.0   # Proportional slip-ratio restoring torque gain [N*m]

    # Friction-circle saturation supervisor (Professor Lin (林教授), '*')
    sat_rho_thresh: float = 0.93      # Per-wheel combined-slip utilization threshold
    sat_margin_thresh: float = 0.14   # Mean residual friction-circle margin threshold
    sat_deficit_thresh: float = 160.0 # Yaw-moment allocation deficit threshold [N*m]
    sat_hold_time: float = 0.025      # Debounce duration before latching boundary alarm [s]
    early_decel_mu_frac: float = 0.85 # Coordinated straight-line decel fraction of mu*g


@dataclass
class ScenarioConfig:
    """Complete scenario specification for a vehicle-dynamics simulation run."""

    name: str
    v0_kph: float
    mu: float
    duration: float = 5.0
    dt: float = 0.001
    n_substeps: int = 1
    fault_time: float = 0.5
    fault_wheel: int = 1                  # 1 = FR (Front-Right)
    fault_burst_tau: float = 0.015        # Blowout / shaft-snap ramp time [s]
    fault_drag_mu_ratio: float = 0.92     # Deflated carcass drag / (mu * Fz_FR), <= 1.0
    fault_lat_mu_ratio: float = 0.08      # Residual blown-tire lateral grip fraction
    fault_steer_kick_rad: float = -0.016  # Positive scrub-radius rack kick on blowout [rad]
    fault_steer_kick_decay: float = 0.35  # Decay time constant of mechanical rack kick [s]
    lane_half_width: float = 1.75         # Standard 3.5 m test lane half-width [m]
    crosswind_base_mps: float = -3.5      # Steady global Y crosswind [m/s] (- pushes right)
    crosswind_gust_mps: float = 0.0       # Additional crosswind gust amplitude [m/s]
    crosswind_gust_start: float = 0.35    # Gust onset time [s]
    crosswind_gust_ramp: float = 0.40     # Gust rise duration [s]
    vehicle: VehicleParams = field(default_factory=VehicleParams)
    driver: DriverParams = field(default_factory=DriverParams)
    controller: ZeroRingControllerParams = field(default_factory=ZeroRingControllerParams)


@dataclass
class SimulationResult:
    """Time-series outputs and key scalar verification metrics."""

    scenario_name: str
    t: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    r: np.ndarray
    x_pos: np.ndarray
    y_pos: np.ndarray
    psi: np.ndarray
    beta: np.ndarray
    delta: np.ndarray
    omega: np.ndarray                # (N, 4)
    fz: np.ndarray                   # (N, 4)
    fx_tire: np.ndarray              # (N, 4)
    fy_tire: np.ndarray              # (N, 4)
    t_motor: np.ndarray              # (N, 4)
    kappa: np.ndarray                # (N, 4)
    alpha: np.ndarray                # (N, 4)
    rho: np.ndarray                  # (N, 4) friction circle utilization sqrt(Fx^2+Fy^2)/(mu*Fz)
    residual_margin: np.ndarray      # (N,) mean healthy-wheel residual friction margin (1 - rho)
    mz_cmd: np.ndarray               # (N,)
    mz_avail: np.ndarray             # (N,)
    mz_deficit: np.ndarray           # (N,)
    wind_y: np.ndarray               # (N,)
    boundary_state: list[str]
    early_decel_active: np.ndarray   # (N,) bool

    # Scalar summary metrics
    max_abs_y: float
    final_abs_y: float
    max_abs_yaw_rate: float
    max_abs_beta_deg: float
    lane_departed: bool
    max_healthy_rho: float
    min_residual_margin: float
    max_friction_violation: float
    boundary_alarm_triggered: bool
    boundary_alarm_time: Optional[float]
    boundary_alarm_label: str
    final_speed_kph: float

    @property
    def min_avg_margin(self) -> float:
        """Smallest post-fault average headroom across the three healthy wheels."""
        return self.min_residual_margin

    @property
    def min_single_wheel_margin(self) -> float:
        """Smallest headroom of any healthy wheel at any post-fault sample."""
        return 1.0 - self.max_healthy_rho


def crosswind_profile(t: float, cfg: ScenarioConfig) -> float:
    """Smooth global Y-axis crosswind speed [m/s] (negative blows toward -Y / right)."""
    w = cfg.crosswind_base_mps
    if abs(cfg.crosswind_gust_mps) > 1e-9 and t >= cfg.crosswind_gust_start:
        s = min(1.0, (t - cfg.crosswind_gust_start) / max(cfg.crosswind_gust_ramp, 1e-3))
        # Smooth C1 half-cosine ramp
        w += cfg.crosswind_gust_mps * 0.5 * (1.0 - np.cos(np.pi * s))
    return float(w)


def compute_aero_forces(
    vx: float, vy: float, psi: float, wind_y_global: float, vp: VehicleParams
) -> tuple[float, float, float, float]:
    """Compute aerodynamic drag, lateral crosswind force, yaw moment, and downforce."""
    # Relative air velocity in body frame (wind_X_global = 0, wind_Y_global = wind_y_global)
    w_bx = wind_y_global * np.sin(psi)
    w_by = wind_y_global * np.cos(psi)
    v_air_x = vx - w_bx
    v_air_y = vy - w_by
    v_air_sq = v_air_x * v_air_x + v_air_y * v_air_y
    v_air = float(np.sqrt(v_air_sq))

    q_dyn = 0.5 * AIR_DENSITY * v_air_sq
    fx_aero = -0.5 * AIR_DENSITY * vp.cd_a * v_air_x * v_air

    # Aerodynamic slip angle: positive when air strikes from the right (-y) pushing +y
    # Here v_air_y = vy - w_by; if wind blows toward -y (w_by < 0), v_air_y > 0, force pushes -y.
    beta_a = float(np.arctan2(-v_air_y, max(abs(v_air_x), 1.0)))
    cy = vp.cy_max * float(np.sin(2.0 * beta_a))
    fy_aero = q_dyn * vp.af_side_ref * cy
    mz_aero = vp.x_cp * fy_aero

    # Downforce depends primarily on forward airspeed
    f_down = 0.5 * AIR_DENSITY * vp.cl_a * max(v_air_x, 0.0) ** 2
    return float(fx_aero), float(fy_aero), float(mz_aero), float(f_down)


def compute_normal_loads(
    ax: float, ay: float, f_down: float, vp: VehicleParams
) -> np.ndarray:
    """Quasi-static vertical wheel loads with aero downforce and load transfer."""
    L = vp.wheelbase
    fz_f_tot = vp.mass * GRAVITY * (vp.lr / L) + vp.downforce_front_frac * f_down
    fz_r_tot = vp.mass * GRAVITY * (vp.lf / L) + (1.0 - vp.downforce_front_frac) * f_down

    dfz_x = vp.mass * ax * vp.h_cg / L
    # +ay accelerates vehicle left (+y), transferring load to RIGHT wheels (FR, RR)
    dfz_yf = vp.roll_stiff_front * vp.mass * ay * vp.h_cg / vp.tf
    dfz_yr = (1.0 - vp.roll_stiff_front) * vp.mass * ay * vp.h_cg / vp.tr

    fz = np.array(
        [
            0.5 * fz_f_tot - 0.5 * dfz_x - dfz_yf,  # FL
            0.5 * fz_f_tot - 0.5 * dfz_x + dfz_yf,  # FR
            0.5 * fz_r_tot + 0.5 * dfz_x - dfz_yr,  # RL
            0.5 * fz_r_tot + 0.5 * dfz_x + dfz_yr,  # RR
        ],
        dtype=float,
    )
    return np.maximum(fz, 10.0)


def compute_tire_forces(
    vx: float,
    vy: float,
    r: float,
    delta: float,
    omega: np.ndarray,
    fz: np.ndarray,
    mu: float,
    fault_progress: float,
    cfg: ScenarioConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combined-slip Pacejka Magic Formula enforcing strict friction circle per wheel.

    Returns
    -------
    fx_tire, fy_tire : tire-frame longitudinal and lateral forces (4,)
    fx_body, fy_body : body-frame longitudinal and lateral forces (4,)
    kappa, alpha     : longitudinal slip ratio and lateral slip angle (4,)
    """
    vp = cfg.vehicle
    wx, wy = vp.wheel_positions()
    deltas = np.array([delta, delta, 0.0, 0.0], dtype=float)
    cos_d = np.cos(deltas)
    sin_d = np.sin(deltas)

    # Wheel hub velocities in body frame -> wheel frame
    v_bx = vx - r * wy
    v_by = vy + r * wx
    v_wx = v_bx * cos_d + v_by * sin_d
    v_wy = -v_bx * sin_d + v_by * cos_d

    v_denom = np.maximum(np.abs(v_wx), 2.0)
    kappa = np.clip((vp.rw * omega - v_wx) / v_denom, -1.5, 1.5)
    alpha = -np.arctan2(v_wy, v_denom)

    # Normalized combined slip
    sx = kappa / vp.kappa_peak
    sy = np.tan(np.clip(alpha, -1.1, 1.1)) / np.tan(vp.alpha_peak)
    s = np.hypot(sx, sy)

    B = vp.pacejka_b
    C = vp.pacejka_c
    E = vp.pacejka_e
    d_max = mu * fz

    # Pacejka Magic Formula on combined slip magnitude: |sin(...)| <= 1 => F_tot <= mu*Fz
    bs = B * s
    f_tot = d_max * np.sin(C * np.arctan(bs - E * (bs - np.arctan(bs))))

    # Resolve along normalized slip components smoothly near s = 0
    fx_tire = np.zeros(4, dtype=float)
    fy_tire = np.zeros(4, dtype=float)
    slope0 = d_max * B * C
    small = s < 1.0e-6
    fx_tire[small] = slope0[small] * sx[small]
    fy_tire[small] = slope0[small] * sy[small]
    nz = ~small
    fx_tire[nz] = f_tot[nz] * (sx[nz] / s[nz])
    fy_tire[nz] = f_tot[nz] * (sy[nz] / s[nz])

    # Apply tire blowout / axle-snap degradation on the faulted wheel (FR)
    if fault_progress > 0.0:
        fw = cfg.fault_wheel
        d_fw = mu * fz[fw]
        # Blend from healthy tire to shredded carcass drag + severely degraded lateral grip
        f_drag_blown = -cfg.fault_drag_mu_ratio * d_fw * np.tanh(v_wx[fw] / 1.5)
        f_lat_blown = cfg.fault_lat_mu_ratio * fy_tire[fw]

        fx_fw = (1.0 - fault_progress) * fx_tire[fw] + fault_progress * f_drag_blown
        fy_fw = (1.0 - fault_progress) * fy_tire[fw] + fault_progress * f_lat_blown

        # Strictly enforce friction circle even on the failed tire carcass
        mag_fw = float(np.hypot(fx_fw, fy_fw))
        if mag_fw > d_fw and mag_fw > 1e-9:
            scale = d_fw / mag_fw
            fx_fw *= scale
            fy_fw *= scale

        fx_tire[fw] = fx_fw
        fy_tire[fw] = fy_fw

    # Rotate tire forces to body frame
    fx_body = fx_tire * cos_d - fy_tire * sin_d
    fy_body = fx_tire * sin_d + fy_tire * cos_d
    return fx_tire, fy_tire, fx_body, fy_body, kappa, alpha


def allocate_three_wheel_torques(
    mz_cmd: float,
    fx_cmd: float,
    fx_lim: np.ndarray,
    active_mask: np.ndarray,
    wy: np.ndarray,
    ctrl: ZeroRingControllerParams,
) -> tuple[np.ndarray, float]:
    """Box-constrained weighted least-squares allocator respecting friction circles.

    Solves at 1000 Hz:
        min_{F_x}  w_M * (sum(-y_i F_xi) - M_z_cmd)^2
                 + w_F * (sum(F_xi) - F_x_cmd)^2
                 + sum_i w_bal * (F_xi / (F_x_lim_i + eps))^2
        s.t.       |F_xi| <= F_x_lim_i   for active wheels
                   F_xi = 0              for faulted wheel

    Uses exact coordinate descent on this 3-variable strongly convex quadratic
    (fixed budget of 25 sweeps, no wall-clock guarantee).
    """
    active_idx = np.where(active_mask)[0]
    fx_alloc = np.zeros(4, dtype=float)
    if len(active_idx) == 0:
        return fx_alloc, 0.0

    # Maximum physically achievable yaw moment within the friction-circle box
    mz_avail = float(np.sum(np.abs(wy[active_idx]) * fx_lim[active_idx]))

    a_m = -wy[active_idx]  # yaw-moment lever arms: M_z = sum(a_m * F_x)
    lims = np.maximum(fx_lim[active_idx], 0.0)
    inv_lim_sq = ctrl.w_balance / np.maximum(lims, 25.0) ** 2

    # Build Hessian H and linear term g for 0.5 x^T H x - g^T x
    H = (
        ctrl.w_mz * np.outer(a_m, a_m)
        + ctrl.w_fx * np.ones((len(active_idx), len(active_idx)), dtype=float)
        + np.diag(inv_lim_sq)
    )
    g = ctrl.w_mz * mz_cmd * a_m + ctrl.w_fx * fx_cmd * np.ones(len(active_idx), dtype=float)

    x = np.zeros(len(active_idx), dtype=float)
    diag = np.maximum(np.diag(H), 1e-12)
    for _ in range(25):
        for k in range(len(active_idx)):
            # Residual excluding diagonal term
            r_k = g[k] - float(np.dot(H[k], x)) + diag[k] * x[k]
            x[k] = float(np.clip(r_k / diag[k], -lims[k], lims[k]))

    fx_alloc[active_idx] = x
    return fx_alloc, mz_avail


def _simulate_vehicle_rust(cfg: ScenarioConfig) -> SimulationResult:
    vp = cfg.vehicle
    dp = cfg.driver
    cp = cfg.controller
    payload = {
        "name": cfg.name,
        "v0_kph": float(cfg.v0_kph),
        "mu": float(cfg.mu),
        "duration": float(cfg.duration),
        "dt": float(cfg.dt),
        "n_substeps": int(cfg.n_substeps),
        "fault_time": float(cfg.fault_time),
        "fault_wheel": int(cfg.fault_wheel),
        "fault_burst_tau": float(cfg.fault_burst_tau),
        "fault_drag_mu_ratio": float(cfg.fault_drag_mu_ratio),
        "fault_lat_mu_ratio": float(cfg.fault_lat_mu_ratio),
        "fault_steer_kick_rad": float(cfg.fault_steer_kick_rad),
        "fault_steer_kick_decay": float(cfg.fault_steer_kick_decay),
        "lane_half_width": float(cfg.lane_half_width),
        "crosswind_base_mps": float(cfg.crosswind_base_mps),
        "crosswind_gust_mps": float(cfg.crosswind_gust_mps),
        "crosswind_gust_start": float(cfg.crosswind_gust_start),
        "crosswind_gust_ramp": float(cfg.crosswind_gust_ramp),
        "mass": float(vp.mass),
        "iz": float(vp.iz),
        "lf": float(vp.lf),
        "lr": float(vp.lr),
        "tf": float(vp.tf),
        "tr": float(vp.tr),
        "h_cg": float(vp.h_cg),
        "rw": float(vp.rw),
        "jw": float(vp.jw),
        "roll_stiff_front": float(vp.roll_stiff_front),
        "cd_a": float(vp.cd_a),
        "cl_a": float(vp.cl_a),
        "downforce_front_frac": float(vp.downforce_front_frac),
        "af_side_ref": float(vp.af_side_ref),
        "cy_max": float(vp.cy_max),
        "x_cp": float(vp.x_cp),
        "pacejka_b": float(vp.pacejka_b),
        "pacejka_c": float(vp.pacejka_c),
        "pacejka_e": float(vp.pacejka_e),
        "kappa_peak": float(vp.kappa_peak),
        "alpha_peak": float(vp.alpha_peak),
        "c_roll": float(vp.c_roll),
        "t_motor_max": float(vp.t_motor_max),
        "tau_motor": float(vp.tau_motor),
        "tau_load_transfer": float(vp.tau_load_transfer),
        "reaction_delay": float(dp.reaction_delay),
        "kp_y": float(dp.kp_y),
        "kp_psi": float(dp.kp_psi),
        "kd_r": float(dp.kd_r),
        "max_steer": float(dp.max_steer),
        "max_steer_rate": float(dp.max_steer_rate),
        "tau_steer": float(dp.tau_steer),
        "enabled": bool(cp.enabled),
        "control_dt": float(cp.control_dt),
        "fault_detect_delay": float(cp.fault_detect_delay),
        "k_r": float(cp.k_r),
        "k_psi": float(cp.k_psi),
        "k_beta": float(cp.k_beta),
        "k_y": float(cp.k_y),
        "k_ydot": float(cp.k_ydot),
        "mz_cmd_max": float(cp.mz_cmd_max),
        "tau_dob": float(cp.tau_dob),
        "alloc_margin": float(cp.alloc_margin),
        "w_mz": float(cp.w_mz),
        "w_fx": float(cp.w_fx),
        "w_balance": float(cp.w_balance),
        "slip_guard_start": float(cp.slip_guard_start),
        "slip_guard_gain": float(cp.slip_guard_gain),
        "sat_rho_thresh": float(cp.sat_rho_thresh),
        "sat_margin_thresh": float(cp.sat_margin_thresh),
        "sat_deficit_thresh": float(cp.sat_deficit_thresh),
        "sat_hold_time": float(cp.sat_hold_time),
        "early_decel_mu_frac": float(cp.early_decel_mu_frac),
    }
    raw = rust_core.simulate_vehicle_rs(payload)
    return SimulationResult(
        scenario_name=raw["scenario_name"],
        t=np.asarray(raw["t"], dtype=float),
        vx=np.asarray(raw["vx"], dtype=float),
        vy=np.asarray(raw["vy"], dtype=float),
        r=np.asarray(raw["r"], dtype=float),
        x_pos=np.asarray(raw["x_pos"], dtype=float),
        y_pos=np.asarray(raw["y_pos"], dtype=float),
        psi=np.asarray(raw["psi"], dtype=float),
        beta=np.asarray(raw["beta"], dtype=float),
        delta=np.asarray(raw["delta"], dtype=float),
        omega=np.asarray(raw["omega"], dtype=float),
        fz=np.asarray(raw["fz"], dtype=float),
        fx_tire=np.asarray(raw["fx_tire"], dtype=float),
        fy_tire=np.asarray(raw["fy_tire"], dtype=float),
        t_motor=np.asarray(raw["t_motor"], dtype=float),
        kappa=np.asarray(raw["kappa"], dtype=float),
        alpha=np.asarray(raw["alpha"], dtype=float),
        rho=np.asarray(raw["rho"], dtype=float),
        residual_margin=np.asarray(raw["residual_margin"], dtype=float),
        mz_cmd=np.asarray(raw["mz_cmd"], dtype=float),
        mz_avail=np.asarray(raw["mz_avail"], dtype=float),
        mz_deficit=np.asarray(raw["mz_deficit"], dtype=float),
        wind_y=np.asarray(raw["wind_y"], dtype=float),
        boundary_state=list(raw["boundary_state"]),
        early_decel_active=np.asarray(raw["early_decel_active"], dtype=bool),
        max_abs_y=float(raw["max_abs_y"]),
        final_abs_y=float(raw["final_abs_y"]),
        max_abs_yaw_rate=float(raw["max_abs_yaw_rate"]),
        max_abs_beta_deg=float(raw["max_abs_beta_deg"]),
        lane_departed=bool(raw["lane_departed"]),
        max_healthy_rho=float(raw["max_healthy_rho"]),
        min_residual_margin=float(raw["min_residual_margin"]),
        max_friction_violation=float(raw["max_friction_violation"]),
        boundary_alarm_triggered=bool(raw["boundary_alarm_triggered"]),
        boundary_alarm_time=raw["boundary_alarm_time"],
        boundary_alarm_label=str(raw["boundary_alarm_label"]),
        final_speed_kph=float(raw["final_speed_kph"]),
    )


def simulate_vehicle(cfg: ScenarioConfig, *, backend: BackendName = "auto") -> SimulationResult:
    """Run closed-loop 3-DOF + 4-wheel nonlinear vehicle dynamics simulation."""
    _validate_scenario_config(cfg)
    if use_rust(backend):
        return _simulate_vehicle_rust(cfg)
    vp = cfg.vehicle
    dp = cfg.driver
    cp = cfg.controller
    wx, wy = vp.wheel_positions()

    dt = cfg.dt
    n_steps = int(round(cfg.duration / dt)) + 1
    t_arr = np.linspace(0.0, cfg.duration, n_steps)
    dt_sub = dt / cfg.n_substeps

    v0 = cfg.v0_kph / 3.6
    # State vector: [vx, vy, r, X, Y, psi, omega_fl, omega_fr, omega_rl, omega_rr]
    state = np.array(
        [v0, 0.0, 0.0, 0.0, 0.0, 0.0, v0 / vp.rw, v0 / vp.rw, v0 / vp.rw, v0 / vp.rw],
        dtype=float,
    )

    # Pre-fault steady trim for baseline crosswind so car starts trimmed on centerline
    fx_a0, fy_a0, mz_a0, f_down0 = compute_aero_forces(v0, 0.0, 0.0, cfg.crosswind_base_mps, vp)
    fz0 = compute_normal_loads(0.0, 0.0, f_down0, vp)
    # Linearized front cornering stiffness to compute gentle initial crosswind trim steer
    c_alpha_front = 2.0 * (cfg.mu * float(np.mean(fz0[:2])) * vp.pacejka_b * vp.pacejka_c / vp.alpha_peak)
    delta_trim = float(np.clip(-fy_a0 / max(c_alpha_front * 2.0, 1.0e4), -0.04, 0.04))

    # Driver delayed-feedback ring buffer
    delay_steps = max(1, int(round(dp.reaction_delay / dt)))
    y_hist = np.zeros(delay_steps, dtype=float)
    psi_hist = np.zeros(delay_steps, dtype=float)
    r_hist = np.zeros(delay_steps, dtype=float)
    hist_idx = 0

    delta_driver = delta_trim
    delta_actual = delta_trim
    t_motor_act = np.full(4, max(0.0, (-fx_a0 + vp.c_roll * vp.mass * GRAVITY) * vp.rw / 4.0), dtype=float)
    ax_filt = 0.0
    ay_filt = 0.0
    r_prev = 0.0
    mz_dob_est = 0.0
    sat_timer = 0.0
    boundary_alarm_triggered = False
    boundary_alarm_time: Optional[float] = None
    active_state = BoundaryState.NOMINAL

    # Output buffers
    vx_out = np.zeros(n_steps)
    vy_out = np.zeros(n_steps)
    r_out = np.zeros(n_steps)
    x_out = np.zeros(n_steps)
    y_out = np.zeros(n_steps)
    psi_out = np.zeros(n_steps)
    beta_out = np.zeros(n_steps)
    delta_out = np.zeros(n_steps)
    omega_out = np.zeros((n_steps, 4))
    fz_out = np.zeros((n_steps, 4))
    fx_tire_out = np.zeros((n_steps, 4))
    fy_tire_out = np.zeros((n_steps, 4))
    t_motor_out = np.zeros((n_steps, 4))
    kappa_out = np.zeros((n_steps, 4))
    alpha_out = np.zeros((n_steps, 4))
    rho_out = np.zeros((n_steps, 4))
    res_margin_out = np.zeros(n_steps)
    mz_cmd_out = np.zeros(n_steps)
    mz_avail_out = np.zeros(n_steps)
    mz_deficit_out = np.zeros(n_steps)
    wind_y_out = np.zeros(n_steps)
    state_labels: list[str] = []
    early_decel_out = np.zeros(n_steps, dtype=bool)

    def derivatives(
        s_vec: np.ndarray,
        t_now: float,
        delta_now: float,
        t_mot_now: np.ndarray,
        fz_now: np.ndarray,
        wind_now: float,
    ) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        vx_s, vy_s, r_s, _, _, psi_s = s_vec[:6]
        omega_s = s_vec[6:10]

        fault_prog = 0.0
        if t_now >= cfg.fault_time:
            fault_prog = float(1.0 - np.exp(-(t_now - cfg.fault_time) / max(cfg.fault_burst_tau, 1e-4)))

        fx_t, fy_t, fx_b, fy_b, kap, alp = compute_tire_forces(
            vx_s, vy_s, r_s, delta_now, omega_s, fz_now, cfg.mu, fault_prog, cfg
        )
        fx_a, fy_a, mz_a, _ = compute_aero_forces(vx_s, vy_s, psi_s, wind_now, vp)

        # Baseline rolling resistance on healthy wheels
        f_roll = vp.c_roll * fz_now * np.tanh(vx_s / 1.0)
        fx_sum = float(np.sum(fx_b) - np.sum(f_roll) + fx_a)
        fy_sum = float(np.sum(fy_b) + fy_a)
        mz_sum = float(np.sum(wx * fy_b - wy * fx_b) + mz_a)

        ax_body = fx_sum / vp.mass
        ay_body = fy_sum / vp.mass

        dvx = ax_body + r_s * vy_s
        dvy = ay_body - r_s * vx_s
        dr = mz_sum / vp.iz
        dX = vx_s * np.cos(psi_s) - vy_s * np.sin(psi_s)
        dY = vx_s * np.sin(psi_s) + vy_s * np.cos(psi_s)
        dpsi = r_s

        # Wheel rotational dynamics (failed half-shaft carries zero motor torque)
        t_eff = t_mot_now.copy()
        if t_now >= cfg.fault_time:
            t_eff[cfg.fault_wheel] = 0.0
        b_wheel = 0.12
        domega = (t_eff - vp.rw * fx_t - b_wheel * omega_s) / vp.jw
        if t_now >= cfg.fault_time:
            # Blown carcass drag opposes wheel spin
            domega[cfg.fault_wheel] = (-vp.rw * abs(fx_t[cfg.fault_wheel]) * np.sign(omega_s[cfg.fault_wheel]) - 2.5 * omega_s[cfg.fault_wheel]) / vp.jw

        ds = np.empty(10, dtype=float)
        ds[0] = dvx
        ds[1] = dvy
        ds[2] = dr
        ds[3] = dX
        ds[4] = dY
        ds[5] = dpsi
        ds[6:10] = domega
        return ds, ax_body, ay_body, fx_t, fy_t, kap, alp

    for i in range(n_steps):
        t_now = float(t_arr[i])
        vx, vy, r, x_p, y_p, psi = state[:6]
        omega = state[6:10]
        wind_now = crosswind_profile(t_now, cfg)

        fault_occurred = t_now >= cfg.fault_time
        fault_detected = t_now >= (cfg.fault_time + cp.fault_detect_delay)
        fault_prog = (
            float(1.0 - np.exp(-(t_now - cfg.fault_time) / max(cfg.fault_burst_tau, 1e-4)))
            if fault_occurred
            else 0.0
        )

        # Aero & normal loads
        fx_a, fy_a, mz_a, f_down = compute_aero_forces(vx, vy, psi, wind_now, vp)
        fz = compute_normal_loads(ax_filt, ay_filt, f_down, vp)

        # Evaluate instantaneous tire forces for logging & controller feedback
        fx_t, fy_t, fx_b, fy_b, kap, alp = compute_tire_forces(
            vx, vy, r, delta_actual, omega, fz, cfg.mu, fault_prog, cfg
        )

        # Friction-circle utilization per wheel: rho_j = sqrt(Fx^2 + Fy^2) / (mu * Fz)
        f_lim_phys = np.maximum(cfg.mu * fz, 1.0)
        f_mag = np.hypot(fx_t, fy_t)
        rho = f_mag / f_lim_phys

        active_mask = np.ones(4, dtype=bool)
        if fault_detected:
            active_mask[cfg.fault_wheel] = False

        healthy_rho = rho[active_mask]
        res_margin = float(np.mean(np.maximum(0.0, 1.0 - healthy_rho)))

        # Human driver lane-keeping steering (using delayed visual/vestibular state)
        y_del = y_hist[hist_idx]
        psi_del = psi_hist[hist_idx]
        r_del = r_hist[hist_idx]
        y_hist[hist_idx] = y_p
        psi_hist[hist_idx] = psi
        r_hist[hist_idx] = r
        hist_idx = (hist_idx + 1) % delay_steps

        delta_cmd_driver = delta_trim - dp.kp_y * y_del - dp.kp_psi * psi_del - dp.kd_r * r_del
        delta_cmd_driver = float(np.clip(delta_cmd_driver, -dp.max_steer, dp.max_steer))
        max_step = dp.max_steer_rate * dt
        delta_driver += float(np.clip(delta_cmd_driver - delta_driver, -max_step, max_step))

        # Mechanical positive scrub-radius rack kick upon FR tire blowout
        delta_kick = 0.0
        if fault_occurred:
            dt_f = t_now - cfg.fault_time
            delta_kick = cfg.fault_steer_kick_rad * (1.0 - np.exp(-dt_f / 0.02)) * np.exp(
                -dt_f / max(cfg.fault_steer_kick_decay, 1e-3)
            )
        delta_target = float(np.clip(delta_driver + delta_kick, -dp.max_steer, dp.max_steer))
        delta_actual += (delta_target - delta_actual) * (dt / max(dp.tau_steer, dt))

        # Compute Zero-Ring 1.0 (1000 Hz) or Baseline motor torque commands
        beta = float(np.arctan2(vy, max(vx, 1.0)))
        ydot_global = vx * np.sin(psi) + vy * np.cos(psi)
        f_cruise_eq = -fx_a + vp.c_roll * float(np.sum(fz))

        mz_cmd = 0.0
        mz_avail = 0.0
        mz_deficit = 0.0
        t_mot_cmd = np.zeros(4, dtype=float)

        if cp.enabled:
            # Update yaw disturbance observer (DOB)
            r_dot_est = (r - r_prev) / dt
            mz_known = float(np.sum(wx * fy_b - wy * fx_b))
            # Compare observed yaw acceleration with known healthy-wheel torque effect
            mz_ext_inst = vp.iz * r_dot_est - float(np.sum(-wy[active_mask] * fx_b[active_mask]))
            mz_dob_est += (mz_ext_inst - mz_dob_est) * (dt / max(cp.tau_dob, dt))

            if fault_detected and active_state == BoundaryState.NOMINAL:
                active_state = BoundaryState.FAULT_ISOLATED_3WD

            # High-level corrective yaw moment command
            if boundary_alarm_triggered:
                # In EARLY_DECEL_REQUEST mode: prioritize yaw-rate & sideslip stability
                # during controlled deceleration rather than futile lane fighting on ice.
                mz_fb = -cp.k_r * r - 0.5 * cp.k_psi * psi - cp.k_beta * beta
                mz_cmd = float(np.clip(mz_fb - 0.50 * mz_dob_est, -cp.mz_cmd_max, cp.mz_cmd_max))
            elif fault_detected or abs(r) > 0.002 or abs(y_p) > 0.02:
                y_err_sat = float(np.clip(y_p, -2.0, 2.0))
                mz_fb = (
                    -cp.k_r * r
                    - cp.k_psi * psi
                    - cp.k_beta * beta
                    - cp.k_y * y_err_sat
                    - cp.k_ydot * ydot_global
                )
                mz_cmd = float(np.clip(mz_fb - 0.65 * mz_dob_est, -cp.mz_cmd_max, cp.mz_cmd_max))
            else:
                mz_cmd = 0.0

            # Longitudinal force target: hold speed until boundary supervisor requests early decel
            if boundary_alarm_triggered:
                ax_req = -cp.early_decel_mu_frac * cfg.mu * GRAVITY
                fx_cmd = vp.mass * ax_req - fx_a
            else:
                # Slight speed holding around v0 (no aggressive acceleration after fault)
                fx_cmd = f_cruise_eq if not fault_detected else 0.0

            # Per-wheel available longitudinal force inside combined-slip friction circle
            f_budget_sq = (cp.alloc_margin * cfg.mu * fz) ** 2 - fy_t ** 2
            fx_lim_fc = np.sqrt(np.maximum(0.0, f_budget_sq))
            fx_lim = np.minimum(fx_lim_fc, vp.t_motor_max / vp.rw)
            if fault_detected:
                fx_lim[cfg.fault_wheel] = 0.0

            fx_alloc, mz_avail = allocate_three_wheel_torques(
                mz_cmd=mz_cmd,
                fx_cmd=fx_cmd,
                fx_lim=fx_lim,
                active_mask=active_mask,
                wy=wy,
                ctrl=cp,
            )
            mz_deficit = max(0.0, abs(mz_cmd) - mz_avail)

            # Convert allocated longitudinal forces to wheel-side motor torques + 1000 Hz slip guard
            for w_idx in range(4):
                if not active_mask[w_idx]:
                    t_mot_cmd[w_idx] = 0.0
                    continue
                t_raw = vp.rw * fx_alloc[w_idx]
                # Slip-ratio guard keeps healthy tire inside Pacejka linear/peak region
                k_lim = cp.slip_guard_start * vp.kappa_peak
                if kap[w_idx] > k_lim:
                    t_raw -= cp.slip_guard_gain * (kap[w_idx] - k_lim)
                elif kap[w_idx] < -k_lim:
                    t_raw += cp.slip_guard_gain * (-k_lim - kap[w_idx])
                t_mot_cmd[w_idx] = float(np.clip(t_raw, -vp.t_motor_max, vp.t_motor_max))

            # Friction-circle saturation supervisor (Professor Lin (林教授), '*')
            # Check physical saturation on remaining healthy wheels
            n_sat = int(np.sum(healthy_rho >= cp.sat_rho_thresh))
            peak_healthy_rho = float(np.max(healthy_rho)) if len(healthy_rho) > 0 else 0.0
            is_saturated_now = (
                (peak_healthy_rho >= cp.sat_rho_thresh and res_margin <= cp.sat_margin_thresh)
                or (n_sat >= 2 and mz_deficit >= cp.sat_deficit_thresh)
                or (mz_deficit >= 2.0 * cp.sat_deficit_thresh and peak_healthy_rho >= 0.88)
            )
            if is_saturated_now:
                sat_timer += dt
            else:
                sat_timer = max(0.0, sat_timer - 0.5 * dt)

            if not boundary_alarm_triggered and sat_timer >= cp.sat_hold_time:
                boundary_alarm_triggered = True
                boundary_alarm_time = t_now
                active_state = BoundaryState.FRICTION_CIRCLE_SATURATED
        else:
            # Baseline (No Zero-Ring): open symmetric cruise torque before fault,
            # coasting/zero differential assist after fault (driver relies solely on steering).
            if not fault_occurred:
                t_mot_cmd[:] = np.clip(f_cruise_eq * vp.rw / 4.0, -vp.t_motor_max, vp.t_motor_max)
            else:
                t_mot_cmd[:] = 0.0
            mz_avail = float(
                np.sum(np.abs(wy[active_mask]) * np.sqrt(np.maximum(0.0, (cfg.mu * fz[active_mask]) ** 2 - fy_t[active_mask] ** 2)))
            )

        # Log current step
        vx_out[i] = vx
        vy_out[i] = vy
        r_out[i] = r
        x_out[i] = x_p
        y_out[i] = y_p
        psi_out[i] = psi
        beta_out[i] = beta
        delta_out[i] = delta_actual
        omega_out[i] = omega
        fz_out[i] = fz
        fx_tire_out[i] = fx_t
        fy_tire_out[i] = fy_t
        t_motor_out[i] = t_motor_act
        if fault_occurred:
            t_motor_out[i, cfg.fault_wheel] = 0.0  # effective torque at the disconnected shaft
        kappa_out[i] = kap
        alpha_out[i] = alp
        rho_out[i] = rho
        res_margin_out[i] = res_margin
        mz_cmd_out[i] = mz_cmd
        mz_avail_out[i] = mz_avail
        mz_deficit_out[i] = mz_deficit
        wind_y_out[i] = wind_now
        state_labels.append(active_state.value)
        early_decel_out[i] = boundary_alarm_triggered

        r_prev = r

        # Integrate 1 ms step using sub-stepped RK4
        if i < n_steps - 1:
            t_motor_act = t_motor_act + (t_mot_cmd - t_motor_act) * (dt / max(vp.tau_motor, dt))
            if fault_occurred:
                t_motor_act[cfg.fault_wheel] = 0.0

            s_cur = state.copy()
            ax_step = ax_filt
            ay_step = ay_filt
            for sub in range(cfg.n_substeps):
                t_s = t_now + sub * dt_sub
                k1, ax1, ay1, _, _, _, _ = derivatives(s_cur, t_s, delta_actual, t_motor_act, fz, wind_now)
                k2, _, _, _, _, _, _ = derivatives(
                    s_cur + 0.5 * dt_sub * k1, t_s + 0.5 * dt_sub, delta_actual, t_motor_act, fz, wind_now
                )
                k3, _, _, _, _, _, _ = derivatives(
                    s_cur + 0.5 * dt_sub * k2, t_s + 0.5 * dt_sub, delta_actual, t_motor_act, fz, wind_now
                )
                k4, _, _, _, _, _, _ = derivatives(
                    s_cur + dt_sub * k3, t_s + dt_sub, delta_actual, t_motor_act, fz, wind_now
                )
                s_cur = s_cur + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                # Keep forward velocity & wheel speeds physically non-negative during decel
                s_cur[0] = max(s_cur[0], 0.5)
                s_cur[6:10] = np.maximum(s_cur[6:10], 0.0)
                ax_step, ay_step = ax1, ay1

            state = s_cur
            alpha_lt = dt / max(vp.tau_load_transfer, dt)
            ax_filt += alpha_lt * (ax_step - ax_filt)
            ay_filt += alpha_lt * (ay_step - ay_filt)

    # Summary metrics
    healthy_cols = [idx for idx in range(4) if idx != cfg.fault_wheel]
    post_fault = t_arr >= cfg.fault_time
    max_abs_y = float(np.max(np.abs(y_out)))
    final_abs_y = float(np.abs(y_out[-1]))
    max_abs_yaw_rate = float(np.max(np.abs(r_out)))
    max_abs_beta_deg = float(np.rad2deg(np.max(np.abs(beta_out))))
    lane_departed = bool(max_abs_y > cfg.lane_half_width)
    if np.any(post_fault):
        max_healthy_rho = float(np.max(rho_out[post_fault][:, healthy_cols]))
        # Evaluate against the physical fault instant, including the detection lag.
        # The controller above still uses only information observable at each step.
        res_margin_out[post_fault] = 1 - rho_out[post_fault][:, healthy_cols].mean(axis=1)
        min_residual_margin = float(np.min(res_margin_out[post_fault]))
    else:
        max_healthy_rho = 0.0
        min_residual_margin = 1.0
    max_friction_violation = float(np.max(np.hypot(fx_tire_out, fy_tire_out) - cfg.mu * fz_out))
    final_speed_kph = float(vx_out[-1] * 3.6)

    return SimulationResult(
        scenario_name=cfg.name,
        t=t_arr,
        vx=vx_out,
        vy=vy_out,
        r=r_out,
        x_pos=x_out,
        y_pos=y_out,
        psi=psi_out,
        beta=beta_out,
        delta=delta_out,
        omega=omega_out,
        fz=fz_out,
        fx_tire=fx_tire_out,
        fy_tire=fy_tire_out,
        t_motor=t_motor_out,
        kappa=kappa_out,
        alpha=alpha_out,
        rho=rho_out,
        residual_margin=res_margin_out,
        mz_cmd=mz_cmd_out,
        mz_avail=mz_avail_out,
        mz_deficit=mz_deficit_out,
        wind_y=wind_y_out,
        boundary_state=state_labels,
        early_decel_active=early_decel_out,
        max_abs_y=max_abs_y,
        final_abs_y=final_abs_y,
        max_abs_yaw_rate=max_abs_yaw_rate,
        max_abs_beta_deg=max_abs_beta_deg,
        lane_departed=lane_departed,
        max_healthy_rho=max_healthy_rho,
        min_residual_margin=min_residual_margin,
        max_friction_violation=max_friction_violation,
        boundary_alarm_triggered=boundary_alarm_triggered,
        boundary_alarm_time=boundary_alarm_time,
        boundary_alarm_label=(
            BoundaryState.FRICTION_CIRCLE_SATURATED.value
            if boundary_alarm_triggered
            else (BoundaryState.FAULT_ISOLATED_3WD.value if cp.enabled else "NO_ZERO_RING_BASELINE")
        ),
        final_speed_kph=final_speed_kph,
    )


def make_jiading_160kph_scenario(zero_ring_enabled: bool = True) -> ScenarioConfig:
    """Chapter 87 Jiading wet oil-film + crushed ice benchmark (160 km/h, mu=0.32).

    At t = 0.5 s, the front-right (FR) half-shaft/tire suffers catastrophic failure.
    With Zero-Ring 1.0 enabled, 1000 Hz 3-wheel torque vectoring stabilizes yaw
    within physical friction-circle margins and holds lateral deviation ~0.18 m.
    Without Zero-Ring 1.0, conventional delayed human counter-steer departs the lane.
    """
    return ScenarioConfig(
        name="Jiading 160 km/h (Zero-Ring 1.0)" if zero_ring_enabled else "Jiading 160 km/h (No Zero-Ring Baseline)",
        v0_kph=160.0,
        mu=0.32,
        duration=4.5,
        dt=0.001,
        fault_time=0.5,
        fault_wheel=1,
        fault_burst_tau=0.015,
        fault_drag_mu_ratio=0.92,
        fault_lat_mu_ratio=0.08,
        fault_steer_kick_rad=-0.016,
        fault_steer_kick_decay=0.35,
        lane_half_width=1.75,
        crosswind_base_mps=-3.5,
        crosswind_gust_mps=0.0,
        controller=ZeroRingControllerParams(enabled=zero_ring_enabled),
    )


def make_finland_140kph_scenario() -> ScenarioConfig:
    """Chapter 80 Finland beyond-boundary stress test (140 km/h, ultra-low mu + gale).

    Polished black ice (mu=0.14) combined with a strong lateral crosswind gust and
    FR corner failure exhaust the available moment before all three tires reach
    unit utilization. The supervisor triggers:
        FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST
    following the '*' annotation by Professor Lin (林教授).
    """
    return ScenarioConfig(
        name="Finland 140 km/h Over-Limit Stress Test (Zero-Ring 1.0)",
        v0_kph=140.0,
        mu=0.14,
        duration=4.5,
        dt=0.001,
        fault_time=0.5,
        fault_wheel=1,
        fault_burst_tau=0.015,
        fault_drag_mu_ratio=0.92,
        fault_lat_mu_ratio=0.08,
        fault_steer_kick_rad=-0.018,
        fault_steer_kick_decay=0.35,
        lane_half_width=1.75,
        crosswind_base_mps=-5.0,
        crosswind_gust_mps=-15.5,
        crosswind_gust_start=0.35,
        crosswind_gust_ramp=0.45,
        controller=ZeroRingControllerParams(enabled=True),
    )
