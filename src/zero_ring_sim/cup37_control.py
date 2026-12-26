"""Cup #37 thin-wall paper cup 5-finger sEMG bionic hand impedance-control simulator.

Jingxing Zero-Point Racing (#77) | ZERO-POINT (《零点》) Open Simulation Archive
Official Homepage: https://zp77book.github.io/

Reproduces Volume IV, where Lin Yue (林越) lifts Cup #37 (37 号薄壁纸杯) filled
9/10 with warm water using a five-finger surface-EMG (sEMG) bionic prosthetic hand.

Physical Subsystems Modeled:
    1. Stochastic surface EMG (sEMG) generator (band-limited MUAP carrier +
       50 Hz powerline hum + electrode noise + motion artifact) and causal real-time
       signal conditioning (IIR notch + 4th-order Butterworth bandpass + rectification
       + low-pass envelope extraction).
    2. Nonlinear thin-wall cylindrical paper cup elasticity with moisture-softened
       local shell buckling threshold (F_buckle) and dynamic anti-slip lower bound
       (F_slip_min) during vertical lift acceleration.
    3. Forearm & shoulder micro-disturbances (4.8 Hz & 7.3 Hz physiological tremor +
       transient shoulder posture micro-jolts + lateral wrist sway).
    4. Five-finger synergy load-sharing (thumb opposition vs. index/middle/ring/pinky)
       with 1000 Hz admittance-impedance closed-loop force control.
    5. Free-surface fundamental sloshing mode + volume-conserving wall-squeeze water
       level rise against the 9.0 mm (9/10 full) rim freeboard.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from ._backend import BackendName, rust_core, use_rust

GRAVITY: float = 9.81
FINGER_NAMES: tuple[str, str, str, str, str] = ("Thumb", "Index", "Middle", "Ring", "Pinky")
# Opposing-thumb equilibrium: Thumb = 1.0 * F_n, sum(4 fingers) = 1.0 * F_n
FINGER_LOAD_SHARES: np.ndarray = np.array([1.00, 0.35, 0.30, 0.20, 0.15], dtype=float)
MAX_CUP37_STEPS: int = 5_000_000
MIN_CUP37_FS: float = 800.0
MAX_CUP37_FS: float = 100_000.0


def _is_finite_float(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return bool(np.isfinite(float(val)))


def _validate_cup37_params(p: Cup37Parameters) -> int:
    if isinstance(p.seed, bool) or not isinstance(p.seed, (int, np.integer)):
        raise ValueError("seed must be an integer in [0, 2^64 - 1]")
    seed_i = int(p.seed)
    if seed_i < 0 or seed_i > 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError("seed must be an integer in [0, 2^64 - 1]")

    float_vals = (
        p.duration,
        p.fs,
        p.cup_mass,
        p.water_mass,
        p.cup_height,
        p.fill_ratio,
        p.cup_radius,
        p.mu_finger,
        p.f_buckle,
        p.delta_crit,
        p.c_cup,
        p.post_buckle_stiff_ratio,
        p.t_contact_start,
        p.t_ramp_end,
        p.t_lift_start,
        p.t_lift_end,
        p.lift_height,
        p.f_target,
        p.tremor_amp_m,
        p.tremor_f1_hz,
        p.tremor_f2_hz,
        p.jolt1_time,
        p.jolt1_amp_m,
        p.jolt2_time,
        p.jolt2_amp_m,
        p.wrist_sway_acc_amp,
        p.sensor_noise_std,
        p.tau_sensor,
        p.tau_actuator,
        p.max_finger_vel,
        p.m_d,
        p.b_d,
        p.k_d,
        p.kp_force,
        p.ki_force,
        p.kd_force,
        p.slosh_zeta,
        p.squeeze_level_gain,
        p.wall_slosh_coupling,
    )
    if not all(_is_finite_float(v) for v in float_vals):
        raise ValueError("Cup37Parameters contains non-finite numeric parameter")
    if p.fs <= MIN_CUP37_FS or p.fs > MAX_CUP37_FS:
        raise ValueError("fs must be in (800.0, 100_000.0] Hz to satisfy 20-400 Hz sEMG Nyquist band")
    if p.duration <= 0.0:
        raise ValueError("duration must be positive")
    steps = round(float(p.duration) * float(p.fs))
    if steps < 2 or steps > MAX_CUP37_STEPS:
        raise ValueError(f"duration * fs sample count must be in [2, {MAX_CUP37_STEPS}]")
    if (
        p.cup_mass < 0.0
        or p.water_mass < 0.0
        or p.total_mass <= 0.0
        or p.cup_height <= 0.0
        or not (0.0 <= p.fill_ratio <= 1.0)
        or p.cup_radius <= 0.0
        or p.mu_finger <= 0.0
        or p.f_buckle <= 0.0
        or p.delta_crit <= 0.0
        or p.c_cup < 0.0
        or p.post_buckle_stiff_ratio < 0.0
    ):
        raise ValueError("Cup37Parameters cup geometry, mass, or buckling bounds violated")
    if (
        p.t_contact_start < 0.0
        or p.t_ramp_end <= p.t_contact_start
        or p.t_lift_start < 0.0
        or p.t_lift_start >= p.duration
        or p.t_lift_end <= p.t_lift_start
    ):
        raise ValueError("Cup37Parameters timeline ordering violated")
    if (
        p.f_target <= 0.0
        or p.tremor_f1_hz < 0.0
        or p.tremor_f2_hz < 0.0
        or p.sensor_noise_std < 0.0
        or p.tau_sensor < 0.0
        or p.tau_actuator < 0.0
        or p.max_finger_vel < 0.0
        or p.m_d <= 0.0
        or p.b_d < 0.0
        or p.k_d < 0.0
        or p.slosh_zeta < 0.0
        or p.squeeze_level_gain < 0.0
    ):
        raise ValueError("Cup37Parameters controller, sensor, or slosh parameters out of bounds")
    return int(steps) + 1


def _cup37_params_payload(p: Cup37Parameters) -> dict[str, float | int]:
    return {
        "duration": float(p.duration),
        "fs": float(p.fs),
        "seed": int(p.seed),
        "cup_mass": float(p.cup_mass),
        "water_mass": float(p.water_mass),
        "cup_height": float(p.cup_height),
        "fill_ratio": float(p.fill_ratio),
        "cup_radius": float(p.cup_radius),
        "mu_finger": float(p.mu_finger),
        "f_buckle": float(p.f_buckle),
        "delta_crit": float(p.delta_crit),
        "c_cup": float(p.c_cup),
        "post_buckle_stiff_ratio": float(p.post_buckle_stiff_ratio),
        "t_contact_start": float(p.t_contact_start),
        "t_ramp_end": float(p.t_ramp_end),
        "t_lift_start": float(p.t_lift_start),
        "t_lift_end": float(p.t_lift_end),
        "lift_height": float(p.lift_height),
        "f_target": float(p.f_target),
        "tremor_amp_m": float(p.tremor_amp_m),
        "tremor_f1_hz": float(p.tremor_f1_hz),
        "tremor_f2_hz": float(p.tremor_f2_hz),
        "jolt1_time": float(p.jolt1_time),
        "jolt1_amp_m": float(p.jolt1_amp_m),
        "jolt2_time": float(p.jolt2_time),
        "jolt2_amp_m": float(p.jolt2_amp_m),
        "wrist_sway_acc_amp": float(p.wrist_sway_acc_amp),
        "sensor_noise_std": float(p.sensor_noise_std),
        "tau_sensor": float(p.tau_sensor),
        "tau_actuator": float(p.tau_actuator),
        "max_finger_vel": float(p.max_finger_vel),
        "m_d": float(p.m_d),
        "b_d": float(p.b_d),
        "k_d": float(p.k_d),
        "kp_force": float(p.kp_force),
        "ki_force": float(p.ki_force),
        "kd_force": float(p.kd_force),
        "slosh_zeta": float(p.slosh_zeta),
        "squeeze_level_gain": float(p.squeeze_level_gain),
        "wall_slosh_coupling": float(p.wall_slosh_coupling),
    }


@dataclass(frozen=True)
class Cup37Parameters:
    """Biomechanical, cup-shell, fluid-slosh, and controller parameters for Cup #37."""

    # Simulation timing
    duration: float = 6.0             # Total grasp-lift-hold duration [s]
    fs: float = 1000.0                # DSP & force control frequency [Hz]
    seed: int = 77                    # Deterministic RNG seed (#77)

    # Cup #37 geometry & 9/10 warm water payload
    cup_mass: float = 0.005           # Empty thin-wall paper cup [kg]
    water_mass: float = 0.225         # 225 mL warm water (9/10 of 250 mL) [kg]
    cup_height: float = 0.090         # Cup height H [m]
    fill_ratio: float = 0.90          # Nine-tenths full (freeboard = 9.0 mm)
    cup_radius: float = 0.036         # Mean grip-zone radius R_c [m]
    mu_finger: float = 0.58           # Silicone pad vs. warm paper friction [-]

    # Thin-wall paper cup nonlinear elastic shell & buckling limit
    f_buckle: float = 2.78            # Critical local buckling / crush force [N]
    delta_crit: float = 0.00255       # Critical wall indentation at buckling [m] (2.55 mm)
    c_cup: float = 12.0               # Viscoelastic wall damping [N*s/m]
    post_buckle_stiff_ratio: float = 0.14  # Collapsed stiffness ratio after creasing

    # Grasp, lift & forearm/shoulder disturbance timeline
    t_contact_start: float = 0.35     # Fingers touch cup wall [s]
    t_ramp_end: float = 1.15          # Target grip force reached [s]
    t_lift_start: float = 1.30        # Vertical lift begins [s]
    t_lift_end: float = 2.40          # Vertical lift finishes (0.14 m height) [s]
    lift_height: float = 0.14         # Lift displacement [m]
    f_target: float = 2.42            # Nominal safe clamping setpoint [N]

    # Forearm / shoulder micro-disturbances
    tremor_amp_m: float = 0.00024     # Residual-limb socket tremor amplitude [m] (0.24 mm)
    tremor_f1_hz: float = 4.8         # Primary physiological tremor frequency [Hz]
    tremor_f2_hz: float = 7.3         # Secondary tremor harmonic [Hz]
    jolt1_time: float = 3.20          # First shoulder micro-jolt timestamp [s]
    jolt1_amp_m: float = 0.00032      # Micro-jolt displacement impulse [m] (0.32 mm)
    jolt2_time: float = 4.65          # Second forearm fatigue twitch [s]
    jolt2_amp_m: float = -0.00028     # Micro-jolt displacement impulse [m] (-0.28 mm)
    wrist_sway_acc_amp: float = 0.11  # Lateral wrist sway acceleration [m/s^2]

    # Tactile sensor & tendon actuator dynamics
    sensor_noise_std: float = 0.004   # Fingertip force sensor RMS noise [N]
    tau_sensor: float = 0.002         # Sensor + conditioning lag [s]
    tau_actuator: float = 0.004       # Coreless DC micro-motor tendon lag [s]
    max_finger_vel: float = 0.065     # Tendon velocity saturation [m/s]

    # Admittance-impedance closed-loop parameters (1000 Hz)
    m_d: float = 0.008                # Virtual admittance inertia [kg]
    b_d: float = 6.0                  # Virtual admittance damping [N*s/m]
    k_d: float = 3.5                  # Gentle virtual centering stiffness [N/m]
    kp_force: float = 1.50            # Direct impedance force error gain [-]
    ki_force: float = 90.0            # Integral force tracking gain [1/s]
    kd_force: float = 0.002           # Derivative force lead damping gain [s]

    # Water sloshing & squeeze-rise coupling
    slosh_zeta: float = 0.045         # Fundamental slosh damping ratio [-]
    squeeze_level_gain: float = 1.35  # Water rise per unit radial indentation [m/m]
    wall_slosh_coupling: float = 0.45 # Impulsive indentation-to-slosh coupling [-]

    @property
    def total_mass(self) -> float:
        return self.cup_mass + self.water_mass

    @property
    def freeboard_m(self) -> float:
        return self.cup_height * (1.0 - self.fill_ratio)

    @property
    def k1_shell(self) -> float:
        """Linear shell stiffness coefficient k1 in F = k1*d - k3*d^3 peaking at (delta_crit, f_buckle)."""
        return 1.5 * self.f_buckle / self.delta_crit

    @property
    def k3_shell(self) -> float:
        """Cubic geometric softening coefficient k3 in F = k1*d - k3*d^3."""
        return self.k1_shell / (3.0 * self.delta_crit ** 2)


@dataclass
class Cup37Result:
    """Time-series trajectories and strict pass/fail metrics for Cup #37."""

    mode_name: str
    closed_loop: bool
    t: np.ndarray
    semg_raw: np.ndarray
    semg_env: np.ndarray
    f_ref: np.ndarray
    f_contact: np.ndarray
    f_meas: np.ndarray
    f_fingers: np.ndarray            # (N, 5) individual finger normal forces
    f_slip_min: np.ndarray
    f_buckle_limit: np.ndarray
    delta_wall_mm: np.ndarray
    arm_disturbance_mm: np.ndarray
    lift_z_m: np.ndarray
    lift_az_mps2: np.ndarray
    water_rise_mm: np.ndarray       # Unconstrained equivalent, including after first overflow
    slosh_mm: np.ndarray
    freeboard_mm: float

    # Key verification metrics (evaluated over active hold & lift steady window t >= t_lift_start)
    steady_force_mean: float
    steady_force_p2p: float          # Peak-to-peak contact force fluctuation [N]
    steady_force_max_err: float      # Max |F_contact - F_ref| [N]
    steady_force_rms_err: float      # RMS(F_contact - F_ref) [N]
    max_contact_force: float
    min_hold_force: float
    min_margin_to_buckle: float
    min_margin_to_slip: float
    steady_indentation_mm: float
    max_indentation_mm: float
    max_water_rise_mm: float
    buckled: bool
    slipped: bool
    spilled: bool

    @property
    def theoretical_unconstrained_water_rise_mm(self) -> float:
        """Peak squeeze + slosh without draining liquid after rim crossing.

        The trajectory after the first overflow indicates a failure margin. It
        cannot predict the retained water level or the volume actually spilled.
        """
        return self.max_water_rise_mm

    @property
    def rim_height_mm(self) -> float:
        """Rim height relative to the initial water surface (freeboard)."""
        return self.freeboard_mm


@dataclass(frozen=True)
class Cup37SignalProbe:
    """Independent reference-electrode crosstalk experiment on the same MUAP trace."""

    t: np.ndarray
    baseline_uv: np.ndarray
    injected_uv: np.ndarray
    corrected_uv: np.ndarray
    fast_filter_delay_ms: float
    envelope_delay_ms: float

    def metrics(self) -> dict[str, float]:
        """Peak suppression includes the noise added by the reference channel."""
        peak = float(np.max(np.abs(self.injected_uv)))
        residual = float(np.max(np.abs(self.corrected_uv - self.baseline_uv)))
        if not (np.isfinite(peak) and peak > 0.0 and np.isfinite(residual)):
            raise ValueError("Signal probe metrics require finite positive injected peak")
        return {
            "injected_peak_uv": peak,
            "residual_peak_uv": residual,
            "attenuation_db": float(20 * np.log10(peak / max(residual, 1e-12))),
            "fast_filter_delay_ms": self.fast_filter_delay_ms,
            "envelope_delay_ms": self.envelope_delay_ms,
        }


def _fast_filter(samples: np.ndarray, fs: float) -> np.ndarray:
    """Causal acquisition channel upstream of rectification."""
    notch = signal.iirnotch(50.0, Q=30.0, fs=fs)
    band = signal.butter(4, [20.0, 400.0], btype="band", fs=fs)
    return signal.lfilter(*band, signal.lfilter(*notch, samples))


def _envelope(samples: np.ndarray, fs: float) -> np.ndarray:
    rectified = np.abs(_fast_filter(samples, fs)) / np.sqrt(2.0 / np.pi)
    low_pass = signal.butter(2, 4.0, fs=fs)
    return np.maximum(0.0, signal.lfilter(*low_pass, rectified))


def _generate_and_filter_semg(
    t: np.ndarray, p: Cup37Parameters, rng: np.random.Generator, override_uv: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic noisy forearm sEMG and apply causal real-time filtering.

    Returns
    -------
    intent_true : smooth normalized neuromuscular activation in [0, 1]
    semg_raw    : noisy surface EMG voltage signal (normalized mV scale)
    semg_env    : causally conditioned envelope in [0, ~1.2]
    """
    n = len(t)
    fs = p.fs

    # Smooth C2 neuromuscular activation profile from Lin Yue's residual forearm
    intent_true = np.zeros(n, dtype=float)
    mask_ramp = (t >= p.t_contact_start) & (t < p.t_ramp_end)
    s = (t[mask_ramp] - p.t_contact_start) / (p.t_ramp_end - p.t_contact_start)
    # Quintic minimum-jerk ramp
    intent_true[mask_ramp] = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    intent_true[t >= p.t_ramp_end] = 1.0

    # Subtle natural muscular recruitment modulation during lift-off & fatigue twitch
    lift_mask = (t >= p.t_lift_start) & (t <= p.t_lift_end)
    s_lift = (t[lift_mask] - p.t_lift_start) / (p.t_lift_end - p.t_lift_start)
    intent_true[lift_mask] += 0.04 * np.sin(np.pi * s_lift)

    # Stochastic MUAP carrier: white noise bandpass-filtered to 25-320 Hz
    white = rng.normal(0.0, 1.0, size=n)
    b_carr, a_carr = signal.butter(4, [25.0 / (0.5 * fs), 320.0 / (0.5 * fs)], btype="band")
    carrier = signal.lfilter(b_carr, a_carr, white)
    carrier /= max(float(np.std(carrier)), 1e-6)

    # Multiplicative EMG signal + 50 Hz powerline hum + electrode baseline + motion artifact
    hum_50hz = 0.22 * np.sin(2.0 * np.pi * 50.0 * t + 0.4)
    baseline_noise = rng.normal(0.0, 0.045, size=n)
    motion_artifact = (
        0.16 * np.exp(-0.5 * ((t - p.jolt1_time) / 0.06) ** 2) * np.sin(2.0 * np.pi * 6.0 * t)
        - 0.14 * np.exp(-0.5 * ((t - p.jolt2_time) / 0.06) ** 2) * np.sin(2.0 * np.pi * 7.0 * t)
    )
    semg_raw = intent_true * carrier + hum_50hz + baseline_noise + motion_artifact

    # Always consume the same synthetic draw so replay leaves tactile noise unchanged.
    if override_uv is not None:
        semg_raw = np.asarray(override_uv, dtype=float) / 1000.0
        if semg_raw.shape != t.shape or not np.isfinite(semg_raw).all():
            raise ValueError("Expected one finite sEMG sample in microvolts per time step")
    return intent_true, semg_raw, _envelope(semg_raw, fs)


def run_cup37_signal_probe(
    params: Cup37Parameters | None = None, *, pulse_uv: float = 180.0, backend: BackendName = "auto"
) -> Cup37SignalProbe:
    """Calibrate a causal, three-tap reference canceller on an independent trial.

    One synthetic amplitude unit represents 1 mV. The shoulder reference is
    assumed to have no volitional forearm component. Both reference recordings
    have 1 μV RMS electronics noise. The simultaneous reference uses no lookahead.
    The fast-channel impulse energy centroid measures digital filtering only.
    """
    p = params if params is not None else Cup37Parameters()
    _validate_cup37_params(p)
    if not _is_finite_float(pulse_uv) or pulse_uv <= 0 or not 0 < p.jolt1_time < p.duration:
        raise ValueError("Use a finite positive pulse and an in-window shoulder jolt")
    if use_rust(backend):
        raw = rust_core.run_cup37_signal_probe_rs(int(p.seed), float(pulse_uv), _cup37_params_payload(p))
        return Cup37SignalProbe(
            t=np.asarray(raw["t"], dtype=float),
            baseline_uv=np.asarray(raw["baseline_uv"], dtype=float),
            injected_uv=np.asarray(raw["injected_uv"], dtype=float),
            corrected_uv=np.asarray(raw["corrected_uv"], dtype=float),
            fast_filter_delay_ms=float(raw["fast_filter_delay_ms"]),
            envelope_delay_ms=float(raw["envelope_delay_ms"]),
        )
    fs = p.fs
    t = np.linspace(0, p.duration, round(fs * p.duration) + 1)
    _, raw, _ = _generate_and_filter_semg(t, p, np.random.default_rng(p.seed))
    baseline = raw * 1000.0
    rng = np.random.default_rng([p.seed, 37])

    # Identify the leakage path from a separate shoulder-only calibration.
    # Truth is used for synthetic signal generation, never by the estimator.
    path = np.array([0.76, 0.22, 0.02])
    shoulder = rng.normal(0, 65.0, round(fs))
    measured = shoulder + rng.normal(size=shoulder.size)
    leakage = signal.lfilter(path, [1], shoulder) + rng.normal(size=shoulder.size)
    design = np.lib.stride_tricks.sliding_window_view(measured, path.size)[:, ::-1]
    taps = np.linalg.lstsq(design, leakage[path.size-1:], rcond=None)[0]

    pulse = np.exp(-0.5 * ((t - p.jolt1_time) / 0.0015) ** 2)
    pulse *= pulse_uv / signal.lfilter(path, [1], pulse).max()
    injected = signal.lfilter(path, [1], pulse)
    reference = pulse + rng.normal(size=t.size)
    corrected = baseline + injected - signal.lfilter(taps, [1], reference)

    impulse = signal.unit_impulse(round(3 * fs))
    energy = _fast_filter(impulse, fs) ** 2
    fast_ms = float(np.average(np.arange(energy.size), weights=energy) * 1000.0 / fs)
    _, delay = signal.group_delay(signal.butter(2, 4.0, fs=fs), w=[0.0], fs=fs)
    return Cup37SignalProbe(t, baseline, injected, corrected, fast_ms, float(delay[0] * 1000.0 / fs))


def _lift_kinematics(t: np.ndarray, p: Cup37Parameters) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimum-jerk vertical lift trajectory z(t), a_z(t) and forearm micro-disturbance."""
    n = len(t)
    z = np.zeros(n, dtype=float)
    az = np.zeros(n, dtype=float)

    T = p.t_lift_end - p.t_lift_start
    m_lift = (t >= p.t_lift_start) & (t <= p.t_lift_end)
    tau = (t[m_lift] - p.t_lift_start) / T
    # Minimum-jerk polynomial: z = H * (10*tau^3 - 15*tau^4 + 6*tau^5)
    z[m_lift] = p.lift_height * (10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5)
    az[m_lift] = (p.lift_height / (T**2)) * (60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3)
    z[t > p.t_lift_end] = p.lift_height

    # Physiological forearm/shoulder tremor active once arm begins lifting & holding
    tremor_env = 0.5 * (1.0 + np.tanh((t - p.t_lift_start) / 0.15))
    d_tremor = tremor_env * p.tremor_amp_m * (
        0.65 * np.sin(2.0 * np.pi * p.tremor_f1_hz * t + 0.3)
        + 0.35 * np.sin(2.0 * np.pi * p.tremor_f2_hz * t + 1.7)
    )
    # Two transient shoulder/forearm micro-jolts during sustained mid-air hold
    d_jolt1 = p.jolt1_amp_m * np.exp(-0.5 * ((t - p.jolt1_time) / 0.055) ** 2)
    d_jolt2 = p.jolt2_amp_m * np.exp(-0.5 * ((t - p.jolt2_time) / 0.060) ** 2)
    d_arm = d_tremor + d_jolt1 + d_jolt2

    # Coupled vertical tremor acceleration (tiny) added to lift acceleration
    az_tremor = tremor_env * 0.14 * np.sin(2.0 * np.pi * p.tremor_f1_hz * t)
    return z, az + az_tremor, d_arm


def _cup_wall_force(
    delta: float, ddelta_dt: float, buckled: bool, p: Cup37Parameters
) -> float:
    """Nonlinear thin-wall paper cup force-indentation law with crease collapse."""
    if delta <= 0.0:
        return 0.0
    if not buckled:
        d_clamped = min(delta, p.delta_crit)
        f_el = p.k1_shell * d_clamped - p.k3_shell * (d_clamped**3)
        return max(0.0, f_el + p.c_cup * ddelta_dt)
    # After local shell buckling, wall collapses into a softened creased fold
    k_post = p.post_buckle_stiff_ratio * p.k1_shell
    f_collapse = 0.55 * p.f_buckle + k_post * max(0.0, delta - p.delta_crit)
    return max(0.0, f_collapse + 0.4 * p.c_cup * ddelta_dt)


def simulate_cup37(
    closed_loop: bool = True,
    params: Cup37Parameters | None = None,
    *,
    semg_uv: np.ndarray | None = None,
    backend: BackendName = "auto",
) -> Cup37Result:
    """Run Cup #37 5-finger sEMG bionic hand grasp-lift-hold simulation.

    Parameters
    ----------
    closed_loop : bool
        If True, enables 1000 Hz tactile-force admittance/impedance closed-loop
        regulation + safety corridor clamping.
        If False, runs an open-loop proportional sEMG baseline (no force feedback),
        demonstrating why sEMG ripple + forearm tremor crush the thin paper cup.
    semg_uv : optional array
        Replay one sample per control step in μV, e.g. a corrected crosstalk trial.
    backend : {'auto', 'rust', 'python'}
        Select native Rust (`_rust_core`) or pure-Python reference engine.
    """
    p = params if params is not None else Cup37Parameters()
    n = _validate_cup37_params(p)
    if semg_uv is not None:
        arr_ov = np.asarray(semg_uv, dtype=float)
        if arr_ov.shape != (n,) or not np.isfinite(arr_ov).all():
            raise ValueError("Expected one finite sEMG sample in microvolts per time step")
        ov_list = arr_ov.tolist()
    else:
        ov_list = None
    if use_rust(backend):
        raw = rust_core.simulate_cup37_rs(bool(closed_loop), int(p.seed), ov_list, _cup37_params_payload(p))
        return Cup37Result(
            mode_name=str(raw["mode_name"]),
            closed_loop=bool(raw["closed_loop"]),
            t=np.asarray(raw["t"], dtype=float),
            semg_raw=np.asarray(raw["semg_raw"], dtype=float),
            semg_env=np.asarray(raw["semg_env"], dtype=float),
            f_ref=np.asarray(raw["f_ref"], dtype=float),
            f_contact=np.asarray(raw["f_contact"], dtype=float),
            f_meas=np.asarray(raw["f_meas"], dtype=float),
            f_fingers=np.asarray(raw["f_fingers"], dtype=float),
            f_slip_min=np.asarray(raw["f_slip_min"], dtype=float),
            f_buckle_limit=np.asarray(raw["f_buckle_limit"], dtype=float),
            delta_wall_mm=np.asarray(raw["delta_wall_mm"], dtype=float),
            arm_disturbance_mm=np.asarray(raw["arm_disturbance_mm"], dtype=float),
            lift_z_m=np.asarray(raw["lift_z_m"], dtype=float),
            lift_az_mps2=np.asarray(raw["lift_az_mps2"], dtype=float),
            water_rise_mm=np.asarray(raw["water_rise_mm"], dtype=float),
            slosh_mm=np.asarray(raw["slosh_mm"], dtype=float),
            freeboard_mm=float(raw["freeboard_mm"]),
            steady_force_mean=float(raw["steady_force_mean"]),
            steady_force_p2p=float(raw["steady_force_p2p"]),
            steady_force_max_err=float(raw["steady_force_max_err"]),
            steady_force_rms_err=float(raw["steady_force_rms_err"]),
            max_contact_force=float(raw["max_contact_force"]),
            min_hold_force=float(raw["min_hold_force"]),
            min_margin_to_buckle=float(raw["min_margin_to_buckle"]),
            min_margin_to_slip=float(raw["min_margin_to_slip"]),
            steady_indentation_mm=float(raw["steady_indentation_mm"]),
            max_indentation_mm=float(raw["max_indentation_mm"]),
            max_water_rise_mm=float(raw["max_water_rise_mm"]),
            buckled=bool(raw["buckled"]),
            slipped=bool(raw["slipped"]),
            spilled=bool(raw["spilled"]),
        )
    rng = np.random.default_rng(p.seed)
    dt = 1.0 / p.fs
    t = np.linspace(0.0, p.duration, n)

    _, semg_raw, semg_env = _generate_and_filter_semg(t, p, rng, semg_uv)
    lift_z, lift_az, d_arm = _lift_kinematics(t, p)

    # Lateral wrist sway acceleration exciting liquid sloshing
    sway_env = 0.5 * (1.0 + np.tanh((t - p.t_lift_start) / 0.15))
    ay_wrist = sway_env * p.wrist_sway_acc_amp * (
        0.7 * np.sin(2.0 * np.pi * 1.45 * t + 0.5)
        + 0.3 * np.sin(2.0 * np.pi * p.tremor_f1_hz * t)
    )
    # Brief lateral sway kick during shoulder jolts
    ay_wrist += 0.28 * np.exp(-0.5 * ((t - p.jolt1_time) / 0.05) ** 2)
    ay_wrist -= 0.24 * np.exp(-0.5 * ((t - p.jolt2_time) / 0.05) ** 2)

    # Fundamental antisymmetric slosh mode frequency in cylindrical cup
    lam1 = 1.8412
    h0 = p.cup_height * p.fill_ratio
    omega_s = float(np.sqrt((lam1 * GRAVITY / p.cup_radius) * np.tanh(lam1 * h0 / p.cup_radius)))
    slosh_lat_gain = (2.0 * p.cup_radius / (lam1**2 - 1.0)) * (omega_s**2 / GRAVITY)

    # Dynamic anti-slip lower bound during lift/hold
    f_slip_min = np.zeros(n, dtype=float)
    lift_active = t >= p.t_lift_start
    f_slip_min[lift_active] = p.total_mass * np.maximum(0.0, GRAVITY + lift_az[lift_active]) / (2.0 * p.mu_finger)
    # Ramp-in slip requirement smoothly right before lift-off for clean visual corridor
    pre_lift = (t >= p.t_ramp_end) & (~lift_active)
    f_slip_min[pre_lift] = p.total_mass * GRAVITY / (2.0 * p.mu_finger)

    # Nominal reference force trajectory mapped from conditioned sEMG + reflex corridor
    # Equilibrium wall indentation corresponding to p.f_target (solved once)
    d_grid = np.linspace(0.0, p.delta_crit, 500)
    f_grid = p.k1_shell * d_grid - p.k3_shell * (d_grid**3)
    delta_eq_target = float(np.interp(p.f_target, f_grid, d_grid))

    # Build reference force command:
    # Closed-loop: low-frequency sEMG intent mapped through spinal-reflex corridor clamp
    #              so sEMG burst noise cannot command crushing forces.
    # Open-loop:   direct proportional sEMG envelope -> finger closure command.
    b_ref, a_ref = signal.butter(2, 1.2 / (0.5 * p.fs), btype="low")
    semg_slow = np.clip(signal.lfilter(b_ref, a_ref, semg_env), 0.0, 1.35)
    f_ref = np.zeros(n, dtype=float)
    for i in range(n):
        if t[i] < p.t_contact_start:
            f_ref[i] = 0.0
        elif t[i] < p.t_ramp_end:
            # Smooth intent ramp guided by Lin Yue's sEMG initiation
            s_r = (t[i] - p.t_contact_start) / (p.t_ramp_end - p.t_contact_start)
            ramp = 10.0 * s_r**3 - 15.0 * s_r**4 + 6.0 * s_r**5
            f_ref[i] = p.f_target * ramp
        else:
            # Tactile reflex blends ultra-smooth sEMG intent bias (+-0.02 N) inside corridor
            emg_bias = float(np.clip(semg_slow[i] - 1.0, -0.08, 0.08)) * 0.15
            f_ref[i] = float(np.clip(p.f_target + emg_bias, 2.20, 2.60))

    # Plant & controller state variables
    x_finger = 0.0            # Controlled tendon-finger displacement [m]
    v_finger = 0.0            # Finger velocity [m/s]
    x_adm = 0.0               # Virtual admittance displacement [m]
    v_adm = 0.0               # Virtual admittance velocity [m/s]
    int_err = 0.0             # Force integral error [N*s]
    f_meas = 0.0              # Filtered tactile force measurement [N]
    f_meas_prev = 0.0
    de_filt = 0.0             # Filtered force-error derivative [N/s]
    delta_prev = 0.0
    v_delta_prev = 0.0
    eta_slosh = 0.0           # Rim slosh wave elevation [m]
    v_slosh = 0.0             # Slosh velocity [m/s]
    m_finger_eff = 0.035      # Effective finger-tendon inertia for open-loop torque mode [kg]
    b_finger_eff = 14.0       # Tendon viscous damping in open-loop torque mode [N*s/m]

    buckled = False
    slipped = False

    # Output logs
    f_contact_out = np.zeros(n)
    f_meas_out = np.zeros(n)
    f_fingers_out = np.zeros((n, 5))
    delta_mm_out = np.zeros(n)
    water_rise_mm_out = np.zeros(n)
    slosh_mm_out = np.zeros(n)

    sensor_noise = rng.normal(0.0, p.sensor_noise_std, size=n)

    for i in range(n):
        # Instantaneous cup wall indentation = finger closure + forearm micro-disturbance
        delta = max(0.0, x_finger + d_arm[i])
        ddelta_dt = (delta - delta_prev) / dt
        a_delta = (ddelta_dt - v_delta_prev) / dt
        delta_prev = delta
        v_delta_prev = ddelta_dt

        # Check thin-wall shell buckling threshold
        if delta >= p.delta_crit:
            buckled = True

        f_true = _cup_wall_force(delta, ddelta_dt, buckled, p)
        if f_true >= p.f_buckle:
            buckled = True

        # Check cup slip once vertical lift begins
        if t[i] >= p.t_lift_start and f_true < f_slip_min[i]:
            slipped = True

        # Tactile sensor model (1st-order lag + Gaussian noise)
        f_raw_meas = max(0.0, f_true + sensor_noise[i])
        f_meas += (f_raw_meas - f_meas) * (dt / max(p.tau_sensor, dt))

        # Five-finger normal force distribution (opposing thumb + 4 fingers)
        f_fingers_out[i] = f_true * FINGER_LOAD_SHARES

        # Update free-surface water slosh dynamics + wall-squeeze level rise
        # Buckling collapse causes an immediate inward squeeze pulse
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
            # Permanent wall fold dramatically reduces internal cup volume
            squeeze_rise += 3.8 * max(0.0, delta - p.delta_crit)
        # Continue without volume loss to quantify overshoot beyond the rim.
        # This is a theoretical equivalent once overflow or grasp failure occurs.
        water_rise = squeeze_rise + abs(eta_slosh)

        # Log current sample
        f_contact_out[i] = f_true
        f_meas_out[i] = f_meas
        delta_mm_out[i] = delta * 1000.0
        water_rise_mm_out[i] = water_rise * 1000.0
        slosh_mm_out[i] = eta_slosh * 1000.0

        # Compute next finger actuator state
        if closed_loop:
            if t[i] < p.t_contact_start:
                x_cmd = 0.0
                x_adm = 0.0
                v_adm = 0.0
                int_err = 0.0
                de_filt = 0.0
                f_meas_prev = 0.0
            else:
                e_f = f_ref[i] - f_meas
                # Derivative on measurement (avoids setpoint kick), 3 ms smoothing
                df_dt = (f_meas - f_meas_prev) / dt
                f_meas_prev = f_meas
                de_filt += (-df_dt - de_filt) * (dt / 0.003)
                int_err = float(np.clip(int_err + e_f * dt, -0.10, 0.10))

                # Virtual admittance-impedance dynamics: M_d*x_dd + B_d*x_d + K_d*x = F_ctrl
                # Semi-implicit update with implicit damping
                f_ctrl = p.kp_force * e_f + p.ki_force * int_err + p.kd_force * de_filt
                v_adm = (v_adm + (dt / p.m_d) * (f_ctrl - p.k_d * x_adm)) / (1.0 + (p.b_d / p.m_d) * dt)
                v_adm = float(np.clip(v_adm, -p.max_finger_vel, p.max_finger_vel))
                x_adm = float(np.clip(x_adm + v_adm * dt, -0.003, 0.005))

                # Feedforward nominal equilibrium indentation + compliant admittance correction
                x_ff = delta_eq_target * (f_ref[i] / max(p.f_target, 1e-6))
                x_cmd = max(0.0, x_ff + x_adm)

            # Coreless DC tendon position servo with velocity saturation
            v_des = np.clip((x_cmd - x_finger) / max(p.tau_actuator, dt), -p.max_finger_vel, p.max_finger_vel)
            v_finger += (v_des - v_finger) * (dt / max(p.tau_actuator * 0.5, dt))
            x_finger = float(np.clip(x_finger + v_finger * dt, 0.0, 0.012))
        else:
            # Open-loop proportional sEMG baseline (no tactile force feedback):
            # Commands tendon actuation force proportional to conditioned sEMG envelope.
            # When EMG ripple + forearm tremor push the paper wall past F_buckle, the
            # collapsed shell stiffness allows the finger to snap inward and crush the cup.
            if t[i] < p.t_contact_start:
                x_finger = 0.0
                v_finger = 0.0
            else:
                f_tendon_ol = p.f_target * 1.05 * semg_env[i]
                # Direct force balance on finger: m*x_dd + b*x_d = F_tendon - F_wall
                v_finger = (v_finger + (dt / m_finger_eff) * (f_tendon_ol - f_true)) / (
                    1.0 + (b_finger_eff / m_finger_eff) * dt
                )
                v_finger = float(np.clip(v_finger, -p.max_finger_vel, p.max_finger_vel))
                x_finger = float(np.clip(x_finger + v_finger * dt, 0.0, 0.010))

    # Compute verification metrics over active lift + sustained hold phase (t >= t_lift_start)
    hold_mask = t >= p.t_lift_start
    f_hold = f_contact_out[hold_mask]
    f_ref_hold = f_ref[hold_mask]
    f_err_hold = f_hold - f_ref_hold

    steady_force_mean = float(np.mean(f_hold))
    steady_force_p2p = float(np.max(f_hold) - np.min(f_hold))
    steady_force_max_err = float(np.max(np.abs(f_err_hold)))
    steady_force_rms_err = float(np.sqrt(np.mean(f_err_hold**2)))
    max_contact_force = float(np.max(f_contact_out))
    min_hold_force = float(np.min(f_hold))
    min_margin_to_buckle = float(p.f_buckle - max_contact_force)
    min_margin_to_slip = float(np.min(f_hold - f_slip_min[hold_mask]))
    steady_indentation_mm = float(np.mean(delta_mm_out[hold_mask]))
    max_indentation_mm = float(np.max(delta_mm_out))
    max_water_rise_mm = float(np.max(water_rise_mm_out))
    freeboard_mm = round(p.freeboard_m * 1000.0, 12)
    # Conservative loss-of-grasp rule: slip or buckling also fails the spill check.
    spilled = bool(max_water_rise_mm >= freeboard_mm or buckled or slipped)

    return Cup37Result(
        mode_name="Closed-Loop sEMG-Impedance Control" if closed_loop else "Open-Loop sEMG Baseline",
        closed_loop=closed_loop,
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
        steady_force_mean=steady_force_mean,
        steady_force_p2p=steady_force_p2p,
        steady_force_max_err=steady_force_max_err,
        steady_force_rms_err=steady_force_rms_err,
        max_contact_force=max_contact_force,
        min_hold_force=min_hold_force,
        min_margin_to_buckle=min_margin_to_buckle,
        min_margin_to_slip=min_margin_to_slip,
        steady_indentation_mm=steady_indentation_mm,
        max_indentation_mm=max_indentation_mm,
        max_water_rise_mm=max_water_rise_mm,
        buckled=buckled,
        slipped=slipped,
        spilled=spilled,
    )


def run_cup37_benchmark(params: Cup37Parameters | None = None) -> tuple[Cup37Result, Cup37Result]:
    """Run both Closed-Loop sEMG-Impedance and Open-Loop sEMG Baseline benchmarks."""
    p = params if params is not None else Cup37Parameters()
    res_closed = simulate_cup37(closed_loop=True, params=p)
    res_open = simulate_cup37(closed_loop=False, params=p)
    return res_closed, res_open
