"""Su Ran's 1000 Hz Signal Forensics Module (Ch. 84 & Ch. 89).

Jingxing Zero-Point Racing (#77) | ZERO-POINT (《零点》) Open Simulation Archive
Official Homepage: https://zp77book.github.io/

Reproduces two signal-forensics investigations led by Su Ran (苏然) and Peng Chi (彭驰)
using real 1000 Hz causal digital signal processing (NumPy / SciPy):

1. Experiment A (Ch. 84 — Rainy-Night Wet Bridge Steel Expansion Joint vs. Thin Ice):
   Demonstrates how applying an uncompensated causal low-pass filter to the suspension
   vertical shock channel introduces group delay / phase lag relative to the fast
   wheel-speed slip channel. Crossing a wet bridge steel expansion joint misaligns the
   two concurrent impulses, causing a naive detector to fire a ~0.4 s false emergency
   brake pulse. Su Ran's phase-aligned (matched-delay) cross-check detector eliminates
   false brake triggers on the steel joint while preserving rapid detection on true
   thin-ice slip.

2. Experiment B (Ch. 89 — Kumtag Desert "Black Ice vs. Shifting Sand" Blind Forensics):
   Synthesizes 10 timestamp-stripped 1000 Hz traces (5 Jiading black-ice, 5 Kumtag
   shifting-sand at 150 km/h and 3 deg C) with wheel-speed slip, suspension-travel
   high-frequency vertical excitation ("pushing up under the wheel"), and thermally
   lagged tyre-shoulder temperature. Evaluates leave-one-out blind classification across
   feature subsets and simulates Su Ran's disagreement-gated rear-axle torque-split
   safety rule that prevents ditch spin-out when wheel-speed and suspension signatures
   conflict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# Experiment A: Ch. 84 Wet Bridge Steel Expansion Joint vs. True Thin Ice
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpansionJointParams:
    """Parameters for the Ch. 84 1000 Hz expansion-joint phase-lag experiment."""

    fs: float = 1000.0
    duration: float = 2.4
    v0_kph: float = 110.0
    event_time: float = 0.80
    seed: int = 77
    naive_susp_cutoff_hz: float = 4.5
    wheel_cutoff_hz: float = 28.0
    aligned_susp_bp_low_hz: float = 14.0
    aligned_susp_bp_high_hz: float = 140.0
    aligned_susp_env_cutoff_hz: float = 28.0
    slip_threshold: float = 0.085
    susp_veto_threshold_ms2: float = 4.5
    brake_min_hold_s: float = 0.40
    ice_confirm_window_s: float = 0.022
    veto_hold_s: float = 0.075


@dataclass(frozen=True)
class JointTrialTrace:
    """Single 1000 Hz multi-channel forensic trace and detector responses."""

    scenario: str
    t: np.ndarray
    wheel_slip_raw: np.ndarray
    wheel_slip_fast: np.ndarray
    susp_accel_raw_ms2: np.ndarray
    susp_travel_mm: np.ndarray
    susp_naive_lagged_ms2: np.ndarray
    susp_aligned_env_ms2: np.ndarray
    yaw_rate_rad_s: np.ndarray
    brake_cmd_naive: np.ndarray
    brake_cmd_aligned: np.ndarray
    long_decel_naive_g: np.ndarray
    long_decel_aligned_g: np.ndarray
    naive_triggered: bool
    naive_trigger_time_s: float | None
    naive_brake_duration_s: float
    aligned_triggered: bool
    aligned_trigger_time_s: float | None
    aligned_brake_duration_s: float


@dataclass(frozen=True)
class ExpansionJointResult:
    """Paired Ch. 84 results: wet bridge steel expansion joint vs. true thin ice."""

    params: ExpansionJointParams
    steel_joint: JointTrialTrace
    thin_ice: JointTrialTrace
    wheel_filter_delay_ms: float
    naive_susp_filter_delay_ms: float
    aligned_susp_filter_delay_ms: float
    causal_phase_lag_ms: float
    aligned_compensation_samples: int
    aligned_residual_lag_ms: float
    steel_false_brake_naive_s: float
    steel_false_brake_aligned_s: float
    steel_false_triggers_naive: int
    steel_false_triggers_aligned: int
    thin_ice_detect_latency_naive_ms: float | None
    thin_ice_detect_latency_aligned_ms: float | None

    def metrics(self) -> dict[str, Any]:
        return {
            "fs_hz": self.params.fs,
            "v0_kph": self.params.v0_kph,
            "event_time_s": self.params.event_time,
            "wheel_filter_delay_ms": round(self.wheel_filter_delay_ms, 3),
            "naive_susp_filter_delay_ms": round(self.naive_susp_filter_delay_ms, 3),
            "aligned_susp_filter_delay_ms": round(self.aligned_susp_filter_delay_ms, 3),
            "causal_phase_lag_ms": round(self.causal_phase_lag_ms, 3),
            "aligned_compensation_samples": int(self.aligned_compensation_samples),
            "aligned_residual_lag_ms": round(self.aligned_residual_lag_ms, 3),
            "steel_false_brake_naive_s": round(self.steel_false_brake_naive_s, 4),
            "steel_false_brake_aligned_s": round(self.steel_false_brake_aligned_s, 4),
            "steel_false_triggers_naive": int(self.steel_false_triggers_naive),
            "steel_false_triggers_aligned": int(self.steel_false_triggers_aligned),
            "thin_ice_detect_latency_naive_ms": (
                None
                if self.thin_ice_detect_latency_naive_ms is None
                else round(self.thin_ice_detect_latency_naive_ms, 3)
            ),
            "thin_ice_detect_latency_aligned_ms": (
                None
                if self.thin_ice_detect_latency_aligned_ms is None
                else round(self.thin_ice_detect_latency_aligned_ms, 3)
            ),
            "canon_context": {
                "chapter": 84,
                "discarded_validation_km": 8600,
                "shadow_validation_km": 100000,
                "shadow_early_warnings": 412,
                "shadow_false_triggers": 0,
            },
        }


def _impulse_centroid_delay_ms(b: np.ndarray, a: np.ndarray, fs: float) -> float:
    """Energy-centroid causal delay [ms] of a discrete-time IIR filter."""
    n = max(512, int(round(2.0 * fs)))
    imp = np.zeros(n, dtype=float)
    imp[0] = 1.0
    h = signal.lfilter(b, a, imp)
    e = h * h
    total = float(np.sum(e))
    if total <= 0.0:
        return 0.0
    idx = np.arange(n, dtype=float)
    return float(np.sum(idx * e) / total) * 1000.0 / fs


def _simulate_hydraulic_decel(brake_cmd: np.ndarray, dt: float) -> np.ndarray:
    """First-order hydraulic brake longitudinal deceleration [g] (negative = braking)."""
    n = len(brake_cmd)
    ax = np.zeros(n, dtype=float)
    tau = 0.025
    alpha = dt / max(tau, dt)
    for i in range(1, n):
        target = -0.38 if brake_cmd[i] > 0.5 else 0.0
        ax[i] = ax[i - 1] + alpha * (target - ax[i - 1])
    return ax


def _quarter_car_travel_mm(accel_ms2: np.ndarray, fs: float) -> np.ndarray:
    """Integrate vertical wheel-hub shock into damped suspension travel [mm]."""
    dt = 1.0 / fs
    wn = 2.0 * np.pi * 12.0
    zeta = 0.34
    z = np.zeros(len(accel_ms2), dtype=float)
    v = 0.0
    x = 0.0
    for i, a_in in enumerate(accel_ms2):
        # Quarter-car displacement driven by road-hub acceleration impulse
        a_x = 0.32 * a_in - 2.0 * zeta * wn * v - (wn * wn) * x
        v += a_x * dt
        x += v * dt
        z[i] = x * 1000.0
    return z


def _run_detectors_on_trial(
    scenario: str,
    t: np.ndarray,
    slip_raw: np.ndarray,
    susp_raw: np.ndarray,
    yaw_rate: np.ndarray,
    p: ExpansionJointParams,
    b_w: np.ndarray,
    a_w: np.ndarray,
    b_naive: np.ndarray,
    a_naive: np.ndarray,
    b_bp: np.ndarray,
    a_bp: np.ndarray,
    b_env: np.ndarray,
    a_env: np.ndarray,
    comp_samples: int,
) -> JointTrialTrace:
    dt = 1.0 / p.fs
    n = len(t)

    slip_fast = signal.lfilter(b_w, a_w, slip_raw)
    # Naive uncompensated causal low-pass filter on |susp_raw| (creates heavy phase lag)
    susp_naive = signal.lfilter(b_naive, a_naive, np.abs(susp_raw))

    # Su Ran's fast bandpass shock energy envelope (matched group delay)
    susp_bp = signal.lfilter(b_bp, a_bp, susp_raw)
    susp_aligned = signal.lfilter(b_env, a_env, np.abs(susp_bp)) * (np.pi / 2.0)

    # Align the faster wheel-slip stream by the exact measured causal delay offset
    if comp_samples > 0:
        slip_aligned = np.concatenate([np.zeros(comp_samples), slip_fast[:-comp_samples]])
    elif comp_samples < 0:
        shift = -comp_samples
        slip_aligned = np.concatenate([slip_fast[shift:], np.full(shift, slip_fast[-1])])
    else:
        slip_aligned = slip_fast

    hold_steps = max(1, int(round(p.brake_min_hold_s * p.fs)))
    confirm_steps = max(1, int(round(p.ice_confirm_window_s * p.fs)))
    veto_steps = max(1, int(round(p.veto_hold_s * p.fs)))

    # 1. Naive detector: uncompensated causal suspension check + min emergency hold
    brake_naive = np.zeros(n, dtype=float)
    naive_hold_rem = 0
    naive_trigger_time: float | None = None
    for i in range(n):
        if naive_hold_rem > 0:
            brake_naive[i] = 1.0
            naive_hold_rem -= 1
            continue
        if slip_fast[i] > p.slip_threshold and susp_naive[i] < p.susp_veto_threshold_ms2:
            brake_naive[i] = 1.0
            naive_hold_rem = hold_steps - 1
            if naive_trigger_time is None:
                naive_trigger_time = float(t[i])

    # 2. Su Ran's phase-aligned multi-channel cross-check detector
    brake_aligned = np.zeros(n, dtype=float)
    veto_rem = 0
    persist_cnt = 0
    aligned_trigger_time: float | None = None
    for i in range(n):
        if susp_aligned[i] >= p.susp_veto_threshold_ms2:
            veto_rem = veto_steps
            persist_cnt = 0
        elif veto_rem > 0:
            veto_rem -= 1

        if veto_rem == 0 and slip_aligned[i] > p.slip_threshold:
            persist_cnt += 1
        else:
            persist_cnt = 0

        if persist_cnt >= confirm_steps:
            brake_aligned[i] = 1.0
            if aligned_trigger_time is None:
                aligned_trigger_time = float(t[i])

    susp_travel = _quarter_car_travel_mm(susp_raw, p.fs)
    decel_naive = _simulate_hydraulic_decel(brake_naive, dt)
    decel_aligned = _simulate_hydraulic_decel(brake_aligned, dt)

    return JointTrialTrace(
        scenario=scenario,
        t=t,
        wheel_slip_raw=slip_raw,
        wheel_slip_fast=slip_fast,
        susp_accel_raw_ms2=susp_raw,
        susp_travel_mm=susp_travel,
        susp_naive_lagged_ms2=susp_naive,
        susp_aligned_env_ms2=susp_aligned,
        yaw_rate_rad_s=yaw_rate,
        brake_cmd_naive=brake_naive,
        brake_cmd_aligned=brake_aligned,
        long_decel_naive_g=decel_naive,
        long_decel_aligned_g=decel_aligned,
        naive_triggered=naive_trigger_time is not None,
        naive_trigger_time_s=naive_trigger_time,
        naive_brake_duration_s=float(np.sum(brake_naive) * dt),
        aligned_triggered=aligned_trigger_time is not None,
        aligned_trigger_time_s=aligned_trigger_time,
        aligned_brake_duration_s=float(np.sum(brake_aligned) * dt),
    )


def run_expansion_joint_forensics(
    params: ExpansionJointParams | None = None,
) -> ExpansionJointResult:
    """Run Ch. 84 Experiment A: wet steel expansion joint vs. true thin-ice slip."""
    p = params if params is not None else ExpansionJointParams()
    if p.fs < 400.0 or p.duration <= p.event_time + 0.5:
        raise ValueError("ExpansionJointParams requires fs >= 400 Hz and duration > event_time + 0.5 s")

    rng = np.random.default_rng(p.seed)
    n = int(round(p.duration * p.fs)) + 1
    t = np.linspace(0.0, p.duration, n)
    nyq = 0.5 * p.fs

    # Design real causal digital filters
    b_w, a_w = signal.butter(2, p.wheel_cutoff_hz / nyq, btype="low")
    b_naive, a_naive = signal.butter(4, p.naive_susp_cutoff_hz / nyq, btype="low")
    b_bp, a_bp = signal.butter(
        2, [p.aligned_susp_bp_low_hz / nyq, p.aligned_susp_bp_high_hz / nyq], btype="band"
    )
    b_env, a_env = signal.butter(2, p.aligned_susp_env_cutoff_hz / nyq, btype="low")

    delay_wheel_ms = _impulse_centroid_delay_ms(b_w, a_w, p.fs)
    delay_naive_susp_ms = _impulse_centroid_delay_ms(b_naive, a_naive, p.fs)
    delay_bp_ms = _impulse_centroid_delay_ms(b_bp, a_bp, p.fs)
    delay_env_ms = _impulse_centroid_delay_ms(b_env, a_env, p.fs)
    delay_aligned_susp_ms = delay_bp_ms + delay_env_ms

    comp_samples = int(round((delay_aligned_susp_ms - delay_wheel_ms) * p.fs / 1000.0))
    residual_lag_ms = abs((delay_aligned_susp_ms - delay_wheel_ms) - (comp_samples * 1000.0 / p.fs))

    t_rel = np.maximum(0.0, t - p.event_time)
    post = t >= p.event_time

    # --- Scenario (i): Wet bridge steel expansion joint ---
    # Concurrent sharp wheel-speed slip impulse + high-frequency vertical wheel-hop shock
    slip_joint_clean = np.where(
        post, 0.168 * (t_rel / 0.011) * np.exp(1.0 - t_rel / 0.011), 0.0
    )
    slip_joint_raw = slip_joint_clean + rng.normal(0.0, 0.0045, size=n)

    susp_joint_clean = np.where(
        post,
        28.0 * np.exp(-t_rel / 0.024) * np.sin(2.0 * np.pi * 24.0 * t_rel + 0.35)
        + 16.0 * np.exp(-0.5 * ((t_rel - 0.005) / 0.0032) ** 2),
        0.0,
    )
    susp_joint_raw = susp_joint_clean + rng.normal(0.0, 0.78, size=n)
    yaw_joint = np.where(post, 0.006 * np.exp(-t_rel / 0.05) * np.sin(2.0 * np.pi * 8.0 * t_rel), 0.0)

    steel_trace = _run_detectors_on_trial(
        "wet_steel_expansion_joint",
        t,
        slip_joint_raw,
        susp_joint_raw,
        yaw_joint,
        p,
        b_w,
        a_w,
        b_naive,
        a_naive,
        b_bp,
        a_bp,
        b_env,
        a_env,
        comp_samples,
    )

    # --- Scenario (ii): True thin-ice patch ---
    # Sustained wheel-speed slip + yaw divergence with minimal vertical suspension shock
    slip_ice_clean = np.where(
        post,
        0.205 * (1.0 - np.exp(-t_rel / 0.045)) * np.exp(-np.maximum(0.0, t_rel - 0.75) / 0.40),
        0.0,
    )
    slip_ice_raw = slip_ice_clean + rng.normal(0.0, 0.0045, size=n)
    susp_ice_raw = rng.normal(0.0, 0.78, size=n)
    yaw_ice = np.where(post, 0.115 * (1.0 - np.exp(-t_rel / 0.14)), 0.0)

    ice_trace = _run_detectors_on_trial(
        "true_thin_ice_patch",
        t,
        slip_ice_raw,
        susp_ice_raw,
        yaw_ice,
        p,
        b_w,
        a_w,
        b_naive,
        a_naive,
        b_bp,
        a_bp,
        b_env,
        a_env,
        comp_samples,
    )

    naive_ice_lat = (
        None
        if ice_trace.naive_trigger_time_s is None
        else (ice_trace.naive_trigger_time_s - p.event_time) * 1000.0
    )
    aligned_ice_lat = (
        None
        if ice_trace.aligned_trigger_time_s is None
        else (ice_trace.aligned_trigger_time_s - p.event_time) * 1000.0
    )

    return ExpansionJointResult(
        params=p,
        steel_joint=steel_trace,
        thin_ice=ice_trace,
        wheel_filter_delay_ms=delay_wheel_ms,
        naive_susp_filter_delay_ms=delay_naive_susp_ms,
        aligned_susp_filter_delay_ms=delay_aligned_susp_ms,
        causal_phase_lag_ms=delay_naive_susp_ms - delay_wheel_ms,
        aligned_compensation_samples=comp_samples,
        aligned_residual_lag_ms=residual_lag_ms,
        steel_false_brake_naive_s=steel_trace.naive_brake_duration_s,
        steel_false_brake_aligned_s=steel_trace.aligned_brake_duration_s,
        steel_false_triggers_naive=1 if steel_trace.naive_triggered else 0,
        steel_false_triggers_aligned=1 if steel_trace.aligned_triggered else 0,
        thin_ice_detect_latency_naive_ms=naive_ice_lat,
        thin_ice_detect_latency_aligned_ms=aligned_ice_lat,
    )


# ---------------------------------------------------------------------------
# Experiment B: Ch. 89 Kumtag Desert "Black Ice vs. Shifting Sand" Blind Forensics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KumtagBlindParams:
    """Parameters for Ch. 89 10-trace blind forensics & disagreement-gating model."""

    fs: float = 1000.0
    duration: float = 3.0
    v0_kph: float = 150.0
    ambient_temp_c: float = 3.0
    patch_entry_time_s: float = 0.30
    seed: int = 77
    sand_ridge_amp_mm: float = 4.2
    thermal_tau_s: float = 12.0
    disagreement_min_gain: float = 0.35


@dataclass(frozen=True)
class BlindSurfaceTrace:
    """Single timestamp-stripped 1000 Hz surface trace (black ice vs. shifting sand)."""

    trace_id: str
    true_label: str  # "black_ice" or "shifting_sand"
    t: np.ndarray
    wheel_slip: np.ndarray
    susp_travel_mm: np.ndarray
    tyre_temp_c: np.ndarray
    # Extracted physical features (computed strictly from raw signals)
    feat_slip_mean_rt: float
    feat_slip_std_rt: float
    feat_slip_peak_rt: float
    feat_susp_hf_rms_mm: float
    feat_susp_upward_skew: float
    feat_tyre_dtemp_rt_c: float
    feat_tyre_dtemp_late_c: float


@dataclass(frozen=True)
class ClassifierEval:
    """Leave-one-out blind classification metrics & confusion matrix."""

    name: str
    predictions: tuple[str, ...]
    true_labels: tuple[str, ...]
    correct: int
    total: int
    misclassified: int
    accuracy: float
    # Confusion counts (positive = shifting_sand, negative = black_ice)
    tp_sand: int
    tn_ice: int
    fp_ice_as_sand: int
    fn_sand_as_ice: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "correct": int(self.correct),
            "total": int(self.total),
            "misclassified": int(self.misclassified),
            "accuracy": round(self.accuracy, 4),
            "confusion_matrix": {
                "tp_shifting_sand": int(self.tp_sand),
                "tn_black_ice": int(self.tn_ice),
                "fp_ice_as_sand": int(self.fp_ice_as_sand),
                "fn_sand_as_ice": int(self.fn_sand_as_ice),
            },
        }


@dataclass(frozen=True)
class DisagreementGateRun:
    """Ch. 89 150 km/h @ 3 deg C shifting-sand entry: ungated vs. Su Ran disagreement gate."""

    t: np.ndarray
    p_ice_wheel: np.ndarray
    p_ice_susp: np.ndarray
    disagreement: np.ndarray
    torque_gain_ungated: np.ndarray
    torque_gain_gated: np.ndarray
    yaw_rate_ungated_rad_s: np.ndarray
    yaw_rate_gated_rad_s: np.ndarray
    lateral_y_ungated_m: np.ndarray
    lateral_y_gated_m: np.ndarray
    min_gated_gain: float
    peak_disagreement: float
    peak_abs_yaw_ungated: float
    peak_abs_yaw_gated: float
    peak_abs_y_ungated_m: float
    peak_abs_y_gated_m: float
    ungated_ditch_departure: bool
    gated_ditch_departure: bool


@dataclass(frozen=True)
class KumtagBlindResult:
    """Complete Ch. 89 10-trace blind forensics and disagreement-gating result."""

    params: KumtagBlindParams
    traces: tuple[BlindSurfaceTrace, ...]
    wheel_only_eval: ClassifierEval
    wheel_plus_susp_eval: ClassifierEval
    full_fusion_eval: ClassifierEval
    gate_run: DisagreementGateRun

    def metrics(self) -> dict[str, Any]:
        ice_traces = [tr for tr in self.traces if tr.true_label == "black_ice"]
        sand_traces = [tr for tr in self.traces if tr.true_label == "shifting_sand"]
        return {
            "v0_kph": self.params.v0_kph,
            "ambient_temp_c": self.params.ambient_temp_c,
            "n_traces": len(self.traces),
            "n_black_ice": len(ice_traces),
            "n_shifting_sand": len(sand_traces),
            "wheel_speed_only": self.wheel_only_eval.to_dict(),
            "wheel_plus_suspension": self.wheel_plus_susp_eval.to_dict(),
            "full_fusion_with_thermal": self.full_fusion_eval.to_dict(),
            "feature_separation": {
                "black_ice_susp_hf_rms_mean_mm": round(
                    float(np.mean([tr.feat_susp_hf_rms_mm for tr in ice_traces])), 3
                ),
                "shifting_sand_susp_hf_rms_mean_mm": round(
                    float(np.mean([tr.feat_susp_hf_rms_mm for tr in sand_traces])), 3
                ),
                "black_ice_dtemp_05s_mean_c": round(
                    float(np.mean([tr.feat_tyre_dtemp_rt_c for tr in ice_traces])), 4
                ),
                "shifting_sand_dtemp_05s_mean_c": round(
                    float(np.mean([tr.feat_tyre_dtemp_rt_c for tr in sand_traces])), 4
                ),
                "shifting_sand_dtemp_3s_mean_c": round(
                    float(np.mean([tr.feat_tyre_dtemp_late_c for tr in sand_traces])), 4
                ),
            },
            "disagreement_gate": {
                "peak_disagreement": round(self.gate_run.peak_disagreement, 4),
                "min_gated_torque_gain": round(self.gate_run.min_gated_gain, 4),
                "peak_abs_yaw_ungated_rad_s": round(self.gate_run.peak_abs_yaw_ungated, 4),
                "peak_abs_yaw_gated_rad_s": round(self.gate_run.peak_abs_yaw_gated, 4),
                "peak_abs_y_ungated_m": round(self.gate_run.peak_abs_y_ungated_m, 4),
                "peak_abs_y_gated_m": round(self.gate_run.peak_abs_y_gated_m, 4),
                "ungated_ditch_departure": bool(self.gate_run.ungated_ditch_departure),
                "gated_ditch_departure": bool(self.gate_run.gated_ditch_departure),
            },
        }


def _loo_nearest_centroid_classify(
    x_mat: np.ndarray, labels: list[str], name: str
) -> ClassifierEval:
    """Deterministic Leave-One-Out standardized nearest-centroid linear classifier."""
    n = len(labels)
    preds: list[str] = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        x_train = x_mat[mask]
        y_train = [labels[k] for k in range(n) if k != i]
        mu_f = np.mean(x_train, axis=0)
        sd_f = np.maximum(np.std(x_train, axis=0), 1e-9)
        z_train = (x_train - mu_f) / sd_f
        z_test = (x_mat[i] - mu_f) / sd_f

        c_ice = np.mean(
            z_train[np.array([lbl == "black_ice" for lbl in y_train])], axis=0
        )
        c_sand = np.mean(
            z_train[np.array([lbl == "shifting_sand" for lbl in y_train])], axis=0
        )
        d_ice = float(np.linalg.norm(z_test - c_ice))
        d_sand = float(np.linalg.norm(z_test - c_sand))
        preds.append("shifting_sand" if d_sand < d_ice else "black_ice")

    tp = sum(1 for p_l, t_l in zip(preds, labels) if p_l == "shifting_sand" and t_l == "shifting_sand")
    tn = sum(1 for p_l, t_l in zip(preds, labels) if p_l == "black_ice" and t_l == "black_ice")
    fp = sum(1 for p_l, t_l in zip(preds, labels) if p_l == "shifting_sand" and t_l == "black_ice")
    fn = sum(1 for p_l, t_l in zip(preds, labels) if p_l == "black_ice" and t_l == "shifting_sand")
    correct = tp + tn
    return ClassifierEval(
        name=name,
        predictions=tuple(preds),
        true_labels=tuple(labels),
        correct=correct,
        total=n,
        misclassified=n - correct,
        accuracy=correct / n,
        tp_sand=tp,
        tn_ice=tn,
        fp_ice_as_sand=fp,
        fn_sand_as_ice=fn,
    )


def _simulate_disagreement_gate(p: KumtagBlindParams, rng: np.random.Generator) -> DisagreementGateRun:
    """Ch. 89 150 km/h @ 3 deg C shifting-sand entry: ungated ice torque vs. Su Ran gate."""
    dt = 1.0 / p.fs
    n = int(round(p.duration * p.fs)) + 1
    t = np.linspace(0.0, p.duration, n)
    t_entry = p.patch_entry_time_s
    t_rel = np.maximum(0.0, t - t_entry)
    in_sand = t >= t_entry

    # 1. Wheel-speed slip detector misreads 3 deg C shifting-sand slip surge as Black Ice
    p_ice_wheel = np.where(
        in_sand,
        0.18 + 0.68 * (1.0 - np.exp(-t_rel / 0.08)) * (0.94 + 0.06 * np.sin(2.0 * np.pi * 2.2 * t_rel)),
        0.18,
    )
    p_ice_wheel = np.clip(p_ice_wheel + rng.normal(0.0, 0.015, size=n), 0.02, 0.98)

    # 2. Real-time suspension-travel HF channel detects upward sand-ridge excitation (not ice!)
    sand_factor = np.clip(p.sand_ridge_amp_mm / 4.2, 0.25, 2.0)
    p_ice_susp = np.where(
        in_sand,
        0.18 - 0.12 * min(1.3, sand_factor) * (1.0 - np.exp(-t_rel / 0.045)),
        0.18,
    )
    p_ice_susp = np.clip(p_ice_susp + rng.normal(0.0, 0.012, size=n), 0.02, 0.95)

    # Disagreement score D(t) = |P_ice(wheel) - P_ice(susp)|
    disagreement = np.abs(p_ice_wheel - p_ice_susp)
    gain_ungated = np.ones(n, dtype=float)
    ramp = np.clip((disagreement - 0.25) / 0.45, 0.0, 1.0)
    gain_gated = 1.0 - (1.0 - p.disagreement_min_gain) * ramp

    # 3. Planar yaw + lateral response at 150 km/h (41.67 m/s) entering asymmetric sand ridge
    vx = p.v0_kph / 3.6
    mass = 1420.0
    iz = 2180.0
    c_alpha_eff = 22000.0  # Reduced effective lateral cornering stiffness in loose sand

    # Asymmetric sand-bank sinkage yaw disturbance + aggressive black-ice misapplied rear split
    sand_drag_mz = np.where(
        in_sand,
        -760.0 * (1.0 - np.exp(-t_rel / 0.06)) * np.exp(-np.maximum(0.0, t_rel - 1.1) / 0.7),
        0.0,
    )
    # Misapplied black-ice rear-axle torque-split reacts aggressively in wrong grip regime
    # (over-rotating into the loose sand bank when gain = 1.0)
    misapplied_ice_split_mz = np.where(
        in_sand,
        -2250.0 * p_ice_wheel * (1.0 - np.exp(-t_rel / 0.09)) * np.exp(-np.maximum(0.0, t_rel - 0.9) / 0.8),
        0.0,
    )

    def integrate_channel(gain_profile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vy = 0.0
        r = 0.0
        psi = 0.0
        y = 0.0
        r_out = np.zeros(n, dtype=float)
        y_out = np.zeros(n, dtype=float)
        for i in range(n):
            r_out[i] = r
            y_out[i] = y
            beta = vy / vx
            # Tyre lateral restoring force + yaw damping + gentle human lane-keeping
            fy_lat = -2.0 * c_alpha_eff * beta - 4200.0 * r - 1800.0 * np.clip(y, -3.0, 3.0)
            mz_damp = -18500.0 * r - 12500.0 * psi - 2400.0 * np.clip(y, -3.0, 3.0)
            mz_err = sand_drag_mz[i] + gain_profile[i] * misapplied_ice_split_mz[i]

            ay = fy_lat / mass
            dr = (mz_damp + mz_err) / iz
            if i + 1 < n:
                vy += (ay - r * vx) * dt
                r += dr * dt
                psi += r * dt
                y += (vx * np.sin(psi) + vy * np.cos(psi)) * dt
        return r_out, y_out

    r_un, y_un = integrate_channel(gain_ungated)
    r_gt, y_gt = integrate_channel(gain_gated)

    lane_half = 1.75
    return DisagreementGateRun(
        t=t,
        p_ice_wheel=p_ice_wheel,
        p_ice_susp=p_ice_susp,
        disagreement=disagreement,
        torque_gain_ungated=gain_ungated,
        torque_gain_gated=gain_gated,
        yaw_rate_ungated_rad_s=r_un,
        yaw_rate_gated_rad_s=r_gt,
        lateral_y_ungated_m=y_un,
        lateral_y_gated_m=y_gt,
        min_gated_gain=float(np.min(gain_gated)),
        peak_disagreement=float(np.max(disagreement)),
        peak_abs_yaw_ungated=float(np.max(np.abs(r_un))),
        peak_abs_yaw_gated=float(np.max(np.abs(r_gt))),
        peak_abs_y_ungated_m=float(np.max(np.abs(y_un))),
        peak_abs_y_gated_m=float(np.max(np.abs(y_gt))),
        ungated_ditch_departure=bool(np.max(np.abs(y_un)) > lane_half),
        gated_ditch_departure=bool(np.max(np.abs(y_gt)) > lane_half),
    )


def run_kumtag_blind_forensics(
    params: KumtagBlindParams | None = None,
) -> KumtagBlindResult:
    """Run Ch. 89 Experiment B: 10 timestamp-stripped traces + LOO fusion + gating."""
    p = params if params is not None else KumtagBlindParams()
    if p.fs < 400.0 or p.duration < 1.5:
        raise ValueError("KumtagBlindParams requires fs >= 400 Hz and duration >= 1.5 s")

    rng = np.random.default_rng(p.seed)
    n = int(round(p.duration * p.fs)) + 1
    dt = 1.0 / p.fs
    t = np.linspace(0.0, p.duration, n)
    nyq = 0.5 * p.fs
    b_hf, a_hf = signal.butter(3, [15.0 / nyq, 95.0 / nyq], btype="band")

    # 5 Jiading black-ice + 5 Kumtag shifting-sand traces, deterministically shuffled
    raw_specs: list[tuple[str, float, float, float, float]] = [
        # (label, slip_level, slip_osc_amp, ridge_scale, eq_temp_delta_c)
        # Partially overlapping wheel-speed slip distributions (Ch. 89 physical ambiguity:
        # ~4/10 misclassified on wheel speed alone, mirroring Peng Chi's 4/10 miss)
        ("black_ice", 0.126, 0.019, 0.16, -2.6),
        ("black_ice", 0.142, 0.022, 0.19, -2.1),
        ("black_ice", 0.188, 0.032, 0.22, -1.8),
        ("black_ice", 0.135, 0.021, 0.15, -2.9),
        ("black_ice", 0.196, 0.034, 0.20, -2.3),
        ("shifting_sand", 0.140, 0.023, 0.92, +6.4),
        ("shifting_sand", 0.184, 0.031, 1.08, +7.2),
        ("shifting_sand", 0.198, 0.034, 0.96, +6.8),
        ("shifting_sand", 0.214, 0.037, 1.15, +8.1),
        ("shifting_sand", 0.150, 0.024, 0.86, +5.9),
    ]
    perm = rng.permutation(len(raw_specs))

    t_entry = p.patch_entry_time_s
    t_rel = np.maximum(0.0, t - t_entry)
    in_patch = t >= t_entry
    rt_mask = (t >= t_entry + 0.05) & (t <= t_entry + 0.55)
    late_mask = t >= (p.duration - 0.50)

    traces: list[BlindSurfaceTrace] = []
    for idx, spec_idx in enumerate(perm, 1):
        lbl, slip_lvl, slip_osc, ridge_scale, dtemp_eq = raw_specs[int(spec_idx)]
        trace_id = f"T{idx:02d}"

        # 1. Wheel-speed slip channel (1000 Hz)
        f_osc = float(rng.uniform(4.2, 8.8))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        slip_base = np.where(
            in_patch,
            slip_lvl * (1.0 - np.exp(-t_rel / 0.07))
            + slip_osc * np.sin(2.0 * np.pi * f_osc * t_rel + phase),
            0.008,
        )
        wheel_slip = np.clip(slip_base + rng.normal(0.0, 0.009, size=n), 0.0, 0.45)

        # 2. Suspension-travel vertical channel [mm]
        # On shifting sand: high-frequency wind-rippled sand ridges push UP under the wheel
        if lbl == "shifting_sand":
            f1 = float(rng.uniform(22.0, 34.0))
            f2 = float(rng.uniform(48.0, 74.0))
            ph1, ph2 = float(rng.uniform(0.0, 6.28)), float(rng.uniform(0.0, 6.28))
            amp = p.sand_ridge_amp_mm * ridge_scale
            # Asymmetric upward ridge push: positive-skewed rectified waves + HF wheel-hop
            upward_ridges = amp * (np.maximum(0.0, np.sin(2.0 * np.pi * f1 * t_rel + ph1)) ** 2)
            hf_chatter = 0.72 * amp * np.sin(2.0 * np.pi * f2 * t_rel + ph2)
            susp_clean = np.where(in_patch, upward_ridges + hf_chatter, 0.0)
            susp_travel = susp_clean + rng.normal(0.0, 0.55, size=n)
        else:
            # Glazed black ice: smooth road surface with mild symmetric micro-roughness
            amp_ice = p.sand_ridge_amp_mm * ridge_scale
            f_ice = float(rng.uniform(16.0, 28.0))
            susp_clean = np.where(
                in_patch, 0.45 * amp_ice * np.sin(2.0 * np.pi * f_ice * t_rel + phase), 0.0
            )
            susp_travel = susp_clean + rng.normal(0.0, 0.48, size=n)

        # 3. Thermally lagged tyre-shoulder temperature [deg C] (first-order ODE, tau = 12 s)
        t_init = 18.0 + float(rng.uniform(-0.4, 0.4))
        tyre_temp = np.empty(n, dtype=float)
        tyre_temp[0] = t_init
        alpha_th = dt / max(p.thermal_tau_s, dt)
        for k in range(1, n):
            t_target = t_init + dtemp_eq if in_patch[k] else t_init
            tyre_temp[k] = tyre_temp[k - 1] + alpha_th * (t_target - tyre_temp[k - 1])
        tyre_temp += rng.normal(0.0, 0.015, size=n)

        # Extract real-time (0.5 s window) and late-window physical features
        slip_rt = wheel_slip[rt_mask]
        susp_hf = signal.lfilter(b_hf, a_hf, susp_travel)
        susp_hf_rt = susp_hf[rt_mask]
        susp_raw_rt = susp_travel[rt_mask]
        s_centered = susp_raw_rt - float(np.mean(susp_raw_rt))
        s_std = max(float(np.std(s_centered)), 1e-6)
        upward_skew = float(np.mean((s_centered / s_std) ** 3))

        dtemp_rt = float(np.mean(tyre_temp[rt_mask][-50:]) - tyre_temp[0])
        dtemp_late = float(np.mean(tyre_temp[late_mask]) - tyre_temp[0])

        traces.append(
            BlindSurfaceTrace(
                trace_id=trace_id,
                true_label=lbl,
                t=t,
                wheel_slip=wheel_slip,
                susp_travel_mm=susp_travel,
                tyre_temp_c=tyre_temp,
                feat_slip_mean_rt=float(np.mean(slip_rt)),
                feat_slip_std_rt=float(np.std(slip_rt)),
                feat_slip_peak_rt=float(np.max(slip_rt)),
                feat_susp_hf_rms_mm=float(np.sqrt(np.mean(susp_hf_rt * susp_hf_rt))),
                feat_susp_upward_skew=upward_skew,
                feat_tyre_dtemp_rt_c=dtemp_rt,
                feat_tyre_dtemp_late_c=dtemp_late,
            )
        )

    labels = [tr.true_label for tr in traces]
    x_wheel = np.array(
        [[tr.feat_slip_mean_rt, tr.feat_slip_std_rt, tr.feat_slip_peak_rt] for tr in traces],
        dtype=float,
    )
    x_wheel_susp = np.array(
        [
            [
                tr.feat_slip_mean_rt,
                tr.feat_susp_hf_rms_mm,
                tr.feat_susp_upward_skew,
            ]
            for tr in traces
        ],
        dtype=float,
    )
    x_full = np.array(
        [
            [
                tr.feat_slip_mean_rt,
                tr.feat_susp_hf_rms_mm,
                tr.feat_susp_upward_skew,
                tr.feat_tyre_dtemp_late_c,
            ]
            for tr in traces
        ],
        dtype=float,
    )

    eval_wheel = _loo_nearest_centroid_classify(x_wheel, labels, "wheel_speed_only")
    eval_susp = _loo_nearest_centroid_classify(x_wheel_susp, labels, "wheel_plus_suspension")
    eval_full = _loo_nearest_centroid_classify(x_full, labels, "full_fusion_with_thermal")
    gate_run = _simulate_disagreement_gate(p, rng)

    return KumtagBlindResult(
        params=p,
        traces=tuple(traces),
        wheel_only_eval=eval_wheel,
        wheel_plus_susp_eval=eval_susp,
        full_fusion_eval=eval_full,
        gate_run=gate_run,
    )


@dataclass(frozen=True)
class SuRanForensicsSuite:
    """Combined output of Su Ran's Ch. 84 & Ch. 89 signal forensics experiments."""

    expansion_joint: ExpansionJointResult
    kumtag_blind: KumtagBlindResult

    def metrics(self) -> dict[str, Any]:
        return {
            "ch84_expansion_joint": self.expansion_joint.metrics(),
            "ch89_kumtag_blind_classification": self.kumtag_blind.metrics(),
        }


def run_suran_signal_forensics(
    joint_params: ExpansionJointParams | None = None,
    kumtag_params: KumtagBlindParams | None = None,
) -> SuRanForensicsSuite:
    """Execute both Su Ran signal forensics experiments with deterministic defaults."""
    exp_a = run_expansion_joint_forensics(joint_params)
    exp_b = run_kumtag_blind_forensics(kumtag_params)
    return SuRanForensicsSuite(expansion_joint=exp_a, kumtag_blind=exp_b)
