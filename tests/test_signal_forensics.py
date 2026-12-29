"""Unit tests for Su Ran's 1000 Hz Signal Forensics module (Ch. 84 & Ch. 89)."""

from __future__ import annotations

import numpy as np
import pytest

from zero_ring_sim.signal_forensics import (
    ExpansionJointParams,
    KumtagBlindParams,
    run_expansion_joint_forensics,
    run_kumtag_blind_forensics,
    run_suran_signal_forensics,
)


def test_ch84_causal_phase_lag_causes_false_brake_and_alignment_eliminates_it():
    res = run_expansion_joint_forensics()

    # Exact 1000 Hz trace shape and finiteness
    assert res.steel_joint.t.shape == (2401,)
    assert np.all(np.isfinite(res.steel_joint.wheel_slip_fast))
    assert np.all(np.isfinite(res.steel_joint.susp_naive_lagged_ms2))
    assert np.all(np.isfinite(res.steel_joint.susp_aligned_env_ms2))

    # Naive uncompensated causal LPF creates genuine group-delay lag and > 0.2 s (~0.40 s) false brake
    assert res.causal_phase_lag_ms > 50.0
    assert res.steel_joint.naive_triggered is True
    assert res.steel_false_triggers_naive >= 1
    assert res.steel_false_brake_naive_s > 0.20
    assert res.steel_false_brake_naive_s == pytest.approx(0.40, abs=0.05)

    # Su Ran's matched-delay aligned cross-check eliminates false triggers on the steel joint
    assert abs(res.aligned_residual_lag_ms) < 5.0
    assert res.steel_joint.aligned_triggered is False
    assert res.steel_false_triggers_aligned == 0
    assert res.steel_false_brake_aligned_s == 0.0

    # True thin-ice patch still triggers rapid aligned detection
    assert res.thin_ice.aligned_triggered is True
    assert res.thin_ice_detect_latency_aligned_ms is not None
    assert 0.0 < res.thin_ice_detect_latency_aligned_ms < 80.0


def test_ch84_higher_naive_cutoff_reduces_causal_phase_lag():
    """Verify causal phase lag is genuinely computed by SciPy DSP, not hardcoded."""
    slow = run_expansion_joint_forensics(ExpansionJointParams(naive_susp_cutoff_hz=3.5))
    fast = run_expansion_joint_forensics(ExpansionJointParams(naive_susp_cutoff_hz=25.0))
    assert slow.causal_phase_lag_ms > fast.causal_phase_lag_ms + 40.0


def test_ch89_blind_10_trace_classification_and_disagreement_gating():
    res = run_kumtag_blind_forensics()

    assert len(res.traces) == 10
    labels = [tr.true_label for tr in res.traces]
    assert labels.count("black_ice") == 5
    assert labels.count("shifting_sand") == 5

    # Wheel-speed-only baseline exhibits real Ch. 89 ambiguity (>= 2/10 misclassified; canon ~4/10)
    assert res.wheel_only_eval.total == 10
    assert res.wheel_only_eval.misclassified >= 2

    # Adding suspension-travel HF vertical excitation resolves blind ambiguity (>= 9/10)
    assert res.wheel_plus_susp_eval.correct >= 9
    assert res.full_fusion_eval.correct >= 9

    # Real-time suspension HF excitation strictly separates shifting sand from black ice
    ice_hf = [tr.feat_susp_hf_rms_mm for tr in res.traces if tr.true_label == "black_ice"]
    sand_hf = [tr.feat_susp_hf_rms_mm for tr in res.traces if tr.true_label == "shifting_sand"]
    assert min(sand_hf) > max(ice_hf) * 2.5

    # Tyre-shoulder temperature lags thermal equilibrium (0.5 s delta << 3.0 s delta)
    sand_rt_dt = np.mean([tr.feat_tyre_dtemp_rt_c for tr in res.traces if tr.true_label == "shifting_sand"])
    sand_late_dt = np.mean([tr.feat_tyre_dtemp_late_c for tr in res.traces if tr.true_label == "shifting_sand"])
    assert 0.0 < sand_rt_dt < sand_late_dt

    # Disagreement gate throttles rear-axle torque-split gain when channels conflict
    gate = res.gate_run
    assert gate.peak_disagreement > 0.5
    assert gate.min_gated_gain < 0.5
    assert gate.ungated_ditch_departure is True
    assert gate.gated_ditch_departure is False
    assert gate.peak_abs_y_gated_m < gate.peak_abs_y_ungated_m


def test_ch89_zero_sand_ridge_collapses_suspension_separation():
    """Verify Ch. 89 features are computed dynamically from waveforms."""
    normal = run_kumtag_blind_forensics(KumtagBlindParams(sand_ridge_amp_mm=4.2))
    flat = run_kumtag_blind_forensics(KumtagBlindParams(sand_ridge_amp_mm=0.1))
    normal_sand = np.mean([tr.feat_susp_hf_rms_mm for tr in normal.traces if tr.true_label == "shifting_sand"])
    flat_sand = np.mean([tr.feat_susp_hf_rms_mm for tr in flat.traces if tr.true_label == "shifting_sand"])
    assert normal_sand > flat_sand * 4.0


def test_suran_signal_forensics_is_deterministic_and_json_clean():
    a = run_suran_signal_forensics()
    b = run_suran_signal_forensics()
    assert a.metrics() == b.metrics()
    m = a.metrics()
    assert m["ch84_expansion_joint"]["canon_context"]["discarded_validation_km"] == 8600
    assert m["ch84_expansion_joint"]["canon_context"]["shadow_validation_km"] == 100000
    assert m["ch89_kumtag_blind_classification"]["v0_kph"] == 150.0
    assert m["ch89_kumtag_blind_classification"]["ambient_temp_c"] == 3.0
