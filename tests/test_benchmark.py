"""Unit tests for the Zero-Ring Open Control Benchmark v1.0 & Physical DQ Referee."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from zero_ring_sim.benchmark import (
    evaluate_controller,
    run_benchmark_suite,
    zero_ring_reference_controller,
)


def test_builtin_benchmark_baselines_pass_and_dq_as_expected():
    entries = run_benchmark_suite(seed=77)
    by_name = {e.controller_name: e for e in entries}

    ref = by_name["zero_ring_reference"]
    pid = by_name["conservative_pid"]
    naive = by_name["naive_uncontrolled"]
    over = by_name["aggressive_overlimit"]

    # Reference and conservative PD pass all 3 tasks cleanly
    assert ref.passed is True and ref.status == "PASS"
    assert pid.passed is True and pid.status == "PASS"
    assert ref.composite_score > pid.composite_score > 0.0
    assert ref.task1_jiading.max_healthy_rho <= 1.0 + 1e-6
    assert ref.task2_jeddah.max_healthy_rho <= 1.0 + 1e-6
    assert ref.task3_cup37.force_rmse_n < 0.10
    assert ref.task3_cup37.fast_filter_delay_ms < 8.0
    assert not ref.task3_cup37.spilled and not ref.task3_cup37.crushed

    # Naive uncontrolled leaves lane on both vehicle tasks -> DQ
    assert naive.passed is False and naive.status == "DQ"
    assert naive.composite_score == 0.0
    assert "DQ:LANE_DEPARTED" in naive.task1_jiading.dq_reasons
    assert "DQ:LANE_DEPARTED" in naive.task2_jeddah.dq_reasons

    # Aggressive over-limit violates friction circle -> DQ
    assert over.passed is False and over.status == "DQ"
    assert over.composite_score == 0.0
    assert "DQ:FRICTION_CIRCLE_VIOLATION" in over.task1_jiading.dq_reasons
    assert "DQ:FRICTION_CIRCLE_VIOLATION" in over.task2_jeddah.dq_reasons

    # Ranking: PASS entries ranked first in descending composite_score, then DQ entries
    pass_entries = [e for e in entries if e.passed]
    dq_entries = [e for e in entries if not e.passed]
    assert entries[: len(pass_entries)] == sorted(
        pass_entries, key=lambda e: (-e.composite_score, e.controller_name)
    )
    assert entries[len(pass_entries) :] == dq_entries


def test_referee_disqualifies_non_finite_and_over_torque_controllers():
    def nan_controller(state, params):
        if state["fault_active"]:
            return (float("nan"), 0.0, 0.0, 0.0)
        return zero_ring_reference_controller(state, params)

    def over_torque_controller(state, params):
        if state["fault_active"]:
            return (1200.0, 0.0, 1200.0, -1200.0)
        return zero_ring_reference_controller(state, params)

    nan_entry = evaluate_controller("nan_ctrl", nan_controller)
    assert nan_entry.passed is False and nan_entry.composite_score == 0.0
    assert "DQ:NON_FINITE" in nan_entry.task1_jiading.dq_reasons

    ot_entry = evaluate_controller("over_torque_ctrl", over_torque_controller)
    assert ot_entry.passed is False and ot_entry.composite_score == 0.0
    assert "DQ:TORQUE_LIMIT_VIOLATION" in ot_entry.task1_jiading.dq_reasons
    assert "DQ:FRICTION_CIRCLE_VIOLATION" in ot_entry.task1_jiading.dq_reasons


def test_referee_disqualifies_cup37_crush_and_slip_hooks():
    def crush_cup(state, params):
        return 8.5  # Large positive admittance force -> exceeds wall buckling limit

    def drop_cup(state, params):
        return -8.5  # Large negative admittance force -> releases grip below slip limit

    def nan_cup(state, params):
        return float("nan")

    crushed = evaluate_controller("crush_test", zero_ring_reference_controller, cup_hook=crush_cup)
    assert crushed.passed is False and crushed.composite_score == 0.0
    assert crushed.task3_cup37.used_custom_hook is True
    assert crushed.task3_cup37.crushed is True
    assert "DQ:CUP_CRUSHED" in crushed.task3_cup37.dq_reasons

    dropped = evaluate_controller("drop_test", zero_ring_reference_controller, cup_hook=drop_cup)
    assert dropped.passed is False and dropped.composite_score == 0.0
    assert dropped.task3_cup37.slipped is True
    assert "DQ:CUP_SLIPPED" in dropped.task3_cup37.dq_reasons

    nan_entry = evaluate_controller("nan_cup_test", zero_ring_reference_controller, cup_hook=nan_cup)
    assert nan_entry.passed is False and nan_entry.composite_score == 0.0
    assert "DQ:NON_FINITE" in nan_entry.task3_cup37.dq_reasons


def test_benchmark_is_100_percent_deterministic():
    run1 = [e.to_dict() for e in run_benchmark_suite(seed=77)]
    run2 = [e.to_dict() for e in run_benchmark_suite(seed=77)]
    assert run1 == run2


def test_cli_benchmark_with_external_controller_and_json_output(tmp_path):
    root = Path(__file__).resolve().parents[1]
    ctrl = root / "examples" / "custom_controller.py"
    out_json = tmp_path / "scorecard.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "zero_ring_sim.cli",
            "--benchmark",
            "--controller",
            str(ctrl),
            "--json",
            str(out_json),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "Zero-Ring Benchmark v1.0" in proc.stdout
    assert "custom_controller" in proc.stdout

    data = json.loads(out_json.read_text(encoding="utf-8"))
    by_name = {e["controller_name"]: e for e in data["entries"]}
    assert by_name["custom_controller"]["status"] == "PASS"
    assert by_name["custom_controller"]["composite_score"] == pytest.approx(
        by_name["zero_ring_reference"]["composite_score"], abs=1e-9
    )
    assert by_name["naive_uncontrolled"]["status"] == "DQ"
    assert by_name["aggressive_overlimit"]["status"] == "DQ"
