"""Tests for the #77 declassified archive plotting system (lang / theme / vector export)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from zero_ring_sim.operating_envelope import scan_operating_envelope
from zero_ring_sim.plotting import (
    configure_style,
    plot_finland_140kph_friction_circle,
    plot_jiading_160kph_comparison,
    plot_operating_envelope,
    plot_suran_signal_forensics,
)
from zero_ring_sim.signal_forensics import run_suran_signal_forensics
from zero_ring_sim.vehicle_dynamics import (
    make_finland_140kph_scenario,
    make_jiading_160kph_scenario,
    simulate_vehicle,
)


def test_plotting_supports_zh_en_dark_print_and_vector_formats(tmp_path):
    active = simulate_vehicle(make_jiading_160kph_scenario(zero_ring_enabled=True))
    base = simulate_vehicle(make_jiading_160kph_scenario(zero_ring_enabled=False))

    png_zh = plot_jiading_160kph_comparison(active, base, tmp_path / "f1_zh.png", lang="zh", theme="dark")
    png_en = plot_jiading_160kph_comparison(active, base, tmp_path / "f1_en.png", lang="en", theme="print")
    svg_out = plot_jiading_160kph_comparison(active, base, tmp_path / "f1_vec.png", lang="en", theme="print", fmt="svg")
    pdf_out = plot_jiading_160kph_comparison(active, base, tmp_path / "f1_doc.png", lang="zh", theme="print", fmt="pdf")

    assert png_zh.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png_en.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert svg_out.suffix == ".svg"
    assert "<svg" in svg_out.read_text(encoding="utf-8")[:512]
    assert pdf_out.suffix == ".pdf"
    assert pdf_out.read_bytes()[:5] == b"%PDF-"


def test_plotting_rejects_invalid_lang_theme_or_format(tmp_path):
    suite = run_suran_signal_forensics()
    with pytest.raises(ValueError):
        plot_suran_signal_forensics(suite, tmp_path / "bad.png", lang="fr")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        configure_style("neon")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        plot_suran_signal_forensics(suite, tmp_path / "bad.png", fmt="bmp")  # type: ignore[arg-type]


def test_cli_lang_theme_format_and_no_metrics_flags(tmp_path):
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "run_all.py"),
            "--scenario",
            "forensics",
            "--lang",
            "en",
            "--theme",
            "print",
            "--format",
            "svg",
            "--no-metrics",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    svg = tmp_path / "fig06_suran_signal_forensics.svg"
    assert svg.is_file()
    assert "<svg" in svg.read_text(encoding="utf-8")[:512]
    assert not (tmp_path / "simulation_metrics.json").exists()
    assert "Su Ran" in svg.read_text(encoding="utf-8")
    assert "en/print/svg" in proc.stdout


def test_fig02_reports_exact_torque_deficit_branch_at_alarm(tmp_path):
    res_fin = simulate_vehicle(make_finland_140kph_scenario())
    svg = plot_finland_140kph_friction_circle(
        res_fin, tmp_path / "fig02.svg", lang="en", theme="dark", fmt="svg"
    )
    txt = svg.read_text(encoding="utf-8")
    assert "0.715 s" in txt
    assert "0.901" in txt
    assert "497" in txt


def test_fig05_annotations_update_dynamically_for_alternate_seed(tmp_path):
    # Compact slice around mu=0.48 & 34 m/s so both seeds finish in ~1 s
    speeds = tuple(float(v) for v in range(100, 165, 5))
    mus = (0.42, 0.48, 0.54)
    winds = (0.0, 18.0, 34.0)

    env77 = scan_operating_envelope(speeds_kph=speeds, mus=mus, winds_ms=winds, seed=77)
    env42 = scan_operating_envelope(speeds_kph=speeds, mus=mus, winds_ms=winds, seed=42)

    svg77 = plot_operating_envelope(env77, tmp_path / "env77.svg", lang="en", fmt="svg").read_text(encoding="utf-8")
    svg42 = plot_operating_envelope(env42, tmp_path / "env42.svg", lang="en", fmt="svg").read_text(encoding="utf-8")

    assert "120 km/h" in svg77 and "125 → amber decel · 145 → fail" in svg77
    assert "125 km/h" in svg42 and "130 → amber decel · 155 → fail" in svg42


def test_fig06_distinguishes_centroid_delay_and_response_peak_shift(tmp_path):
    suite = run_suran_signal_forensics()
    svg_zh = plot_suran_signal_forensics(suite, tmp_path / "f6_zh.svg", lang="zh", fmt="svg").read_text(encoding="utf-8")
    svg_en = plot_suran_signal_forensics(suite, tmp_path / "f6_en.svg", lang="en", fmt="svg").read_text(encoding="utf-8")
    assert "100.2 ms" in svg_zh and "90.0 ms" in svg_zh
    assert "100.2 ms" in svg_en and "90.0 ms" in svg_en
    assert "合成轨迹" in svg_zh and "Synthetic" in svg_en
