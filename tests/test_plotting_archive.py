"""Tests for the #77 declassified archive plotting system (lang / theme / vector export)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from zero_ring_sim.plotting import (
    configure_style,
    plot_jiading_160kph_comparison,
    plot_suran_signal_forensics,
)
from zero_ring_sim.signal_forensics import run_suran_signal_forensics
from zero_ring_sim.vehicle_dynamics import make_jiading_160kph_scenario, simulate_vehicle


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
