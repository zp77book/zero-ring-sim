"""Tests that custom controller templates execute cleanly when copied outside the repository."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from zero_ring_sim.cli import main as cli_main
from zero_ring_sim.controller_template import (
    load_controller_from_file,
    simulate_with_custom_controller,
)
from zero_ring_sim.jeddah_storm import simulate_jeddah
from zero_ring_sim.telemetry import validate_telemetry_payload

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO_ROOT / "src" / "zero_ring_sim" / "controller_template.py"
STANDALONE_EXAMPLE_PATH = REPO_ROOT / "examples" / "custom_controller.py"


@pytest.mark.parametrize(
    "source_path",
    [TEMPLATE_PATH, STANDALONE_EXAMPLE_PATH],
    ids=["controller_template", "examples_custom_controller"],
)
def test_copied_controller_runs_outside_repo_via_loader_and_cli(
    source_path: Path, tmp_path: Path
) -> None:
    """Copying the controller script into an external tmp_path must never fail with ImportError."""
    external_copy = tmp_path / f"external_{source_path.name}"
    shutil.copy2(source_path, external_copy)

    # 1. Direct loader + custom plant simulation
    fn = load_controller_from_file(external_copy)
    res = simulate_with_custom_controller(fn, v0_kph=120.0, mu=0.48, wind_ms=34.0, seed=77)
    ref = simulate_jeddah(v0_kph=120.0, mu=0.48, wind_ms=34.0, seed=77)
    assert not res.lane_departed
    assert res.max_abs_y == pytest.approx(ref.max_abs_y, rel=1e-3)

    # 2. In-process CLI invocation with --controller and --export-telemetry
    out_zptel = tmp_path / f"{source_path.stem}.zptel.json"
    cli_main([
        "--scenario", "jeddah",
        "--wind", "34",
        "--controller", str(external_copy),
        "--export-telemetry", str(out_zptel),
    ])
    payload = json.loads(out_zptel.read_text(encoding="utf-8"))
    validate_telemetry_payload(payload)
    assert payload["wind_ms"] == 34.0
    assert payload["metrics"]["max_abs_y_m"] == pytest.approx(ref.max_abs_y, rel=1e-3)


def test_python_m_zero_ring_sim_cli_from_external_cwd(tmp_path: Path) -> None:
    """Running `python -m zero_ring_sim.cli --controller <copied>` from an external cwd exits 0."""
    external_copy = tmp_path / "zp_standalone_controller_test.py"
    shutil.copy2(TEMPLATE_PATH, external_copy)
    out_zptel = tmp_path / "subproc_out.zptel.json"

    env = os.environ.copy()
    src_dir = str(REPO_ROOT / "src")
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_py}" if existing_py else src_dir

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "zero_ring_sim.cli",
            "--scenario",
            "jeddah",
            "--wind",
            "34",
            "--controller",
            str(external_copy),
            "--export-telemetry",
            str(out_zptel),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "[custom controller:" in proc.stdout
    payload = json.loads(out_zptel.read_text(encoding="utf-8"))
    validate_telemetry_payload(payload)
