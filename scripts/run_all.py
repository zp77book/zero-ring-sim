#!/usr/bin/env python3
"""Run from any working directory, with or without an editable install."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zero_ring_sim.cli import main

if __name__ == "__main__":
    main(default_output=REPO_ROOT / "figures")
