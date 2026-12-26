# Hardening Audit Report (`chore/hardening-audit`)

**Repository**: `zero-ring-sim` (`v4.0.1`) · **Branch**: `chore/hardening-audit`  
**Audit Team**: (1) CI & Release Auditor · (2) Numerical & Parity Test Engineer · (3) Adversarial Reviewer  
**Adversarial Sign-Off**: `APPROVED` (zero blocking defects; zero new dependencies; existing release assets and docs untouched)

---

## 1. CI Workflows, Lockfile & Release/Zenodo Metadata Audit

### 1.1 Manifest & Version Consistency
All active code/package manifests and lockfile agree on **`4.0.1`**:
- `pyproject.toml:7` (`version = "4.0.1"`), `:6,11,32-39` (`name`, `requires-python = ">=3.10"`, `dependencies`, `scripts`)
- `crates/zero-ring-core/Cargo.toml:3` (`version = "4.0.1"`), `:18-19` (`wasm-bindgen = "=0.2.130"`, `pyo3 = "0.23"`, `abi3-py310`)
- `crates/zero-ring-core/Cargo.lock:269-270` (`zero-ring-core` `4.0.1`)
- `crates/zero-ring-core/pyproject.toml:7` (`version = "4.0.1"`)
- `src/zero_ring_sim/__init__.py:98` (`__version__ = "4.0.1"`; `_rust_core.__version__` via `env!("CARGO_PKG_VERSION")` at `crates/zero-ring-core/src/py_api.rs:497`)
- `CITATION.cff:10` (`version: "4.0.1"`, `date-released: "2026-12-22"` at `:11`)

### 1.2 CI & Packaging Hardening Edits Applied
Only `.github/workflows/ci.yml` and `crates/zero-ring-core/pyproject.toml` were updated (validated with `actionlint -verbose`: **0 errors** across both workflows; `prepare_sdist.py` dry-run staged `4.0.1` cleanly):
- **Lockfile enforcement**: Added `--locked` to `cargo test --release --locked` (`.github/workflows/ci.yml:24`), `cargo build --release --locked --target wasm32-unknown-unknown --features wasm` (`:27`), and `maturin develop --release --locked` (`:107`), bounded `"maturin>=1.16,<2.0"` (`:105`), and added `locked = true` to `crates/zero-ring-core/pyproject.toml:25` (matching root `pyproject.toml:68`).
- **PR wheel build & parity matrix**: Expanded `maturin-wheels` from `[ubuntu-latest, windows-latest]` to `[ubuntu-latest, windows-latest, macos-latest]` (`.github/workflows/ci.yml:77`) so Apple Silicon `arm64` FMA/libm parity runs on PRs, added `MPLBACKEND: Agg` (`:79`), `cache: pip` (`:88-89`), UTF-8 file read at `:64`, and cross-OS execution of both `tests/test_rust_python_parity.py` and `tests/test_hardening*.py` against the compiled `_rust_core` extension (`:110-112`).
- **Actions consistency**: Aligned `.github/workflows/ci.yml:17-19,40-43,81-86` to `actions/checkout@v6` (`persist-credentials: false`) and `actions/setup-python@v6`, matching `.github/workflows/release-wheels.yml`.

### 1.3 Release Wheel Matrix & Zenodo/Citation Findings (Read-Only Observations)
- **Release wheel matrix (`.github/workflows/release-wheels.yml:45-56,105`)**: Builds and verifies 5 `cp310-abi3` wheels (`ubuntu-24.04` x86_64, `ubuntu-24.04-arm` aarch64, `windows-2022` x64, `macos-15-intel` x86_64, `macos-15` aarch64) plus 1 sdist `.tar.gz`. Smoke checks in `.github/scripts/check_wheel.py` run under CPython `3.12` only (not the `3.10` ABI3 floor or `3.13+`), and no `win_arm64`/`musllinux` wheels are built.
- **Packaging script caveats**:
  - `.github/scripts/prepare_sdist.py:19-28` checks version parity across `pyproject.toml`, `crates/zero-ring-core/pyproject.toml`, and `Cargo.toml`, but does not check `src/zero_ring_sim/__init__.py` or `CITATION.cff`; `:25-28` checks `GITHUB_REF_NAME == f"v{version}"` whenever `GITHUB_EVENT_NAME == "push"` without checking `GITHUB_REF_TYPE == "tag"`; `:35-43` uses `git ls-files -z` (so newly added tests must be tracked in git prior to building an sdist) and preserves local CRLF if run on Windows with `core.autocrlf=true`.
  - `.github/scripts/check_wheel.py:18,42,67,78-83` runs only `test_rust_python_parity.py` (not `test_hardening_edge_cases.py`), splits `wheel.stem` assuming a 5-part PEP 427 filename (no build tag), and uses `os.defpath` (`".;C:\\bin"` on Windows).
- **Zenodo / Citation metadata**: `CITATION.cff:1-54` is valid CFF v1.2.0 (`MIT`, ORCID `0009-0008-8039-6418`). Top-level `doi:` (`:12`) points to Concept DOI `10.5281/zenodo.25485491` (matching `README.md:6`); `identifiers:` (`:13-19`) lists `v4.0.0` DOI `10.5281/zenodo.25485492` before the Concept DOI with no `v4.0.1`-specific DOI recorded yet. No `.zenodo.json` exists (Zenodo falls back to `CITATION.cff`). Untouched release doc note: `docs/ZP-TR-01_Technical_Report.md:9` header still displays `v4.0.0`.

---

## 2. Numerical, FFI Safety & Cross-Layer Parity Bugs Proven and Fixed

Core nominal physics algorithms and all published benchmark numbers remain bit-compatible. Only concrete FFI `panic = "abort"` crashes (`crates/zero-ring-core/Cargo.toml:25`), `NaN`/`Inf` propagation bugs, and Rust/Python parity drifts proven by new tests were guarded:

| Category | Concrete Defect Proven | Minimal Fix (Exact Locations) |
| :--- | :--- | :--- |
| **FFI `panic = "abort"` OOB / `clamp` / overflow** | Direct `_rust_core.*` calls with `fault_wheel >= 4`, negative `clamp` bounds (`max_steer`, `max_steer_rate`, `mz_cmd_max`, `t_motor_max`, `max_finger_vel`), `dt <= 0`, `duration <= 0`, `n_substeps < 1`, huge step counts, mismatched/empty `simulate_storm_batch_rs` slices, or short `semg_uv` aborted the Python process (`SIGABRT`). | Added validators enforced pre-`py.allow_threads` returning `PyValueError` (`crates/zero-ring-core/src/py_api.rs:19-52,202,256-257,322-323,347-348,433-434,480-481`; `vehicle.rs:98-174,193-219,277-319,348-405`; `storm.rs:35-96,281`; `cup37.rs:200-322`; `wasm_api.rs:416-421`), mirrored 1-to-1 in Python (`vehicle_dynamics.py:57-244,738`; `jeddah_storm.py:144-150`; `operating_envelope.py:196`; `cup37_control.py:49-143`; `controller_template.py:157-158`). |
| **Non-finite (`NaN`/`Inf`) & `-Inf` dB leaks** | Non-finite inputs propagated `NaN` silently; `pulse_uv <= 0` produced `-inf` dB attenuation (`cup37.rs:418` pre-fix); `validate_telemetry_payload` accepted non-finite series values. | Rejected non-finite inputs across all Rust/Python entrypoints, enforced `pulse_uv > 0` (`cup37.rs:316-322`; `cup37_control.py:335-347`), and added finiteness validation to `src/zero_ring_sim/telemetry.py:187-220`. |
| **`fault_time > duration` Python crash** | `vehicle_dynamics.py` called `np.max`/`np.min` on an empty `rho_out[post_fault]` slice (`ValueError: zero-size array`), whereas `vehicle.rs` returned `max_healthy_rho=0.0, min_residual_margin=1.0`. | Guarded empty `post_fault` mask in `src/zero_ring_sim/vehicle_dynamics.py:1100-1109` to match Rust. |
| **1-ULP time-grid 1 ms fault-shift drift** | For durations such as `0.85 s` (`fault_time = 0.20 s`), `(duration * i) / (n - 1)` differed by 1 ULP from `np.linspace`, shifting 3 ms fault detection by 1 full ms (`0.11%` trajectory drift). | Aligned Rust stepping to `i * (duration / (n - 1))` with exact endpoint `duration` (`crates/zero-ring-core/src/vehicle.rs:859-881`; `cup37.rs:627-631,768-772`). |
| **Custom `Cup37Parameters` silent Python fallback & 64-bit seed mismatch** | `cup37_control.py` silently fell back to Python whenever `params != Cup37Parameters(seed=p.seed)` even for explicit `backend="rust"`; `cup37.rs` hardcoded `1000 Hz` IIR taps and truncated 64-bit probe seeds to `u32`. | Extended `simulate_cup37_rs` & `run_cup37_signal_probe_rs` with optional `params` dict (`py_api.rs:355-435,472-493`), added exact bilinear IIR coefficient synthesis (`< 5e-15` vs `scipy.signal` for `fs in (800, 100_000] Hz`, preserving `const` fast-path at `1000 Hz`, `cup37.rs:399-531`), fixed 64-bit `SeedSequence([seed, 37])` entropy (`cup37.rs:638-644`), and removed silent fallback (`cup37_control.py:428-429,553-554`). |

---

## 3. Test Coverage Delta

| Suite | Before | After | Delta | Coverage Added |
| :--- | :---: | :---: | :---: | :--- |
| **Rust (`cargo test --locked`)** | `6` | **`12`** | **`+6` integration tests** | `crates/zero-ring-core/tests/hardening_edge_cases.rs` (444 lines): invalid/non-finite rejection, all 4 `fault_wheel` corners + FL/FR mirror symmetry, zero wind / crawl speed / `fault_time` boundaries, `n_substeps=4` + `25,001`-step vehicle stability, storm/envelope bounds, custom `1250 Hz` + `20,001`-step Cup #37 hold. |
| **Python / PyO3 (`pytest -v`)** | `50` | **`129`** | **`+79` parametrized tests** | `tests/test_hardening_edge_cases.py` (545 lines): `NaN`/`±Inf` & invalid structural/physical `ValueError` non-abort checks across `python`, `rust`, and direct `_rust_core.*`; zero/near-zero & `25,001`/`20,001`-step stability; cross-layer Rust-vs-Python parity across all 4 `fault_wheel`s, `n_substeps=4`, `fault_time > duration`, custom `1000 Hz`/`1250 Hz` Cup #37, 64-bit seeds, and signal probes. |

---

## 4. Adversarial Review Summary & Residual Risks

Adversarial Reviewer verified every modified file and test line-by-line (sign-off granted):
- **Cross-architecture tolerance headroom (`x86_64` vs `aarch64`)**: Measured Rust-vs-Python relative error across 4-wheel `ScenarioConfig` (`<= 6.61e-13` vs `2e-4` threshold, `> 3e8x` margin) and `1000/1250 Hz` Cup #37 (`<= 3.80e-12` vs `1e-4`, `> 2.6e7x` margin; probe `6.47e-10` vs `1e-4`); discontinuous latches (`0.93` saturation, buckling thresholds) retain wide headroom against `libm`/FMA ULP differences.
- **Line endings & cross-OS hygiene**: Zero mixed CRLF/LF files; new files are pure LF; `ci.yml` quotes safely across bash and PowerShell.
- **Non-blocking residual risks (out-of-scope read-only files)**:
  1. New test files must be tracked in git (`git add`/commit) before running `.github/scripts/prepare_sdist.py` (`git ls-files -z`).
  2. `check_wheel.py` in `release-wheels.yml` currently runs only `test_rust_python_parity.py` under CPython `3.12` (while PR `ci.yml` now runs both parity and hardening suites on Ubuntu/Windows/macOS).
  3. Extreme finite magnitudes (e.g., `v0_kph > 1e154`) overflow `vx^2` cleanly without Rust panic/abort; no arbitrary upper speed cap is imposed.
  4. `CITATION.cff` lacks a `v4.0.1` version-specific DOI until minted on Zenodo.

---

## 5. Final Verification Results

| Check | Command | Result |
| :--- | :--- | :--- |
| **Branch & Diff** | `git branch --show-current` & `git status -sb` | `chore/hardening-audit`; clean intended edits only (`dist/`, `main`, release docs untouched) |
| **Rust Suite** | `cargo test --locked` (in `crates/zero-ring-core`) | **12 passed, 0 failed** (`6` unit + `6` integration in `0.50 s`), exit `0` |
| **WASM Target** | `cargo build --release --locked --target wasm32-unknown-unknown --features wasm` | **0 warnings, 0 errors**, exit `0` |
| **Python / PyO3 Suite** | `python -m pytest -v` | **129 passed, 0 failed, 0 skipped** (`63.24 s`), exit `0` |
| **Isolated Release Wheel Smoke Parity** | `python -m maturin build --release --locked --out <TEMP>` -> isolated `venv` (`python -I`, `--only-binary=:all:`) | Built `zero_ring_sim-4.0.1-cp310-abi3-win_amd64.whl` (`311,380 B`); isolated import & Rust/Python parity + FFI `ValueError` non-abort checks passed (`jiading_max_y=0.1793m`, `jeddah_max_y=0.1078m`, `cup37_1250Hz_p2p=0.0906N`), exit `0` |
