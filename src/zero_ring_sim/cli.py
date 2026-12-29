"""Reproducible scenario runner. Each command owns only its figure and metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import __version__, plotting
from ._backend import BackendName, HAS_RUST_CORE
from .controller_template import load_controller_from_file, simulate_with_custom_controller
from .cup37_control import Cup37Parameters, run_cup37_benchmark, run_cup37_signal_probe, simulate_cup37
from .telemetry import build_storm_telemetry, build_vehicle_telemetry, save_telemetry
from .vehicle_dynamics import (
    make_finland_140kph_scenario, make_jiading_160kph_scenario, simulate_vehicle,
)


def _vehicle_metrics(result):
    return {
        "max_abs_y_m": round(result.max_abs_y, 4),
        "final_abs_y_m": round(result.final_abs_y, 4),
        "max_abs_yaw_rate_rad_s": round(result.max_abs_yaw_rate, 4),
        "max_abs_beta_deg": round(result.max_abs_beta_deg, 3),
        "max_healthy_rho": round(result.max_healthy_rho, 8),
        "min_residual_margin": round(result.min_avg_margin, 4),  # v1 alias
        "min_avg_margin": round(result.min_avg_margin, 8),
        "min_single_wheel_margin": round(result.min_single_wheel_margin, 8),
        "lane_departed": result.lane_departed,
        "boundary_alarm_triggered": result.boundary_alarm_triggered,
        "boundary_alarm_time_s": result.boundary_alarm_time,
        "boundary_alarm_label": result.boundary_alarm_label,
        "final_speed_kph": round(result.final_speed_kph, 2),
        "max_signed_force_excess_N": result.max_friction_violation,
        "max_friction_violation_N": max(0.0, result.max_friction_violation),
    }


def jiading(out: Path, *, lang: str = "zh", theme: str = "dark", fmt: str = "png") -> dict:
    cfg = make_jiading_160kph_scenario(zero_ring_enabled=True)
    active = simulate_vehicle(cfg)
    base = simulate_vehicle(make_jiading_160kph_scenario(zero_ring_enabled=False))
    plotting.plot_jiading_160kph_comparison(
        active, base, out / f"fig01_jiading_160kph_comparison.{fmt}",
        fault_time=cfg.fault_time, lane_half_width=cfg.lane_half_width,
        lang=lang, theme=theme, fmt=fmt,
    )
    print(f"  peak |Y| {base.max_abs_y:.4f} -> {active.max_abs_y:.4f} m  "
          f"Min Avg Margin {active.min_avg_margin:.2%}  "
          f"Min Single-Wheel Margin {active.min_single_wheel_margin:.2%}")
    return {"jiading_zero_ring": _vehicle_metrics(active),
            "jiading_no_zero_ring_baseline": _vehicle_metrics(base)}


def finland(out: Path, *, lang: str = "zh", theme: str = "dark", fmt: str = "png") -> dict:
    cfg = make_finland_140kph_scenario()
    result = simulate_vehicle(cfg)
    plotting.plot_finland_140kph_friction_circle(
        result, out / f"fig02_finland_140kph_friction_circle.{fmt}",
        mu=cfg.mu, fault_time=cfg.fault_time,
        lang=lang, theme=theme, fmt=fmt,
    )
    peak = result.rho[result.t >= cfg.fault_time].max(axis=0)
    print(f"  {result.boundary_alarm_label} at {result.boundary_alarm_time} s  "
          f"final speed {result.final_speed_kph:.2f} km/h")
    return {"finland_over_limit": {
        **_vehicle_metrics(result),
        "peak_rho_fl": round(float(peak[0]), 4),
        "peak_rho_rl": round(float(peak[2]), 4),
        "peak_rho_rr": round(float(peak[3]), 4),
        "max_mz_deficit_Nm": round(float(np.max(result.mz_deficit)), 2),
    }}


def _cup_metrics(result):
    return {
        "max_contact_force_N": round(result.max_contact_force, 4),
        "max_indentation_mm": round(result.max_indentation_mm, 3),
        "max_water_rise_mm": round(result.max_water_rise_mm, 3),
        "rim_crossed": result.max_water_rise_mm >= result.rim_height_mm,
        "theoretical_unconstrained_water_rise_mm": round(
            result.theoretical_unconstrained_water_rise_mm, 3
        ),
        "freeboard_mm": round(result.freeboard_mm, 2),
        "rim_height_mm": round(result.rim_height_mm, 2),
        "buckled": result.buckled,
        "slipped": result.slipped,
        "spilled": result.spilled,
    }


def cup37(out: Path, *, lang: str = "zh", theme: str = "dark", fmt: str = "png") -> dict:
    params = Cup37Parameters()
    closed, opened = run_cup37_benchmark(params)
    signal = run_cup37_signal_probe(params)
    replay = simulate_cup37(params=params, semg_uv=signal.corrected_uv)
    plotting.plot_cup37_force_control(
        closed, opened, out / f"fig03_cup37_force_control.{fmt}",
        delta_crit_mm=params.delta_crit * 1000,
        lang=lang, theme=theme, fmt=fmt,
    )
    print(f"  ripple {closed.steady_force_p2p:.4f} N  "
          f"rise {closed.max_water_rise_mm:.3f}/{closed.freeboard_mm:.1f} mm  "
          f"open-loop unconstrained {opened.max_water_rise_mm:.3f} mm")
    return {
        "cup37_closed_loop": {
            **_cup_metrics(closed),
            "steady_force_mean_N": round(closed.steady_force_mean, 4),
            "steady_force_p2p_N": round(closed.steady_force_p2p, 4),
            "steady_force_max_err_N": round(closed.steady_force_max_err, 4),
            "steady_force_rms_err_N": round(closed.steady_force_rms_err, 4),
            "steady_indentation_mm": round(closed.steady_indentation_mm, 3),
            "narrowest_force_window_N": float(params.f_buckle - closed.f_slip_min.max()),
        },
        "cup37_open_loop_baseline": _cup_metrics(opened),
        "cup37_signal": {
            **signal.metrics(),
            "replay_steady_force_p2p_N": replay.steady_force_p2p,
            "replay_spilled": replay.spilled,
        },
    }


def jeddah(out: Path, *, lang: str = "zh", theme: str = "dark", fmt: str = "png") -> dict:
    from .jeddah_storm import navigation_sensitivity, simulate_jeddah, simulate_navigation

    active = simulate_jeddah()
    base = simulate_jeddah(zero_ring_enabled=False)
    excess = simulate_jeddah(wind_ms=60)
    nav = simulate_navigation(storm=active)
    plotting.plot_jeddah_34ms_crosswind(
        active, base, excess, nav, out / f"fig04_jeddah_34ms_crosswind.{fmt}",
        lang=lang, theme=theme, fmt=fmt,
    )
    print(f"  peak |Y| {base.max_abs_y:.3f} -> {active.max_abs_y:.3f} m  "
          f"stress test: {excess.boundary_alarm_label}")
    print(f"  navigation drift {nav.drift_per_100m:.3f} m/100 m  "
          f"final error {np.linalg.norm(nav.pure_error[-1]):.2f} -> "
          f"{np.linalg.norm(nav.aided_error[-1]):.2f} m")
    return {
        "jeddah_zero_ring": active.metrics(),
        "jeddah_baseline": base.metrics(),
        "jeddah_over_limit": excess.metrics(),
        "jeddah_navigation": {**nav.metrics(), "sensitivity": navigation_sensitivity(active)},
    }


def envelope(out: Path, *, lang: str = "zh", theme: str = "dark", fmt: str = "png") -> dict:
    from .operating_envelope import scan_operating_envelope

    result = scan_operating_envelope()
    plotting.plot_operating_envelope(
        result, out / f"fig05_operating_envelope_phase.{fmt}",
        lang=lang, theme=theme, fmt=fmt,
    )
    metrics = result.metrics()
    print(" ", metrics["region_counts"])
    return {"operating_envelope": metrics}


def forensics(out: Path, *, lang: str = "zh", theme: str = "dark", fmt: str = "png") -> dict:
    from .signal_forensics import run_suran_signal_forensics

    suite = run_suran_signal_forensics()
    plotting.plot_suran_signal_forensics(
        suite, out / f"fig06_suran_signal_forensics.{fmt}",
        lang=lang, theme=theme, fmt=fmt,
    )
    m = suite.metrics()
    ch84 = m["ch84_expansion_joint"]
    ch89 = m["ch89_kumtag_blind_classification"]
    print(
        f"  Ch.84 false brake {ch84['steel_false_brake_naive_s']:.2f} s -> "
        f"{ch84['steel_false_brake_aligned_s']:.2f} s  |  "
        f"Ch.89 blind LOO {ch89['wheel_speed_only']['correct']}/10 -> "
        f"{ch89['wheel_plus_suspension']['correct']}/10"
    )
    return {"suran_signal_forensics": m}


SCENARIOS = {f.__name__: f for f in (jiading, finland, cup37, jeddah, envelope, forensics)}


def _run_custom_or_export(args: argparse.Namespace) -> None:
    from .jeddah_storm import DEFAULT_MU, DEFAULT_SPEED_KPH, DEFAULT_WIND_MS, simulate_jeddah

    backend: BackendName = args.backend
    scen = args.scenario if args.scenario != "all" else "jeddah"
    engine_tag = f"zero-ring-sim/{'rust' if (backend == 'rust' or (backend == 'auto' and HAS_RUST_CORE)) else 'python'}"

    if args.controller:
        ctrl_path = Path(args.controller)
        ctrl_fn = load_controller_from_file(ctrl_path)
        v0 = args.v0 if args.v0 is not None else DEFAULT_SPEED_KPH
        mu = args.mu if args.mu is not None else DEFAULT_MU
        wind = args.wind if args.wind is not None else DEFAULT_WIND_MS
        res = simulate_with_custom_controller(
            ctrl_fn, v0_kph=v0, mu=mu, wind_ms=wind, seed=args.seed
        )
        payload = build_storm_telemetry(
            res,
            scenario=scen,
            label=f"Custom ({ctrl_path.name}) · {v0:.0f} km/h · mu={mu:.2f} · wind={wind:.0f} m/s",
            controller_name=ctrl_path.stem,
            engine="zero-ring-sim/python-custom",
        )
        print(
            f"  [custom controller: {ctrl_path.name}] peak |Y|={res.max_abs_y:.4f} m  "
            f"max_rho={res.max_healthy_rho:.4f}  lane_departed={res.lane_departed}"
        )
    elif scen in ("jiading", "finland"):
        cfg = (
            make_jiading_160kph_scenario(zero_ring_enabled=True)
            if scen == "jiading"
            else make_finland_140kph_scenario()
        )
        if args.v0 is not None:
            cfg.v0_kph = args.v0
        if args.mu is not None:
            cfg.mu = args.mu
        if args.wind is not None:
            cfg.crosswind_base_mps = -abs(args.wind)
            cfg.crosswind_gust_mps = 0.0
        res = simulate_vehicle(cfg, backend=backend)
        payload = build_vehicle_telemetry(cfg, res, scenario=scen, engine=engine_tag)
        print(
            f"  [{scen}] peak |Y|={res.max_abs_y:.4f} m  max_rho={res.max_healthy_rho:.4f}  "
            f"alarm={res.boundary_alarm_label}"
        )
    else:
        v0 = args.v0 if args.v0 is not None else DEFAULT_SPEED_KPH
        mu = args.mu if args.mu is not None else DEFAULT_MU
        wind = args.wind if args.wind is not None else DEFAULT_WIND_MS
        res = simulate_jeddah(v0_kph=v0, mu=mu, wind_ms=wind, seed=args.seed, backend=backend)
        payload = build_storm_telemetry(
            res,
            scenario="jeddah" if (v0 == DEFAULT_SPEED_KPH and mu == DEFAULT_MU and wind == DEFAULT_WIND_MS) else "custom",
            label=f"Jeddah {v0:.0f} km/h · mu={mu:.2f} · wind={wind:.0f} m/s",
            engine=engine_tag,
        )
        print(
            f"  [storm] peak |Y|={res.max_abs_y:.4f} m  max_rho={res.max_healthy_rho:.4f}  "
            f"alarm={res.boundary_alarm_label}"
        )

    if args.export_telemetry:
        saved = save_telemetry(payload, args.export_telemetry)
        size_kb = saved.stat().st_size / 1024.0
        print(f"  exported zptel/v1.0 -> {saved} ({size_kb:.2f} KB, {len(payload['t'])} frames @ {payload['sample_hz']} Hz)")


def main(argv: list[str] | None = None, *, default_output: Path = Path("figures")) -> None:
    parser = argparse.ArgumentParser(description="ZERO-RING-SIM · Jingxing Zero-Point Racing (#77)")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    parser.add_argument("--output-dir", type=Path, default=default_output,
                        help="figure and JSON directory (default: figures)")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh",
                        help="figure language: zh (Chinese showcase + EN archive header, default) or en (English technical)")
    parser.add_argument("--theme", choices=["dark", "print"], default="dark",
                        help="figure visual theme: dark (#0D1117 archive, default) or print (white paper)")
    parser.add_argument("--format", choices=["png", "svg", "pdf"], default="png", dest="fmt",
                        help="figure output format: png (default, 300 dpi), svg, or pdf")
    parser.add_argument("--no-metrics", action="store_true",
                        help="render figures only without writing simulation_metrics.json")
    parser.add_argument("--v0", type=float, default=None, help="override entry speed [km/h]")
    parser.add_argument("--mu", type=float, default=None, help="override tire friction coefficient [-]")
    parser.add_argument("--wind", type=float, default=None, help="override crosswind magnitude [m/s]")
    parser.add_argument("--seed", type=int, default=77, help="RNG seed for storm gusts (default: 77)")
    parser.add_argument("--controller", type=Path, default=None,
                        help="custom Python controller defining allocate_wheel_torques(state, params)")
    parser.add_argument("--benchmark", action="store_true",
                        help="run Zero-Ring Benchmark v1.0 across 3 tasks under Professor Xu / Academician Zhou DQ gates")
    parser.add_argument("--json", type=Path, default=None, dest="json_out",
                        help="write JSON scorecard when running --benchmark")
    parser.add_argument("--backend", choices=["auto", "rust", "python"], default="auto",
                        help="physics engine backend (default: auto -> Rust PyO3 if available)")
    parser.add_argument("--export-telemetry", type=Path, default=None,
                        help="export 60 Hz zptel/v1.0 black-box telemetry JSON for https://zp77book.github.io/#lab")
    args = parser.parse_args(argv)

    start = perf_counter()
    print(f"ZERO-RING-SIM v{__version__}  |  https://zp77book.github.io/")

    if args.benchmark:
        from .benchmark import benchmark_payload, format_benchmark_table, run_benchmark_suite

        entries = run_benchmark_suite(controller_path=args.controller, seed=args.seed)
        print(format_benchmark_table(entries))
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(benchmark_payload(entries, seed=args.seed), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"  saved benchmark JSON -> {args.json_out}")
        print(f"{perf_counter() - start:.2f} s")
        return

    if args.export_telemetry is not None or args.controller is not None or any(
        x is not None for x in (args.v0, args.mu, args.wind)
    ):
        _run_custom_or_export(args)
        print(f"{perf_counter() - start:.2f} s")
        return

    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    path = out / "simulation_metrics.json"
    runs = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    data = {}
    if args.scenario != "all" and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    for i, name in enumerate(runs, 1):
        print(f"[{i}/{len(runs)}] {name}", flush=True)
        data.update(SCENARIOS[name](out, lang=args.lang, theme=args.theme, fmt=args.fmt))
    if not args.no_metrics:
        payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(payload + "\n", encoding="utf-8")
        tmp.replace(path)
        print(f"{perf_counter() - start:.2f} s  |  {path}")
    else:
        print(f"{perf_counter() - start:.2f} s  |  {out} ({args.lang}/{args.theme}/{args.fmt})")


if __name__ == "__main__":
    main()
