"""Declassified Engineering Archive Plotting System for zero-ring-sim (ZP-TR-01).

Jingxing Zero-Point Racing (#77) | 景行零点车队
Official Homepage: https://zp77book.github.io/

Design System
-------------
- Unified #77 Technical Archive header, KPI summary ribbon, and footer stamp.
- Bilingual support (`lang="zh"` default Chinese showcase + English archive header,
  or `lang="en"` pure English technical edition).
- Dual themes (`theme="dark"` deep carbon `#0D1117` default, or `theme="print"`
  white-background grayscale-safe print edition).
- Vector & raster export (`fmt="png" | "svg" | "pdf"`, or inferred from output suffix).
- Fixed cross-figure semantic palette & grayscale-distinguishable linestyles:
    * Flame Orange (#FF6429) : Zero-Ring / closed-loop / improved scheme / primary result
    * Titanium Silver (#C4CED8, dashed --) : human baseline / open-loop / naive scheme
    * Ice Cyan (#58A6FF)     : sensor signals / auxiliary observations
    * Safe Teal (#35C39A)    : pass / stable region / remaining margin
    * Amber (#E5AF42)        : warning / degraded / approaching limit
    * Limit Crimson (#FF5A60): physical limit / failure / over-limit
- Consistent wheel encoding across Figs. 01, 02, and 04:
    * FL: Cyan solid (-)  |  RL: Titanium dash-dot (-.)  |  RR: Amber dashed (--)  |  FR: Crimson dotted (:)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from .cup37_control import Cup37Result
from .vehicle_dynamics import WHEEL_NAMES, SimulationResult

LangName = Literal["zh", "en"]
ThemeName = Literal["dark", "print"]
FormatName = Literal["png", "svg", "pdf"]

# Legacy module-level constants retained for Notebook 01–03 backward compatibility
BG_DARK = "#0D1117"
PANEL_DARK = "#11161E"
GRID_COLOR = "#1E2633"
SPINE_COLOR = "#303846"
TEXT_PRIMARY = "#EDF2F7"
TITANIUM = "#C4CED8"
SILVER_MUTED = "#8B96A5"
FLAME_ORANGE = "#FF6429"
ICE_CYAN = "#58A6FF"
CRIMSON = "#FF5A60"
SAFE_TEAL = "#35C39A"
AMBER = "#E5AF42"

FOOTER_STAMP = "ZP-TR-01  ·  NUMERICAL SIMULATION  ·  ZERO-RING-SIM v4.1.0  ·  JINGXING #77  ·  https://zp77book.github.io/"


@dataclass(frozen=True)
class ThemePalette:
    name: ThemeName
    bg: str
    panel: str
    card: str
    grid: str
    spine: str
    divider: str
    text_primary: str
    text_secondary: str
    text_muted: str
    orange: str
    silver: str
    cyan: str
    teal: str
    amber: str
    crimson: str
    raw_trace: str
    env_stable: str
    env_decel: str
    env_fail: str
    badge_text: str


DARK_THEME = ThemePalette(
    name="dark",
    bg="#0D1117",
    panel="#11161E",
    card="#151C26",
    grid="#1D2532",
    spine="#2E3745",
    divider="#26303E",
    text_primary="#EDF2F7",
    text_secondary="#C4CED8",
    text_muted="#8A96A6",
    orange="#FF6429",
    silver="#C4CED8",
    cyan="#58A6FF",
    teal="#35C39A",
    amber="#E5AF42",
    crimson="#FF5A60",
    raw_trace="#4A5568",
    env_stable="#175C50",
    env_decel="#B57E28",
    env_fail="#86363E",
    badge_text="#0D1117",
)

PRINT_THEME = ThemePalette(
    name="print",
    bg="#FFFFFF",
    panel="#F8FAFC",
    card="#F1F5F9",
    grid="#E2E8F0",
    spine="#94A3B8",
    divider="#CBD5E1",
    text_primary="#0F172A",
    text_secondary="#334155",
    text_muted="#64748B",
    orange="#D9480F",
    silver="#475569",
    cyan="#0284C7",
    teal="#0F766E",
    amber="#B45309",
    crimson="#DC2626",
    raw_trace="#CBD5E1",
    env_stable="#1D7A67",
    env_decel="#CA8A04",
    env_fail="#B93844",
    badge_text="#FFFFFF",
)


def _get_palette(theme: ThemeName = "dark") -> ThemePalette:
    if theme == "dark":
        return DARK_THEME
    if theme == "print":
        return PRINT_THEME
    raise ValueError(f"Unsupported theme {theme!r}; expected 'dark' or 'print'")


def _validate_lang(lang: str) -> LangName:
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported language {lang!r}; expected 'zh' or 'en'")
    return lang  # type: ignore[return-value]


def _pick_fonts() -> list[str]:
    available = {f.name for f in font_manager.fontManager.ttflist}
    cjk_candidates = [
        "Noto Sans SC",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Microsoft YaHei",
        "Source Han Sans CN",
        "SimHei",
        "PingFang SC",
        "DengXian",
        "DejaVu Sans",
    ]
    chosen = [f for f in cjk_candidates if f in available]
    if "DejaVu Sans" not in chosen:
        chosen.append("DejaVu Sans")
    return chosen


def configure_style(theme: ThemeName = "dark") -> ThemePalette:
    """Apply unified dark archive or print matplotlib theme with upgraded legibility."""
    pal = _get_palette(theme)
    chosen = _pick_fonts()
    plt.rcParams.update(
        {
            "figure.facecolor": pal.bg,
            "axes.facecolor": pal.panel,
            "savefig.facecolor": pal.bg,
            "savefig.edgecolor": pal.bg,
            "text.color": pal.text_primary,
            "axes.labelcolor": pal.text_secondary,
            "axes.edgecolor": pal.spine,
            "axes.titlecolor": pal.text_primary,
            "xtick.color": pal.text_muted,
            "ytick.color": pal.text_muted,
            "grid.color": pal.grid,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.72,
            "axes.grid": True,
            "axes.axisbelow": True,
            "font.family": "sans-serif",
            "font.sans-serif": chosen,
            "axes.unicode_minus": False,
            "legend.facecolor": pal.card,
            "legend.edgecolor": pal.spine,
            "legend.framealpha": 0.94,
            "legend.fontsize": 9.8,
            "axes.titlesize": 12.2,
            "axes.titleweight": "bold",
            "axes.titlepad": 8.0,
            "axes.labelsize": 10.6,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "lines.antialiased": True,
            "svg.fonttype": "none",
        }
    )
    return pal


def configure_dark_style() -> None:
    """Backward-compatible helper applying the dark archive theme."""
    configure_style("dark")


def _style_axes(ax: plt.Axes, pal: ThemePalette | None = None) -> None:
    p = pal or DARK_THEME
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(p.spine)
    ax.spines["bottom"].set_color(p.spine)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=p.text_muted, length=3.5, width=0.8)


def _wheel_style(pal: ThemePalette, wheel_idx: int) -> tuple[str, str, float]:
    """Fixed cross-figure wheel color & linestyle encoding (FL, FR, RL, RR)."""
    table = {
        0: (pal.cyan, "-", 1.95),     # FL
        1: (pal.crimson, ":", 1.45),  # FR (faulted)
        2: (pal.silver, "-.", 1.85),  # RL
        3: (pal.amber, "--", 2.00),   # RR
    }
    return table[wheel_idx]


def _draw_hairline(fig: plt.Figure, y: float, pal: ThemePalette, x0: float = 0.045, x1: float = 0.955) -> None:
    fig.add_artist(
        Line2D([x0, x1], [y, y], transform=fig.transFigure, color=pal.divider, linewidth=0.95)
    )


def _draw_archive_header(
    fig: plt.Figure,
    pal: ThemePalette,
    *,
    fig_num: str,
    section: str,
    title: str,
    subtitle: str,
    kpis: list[tuple[str, str, str]],
    status_pill: tuple[str, str, str] | None = None,
    x0: float = 0.045,
    x1: float = 0.955,
    header_bottom: float = 0.775,
) -> None:
    """Draw the unified #77 declassified archive header + KPI ribbon."""
    # Top archive classification strip
    fig.text(
        x0,
        0.968,
        " 77 ",
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        family="monospace",
        color=pal.badge_text,
        bbox=dict(boxstyle="square,pad=0.22", facecolor=pal.orange, edgecolor="none"),
    )
    fig.text(
        x0 + 0.036,
        0.968,
        f"ZERO-RING   /   {section}",
        ha="left",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        family="monospace",
        color=pal.text_secondary,
    )
    fig.text(
        x1,
        0.968,
        f"ZP-TR-01   ·   FIG. {fig_num} / 06",
        ha="right",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        family="monospace",
        color=pal.text_muted,
    )
    _draw_hairline(fig, 0.946, pal, x0, x1)

    # Main title & concise condition strip
    fig.text(
        x0,
        0.916,
        title,
        ha="left",
        va="center",
        fontsize=19.5,
        fontweight="bold",
        color=pal.text_primary,
    )
    fig.text(
        x0,
        0.880,
        subtitle,
        ha="left",
        va="center",
        fontsize=10.8,
        color=pal.text_muted,
    )

    if status_pill is not None:
        pill_title, pill_sub, pill_col = status_pill
        fig.text(
            x1,
            0.916,
            f"  {pill_title}  ",
            ha="right",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            family="monospace",
            color=pill_col,
            bbox=dict(
                boxstyle="round,pad=0.34",
                facecolor=pal.card,
                edgecolor=pill_col,
                linewidth=1.35,
            ),
        )
        if pill_sub:
            fig.text(
                x1,
                0.880,
                pill_sub,
                ha="right",
                va="center",
                fontsize=9.6,
                fontweight="bold",
                color=pill_col,
            )

    # Hero KPI ribbon
    n_kpi = len(kpis)
    if n_kpi > 0:
        span = x1 - x0
        col_w = span / n_kpi
        y_val = header_bottom + 0.056
        y_lbl = header_bottom + 0.019
        for i, (val, lbl, col) in enumerate(kpis):
            cx = x0 + i * col_w
            if i > 0:
                fig.add_artist(
                    Line2D(
                        [cx - 0.012, cx - 0.012],
                        [header_bottom + 0.010, header_bottom + 0.078],
                        transform=fig.transFigure,
                        color=pal.divider,
                        linewidth=0.85,
                    )
                )
            fig.text(
                cx,
                y_val,
                val,
                ha="left",
                va="center",
                fontsize=22.5 if n_kpi <= 3 else 20.5,
                fontweight="bold",
                color=col,
            )
            fig.text(
                cx,
                y_lbl,
                lbl,
                ha="left",
                va="center",
                fontsize=9.8,
                color=pal.text_secondary,
            )

    _draw_hairline(fig, header_bottom, pal, x0, x1)


def _add_footer(fig: plt.Figure, pal: ThemePalette | None = None, note: str = "") -> None:
    p = pal or DARK_THEME
    _draw_hairline(fig, 0.040, p)
    if note:
        fig.text(
            0.045,
            0.017,
            note,
            ha="left",
            va="center",
            fontsize=8.6,
            color=p.text_muted,
        )
        fig.text(
            0.955,
            0.017,
            "ZP-TR-01  ·  ZERO-RING-SIM v4.1.0  ·  #77  ·  zp77book.github.io",
            ha="right",
            va="center",
            fontsize=8.6,
            color=p.text_muted,
            family="monospace",
        )
    else:
        fig.text(
            0.5,
            0.017,
            FOOTER_STAMP,
            ha="center",
            va="center",
            fontsize=8.6,
            color=p.text_muted,
            family="monospace",
        )


def _resolve_output_path(output_path: Path | str, fmt: FormatName | None) -> tuple[Path, str]:
    out = Path(output_path)
    if fmt is not None:
        ext = fmt.lower().lstrip(".")
        if ext not in ("png", "svg", "pdf"):
            raise ValueError(f"Unsupported format {fmt!r}; expected 'png', 'svg', or 'pdf'")
        out = out.with_suffix(f".{ext}")
    else:
        ext = out.suffix.lower().lstrip(".") or "png"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out, ext


def _export(
    fig: plt.Figure,
    output_path: Path | str,
    pal: ThemePalette,
    *,
    fmt: FormatName | None = None,
    note: str = "",
) -> Path:
    out, ext = _resolve_output_path(output_path, fmt)
    _add_footer(fig, pal, note=note)
    save_kwargs: dict[str, object] = {"facecolor": pal.bg, "edgecolor": pal.bg}
    if ext == "png":
        save_kwargs["dpi"] = 300
    fig.savefig(out, format=ext, **save_kwargs)
    plt.close(fig)
    return out


# ===========================================================================
# FIG. 01 — Jiading 160 km/h Three-Wheel Fault Recovery
# ===========================================================================


def plot_jiading_160kph_comparison(
    res_zr: SimulationResult,
    res_base: SimulationResult,
    output_path: Path | str,
    fault_time: float = 0.5,
    lane_half_width: float = 1.75,
    *,
    lang: LangName = "zh",
    theme: ThemeName = "dark",
    fmt: FormatName | None = None,
) -> Path:
    """Generate Fig. 01 — Jiading 160 km/h hero trajectory + 3 response sub-panels."""
    lang = _validate_lang(lang)
    pal = configure_style(theme)

    reduction_pct = (1.0 - res_zr.max_abs_y / max(res_base.max_abs_y, 1e-9)) * 100.0
    zh = lang == "zh"

    fig = plt.figure(figsize=(14.4, 9.8), dpi=300)
    _draw_archive_header(
        fig,
        pal,
        fig_num="01",
        section="VEHICLE DYNAMICS",
        title="嘉定 · 三轮稳定性" if zh else "Jiading — Three-Wheel Fault Recovery",
        subtitle=(
            f"160 km/h 湿滑路面右前轮失效  ·  μ = 0.32  ·  FR 故障 {fault_time:.2f} s  ·  1000 Hz 扭矩矢量分配"
            if zh
            else f"160 km/h Wet-Ice Right-Front Loss  ·  μ = 0.32  ·  FR Fault @ {fault_time:.2f} s  ·  1000 Hz Allocation"
        ),
        kpis=[
            (
                f"{res_base.max_abs_y:.3f} m",
                "延迟人工修正 · 越过车道边界" if zh else "Delayed Human Driver · Departed",
                pal.silver,
            ),
            (
                f"{res_zr.max_abs_y:.3f} m",
                "ZERO-RING 1.0 · 保持边界内" if zh else "Zero-Ring 1.0 · Stayed in Lane",
                pal.orange,
            ),
            (
                f"−{reduction_pct:.1f}%",
                "横向偏移峰值降幅" if zh else "Peak Lateral Excursion Reduction",
                pal.teal,
            ),
        ],
        header_bottom=0.768,
    )

    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.26, 1.0],
        left=0.062,
        right=0.955,
        top=0.735,
        bottom=0.095,
        wspace=0.25,
        hspace=0.35,
    )

    # --- Hero Panel (a): Full-width proving-ground trajectory ---
    ax1 = fig.add_subplot(gs[0, :])
    _style_axes(ax1, pal)
    x_max = max(float(np.max(res_zr.x_pos)), float(np.max(res_base.x_pos)))
    y_lo = -max(2.65, res_base.max_abs_y + 0.50)
    y_hi = 2.25

    # Restrained proving-ground lane rendering
    ax1.axhspan(-lane_half_width, lane_half_width, color=pal.teal, alpha=0.055, zorder=0)
    ax1.axhspan(lane_half_width, y_hi, color=pal.crimson, alpha=0.045, zorder=0)
    ax1.axhspan(y_lo, -lane_half_width, color=pal.crimson, alpha=0.045, zorder=0)
    ax1.axhline(0.0, color=pal.text_muted, linestyle=(0, (6, 6)), linewidth=0.95, alpha=0.55)
    ax1.axhline(lane_half_width, color=pal.crimson, linestyle="--", linewidth=1.25, alpha=0.85)
    ax1.axhline(
        -lane_half_width,
        color=pal.crimson,
        linestyle="--",
        linewidth=1.25,
        alpha=0.85,
        label=f"车道边界 ±{lane_half_width:g} m" if zh else f"Lane boundary ±{lane_half_width:g} m",
    )

    ax1.plot(
        res_base.x_pos,
        res_base.y_pos,
        color=pal.silver,
        linestyle="--",
        linewidth=2.05,
        alpha=0.92,
        label=(
            f"延迟人工修正 · {res_base.max_abs_y:.3f} m · 越线"
            if zh
            else f"Delayed driver · {res_base.max_abs_y:.3f} m · departed"
        ),
    )
    ax1.plot(
        res_zr.x_pos,
        res_zr.y_pos,
        color=pal.orange,
        linestyle="-",
        linewidth=2.7,
        label=(
            f"ZERO-RING 1.0 · {res_zr.max_abs_y:.3f} m · 边界内"
            if zh
            else f"Zero-Ring 1.0 · {res_zr.max_abs_y:.3f} m · in lane"
        ),
    )

    # FR fault event marker
    idx_f = int(np.argmin(np.abs(res_zr.t - fault_time)))
    xf, yf = float(res_zr.x_pos[idx_f]), float(res_zr.y_pos[idx_f])
    ax1.axvline(xf, color=pal.crimson, linestyle=":", linewidth=1.1, alpha=0.75)
    ax1.scatter([xf], [yf], color=pal.crimson, s=55, zorder=7)
    ax1.annotate(
        f"右前轮失效 ({fault_time:.2f} s)" if zh else f"FR Fault ({fault_time:.2f} s)",
        xy=(xf, yf),
        xytext=(xf + 10.0, 1.02),
        fontsize=9.8,
        fontweight="bold",
        color=pal.crimson,
        arrowprops=dict(arrowstyle="->", color=pal.crimson, lw=1.15),
    )

    # Driver first lane-crossing marker
    crossed = np.where(np.abs(res_base.y_pos) >= lane_half_width)[0]
    if len(crossed) > 0:
        ic = int(crossed[0])
        xc, yc = float(res_base.x_pos[ic]), float(res_base.y_pos[ic])
        ax1.scatter([xc], [yc], color=pal.crimson, marker="x", s=68, linewidths=2.0, zorder=7)
        ax1.annotate(
            f"首次越线  X = {xc:.0f} m" if zh else f"Lane exit  X = {xc:.0f} m",
            xy=(xc, yc),
            xytext=(xc - 36.0, yc - 0.55 if yc < 0 else yc + 0.35),
            fontsize=9.5,
            color=pal.crimson,
            arrowprops=dict(arrowstyle="->", color=pal.crimson, lw=1.0),
        )

    # Peak markers for both trajectories
    pk_zr = int(np.argmax(np.abs(res_zr.y_pos)))
    ax1.scatter([res_zr.x_pos[pk_zr]], [res_zr.y_pos[pk_zr]], color=pal.orange, s=52, zorder=7)
    ax1.annotate(
        f"峰值 {res_zr.max_abs_y:.3f} m" if zh else f"Peak {res_zr.max_abs_y:.3f} m",
        xy=(res_zr.x_pos[pk_zr], res_zr.y_pos[pk_zr]),
        xytext=(res_zr.x_pos[pk_zr] + 12.0, 0.78),
        fontsize=10.0,
        fontweight="bold",
        color=pal.orange,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=pal.card, edgecolor=pal.orange, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=pal.orange, lw=1.15),
    )
    pk_b = int(np.argmax(np.abs(res_base.y_pos)))
    ax1.scatter([res_base.x_pos[pk_b]], [res_base.y_pos[pk_b]], color=pal.silver, s=48, zorder=7)
    ax1.annotate(
        f"基线峰值 {res_base.max_abs_y:.3f} m" if zh else f"Driver peak {res_base.max_abs_y:.3f} m",
        xy=(res_base.x_pos[pk_b], res_base.y_pos[pk_b]),
        xytext=(res_base.x_pos[pk_b] - 4.0, -0.95),
        ha="center",
        fontsize=9.6,
        fontweight="bold",
        color=pal.silver,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=pal.card, edgecolor=pal.silver, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=pal.silver, lw=1.05),
    )

    ax1.set_xlim(0.0, x_max * 1.02)
    ax1.set_ylim(y_lo, y_hi)
    ax1.set_xlabel("纵向行驶距离 X [m]" if zh else "Longitudinal Distance X [m]")
    ax1.set_ylabel("横向位置 Y [m]" if zh else "Lateral Position Y [m]")
    ax1.set_title(
        "(a) 车辆平面轨迹与 3.5 m 测试车道边界（横向比例视觉放大）"
        if zh
        else "(a) Global Trajectory in 3.5 m Test Corridor (Lateral Scale Exaggerated)",
        loc="left",
    )
    ax1.legend(loc="upper right", ncol=3, fontsize=9.8)

    # --- Panel (b): Lateral Offset |Y(t)| ---
    ax2 = fig.add_subplot(gs[1, 0])
    _style_axes(ax2, pal)
    ax2.axvline(fault_time, color=pal.crimson, linestyle=":", linewidth=1.1, alpha=0.8)
    ax2.axhline(lane_half_width, color=pal.crimson, linestyle="--", linewidth=1.2)
    ax2.plot(res_base.t, np.abs(res_base.y_pos), color=pal.silver, linestyle="--", linewidth=1.95,
             label="延迟人工修正" if zh else "Delayed driver")
    ax2.plot(res_zr.t, np.abs(res_zr.y_pos), color=pal.orange, linewidth=2.45, label="ZERO-RING")
    ax2.fill_between(res_zr.t, 0.0, np.abs(res_zr.y_pos), color=pal.orange, alpha=0.11)
    ax2.text(
        res_base.t[-1] * 0.96,
        res_base.max_abs_y - 0.12,
        f"{res_base.max_abs_y:.3f} m",
        ha="right",
        va="top",
        fontsize=9.6,
        fontweight="bold",
        color=pal.silver,
    )
    ax2.text(
        res_zr.t[pk_zr] + 0.15,
        res_zr.max_abs_y + 0.24,
        f"{res_zr.max_abs_y:.3f} m",
        ha="left",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=pal.orange,
    )
    ax2.set_xlim(0.0, float(res_zr.t[-1]))
    ax2.set_ylim(-0.05, max(2.55, res_base.max_abs_y + 0.35))
    ax2.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax2.set_ylabel("横向偏移 |Y| [m]" if zh else "Lateral Offset |Y| [m]")
    ax2.set_title("(b) 横向偏移收敛" if zh else "(b) Lateral Excursion", loc="left")
    ax2.legend(loc="upper left", fontsize=9.2)

    # --- Panel (c): Yaw Rate r(t) ---
    ax3 = fig.add_subplot(gs[1, 1])
    _style_axes(ax3, pal)
    ax3.axvline(fault_time, color=pal.crimson, linestyle=":", linewidth=1.1, alpha=0.8)
    ax3.axhline(0.0, color=pal.spine, linewidth=0.85)
    ax3.plot(
        res_base.t,
        res_base.r,
        color=pal.silver,
        linestyle="--",
        linewidth=1.95,
        label=f"基线 {res_base.max_abs_yaw_rate:.3f}" if zh else f"Driver {res_base.max_abs_yaw_rate:.3f}",
    )
    ax3.plot(
        res_zr.t,
        res_zr.r,
        color=pal.orange,
        linewidth=2.4,
        label=f"ZERO-RING {res_zr.max_abs_yaw_rate:.3f}",
    )
    ax3.fill_between(res_zr.t, 0.0, res_zr.r, color=pal.orange, alpha=0.13)
    ax3.set_xlim(0.0, float(res_zr.t[-1]))
    ax3.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax3.set_ylabel("横摆角速度 r [rad/s]" if zh else "Yaw Rate r [rad/s]")
    ax3.set_title("(c) 横摆角速度响应" if zh else "(c) Yaw Rate", loc="left")
    ax3.legend(loc="lower right", fontsize=9.2)

    # --- Panel (d): 3-Wheel Torque Allocation (Fixed Wheel Palette) ---
    ax4 = fig.add_subplot(gs[1, 2])
    _style_axes(ax4, pal)
    ax4.axvline(fault_time, color=pal.crimson, linestyle=":", linewidth=1.1, alpha=0.8)
    ax4.axhline(0.0, color=pal.spine, linewidth=0.85)
    w_labels = (
        [(0, "FL 再生"), (2, "RL 再生"), (3, "RR 驱动"), (1, "FR 归零")]
        if zh
        else [(0, "FL"), (2, "RL"), (3, "RR"), (1, "FR (0)")]
    )
    for w_idx, w_lbl in w_labels:
        col, ls, lw = _wheel_style(pal, w_idx)
        ax4.plot(res_zr.t, res_zr.t_motor[:, w_idx], color=col, linestyle=ls, linewidth=lw, label=w_lbl)
    ax4.text(
        0.97,
        0.06,
        (
            f"平均裕度 ≥ {res_zr.min_avg_margin:.1%}\n单轮最小 ≥ {res_zr.min_single_wheel_margin:.1%}"
            if zh
            else f"Min avg margin {res_zr.min_avg_margin:.1%}\nMin single wheel {res_zr.min_single_wheel_margin:.1%}"
        ),
        transform=ax4.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color=pal.teal,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=pal.card, edgecolor=pal.teal, lw=0.85),
    )
    ax4.set_xlim(0.0, float(res_zr.t[-1]))
    ax4.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax4.set_ylabel("电机扭矩 T_m [N·m]" if zh else "Motor Torque [N·m]")
    ax4.set_title("(d) 三轮扭矩分配" if zh else "(d) 3-Wheel Allocation", loc="left")
    ax4.legend(loc="upper right", ncol=2, fontsize=8.8, columnspacing=0.8, handlelength=1.8)

    note = (
        "注：主图纵横比例经过视觉放大以清晰展示 3.5 m 车道内偏移；两组驾驶员延迟均为 280 ms。"
        if zh
        else "Note: Lateral axis in (a) is visually exaggerated for corridor clarity; driver delay = 280 ms."
    )
    return _export(fig, output_path, pal, fmt=fmt, note=note)


# ===========================================================================
# FIG. 02 — Finland 140 km/h Friction-Circle Saturation & Limit Test
# ===========================================================================


def plot_finland_140kph_friction_circle(
    res_fin: SimulationResult,
    output_path: Path | str,
    mu: float = 0.14,
    fault_time: float = 0.5,
    *,
    lang: LangName = "zh",
    theme: ThemeName = "dark",
    fmt: FormatName | None = None,
) -> Path:
    """Generate Fig. 02 — Finland 140 km/h limit test with unified friction-circle legend."""
    lang = _validate_lang(lang)
    pal = configure_style(theme)
    zh = lang == "zh"

    t_alarm = res_fin.boundary_alarm_time if res_fin.boundary_alarm_time is not None else fault_time
    dt_alarm_ms = (t_alarm - fault_time) * 1000.0
    post_f = res_fin.t >= fault_time
    pre_alarm = post_f & (res_fin.t <= t_alarm)
    post_alarm = res_fin.t >= t_alarm
    pk_fl = float(np.max(res_fin.rho[post_f, 0]))
    pk_rl = float(np.max(res_fin.rho[post_f, 2]))
    pk_rr = float(np.max(res_fin.rho[post_f, 3]))

    fig = plt.figure(figsize=(14.6, 10.2), dpi=300)
    _draw_archive_header(
        fig,
        pal,
        fig_num="02",
        section="LIMIT TEST",
        title="芬兰 · 摩擦圆极限" if zh else "Finland — Friction-Circle Saturation",
        subtitle=(
            f"140 km/h 极低附着强侧风超界试验  ·  μ = {mu:.2f}  ·  FR 故障 {fault_time:.2f} s  ·  物理摩擦圆上限 ρ = 1.00"
            if zh
            else f"140 km/h Black-Ice & Crosswind Over-Limit Test  ·  μ = {mu:.2f}  ·  FR Fault @ {fault_time:.2f} s"
        ),
        kpis=[
            (
                f"{t_alarm:.3f} s",
                f"触发降速告警（故障后 +{dt_alarm_ms:.0f} ms）" if zh else f"Alarm Triggered (+{dt_alarm_ms:.0f} ms)",
                pal.amber,
            ),
            (
                f"{res_fin.min_single_wheel_margin * 100:.1f}%",
                f"最小单轮裕度（FL 达 {pk_fl * 100:.1f}%）" if zh else f"Min Single-Wheel Margin (FL {pk_fl * 100:.1f}%)",
                pal.crimson,
            ),
            (
                f"{res_fin.final_speed_kph:.1f} km/h",
                "触发提前减速后的末速" if zh else "Final Speed After Early Decel",
                pal.cyan,
            ),
            (
                f"{res_fin.max_abs_y:.2f} m",
                "仍越过 1.75 m 车道边界" if zh else "Peak Offset · Lane Departed",
                pal.crimson,
            ),
        ],
        status_pill=(
            "OUTSIDE OPERATING ENVELOPE",
            "已触发降速请求，车辆仍越过模型车道边界" if zh else "Early decel requested — vehicle still departs lane",
            pal.crimson,
        ),
        header_bottom=0.778,
    )

    gs_outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.00, 1.04],
        left=0.058,
        right=0.945,
        top=0.678,
        bottom=0.090,
        hspace=0.35,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], wspace=0.26)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], wspace=0.27)

    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    wheel_specs = [
        (0, "FL 左前轮" if zh else "FL · Front-Left", pk_fl),
        (2, "RL 左后轮" if zh else "RL · Rear-Left", pk_rl),
        (3, "RR 右后轮" if zh else "RR · Rear-Right", pk_rr),
    ]

    handles_fc, labels_fc = [], []
    for col_i, (w_idx, title_lbl, pk_rho) in enumerate(wheel_specs):
        ax = fig.add_subplot(gs_top[0, col_i])
        ax.set_aspect("equal", adjustable="box")
        for sp in ax.spines.values():
            sp.set_color(pal.spine)
            sp.set_linewidth(0.9)
        ax.tick_params(colors=pal.text_muted)

        f_lim = np.maximum(mu * res_fin.fz[:, w_idx], 1.0)
        nx = res_fin.fx_tire[:, w_idx] / f_lim
        ny = res_fin.fy_tire[:, w_idx] / f_lim

        ax.fill(np.cos(theta), np.sin(theta), color=pal.card, alpha=0.88, zorder=0)
        ax.plot(
            np.cos(theta),
            np.sin(theta),
            color=pal.crimson,
            linestyle="--",
            linewidth=1.6,
            label="物理极限 ρ = 1.00" if zh else "Physical limit ρ = 1.00",
        )
        ax.plot(
            0.94 * np.cos(theta),
            0.94 * np.sin(theta),
            color=pal.text_muted,
            linestyle=":",
            linewidth=1.15,
            label="分配预留 ρ = 0.94" if zh else "Allocator reserve ρ = 0.94",
        )
        ax.axhline(0.0, color=pal.grid, linewidth=0.8)
        ax.axvline(0.0, color=pal.grid, linewidth=0.8)

        # UNIFIED color encoding across ALL 3 friction circles (P0 fix!)
        ax.plot(
            ny[pre_alarm],
            nx[pre_alarm],
            color=pal.cyan,
            linewidth=2.0,
            label="故障 → 告警前" if zh else "Fault → Alarm",
        )
        ax.plot(
            ny[post_alarm],
            nx[post_alarm],
            color=pal.orange,
            linewidth=2.25,
            label="告警后降级阶段" if zh else "Post-alarm decel",
        )

        # Hollow circle at fault start
        idx_start = int(np.argmax(post_f))
        ax.scatter(
            [ny[idx_start]],
            [nx[idx_start]],
            facecolors=pal.panel,
            edgecolors=pal.cyan,
            s=46,
            linewidths=1.6,
            zorder=7,
        )
        # Directional evolution arrow during post-alarm trajectory
        pa_indices = np.where(post_alarm)[0]
        if len(pa_indices) > 250:
            i0 = int(pa_indices[len(pa_indices) // 3])
            i1 = min(i0 + 35, int(pa_indices[-1]))
            if np.hypot(ny[i1] - ny[i0], nx[i1] - nx[i0]) > 0.03:
                ax.annotate(
                    "",
                    xy=(ny[i1], nx[i1]),
                    xytext=(ny[i0], nx[i0]),
                    arrowprops=dict(arrowstyle="->", color=pal.orange, lw=1.4, mutation_scale=11),
                    zorder=8,
                )

        # Peak star marker
        idx_pk = int(np.argmax(res_fin.rho[post_f, w_idx])) + idx_start
        ax.scatter(
            [ny[idx_pk]],
            [nx[idx_pk]],
            color=pal.orange,
            edgecolor=pal.text_primary,
            s=76,
            marker="*",
            zorder=9,
        )

        if pk_rho >= 0.995:
            status_txt, status_col = ("达到极限" if zh else "AT LIMIT"), pal.crimson
        elif pk_rho >= 0.93:
            status_txt, status_col = ("接近极限" if zh else "NEAR LIMIT"), pal.amber
        else:
            status_txt, status_col = ("仍有裕度" if zh else "HEADROOM"), pal.teal

        ax.text(
            0.04,
            0.05,
            f"峰值 {pk_rho * 100:.1f}%  ·  {status_txt}" if zh else f"Peak {pk_rho * 100:.1f}% · {status_txt}",
            transform=ax.transAxes,
            fontsize=9.3,
            fontweight="bold",
            color=status_col,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=pal.bg, edgecolor=status_col, alpha=0.92, lw=0.9),
        )
        ax.set_xlim(-1.18, 1.18)
        ax.set_ylim(-1.18, 1.18)
        ax.set_xlabel("归一化侧向力 Fy/(μ·Fz)" if zh else "Norm. Lateral Fy/(μ·Fz)")
        if col_i == 0:
            ax.set_ylabel("归一化纵向力 Fx/(μ·Fz)" if zh else "Norm. Long. Fx/(μ·Fz)")
            handles_fc, labels_fc = ax.get_legend_handles_labels()
        ax.set_title(f"(a{col_i + 1}) {title_lbl}", loc="left")

    fig.legend(
        handles_fc,
        labels_fc,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.766),
        ncol=4,
        fontsize=9.8,
        frameon=True,
        columnspacing=1.8,
    )

    # --- Bottom-Left (b): Utilization rho(t) & Residual Margin ---
    ax_b = fig.add_subplot(gs_bot[0, 0])
    _style_axes(ax_b, pal)
    ax_b.axvline(fault_time, color=pal.text_muted, linestyle=":", linewidth=1.15)
    ax_b.axhline(1.0, color=pal.crimson, linestyle="--", linewidth=1.35, label="物理极限 1.00" if zh else "Limit 1.00")
    ax_b.axhline(0.94, color=pal.text_muted, linestyle=":", linewidth=1.1, label="分配预留 0.94" if zh else "Reserve 0.94")
    ax_b.axhline(0.93, color=pal.amber, linestyle="-.", linewidth=1.05, label="监督参考 0.93" if zh else "Supv ref 0.93")

    for w_idx, lbl in [(0, "FL"), (2, "RL"), (3, "RR")]:
        col, ls, lw = _wheel_style(pal, w_idx)
        ax_b.plot(res_fin.t, res_fin.rho[:, w_idx], color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax_b.fill_between(
        res_fin.t,
        0.0,
        res_fin.residual_margin,
        color=pal.teal,
        alpha=0.14,
        label=f"三轮均值裕度 (min {res_fin.min_avg_margin * 100:.1f}%)" if zh else f"Mean margin (min {res_fin.min_avg_margin * 100:.1f}%)",
    )
    ax_b.plot(res_fin.t, res_fin.residual_margin, color=pal.teal, linewidth=1.4)

    if res_fin.boundary_alarm_triggered and res_fin.boundary_alarm_time is not None:
        ta = res_fin.boundary_alarm_time
        idx_a = int(np.argmin(np.abs(res_fin.t - ta)))
        rho_at_alarm = float(np.max(res_fin.rho[idx_a, [0, 2, 3]]))
        def_at_alarm = float(res_fin.mz_deficit[idx_a])
        ax_b.axvline(ta, color=pal.orange, linestyle="-", linewidth=2.1)
        ax_b.scatter([ta], [rho_at_alarm], color=pal.orange, edgecolor=pal.text_primary, s=46, zorder=7)
        if rho_at_alarm < 0.93:
            alarm_txt = (
                f"* {ta:.3f} s 触发提前降速请求\n"
                f"ρmax = {rho_at_alarm:.3f} (≥0.88) · 缺口 {def_at_alarm:.0f} N·m (≥320)\n"
                f"持续判据达到 25 ms"
                if zh
                else f"* {ta:.3f} s EARLY_DECEL_REQUEST\n"
                f"ρmax = {rho_at_alarm:.3f} (≥0.88) · deficit {def_at_alarm:.0f} N·m (≥320)\n"
                f"25 ms hold gate satisfied"
            )
        else:
            alarm_txt = (
                f"* {ta:.3f} s 触发提前降速请求\n"
                f"ρmax = {rho_at_alarm:.3f} · 缺口 {def_at_alarm:.0f} N·m\n"
                f"持续判据达到 25 ms"
                if zh
                else f"* {ta:.3f} s EARLY_DECEL_REQUEST\n"
                f"ρmax = {rho_at_alarm:.3f} · deficit {def_at_alarm:.0f} N·m\n"
                f"25 ms hold gate satisfied"
            )
        ax_b.annotate(
            alarm_txt,
            xy=(ta, rho_at_alarm),
            xytext=(ta + 0.56, 0.55),
            fontsize=8.9,
            fontweight="bold",
            color=pal.orange,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=pal.card, edgecolor=pal.orange, lw=1.05),
            arrowprops=dict(arrowstyle="->", color=pal.orange, lw=1.2),
        )

    ax_b.set_xlim(0.0, float(res_fin.t[-1]))
    ax_b.set_ylim(0.0, 1.13)
    ax_b.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax_b.set_ylabel("摩擦圆利用率 ρ / 裕度 [-]" if zh else "Utilization ρ & Margin [-]")
    ax_b.set_title("(b) 三轮利用率饱和与残余裕度坍塌" if zh else "(b) Wheel Utilization & Margin Collapse", loc="left")
    ax_b.legend(loc="lower right", ncol=2, fontsize=8.8, columnspacing=0.9)

    # --- Bottom-Right (c): Yaw Authority Deficit & Speed Reduction ---
    ax_c = fig.add_subplot(gs_bot[0, 1])
    _style_axes(ax_c, pal)
    ax_c.axvline(fault_time, color=pal.text_muted, linestyle=":", linewidth=1.15)
    if res_fin.boundary_alarm_triggered and res_fin.boundary_alarm_time is not None:
        ax_c.axvline(res_fin.boundary_alarm_time, color=pal.orange, linestyle="-", linewidth=1.9)

    mz_req_abs = np.abs(res_fin.mz_cmd)
    max_def = float(np.max(res_fin.mz_deficit))
    ax_c.plot(res_fin.t, mz_req_abs, color=pal.orange, linewidth=2.25, label="需求横摆力矩 |M_z,cmd|" if zh else "Required |M_z,cmd|")
    ax_c.plot(res_fin.t, res_fin.mz_avail, color=pal.silver, linestyle="--", linewidth=1.9, label="三轮可用上限 M_z,avail" if zh else "Available M_z,avail")
    ax_c.fill_between(
        res_fin.t,
        res_fin.mz_avail,
        mz_req_abs,
        where=mz_req_abs > res_fin.mz_avail,
        color=pal.crimson,
        alpha=0.26,
        label=f"力矩缺口（峰值 {max_def:,.0f} N·m）" if zh else f"Deficit (peak {max_def:,.0f} N·m)",
    )
    ax_c.set_xlim(0.0, float(res_fin.t[-1]))
    ax_c.set_ylim(0.0, max(2650.0, float(np.max(mz_req_abs)) * 1.18))
    ax_c.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax_c.set_ylabel("横摆力矩 [N·m]" if zh else "Yaw Moment [N·m]")

    ax_c2 = ax_c.twinx()
    ax_c2.grid(False)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_color(pal.cyan)
    ax_c2.tick_params(axis="y", colors=pal.cyan)
    ax_c2.yaxis.label.set_color(pal.cyan)
    ax_c2.plot(
        res_fin.t,
        res_fin.vx * 3.6,
        color=pal.cyan,
        linestyle="-.",
        linewidth=2.1,
        label=f"车速 {140.0:.0f} → {res_fin.final_speed_kph:.1f} km/h" if zh else f"Speed 140 → {res_fin.final_speed_kph:.1f} km/h",
    )
    ax_c2.set_ylabel("纵向车速 v_x [km/h]" if zh else "Speed v_x [km/h]")
    ax_c2.set_ylim(max(95.0, res_fin.final_speed_kph - 12.0), 148.0)

    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9.0)
    ax_c.set_title("(c) 横摆力矩缺口与降速响应" if zh else "(c) Yaw Authority Deficit & Early Decel", loc="left")

    note = (
        "注：ρ = 1.00 为摩擦圆物理极限，0.94 为分配器预留系数，0.93 为单轮监督参考阈值；监督器另设力矩缺口触发分支。"
        if zh
        else "Note: ρ = 1.00 physical limit, 0.94 allocator reserve, 0.93 single-wheel ref; supervisor also includes a yaw-deficit trigger branch."
    )
    return _export(fig, output_path, pal, fmt=fmt, note=note)


# ===========================================================================
# FIG. 03 — Cup No. 37 Thin-Walled Paper Cup sEMG-Impedance Control
# ===========================================================================


def _draw_cup37_schematic(
    ax: plt.Axes,
    pal: ThemePalette,
    res_cl: Cup37Result,
    res_ol: Cup37Result,
    delta_crit_mm: float,
    zh: bool,
) -> None:
    """Precision vector engineering cross-section of Cup #37 + opposing 5-finger equilibrium."""
    ax.set_facecolor(pal.panel)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.08, 1.08)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_color(pal.spine)
        sp.set_linewidth(0.9)

    # Tapered paper cup silhouette (centered horizontally around x = -0.02)
    cx = -0.02
    x_top_l, x_top_r = cx - 0.25, cx + 0.25
    x_bot_l, x_bot_r = cx - 0.17, cx + 0.17
    y_bot, y_top = 0.28, 0.88
    y_water_init = 0.77
    y_water_peak = 0.815

    # Warm water body fill
    def cup_x(y_val: float, side: int) -> float:
        frac = (y_val - y_bot) / (y_top - y_bot)
        hw = 0.17 + 0.08 * frac
        return cx + side * hw

    xl_w, xr_w = cup_x(y_water_peak, -1), cup_x(y_water_peak, 1)
    water_poly = patches.Polygon(
        [(x_bot_l + 0.01, y_bot + 0.01), (x_bot_r - 0.01, y_bot + 0.01), (xr_w - 0.01, y_water_peak), (xl_w + 0.01, y_water_peak)],
        closed=True,
        facecolor=pal.cyan,
        alpha=0.14,
        edgecolor="none",
    )
    ax.add_patch(water_poly)

    # Cup walls (slightly indented in middle to illustrate "杯壁微凹停住")
    ys_wall = np.linspace(y_bot, y_top, 60)
    indent_profile = 0.020 * np.exp(-0.5 * ((ys_wall - 0.57) / 0.09) ** 2)
    xl_wall = np.array([cup_x(y, -1) for y in ys_wall]) + indent_profile
    xr_wall = np.array([cup_x(y, 1) for y in ys_wall]) - indent_profile
    ax.plot(xl_wall, ys_wall, color=pal.text_primary, linewidth=2.1)
    ax.plot(xr_wall, ys_wall, color=pal.text_primary, linewidth=2.1)
    ax.plot([x_bot_l, x_bot_r], [y_bot, y_bot], color=pal.text_primary, linewidth=2.1)
    ax.plot([x_top_l - 0.015, x_top_r + 0.015], [y_top, y_top], color=pal.text_primary, linewidth=2.4)

    # Water peak meniscus & freeboard callout
    wx = np.linspace(xl_w + 0.012, xr_w - 0.012, 40)
    wy = y_water_peak + 0.008 * np.sin(np.linspace(0, 3 * np.pi, 40))
    ax.plot(wx, wy, color=pal.cyan, linewidth=1.8)
    ax.plot([cup_x(y_water_init, -1) + 0.012, cup_x(y_water_init, 1) - 0.012],
            [y_water_init, y_water_init], color=pal.cyan, linestyle=":", linewidth=1.0, alpha=0.8)

    # Rim freeboard dimension at top-right of cup
    dim_x = cx + 0.31
    ax.annotate("", xy=(dim_x, y_top), xytext=(dim_x, y_water_init),
                arrowprops=dict(arrowstyle="<->", color=pal.crimson, lw=1.15))
    ax.text(
        dim_x + 0.03,
        0.84,
        f"杯沿余高 {res_cl.freeboard_mm:.1f} mm" if zh else f"Freeboard {res_cl.freeboard_mm:.1f} mm",
        fontsize=8.8,
        fontweight="bold",
        color=pal.crimson,
        va="center",
    )
    ax.text(
        dim_x + 0.03,
        0.765,
        f"液面抬升 {res_cl.max_water_rise_mm:.2f} mm" if zh else f"Peak rise {res_cl.max_water_rise_mm:.2f} mm",
        fontsize=8.6,
        color=pal.cyan,
        va="center",
    )

    # Left side: Opposing Thumb 100% -> F
    ax.annotate(
        "",
        xy=(cup_x(0.57, -1) + 0.01, 0.57),
        xytext=(cx - 0.56, 0.57),
        arrowprops=dict(arrowstyle="-|>", color=pal.orange, lw=2.3, mutation_scale=13),
    )
    ax.text(
        cx - 0.58,
        0.63,
        "拇指侧 100%" if zh else "Thumb 100%",
        ha="right",
        va="bottom",
        fontsize=9.3,
        fontweight="bold",
        color=pal.orange,
    )
    ax.text(
        cx - 0.58,
        0.555,
        f"合力 F ≈ {res_cl.steady_force_mean:.2f} N" if zh else f"Net F ≈ {res_cl.steady_force_mean:.2f} N",
        ha="right",
        va="top",
        fontsize=8.8,
        color=pal.text_secondary,
    )

    # Right side: Opposing 4 fingers (35% + 30% + 20% + 15% = 100% -> F)
    finger_specs = (
        [(0.66, "食指 35%"), (0.59, "中指 30%"), (0.52, "无名指 20%"), (0.45, "小指 15%")]
        if zh
        else [(0.66, "Index 35%"), (0.59, "Middle 30%"), (0.52, "Ring 20%"), (0.45, "Pinky 15%")]
    )
    for fy_pos, flbl in finger_specs:
        ax.annotate(
            "",
            xy=(cup_x(fy_pos, 1) - 0.01, fy_pos),
            xytext=(cx + 0.45, fy_pos),
            arrowprops=dict(arrowstyle="-|>", color=pal.orange, lw=1.45, mutation_scale=10),
        )
        ax.text(cx + 0.47, fy_pos, flbl, ha="left", va="center", fontsize=8.6, color=pal.text_secondary)
    ax.text(
        cx + 0.47,
        0.37,
        "对向四指合力 = F" if zh else "Opposing 4 fingers = F",
        ha="left",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=pal.orange,
    )

    # Cup center label
    ax.text(
        cx,
        0.955,
        "CUP No. 37  ·  9/10 满温水（225 mL）" if zh else "CUP No. 37  ·  9/10 Warm Water (225 mL)",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=pal.text_primary,
    )
    ax.text(
        cx,
        0.54,
        f"微凹 {res_cl.max_indentation_mm:.2f} mm\n< 屈曲 {delta_crit_mm:.2f} mm"
        if zh
        else f"Indent {res_cl.max_indentation_mm:.2f}\n< {delta_crit_mm:.2f} mm",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=pal.teal,
    )

    # Bottom unified Peak-vs-Peak comparison strip (resolves P0 peak vs mean inconsistency!)
    box = patches.FancyBboxPatch(
        (-0.94, -0.04),
        1.88,
        0.26,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=pal.card,
        edgecolor=pal.spine,
        linewidth=0.95,
    )
    ax.add_patch(box)
    if zh:
        rows = [
            ("峰值口径对比", "开环基线", "闭环阻抗"),
            ("最大杯壁凹陷（阈值 2.55）", f"{res_ol.max_indentation_mm:.3f} mm", f"{res_cl.max_indentation_mm:.3f} mm"),
            ("等效液面抬升（余高 9.00）", f"{res_ol.max_water_rise_mm:.2f} mm*", f"{res_cl.max_water_rise_mm:.3f} mm"),
            ("仿真判定", "屈曲 · 滑移 · 溢出", "未屈曲 · 未滑移 · 零洒水"),
        ]
    else:
        rows = [
            ("Peak-vs-Peak Metric", "Open-Loop", "Closed-Loop"),
            ("Max Wall Indent (crit 2.55)", f"{res_ol.max_indentation_mm:.3f} mm", f"{res_cl.max_indentation_mm:.3f} mm"),
            ("Max Water Rise (rim 9.00)", f"{res_ol.max_water_rise_mm:.2f} mm*", f"{res_cl.max_water_rise_mm:.3f} mm"),
            ("Verdict", "Buckled · Spilled", "Intact · Zero Spill"),
        ]
    ys_r = [0.185, 0.125, 0.068, 0.010]
    for r_idx, (c0, c1, c2) in enumerate(rows):
        wt = "bold" if r_idx in (0, 3) else "normal"
        ax.text(-0.90, ys_r[r_idx], c0, ha="left", va="center", fontsize=8.3, fontweight=wt, color=pal.text_secondary)
        ax.text(
            0.14,
            ys_r[r_idx],
            c1,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight=wt,
            color=pal.crimson if r_idx == 3 else pal.silver,
        )
        ax.text(
            0.61,
            ys_r[r_idx],
            c2,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=pal.teal if r_idx == 3 else pal.orange,
        )

    ax.set_title("(a) 纸杯剖面、对向五指力平衡与峰值对比" if zh else "(a) Cup Cross-Section, Opposing Equilibrium & Peaks", loc="left")


def plot_cup37_force_control(
    res_cl: Cup37Result,
    res_ol: Cup37Result,
    output_path: Path | str,
    delta_crit_mm: float = 2.55,
    *,
    lang: LangName = "zh",
    theme: ThemeName = "dark",
    fmt: FormatName | None = None,
) -> Path:
    """Generate Fig. 03 — Cup No. 37 bionic hand closed-loop force control."""
    lang = _validate_lang(lang)
    pal = configure_style(theme)
    zh = lang == "zh"

    margin_mm = res_cl.freeboard_mm - res_cl.max_water_rise_mm
    fig = plt.figure(figsize=(14.6, 10.2), dpi=300)
    _draw_archive_header(
        fig,
        pal,
        fig_num="03",
        section="BIONIC CONTROL",
        title="第 37 只纸杯" if zh else "Cup No. 37 — Closed-Loop Grip Control",
        subtitle=(
            "五指肌电仿生手 1000 Hz 阻抗力控闭环  ·  九分满温水（225 mL） ·  含 50 Hz 工频与双次肩部微扰动"
            if zh
            else "5-Finger sEMG Bionic Hand 1000 Hz Impedance Loop  ·  9/10 Warm Water (225 mL)  ·  Shoulder Micro-Jolts"
        ),
        kpis=[
            (
                f"{res_cl.steady_force_p2p:.4f} N",
                "稳态夹持力峰峰值（< 0.10 N）" if zh else "Steady Force Peak-to-Peak (< 0.10 N)",
                pal.orange,
            ),
            (
                f"{res_cl.max_indentation_mm:.3f} mm",
                f"闭环最大凹陷（屈曲阈值 {delta_crit_mm:.2f} mm）" if zh else f"Peak Indent (Buckle Limit {delta_crit_mm:.2f} mm)",
                pal.teal,
            ),
            (
                f"{res_cl.max_water_rise_mm:.3f} mm",
                f"等效液面抬升（杯沿余高 {res_cl.freeboard_mm:.1f} mm）" if zh else f"Peak Water Rise (Rim {res_cl.freeboard_mm:.1f} mm)",
                pal.cyan,
            ),
            (
                "零洒水" if zh else "NO SPILL",
                f"未屈曲 · 未滑移 · 液面余量 {margin_mm:.2f} mm" if zh else f"Intact · Freeboard Margin {margin_mm:.2f} mm",
                pal.teal,
            ),
        ],
        header_bottom=0.772,
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.058,
        right=0.955,
        top=0.738,
        bottom=0.090,
        wspace=0.22,
        hspace=0.34,
    )

    # --- Panel (a): Engineering Schematic + Opposing Force Balance + Peak Table ---
    ax1 = fig.add_subplot(gs[0, 0])
    _draw_cup37_schematic(ax1, pal, res_cl, res_ol, delta_crit_mm, zh)

    # --- Panel (b): Full-Window Force Corridor (0–6 s) ---
    ax2 = fig.add_subplot(gs[0, 1])
    _style_axes(ax2, pal)
    f_buckle = float(res_cl.f_buckle_limit[0])
    corridor = f_buckle - float(np.max(res_cl.f_slip_min))
    ax2.axhline(f_buckle, color=pal.crimson, linestyle="--", linewidth=1.45,
                label=f"屈曲上限 {f_buckle:.2f} N" if zh else f"Buckle limit {f_buckle:.2f} N")
    ax2.plot(res_cl.t, res_cl.f_slip_min, color=pal.cyan, linestyle="-.", linewidth=1.45,
             label="防滑下限" if zh else "Anti-slip floor")
    ax2.fill_between(
        res_cl.t,
        res_cl.f_slip_min,
        f_buckle,
        where=res_cl.t >= 1.15,
        color=pal.teal,
        alpha=0.10,
        label=f"安全窗 ≥ {corridor:.2f} N" if zh else f"Safe corridor ≥ {corridor:.2f} N",
    )
    ax2.plot(res_ol.t, res_ol.f_contact, color=pal.silver, linestyle="--", linewidth=1.75, alpha=0.88,
             label="开环肌电（压溃）" if zh else "Open-loop (buckled)")
    ax2.plot(res_cl.t, res_cl.f_contact, color=pal.orange, linewidth=2.45,
             label="闭环阻抗控制" if zh else "Closed-loop impedance")
    ax2.axvline(3.20, color=pal.amber, linestyle=":", linewidth=1.15)
    ax2.axvline(4.65, color=pal.amber, linestyle=":", linewidth=1.15)
    ax2.text(3.25, f_buckle * 1.05, "肩部微扰动" if zh else "Shoulder jolts", fontsize=8.8, color=pal.amber)
    ax2.set_xlim(0.0, float(res_cl.t[-1]))
    ax2.set_ylim(0.0, 1.15 * max(res_cl.max_contact_force, res_ol.max_contact_force, f_buckle))
    ax2.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax2.set_ylabel("单侧夹持力 F_n [N]" if zh else "Normal Force F_n [N]")
    ax2.set_title("(b) 窄安全窗口闭环夹持力全时程" if zh else "(b) Clamping Force Corridor (Full Horizon)", loc="left")
    ax2.legend(loc="lower right", ncol=2, fontsize=8.8)

    # --- Panel (c): Dedicated Steady-State Clamping Force Zoom (promoted from inset!) ---
    ax3 = fig.add_subplot(gs[1, 0])
    _style_axes(ax3, pal)
    mask_z = (res_cl.t >= 2.2) & (res_cl.t <= 5.8)
    target = float(np.median(res_cl.f_ref[mask_z]))
    span = max(0.085, float(np.max(np.abs(res_cl.f_contact[mask_z] - target))) * 1.55)
    ax3.axhspan(target - 0.05, target + 0.05, color=pal.teal, alpha=0.12,
                label="目标 ±0.05 N（0.10 N 宽）" if zh else "±0.05 N band (0.10 N)")
    ax3.plot(res_cl.t[mask_z], res_cl.f_ref[mask_z], color=pal.text_muted, linestyle=":", linewidth=1.35,
             label="期望参考 F_ref" if zh else "Reference F_ref")
    ax3.plot(res_cl.t[mask_z], res_cl.f_contact[mask_z], color=pal.orange, linewidth=2.2,
             label=f"仿真接触力（P2P {res_cl.steady_force_p2p:.4f} N）" if zh else f"Simulated contact force (P2P {res_cl.steady_force_p2p:.4f} N)")
    ax3.axvline(3.20, color=pal.amber, linestyle=":", linewidth=1.2)
    ax3.axvline(4.65, color=pal.amber, linestyle=":", linewidth=1.2)
    ax3.text(
        0.02,
        0.06,
        (
            f"全保持段 (1.30–6.00 s)：均值 {res_cl.steady_force_mean:.3f} N · 最大误差 {res_cl.steady_force_max_err:.4f} N · RMSE {res_cl.steady_force_rms_err:.4f} N"
            if zh
            else f"Full hold (1.30–6.00 s): Mean {res_cl.steady_force_mean:.3f} N · Max err {res_cl.steady_force_max_err:.4f} N · RMSE {res_cl.steady_force_rms_err:.4f} N"
        ),
        transform=ax3.transAxes,
        fontsize=8.6,
        fontweight="bold",
        color=pal.orange,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=pal.card, edgecolor=pal.orange, lw=0.85),
    )
    ax3.set_xlim(2.2, 5.8)
    ax3.set_ylim(target - span, target + span)
    ax3.set_xlabel("时间 t [s]（稳态提杯保持段）" if zh else "Time t [s] (Steady Hold Window)")
    ax3.set_ylabel("单侧接触力 F_n [N]" if zh else "Contact Force F_n [N]")
    ax3.set_title("(c) 稳态夹持力微波动局部放大（抗震颤与扰动）" if zh else "(c) Steady-State Force Regulation (Zoomed)", loc="left")
    ax3.legend(loc="upper right", fontsize=9.0)

    # --- Panel (d): Stacked Wall Indentation + Rim Freeboard (unified peak metrics!) ---
    gs_d = gs[1, 1].subgridspec(2, 1, hspace=0.18)
    ax4a = fig.add_subplot(gs_d[0])
    ax4b = fig.add_subplot(gs_d[1], sharex=ax4a)
    _style_axes(ax4a, pal)
    _style_axes(ax4b, pal)

    # Top: Wall indentation (peak vs peak)
    ax4a.axhline(delta_crit_mm, color=pal.crimson, linestyle="--", linewidth=1.35,
                 label=f"屈曲阈值 {delta_crit_mm:.2f} mm" if zh else f"Buckle {delta_crit_mm:.2f} mm")
    ax4a.plot(res_ol.t, res_ol.delta_wall_mm, color=pal.silver, linestyle="--", linewidth=1.65,
              label=f"开环峰值 {res_ol.max_indentation_mm:.2f} mm" if zh else f"Open peak {res_ol.max_indentation_mm:.2f} mm")
    ax4a.plot(res_cl.t, res_cl.delta_wall_mm, color=pal.orange, linewidth=2.25,
              label=f"闭环峰值 {res_cl.max_indentation_mm:.2f} mm" if zh else f"Closed peak {res_cl.max_indentation_mm:.2f} mm")
    ax4a.set_ylim(0.0, max(delta_crit_mm * 1.4, res_ol.max_indentation_mm * 1.38))
    ax4a.set_ylabel("凹陷 δ [mm]" if zh else "Indent [mm]")
    ax4a.tick_params(labelbottom=False)
    ax4a.legend(loc="upper left", ncol=3, fontsize=8.4, columnspacing=0.8)
    ax4a.set_title("(d) 杯壁凹陷变形（上）与杯沿液面抬升（下）" if zh else "(d) Wall Indentation (Top) & Rim Freeboard (Bottom)", loc="left")

    # Bottom: Water freeboard (cropped cleanly so 9.00 mm rim & 3.55 mm curve are vivid!)
    y_free_top = 13.2
    ax4b.axhline(res_cl.freeboard_mm, color=pal.crimson, linestyle="--", linewidth=1.4,
                 label=f"杯沿余高 {res_cl.freeboard_mm:.1f} mm" if zh else f"Rim {res_cl.freeboard_mm:.1f} mm")
    ax4b.axhspan(res_cl.freeboard_mm, y_free_top, color=pal.crimson, alpha=0.09)
    ax4b.plot(res_ol.t, np.minimum(res_ol.water_rise_mm, y_free_top + 0.5), color=pal.silver, linestyle="--", linewidth=1.65,
              label=f"开环理论值 {res_ol.max_water_rise_mm:.1f} mm*" if zh else f"Open theory {res_ol.max_water_rise_mm:.1f} mm*")
    ax4b.plot(res_cl.t, res_cl.water_rise_mm, color=pal.orange, linewidth=2.25,
              label=f"闭环峰值 {res_cl.max_water_rise_mm:.2f} mm" if zh else f"Closed peak {res_cl.max_water_rise_mm:.2f} mm")
    ax4b.plot(res_cl.t, np.abs(res_cl.slosh_mm), color=pal.cyan, linewidth=1.35, alpha=0.9,
              label="晃动 |η(t)|" if zh else "Slosh |η(t)|")
    ax4b.set_xlim(0.0, float(res_cl.t[-1]))
    ax4b.set_ylim(0.0, y_free_top)
    ax4b.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax4b.set_ylabel("抬升 [mm]" if zh else "Rise [mm]")
    ax4b.legend(loc="center right", bbox_to_anchor=(0.995, 0.54), ncol=2, fontsize=8.2, columnspacing=0.8)

    note = (
        "* 注：开环 34.07 mm 为忽略杯沿溢出后失水的理论等效抬升（实已溢出）；拇指 100% 与对向四指（35%+30%+20%+15%）形成等值合力 F。"
        if zh
        else "* Open-loop 34.07 mm is the theoretical unconstrained rise ignoring spill; thumb 100% balances opposing 4 fingers (35+30+20+15%)."
    )
    return _export(fig, output_path, pal, fmt=fmt, note=note)


# ===========================================================================
# FIG. 04 — Jeddah 34 m/s Black-Storm Crosswind & 32 km Navigation
# ===========================================================================


def plot_jeddah_34ms_crosswind(
    active,
    baseline,
    stress,
    nav,
    output_path: Path | str,
    *,
    lang: LangName = "zh",
    theme: ThemeName = "dark",
    fmt: FormatName | None = None,
) -> Path:
    """Generate Fig. 04 — cleanly split into Zone A (4.5 s dynamics) & Zone B (32 km nav)."""
    from .jeddah_storm import FAULT_TIME, LANE_HALF_WIDTH

    lang = _validate_lang(lang)
    pal = configure_style(theme)
    zh = lang == "zh"

    red_pct = (1.0 - active.max_abs_y / max(baseline.max_abs_y, 1e-9)) * 100.0
    pure_end = float(np.linalg.norm(nav.pure_error[-1]))
    unanc_end = float(np.linalg.norm(nav.unanchored_error[-1]))
    aided_end = float(np.linalg.norm(nav.aided_error[-1]))

    fig = plt.figure(figsize=(14.8, 10.6), dpi=300)
    _draw_archive_header(
        fig,
        pal,
        fig_num="04",
        section="EXTREME CONDITIONS",
        title="吉达 · 黑风暴" if zh else "Jeddah — Crosswind Disturbance Rejection",
        subtitle=(
            f"34 m/s 基础侧风 + 湍流右前轮失效  ·  120 km/h · μ = {active.mu:.2f} · 32 km 无 GPS 航位推算（seed {active.seed}）"
            if zh
            else f"34 m/s Crosswind + Turbulence RF Loss  ·  120 km/h · μ = {active.mu:.2f} · 32 km Dead Reckoning (seed {active.seed})"
        ),
        kpis=[
            (
                f"{baseline.max_abs_y:.3f} m",
                "延迟人工修正 · 越线" if zh else "Delayed Driver · Departed",
                pal.silver,
            ),
            (
                f"{active.max_abs_y:.3f} m",
                f"ZERO-RING · 偏移降幅 −{red_pct:.1f}%" if zh else f"Zero-Ring · −{red_pct:.1f}% Peak Offset",
                pal.orange,
            ),
            (
                f"{aided_end:.2f} m",
                f"32 km 终点误差（纯推算 {pure_end:,.0f} m）" if zh else f"32 km Final Nav Error (Odom {pure_end:,.0f} m)",
                pal.cyan,
            ),
            (
                f"{stress.max_abs_y:.2f} m",
                f"60 m/s 独立极限测试（{stress.boundary_alarm_time:.2f} s 告警仍越线）"
                if zh
                else f"60 m/s Limit Test ({stress.boundary_alarm_time:.2f} s Alarm · Departed)",
                pal.crimson,
            ),
        ],
        header_bottom=0.785,
    )

    # Explicit non-overlapping Zone A & Zone B bands (zero label collision!)
    fig.text(
        0.045,
        0.758,
        "ZONE A  ·  4.5 s 瞬态三轮降级稳定性（1000 Hz）与 60 m/s 极限对照"
        if zh
        else "ZONE A  ·  4.5 s TRANSIENT 3-WHEEL STABILITY (1000 Hz) & 60 m/s LIMIT COMPARISON",
        fontsize=9.6,
        fontweight="bold",
        color=pal.orange,
    )
    _draw_hairline(fig, 0.415, pal)
    fig.text(
        0.045,
        0.388,
        "ZONE B  ·  32 km 赛段失去外部定位后的航位推算误差（±1σ，14.2 km 测绘地标修正）"
        if zh
        else "ZONE B  ·  32 KM GPS-DENIED DEAD-RECKONING ERRORS (±1σ, 14.2 KM LANDMARK FIX)",
        fontsize=9.6,
        fontweight="bold",
        color=pal.cyan,
    )

    # --- ZONE A: 3 columns (Lateral Excursion | Split Yaw+Lyapunov | 3-Wheel Torques) ---
    gs_a = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.22, 1.05, 1.0],
        left=0.058,
        right=0.955,
        top=0.715,
        bottom=0.478,
        wspace=0.25,
    )

    # (a) Lateral excursion + structured 34 vs 60 m/s limit mini-card
    ax_a = fig.add_subplot(gs_a[0])
    _style_axes(ax_a, pal)
    ax_a.axvline(FAULT_TIME, color=pal.amber, linestyle=":", linewidth=1.2)
    ax_a.axhspan(-LANE_HALF_WIDTH, LANE_HALF_WIDTH, color=pal.teal, alpha=0.075)
    for sign in (-1, 1):
        ax_a.axhline(sign * LANE_HALF_WIDTH, color=pal.crimson, linestyle="--", linewidth=1.1)
    ax_a.plot(baseline.t, baseline.y_pos, color=pal.silver, linestyle="--", linewidth=2.0,
              label=f"人工基线 {baseline.max_abs_y:.3f} m" if zh else f"Driver {baseline.max_abs_y:.3f} m")
    ax_a.plot(active.t, active.y_pos, color=pal.orange, linewidth=2.5,
              label=f"ZERO-RING {active.max_abs_y:.3f} m")
    ax_a.set_xlim(0.0, float(active.t[-1]))
    ax_a.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax_a.set_ylabel("横向偏移 Y [m]" if zh else "Lateral Offset Y [m]")
    ax_a.set_title("(a) 34 m/s 横向偏移与极限对照" if zh else "(a) 34 m/s Excursion & Limit Check", loc="left")
    ax_a.legend(loc="lower left", fontsize=9.0)

    # Structured 34 m/s vs 60 m/s side-by-side comparison box
    card_txt = (
        f"风速极限对照 (ZERO-RING)\n"
        f"34 m/s : {active.max_abs_y:.3f} m  ·  保持边界内\n"
        f"60 m/s : {stress.max_abs_y:.3f} m  ·  {stress.boundary_alarm_time:.2f} s 告警仍越线"
        if zh
        else f"Crosswind Limit Check\n"
        f"34 m/s : {active.max_abs_y:.3f} m · In lane\n"
        f"60 m/s : {stress.max_abs_y:.3f} m · Alarm @ {stress.boundary_alarm_time:.2f} s"
    )
    ax_a.text(
        0.03,
        0.95,
        card_txt,
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        color=pal.text_primary,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=pal.card, edgecolor=pal.amber, lw=0.95, alpha=0.95),
    )

    # (b) Yaw rate (top) and Lyapunov V(t) (bottom) — NO mixed dual y-axis!
    gs_b = gs_a[1].subgridspec(2, 1, hspace=0.16)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharex=ax_b1)
    _style_axes(ax_b1, pal)
    _style_axes(ax_b2, pal)
    ax_b1.axvline(FAULT_TIME, color=pal.amber, linestyle=":", linewidth=1.1)
    ax_b1.axhline(0.0, color=pal.spine, linewidth=0.8)
    ax_b1.plot(baseline.t, baseline.r, color=pal.silver, linestyle="--", linewidth=1.75,
               label="人工基线" if zh else "Driver")
    ax_b1.plot(active.t, active.r, color=pal.orange, linewidth=2.1, label="ZERO-RING")
    ax_b1.set_ylabel("r [rad/s]")
    ax_b1.tick_params(labelbottom=False)
    ax_b1.legend(loc="upper right", fontsize=8.4)
    ax_b1.set_title("(b) 横摆角速度与 Lyapunov 能量" if zh else "(b) Yaw Rate & Lyapunov V(t)", loc="left")

    ax_b2.axvline(FAULT_TIME, color=pal.amber, linestyle=":", linewidth=1.1)
    ax_b2.plot(active.t, active.energy, color=pal.amber, linewidth=2.0, label="V(t) · ZERO-RING")
    ax_b2.fill_between(active.t, 0.0, active.energy, color=pal.amber, alpha=0.14)
    ax_b2.set_xlim(0.0, float(active.t[-1]))
    ax_b2.set_ylim(0.0, active.peak_energy * 1.25)
    ax_b2.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax_b2.set_ylabel("V(t) [J]")
    ax_b2.legend(loc="upper right", fontsize=8.4)

    # (c) 3-Wheel Motor Torques (consistent wheel encoding)
    ax_c = fig.add_subplot(gs_a[2])
    _style_axes(ax_c, pal)
    ax_c.axvline(FAULT_TIME, color=pal.amber, linestyle=":", linewidth=1.1)
    ax_c.axhline(0.0, color=pal.spine, linewidth=0.8)
    for w_idx in (0, 2, 3):
        col, ls, lw = _wheel_style(pal, w_idx)
        ax_c.plot(active.t, active.t_motor[:, w_idx], color=col, linestyle=ls, linewidth=lw, label=WHEEL_NAMES[w_idx])
    ax_c.set_xlim(0.0, float(active.t[-1]))
    ax_c.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax_c.set_ylabel("电机扭矩 [N·m]" if zh else "Torque [N·m]")
    ax_c.set_title("(c) 三轮驱动与再生扭矩" if zh else "(c) 3-Wheel Torque Allocation", loc="left")
    ax_c.legend(loc="lower right", ncol=3, fontsize=8.8, columnspacing=0.8)

    # --- ZONE B: 32 km Dead-Reckoning Navigation (Along-Track & Cross-Track side by side) ---
    gs_nav = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        left=0.058,
        right=0.955,
        top=0.340,
        bottom=0.095,
        wspace=0.22,
    )
    km = nav.distance_m / 1000.0
    link_km = float(km[nav.anchor_index])
    axis_titles = (
        [("(d1) 沿路方向误差（Along-Track ±1σ）", "沿路误差 [m]"), ("(d2) 跨路方向误差（Cross-Track ±1σ）", "跨路误差 [m]")]
        if zh
        else [("(d1) Along-Track Navigation Error (±1σ)", "Along-Track [m]"), ("(d2) Cross-Track Navigation Error (±1σ)", "Cross-Track [m]")]
    )

    for j, (t_str, y_str) in enumerate(axis_titles):
        ax_n = fig.add_subplot(gs_nav[j])
        _style_axes(ax_n, pal)
        ax_n.axhline(0.0, color=pal.spine, linewidth=0.8)
        for err, sig, col, ls, lw, lbl in (
            (
                nav.pure_error,
                nav.pure_sigma,
                pal.silver,
                "--",
                1.6,
                f"纯里程推算 ({pure_end:,.0f} m)" if zh else f"Pure odometry ({pure_end:,.0f} m)",
            ),
            (
                nav.unanchored_error,
                nav.unanchored_sigma,
                pal.amber,
                "-.",
                1.7,
                f"路书融合无定锚 ({unanc_end:,.0f} m)" if zh else f"Notes, no fix ({unanc_end:,.0f} m)",
            ),
            (
                nav.aided_error,
                nav.aided_sigma,
                pal.orange,
                "-",
                2.25,
                f"路书 + 14.2 km 定锚 ({aided_end:.2f} m)" if zh else f"Notes + 14.2 km fix ({aided_end:.2f} m)",
            ),
        ):
            ax_n.plot(km, err[:, j], color=col, linestyle=ls, linewidth=lw, label=lbl)
            ax_n.fill_between(km, err[:, j] - sig[:, j], err[:, j] + sig[:, j], color=col, alpha=0.09, lw=0)

        ax_n.axvline(link_km, color=pal.cyan, linestyle="--", linewidth=1.5)
        ylim_n = ax_n.get_ylim()
        ax_n.annotate(
            f"14.2 km 地标定位修正" if zh else "14.2 km landmark fix",
            xy=(link_km, ylim_n[1] * 0.72),
            xytext=(link_km + 1.8, ylim_n[1] * 0.78),
            fontsize=9.1,
            fontweight="bold",
            color=pal.cyan,
            arrowprops=dict(arrowstyle="->", color=pal.cyan, lw=1.1),
        )
        ax_n.set_xlim(float(km[0]), float(km[-1]))
        ax_n.set_xlabel("赛段里程 [km]" if zh else "Stage Distance [km]")
        ax_n.set_ylabel(y_str)
        ax_n.set_title(t_str, loc="left")
        if j == 0:
            ax_n.legend(loc="upper left", fontsize=8.8)

    note = (
        f"注：未定锚融合方案每百米 RMS 漂移 {nav.drift_per_100m:.2f} m；14.2 km 测绘地标核对将 32 km 终点误差从 {unanc_end:,.1f} m 压至 {aided_end:.2f} m。"
        if zh
        else f"Note: Unanchored fusion drifts {nav.drift_per_100m:.2f} m RMS/100 m; landmark fix at 14.2 km cuts final error from {unanc_end:,.1f} m to {aided_end:.2f} m."
    )
    return _export(fig, output_path, pal, fmt=fmt, note=note)


# ===========================================================================
# FIG. 05 — * Operating Envelope (with Jeddah 120 km/h Critical Zoom!)
# ===========================================================================


def plot_operating_envelope(
    result,
    output_path: Path | str,
    *,
    lang: LangName = "zh",
    theme: ThemeName = "dark",
    fmt: FormatName | None = None,
) -> Path:
    """Generate Fig. 05 — Unsmoothed 3-wind operating envelope + Jeddah 120 km/h critical zoom."""
    from .operating_envelope import reference_points

    lang = _validate_lang(lang)
    pal = configure_style(theme)
    zh = lang == "zh"

    m = result.metrics()
    counts = m["region_counts"]
    n_total = int(m["total_cells"])
    n_stable = int(counts["STABLE"])
    n_decel = int(counts["EARLY_DECEL_REQUEST"])
    n_fail = int(counts["OUTSIDE"])
    red_info = m["outside_region"]
    n_dep = int(red_info["lane_departures"])
    n_unset = int(red_info["in_lane_but_unsettled"])

    # Dynamically compute transition speeds along the Jeddah slice (34 m/s, mu = 0.48)
    idx_34 = int(np.argmin(np.abs(result.winds_ms - 34.0)))
    wind_34 = float(result.winds_ms[idx_34])
    mu_idx_full = int(np.argmin(np.abs(result.mus - 0.48)))
    mu_ref = float(result.mus[mu_idx_full])
    row_ref = result.regions[idx_34][mu_idx_full, :]
    green_spds = result.speeds_kph[row_ref == 0]
    amber_spds = result.speeds_kph[row_ref == 1]
    red_spds = result.speeds_kph[row_ref == 2]
    last_green = float(green_spds[-1]) if len(green_spds) > 0 else None
    first_amber = float(amber_spds[0]) if len(amber_spds) > 0 else None
    first_red = float(red_spds[0]) if len(red_spds) > 0 else None

    kpi4_val = f"{last_green:g} km/h" if last_green is not None else "N/A"
    kpi4_lbl = (
        f"{wind_34:g} m/s · μ={mu_ref:.2f} 最后绿色采样点 (seed {result.seed})"
        if zh
        else f"{wind_34:g} m/s · μ={mu_ref:.2f} Last Green Cell (seed {result.seed})"
    )

    fig = plt.figure(figsize=(15.0, 10.2), dpi=300)
    _draw_archive_header(
        fig,
        pal,
        fig_num="05",
        section="OPERATING ENVELOPE",
        title="适用边界 *" if zh else "Operating Envelope*",
        subtitle=(
            f"三档基础侧风 × 56 档附着系数 μ × 21 档车速  ·  {n_total:,} 个配对扫描工况（{2 * n_total:,} 次积分，seed {result.seed}）"
            if zh
            else f"3 Base Crosswinds × 56 Adhesion Levels × 21 Speeds  ·  {n_total:,} Paired Grid Cases ({2 * n_total:,} Runs, seed {result.seed})"
        ),
        kpis=[
            (
                f"{n_stable:,}",
                f"稳定收敛（{100 * n_stable / n_total:.1f}%）" if zh else f"Stable Convergence ({100 * n_stable / n_total:.1f}%)",
                pal.teal,
            ),
            (
                f"{n_decel:,}",
                f"告警并降速收敛（{100 * n_decel / n_total:.1f}%）" if zh else f"Early Decel & Settle ({100 * n_decel / n_total:.1f}%)",
                pal.amber,
            ),
            (
                f"{n_fail:,}",
                f"未通过判据（{n_dep} 越线 · {n_unset} 未收敛）" if zh else f"Fails Criteria ({n_dep} depart · {n_unset} unsettled)",
                pal.crimson,
            ),
            (
                kpi4_val,
                kpi4_lbl,
                pal.orange,
            ),
        ],
        header_bottom=0.780,
    )

    gs_outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.24, 0.88],
        left=0.056,
        right=0.958,
        top=0.684,
        bottom=0.092,
        hspace=0.36,
    )
    n_slices = len(result.winds_ms)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, n_slices, subplot_spec=gs_outer[0], wspace=0.14)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.48, 1.0], wspace=0.22)

    palette_list = [pal.env_stable, pal.env_decel, pal.env_fail]
    cmap = ListedColormap(palette_list)
    legend_labels = (
        ["稳定收敛", "告警并降速收敛", "未通过适用性判据"]
        if zh
        else ["Stable", "Early decel & settle", "Fails applicability criteria"]
    )

    slice_stats: list[tuple[float, int, int, int]] = []
    for i, wind in enumerate(result.winds_ms):
        ax = fig.add_subplot(gs_top[0, i])
        reg = result.regions[i]
        s0 = int(np.count_nonzero(reg == 0))
        s1 = int(np.count_nonzero(reg == 1))
        s2 = int(np.count_nonzero(reg == 2))
        s_tot = reg.size
        slice_stats.append((float(wind), s0, s1, s2))

        ax.grid(False)
        ax.pcolormesh(
            result.speeds_kph,
            result.mus,
            reg,
            cmap=cmap,
            vmin=-0.5,
            vmax=2.5,
            shading="nearest",
        )
        ax.set_axisbelow(False)
        ax.grid(True, lw=0.45, color="white", alpha=0.12)
        for sp in ax.spines.values():
            sp.set_color(pal.spine)
            sp.set_linewidth(0.95)
        ax.tick_params(colors=pal.text_muted)

        fail_pct = 100.0 * s2 / max(s_tot, 1)
        ax.set_title(
            f"({chr(97 + i)}) {wind:g} m/s  ·  未通过 {fail_pct:.1f}%"
            if zh
            else f"({chr(97 + i)}) {wind:g} m/s  ·  Fail {fail_pct:.1f}%",
            loc="left",
            fontsize=11.8,
        )
        ax.set_xlabel("入场车速 [km/h]" if zh else "Entry Speed [km/h]")
        if i == 0:
            ax.set_ylabel("路面附着系数 μ" if zh else "Tire Adhesion μ")
        else:
            ax.tick_params(labelleft=False)

        # Reference scenario markers (hollow = projection onto nearest wind slice; filled = exact slice)
        for name, (speed, mu_val, magnitude) in reference_points().items():
            if i != int(np.argmin(np.abs(result.winds_ms - magnitude))):
                continue
            if not (
                result.speeds_kph[0] <= speed <= result.speeds_kph[-1]
                and result.mus[0] <= mu_val <= result.mus[-1]
            ):
                continue
            exact = bool(np.isclose(magnitude, wind))
            ax.scatter(
                speed,
                mu_val,
                marker="o",
                s=88,
                linewidths=2.0,
                edgecolors="#FFFFFF",
                facecolors=pal.orange if exact else "none",
                zorder=6,
            )
            if name == "jiading":
                lbl_pt = f"嘉定投影 {speed:g} / {mu_val:.2f}\n({magnitude:g} m/s)" if zh else f"Jiading proj {speed:g}/{mu_val:.2f}\n({magnitude:g} m/s)"
                offs, ha_a = (-10, 16), "right"
            elif name == "finland":
                lbl_pt = f"芬兰峰值投影 {speed:g} / {mu_val:.2f}\n({magnitude:g} m/s 阵风)" if zh else f"Finland peak proj {speed:g}/{mu_val:.2f}\n({magnitude:g} m/s peak)"
                offs, ha_a = (-8, 22), "right"
            else:
                lbl_pt = f"吉达 {speed:g} / {mu_val:.2f}\n(真实采样点)" if zh else f"Jeddah {speed:g}/{mu_val:.2f}\n(exact grid)"
                offs, ha_a = (-10, 26), "right"
            ax.annotate(
                lbl_pt,
                xy=(speed, mu_val),
                xytext=offs,
                textcoords="offset points",
                ha=ha_a,
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#0D1117", alpha=0.84, edgecolor="none"),
                arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.0),
                zorder=7,
            )

        # Draw zoom rectangle on the 34 m/s slice around Jeddah (100–155 km/h, mu 0.41–0.55)
        if np.isclose(wind, 34.0):
            rect = patches.Rectangle(
                (97.5, 0.405),
                55.0,
                0.15,
                linewidth=1.5,
                edgecolor="#FFFFFF",
                facecolor="none",
                linestyle="--",
                zorder=5,
            )
            ax.add_patch(rect)

    # Shared region legend cleanly above the 3 heatmaps
    fig.legend(
        handles=[patches.Patch(facecolor=c, edgecolor=pal.spine, label=l) for c, l in zip(palette_list, legend_labels)],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.768),
        ncol=3,
        fontsize=10.2,
        frameon=True,
        columnspacing=2.2,
    )

    # --- Bottom-Left (d): Enlarged Jeddah Critical Boundary Zoom (dynamic transition bounds) ---
    ax_z = fig.add_subplot(gs_bot[0])
    zoom_max_spd = max(150.0, (first_red + 5.0) if first_red is not None else 150.0)
    zoom_max_spd = min(zoom_max_spd, float(result.speeds_kph[-1]))
    spd_mask = (result.speeds_kph >= 100.0) & (result.speeds_kph <= zoom_max_spd)
    mu_mask = (result.mus >= 0.41) & (result.mus <= 0.55)
    spds_z = result.speeds_kph[spd_mask]
    mus_z = result.mus[mu_mask]
    reg_z = result.regions[idx_34][np.ix_(mu_mask, spd_mask)]

    ax_z.grid(False)
    ax_z.pcolormesh(
        spds_z,
        mus_z,
        reg_z,
        cmap=cmap,
        vmin=-0.5,
        vmax=2.5,
        shading="nearest",
        edgecolors=pal.bg,
        linewidth=0.7,
    )
    for sp in ax_z.spines.values():
        sp.set_color(pal.spine)
    ax_z.tick_params(colors=pal.text_muted)

    # Highlight the exact mu = 0.48 discrete row!
    mu_row_idx = int(np.argmin(np.abs(mus_z - 0.48)))
    mu_exact = float(mus_z[mu_row_idx])
    dmu = float(mus_z[1] - mus_z[0]) if len(mus_z) > 1 else 0.01
    dsp = float(spds_z[1] - spds_z[0]) if len(spds_z) > 1 else 5.0
    row_box = patches.Rectangle(
        (float(spds_z[0]) - 0.5 * dsp, mu_exact - 0.5 * dmu),
        float(spds_z[-1] - spds_z[0]) + dsp,
        dmu,
        linewidth=1.5,
        edgecolor="#FFFFFF",
        facecolor="none",
        alpha=0.82,
        zorder=5,
    )
    ax_z.add_patch(row_box)

    # Fixed novel Jeddah reference point (orange filled circle at 120 km/h)
    jeddah_ref_spd = 120.0
    if spds_z[0] <= jeddah_ref_spd <= spds_z[-1]:
        ax_z.scatter(
            [jeddah_ref_spd],
            [mu_exact],
            marker="o",
            s=105,
            facecolors=pal.orange,
            edgecolors="#FFFFFF",
            linewidths=2.1,
            zorder=7,
        )

    # Dynamically highlight the scanned last green cell with a crisp white cell outline
    anchor_spd = last_green if last_green is not None else jeddah_ref_spd
    if last_green is not None and spds_z[0] <= last_green <= spds_z[-1]:
        green_cell_box = patches.Rectangle(
            (last_green - 0.5 * dsp, mu_exact - 0.5 * dmu),
            dsp,
            dmu,
            linewidth=2.4,
            edgecolor="#FFFFFF",
            facecolor="none",
            zorder=6,
        )
        ax_z.add_patch(green_cell_box)

    trans_parts: list[str] = []
    if first_amber is not None:
        trans_parts.append(f"{first_amber:g} 转黄降速" if zh else f"{first_amber:g} → amber decel")
    if first_red is not None:
        trans_parts.append(f"{first_red:g} 转红未通过" if zh else f"{first_red:g} → fail")
    trans_line = " · ".join(trans_parts)

    if last_green is not None and np.isclose(last_green, jeddah_ref_spd):
        zoom_hdr = (
            f"吉达参考 {jeddah_ref_spd:g} km/h · 最后绿色采样点"
            if zh
            else f"Jeddah ref {jeddah_ref_spd:g} km/h · last green cell"
        )
    elif last_green is not None:
        zoom_hdr = (
            f"最后绿色采样点 {last_green:g} km/h (吉达参考 {jeddah_ref_spd:g})"
            if zh
            else f"Last green cell {last_green:g} km/h (Jeddah ref {jeddah_ref_spd:g})"
        )
    else:
        zoom_hdr = f"吉达参考 {jeddah_ref_spd:g} km/h" if zh else f"Jeddah ref {jeddah_ref_spd:g} km/h"

    zoom_txt = f"{zoom_hdr}\n({trans_line})" if trans_line else zoom_hdr
    ax_z.annotate(
        zoom_txt,
        xy=(anchor_spd, mu_exact),
        xytext=(min(anchor_spd + 4.0, float(spds_z[-1]) - 22.0), mu_exact + 0.043),
        fontsize=9.1,
        fontweight="bold",
        color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0D1117", edgecolor=pal.orange, lw=1.1, alpha=0.93),
        arrowprops=dict(arrowstyle="->", color=pal.orange, lw=1.35),
        zorder=8,
    )
    ax_z.set_xticks(spds_z)
    ax_z.set_xlabel(f"入场车速 [km/h]（{dsp:g} km/h 离散采样步长）" if zh else f"Entry Speed [km/h] ({dsp:g} km/h discrete grid)")
    ax_z.set_ylabel("附着系数 μ" if zh else "Adhesion μ")
    ax_z.set_title(
        f"(d) {wind_34:g} m/s 吉达临界边界局部放大（白框标出 μ = {mu_exact:.2f} 行与最后绿格）"
        if zh
        else f"(d) {wind_34:g} m/s Critical Boundary Zoom (μ = {mu_exact:.2f} Row & Last Green Cell)",
        loc="left",
    )

    # --- Bottom-Right (e): Wind-Escalation Grid Share Breakdown ---
    ax_bar = fig.add_subplot(gs_bot[1])
    _style_axes(ax_bar, pal)
    ax_bar.grid(False)
    y_pos = np.arange(len(slice_stats))
    y_lbls = [f"{w:g} m/s" for w, _, _, _ in slice_stats]
    p0 = np.array([100.0 * s0 / (s0 + s1 + s2) for _, s0, s1, s2 in slice_stats])
    p1 = np.array([100.0 * s1 / (s0 + s1 + s2) for _, s0, s1, s2 in slice_stats])
    p2 = np.array([100.0 * s2 / (s0 + s1 + s2) for _, s0, s1, s2 in slice_stats])

    ax_bar.barh(y_pos, p0, height=0.52, color=pal.env_stable, edgecolor=pal.bg, linewidth=0.8)
    ax_bar.barh(y_pos, p1, left=p0, height=0.52, color=pal.env_decel, edgecolor=pal.bg, linewidth=0.8)
    ax_bar.barh(y_pos, p2, left=p0 + p1, height=0.52, color=pal.env_fail, edgecolor=pal.bg, linewidth=0.8)

    for yi in range(len(slice_stats)):
        if p0[yi] >= 12.0:
            ax_bar.text(p0[yi] / 2.0, yi, f"{p0[yi]:.1f}%", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#FFFFFF")
        if p1[yi] >= 8.5:
            ax_bar.text(p0[yi] + p1[yi] / 2.0, yi, f"{p1[yi]:.1f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#FFFFFF")
        if p2[yi] >= 10.0:
            ax_bar.text(p0[yi] + p1[yi] + p2[yi] / 2.0, yi, f"{p2[yi]:.1f}%", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#FFFFFF")
        else:
            ax_bar.text(101.2, yi, f"{p2[yi]:.1f}%", ha="left", va="center", fontsize=9.2, fontweight="bold", color=pal.crimson)

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(y_lbls, fontsize=10.4, fontweight="bold", color=pal.text_primary)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.0, 110.0)
    ax_bar.set_xlabel("给定扫描网格内工况占比 [%]" if zh else "Share of Scanned Grid Cells [%]")
    ax_bar.set_title("(e) 侧风增强导致的适用区坍缩" if zh else "(e) Envelope Contraction Across Wind Slices", loc="left")

    note = (
        "注：未对网格阶梯边缘做平滑；空心点为参考工况向相邻风速切片的投影；网格占比仅反映扫描空间定义，不代表现实事故概率。"
        if zh
        else "Note: Unsmoothed discrete grid; open markers project v1 references onto nearest wind slice; percentages reflect grid share only."
    )
    return _export(fig, output_path, pal, fmt=fmt, note=note)


# ===========================================================================
# FIG. 06 — Su Ran 1000 Hz Signal Forensics (Ch. 84 & Ch. 89)
# ===========================================================================


def plot_suran_signal_forensics(
    suite,
    output_path: Path | str,
    *,
    lang: LangName = "zh",
    theme: ThemeName = "dark",
    fmt: FormatName | None = None,
) -> Path:
    """Generate Fig. 06 — Su Ran's Ch. 84 & Ch. 89 1000 Hz signal forensics (zero mixed dual axes)."""
    lang = _validate_lang(lang)
    pal = configure_style(theme)
    zh = lang == "zh"

    exp_a = suite.expansion_joint
    exp_b = suite.kumtag_blind
    joint = exp_a.steel_joint
    ice = exp_a.thin_ice
    gate = exp_b.gate_run

    t_naive_ms = exp_a.thin_ice_detect_latency_naive_ms or 0.0
    t_align_ms = exp_a.thin_ice_detect_latency_aligned_ms or 0.0
    dt_cost_ms = t_align_ms - t_naive_ms

    fig = plt.figure(figsize=(14.8, 10.4), dpi=300)
    _draw_archive_header(
        fig,
        pal,
        fig_num="06",
        section="SIGNAL FORENSICS",
        title="苏然 · 信号取证" if zh else "Su Ran — Signal Forensics",
        subtitle=(
            "1000 Hz 因果滤波延迟审计（雨夜桥面钢伸缩缝） ·  150 km/h、3 °C 合成盲测留一验证（黑冰 vs 流沙）"
            if zh
            else "1000 Hz Causal Filter Delay Audit (Wet Steel Expansion Joint)  ·  150 km/h, 3 °C Synthetic Blind LOO Forensics"
        ),
        kpis=[
            (
                f"{exp_a.causal_phase_lag_ms:.1f} ms",
                "两通道滤波器能量重心延迟差" if zh else "Inter-Channel Filter Centroid Delay",
                pal.amber,
            ),
            (
                f"{exp_a.steel_false_brake_naive_s * 1000:.0f} → 0 ms",
                f"钢缝误刹消除（真冰 {t_naive_ms:.0f} → {t_align_ms:.0f} ms）"
                if zh
                else f"Joint False Brake (Ice {t_naive_ms:.0f}→{t_align_ms:.0f} ms)",
                pal.orange,
            ),
            (
                f"{exp_b.wheel_only_eval.correct}/10 → {exp_b.wheel_plus_susp_eval.correct}/10",
                "10 条合成轨迹留一验证" if zh else "10-Trace Synthetic LOO Accuracy",
                pal.teal,
            ),
            (
                f"{gate.peak_abs_y_ungated_m:.2f} → {gate.peak_abs_y_gated_m:.2f} m",
                "冲突降权防冲沟横向偏移" if zh else "Disagreement-Gated Excursion",
                pal.orange,
            ),
        ],
        header_bottom=0.775,
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.058,
        right=0.942,
        top=0.738,
        bottom=0.090,
        wspace=0.28,
        hspace=0.36,
    )

    m_a = (joint.t >= 0.70) & (joint.t <= 1.38)
    t_a = joint.t[m_a]

    # --- Panel (a): Ch. 84 Wet Steel Expansion Joint with explicit 100.2 ms phase-lag arrow ---
    ax1 = fig.add_subplot(gs[0, 0])
    _style_axes(ax1, pal)
    ax1.axvline(exp_a.params.event_time, color=pal.text_muted, linestyle=":", linewidth=1.15)
    ax1.axhline(exp_a.params.slip_threshold, color=pal.cyan, linestyle="--", linewidth=0.95, alpha=0.75)

    b_mask = joint.brake_cmd_naive[m_a] > 0.5
    if np.any(b_mask):
        ax1.fill_between(
            t_a,
            0.0,
            0.225,
            where=b_mask,
            color=pal.crimson,
            alpha=0.14,
            label=f"朴素误刹 {exp_a.steel_false_brake_naive_s * 1000:.0f} ms" if zh else f"Naive false brake {exp_a.steel_false_brake_naive_s * 1000:.0f} ms",
        )
    ax1.plot(t_a, joint.wheel_slip_fast[m_a], color=pal.cyan, linewidth=2.1,
             label="轮速滑移 κ (28 Hz)" if zh else "Wheel slip κ (28 Hz)")
    ax1.set_xlim(0.70, 1.38)
    ax1.set_ylim(-0.01, 0.225)
    ax1.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax1.set_ylabel("轮速滑移 κ [-]" if zh else "Wheel Slip κ [-]", color=pal.cyan)
    ax1.tick_params(axis="y", colors=pal.cyan)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(pal.orange)
    ax1_r.tick_params(axis="y", colors=pal.orange)
    ax1_r.set_ylabel("悬架冲击包络 [m/s²]" if zh else "Susp. Shock [m/s²]", color=pal.orange)
    ax1_r.axhline(exp_a.params.susp_veto_threshold_ms2, color=pal.amber, linestyle=":", linewidth=1.0)
    ax1_r.plot(t_a, joint.susp_naive_lagged_ms2[m_a], color=pal.silver, linestyle="--", linewidth=1.9,
               label="朴素因果低通（滞后）" if zh else "Naive causal LPF (lagged)")
    ax1_r.plot(t_a, joint.susp_aligned_env_ms2[m_a], color=pal.orange, linewidth=2.35,
               label="苏然对齐包络（0 误刹）" if zh else "Aligned shock (0 false brake)")
    y1r_max = max(28.0, float(np.max(joint.susp_aligned_env_ms2[m_a])) * 1.24)
    ax1_r.set_ylim(0.0, y1r_max)

    # Explicit horizontal double-headed arrow measuring exact response peak shift between curves
    t_pk_align = float(joint.t[int(np.argmax(joint.susp_aligned_env_ms2))])
    t_pk_naive = float(joint.t[int(np.argmax(joint.susp_naive_lagged_ms2))])
    peak_shift_ms = (t_pk_naive - t_pk_align) * 1000.0
    y_arrow = 12.2
    ax1_r.annotate(
        "",
        xy=(t_pk_naive, y_arrow),
        xytext=(t_pk_align, y_arrow),
        arrowprops=dict(arrowstyle="<->", color=pal.amber, lw=1.65, mutation_scale=11),
        zorder=8,
    )
    ax1_r.text(
        t_pk_naive + 0.015,
        y_arrow,
        f"本次响应峰值间隔 {peak_shift_ms:.1f} ms" if zh else f"Response peak shift {peak_shift_ms:.1f} ms",
        ha="left",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color=pal.amber,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=pal.card, edgecolor=pal.amber, lw=0.85),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h1r, l1r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h1r, l1 + l1r, loc="upper right", fontsize=8.4)
    ax1.set_title("(a) 第 84 章雨夜钢伸缩缝：相位滞后与误刹抑制" if zh else "(a) Ch. 84 Steel Expansion Joint: Lag & False-Brake Rejection", loc="left")

    # --- Panel (b): Ch. 84 True Thin-Ice Control — 3 clean stacked strips (ZERO mixed dual axes!) ---
    gs_b = gs[0, 1].subgridspec(3, 1, height_ratios=[1.15, 0.95, 0.90], hspace=0.14)
    ax2a = fig.add_subplot(gs_b[0])
    ax2b = fig.add_subplot(gs_b[1], sharex=ax2a)
    ax2c = fig.add_subplot(gs_b[2], sharex=ax2a)
    for ax_sub in (ax2a, ax2b, ax2c):
        _style_axes(ax_sub, pal)
        ax_sub.axvline(exp_a.params.event_time, color=pal.text_muted, linestyle=":", linewidth=1.05)

    # Strip 1: Wheel slip + true-ice detect band
    a_mask = ice.brake_cmd_aligned[m_a] > 0.5
    if np.any(a_mask):
        ax2a.fill_between(t_a, 0.0, 0.25, where=a_mask, color=pal.teal, alpha=0.16,
                          label=f"对齐检出 {t_align_ms:.0f} ms (+{dt_cost_ms:.0f} ms 代价)" if zh else f"Aligned detect {t_align_ms:.0f} ms (+{dt_cost_ms:.0f} ms)")
    ax2a.axhline(exp_a.params.slip_threshold, color=pal.cyan, linestyle="--", linewidth=0.95, alpha=0.8)
    ax2a.plot(t_a, ice.wheel_slip_fast[m_a], color=pal.cyan, linewidth=2.1, label="真薄冰滑移 κ" if zh else "Thin-ice slip κ")
    ax2a.set_ylim(-0.01, 0.25)
    ax2a.set_ylabel("滑移 κ" if zh else "Slip κ")
    ax2a.tick_params(labelbottom=False)
    ax2a.legend(loc="lower right", fontsize=8.3)
    ax2a.set_title("(b) 第 84 章真薄冰对照（三通道分轴，无量纲混用）" if zh else "(b) Ch. 84 True Thin Ice (Dedicated Per-Channel Axes)", loc="left")

    # Strip 2: Suspension shock staying flat well below 4.5 m/s² veto limit
    ax2b.axhline(exp_a.params.susp_veto_threshold_ms2, color=pal.crimson, linestyle="--", linewidth=1.1,
                 label="冲击否决线 4.5 m/s²" if zh else "Veto limit 4.5 m/s²")
    ax2b.plot(t_a, ice.susp_aligned_env_ms2[m_a], color=pal.silver, linewidth=1.7,
              label="对齐悬架冲击（平滑）" if zh else "Aligned shock (smooth)")
    ax2b.set_ylim(0.0, 5.8)
    ax2b.set_ylabel("冲击 [m/s²]" if zh else "Shock [m/s²]")
    ax2b.tick_params(labelbottom=False)
    ax2b.legend(loc="center right", fontsize=8.2)

    # Strip 3: Yaw rate cleanly separated on its own rad/s axis!
    ax2c.plot(t_a, ice.yaw_rate_rad_s[m_a], color=pal.amber, linestyle="-.", linewidth=1.9,
              label="横摆角速度发散 r(t)" if zh else "Yaw divergence r(t)")
    ax2c.set_xlim(0.70, 1.38)
    ax2c.set_ylim(-0.01, max(0.14, float(np.max(ice.yaw_rate_rad_s[m_a])) * 1.25))
    ax2c.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax2c.set_ylabel("r [rad/s]")
    ax2c.legend(loc="lower right", fontsize=8.2)

    # --- Panel (c): Ch. 89 Blind 10-Trace Scatter (ZERO legend overlap + circled 4 missed traces!) ---
    ax3 = fig.add_subplot(gs[1, 0])
    _style_axes(ax3, pal)

    missed_ids = {
        tr.trace_id
        for i, tr in enumerate(exp_b.traces)
        if exp_b.wheel_only_eval.predictions[i] != tr.true_label
    }
    ice_tr = [tr for tr in exp_b.traces if tr.true_label == "black_ice"]
    sand_tr = [tr for tr in exp_b.traces if tr.true_label == "shifting_sand"]

    # Honest shaded sample-gap reference band (NOT a fixed single-feature classifier line!)
    ice_hi = max(tr.feat_susp_hf_rms_mm for tr in ice_tr)
    sand_lo = min(tr.feat_susp_hf_rms_mm for tr in sand_tr)
    ax3.axhspan(ice_hi + 0.15, sand_lo - 0.15, color=pal.teal, alpha=0.075, zorder=0)
    ax3.text(
        0.165,
        0.5 * (ice_hi + sand_lo),
        "样本间隙参考带（实为 3 维 LOO 留一分类）" if zh else "Sample separation gap (3-feature LOO classifier)",
        ha="center",
        va="center",
        fontsize=8.8,
        color=pal.teal,
        style="italic",
    )

    # Plot traces with lower weight on already-correct points and crisp crimson ring on the 4 wheel-only misses!
    for tr in exp_b.traces:
        is_sand = tr.true_label == "shifting_sand"
        is_miss = tr.trace_id in missed_ids
        col = pal.orange if is_sand else pal.cyan
        mk = "^" if is_sand else "o"
        ax3.scatter(
            [tr.feat_slip_mean_rt],
            [tr.feat_susp_hf_rms_mm],
            color=col,
            marker=mk,
            s=100 if is_miss else 78,
            alpha=1.0 if is_miss else 0.62,
            edgecolor=pal.text_primary if is_miss else col,
            linewidth=1.1 if is_miss else 0.7,
            zorder=6 if is_miss else 4,
        )
        if is_miss:
            ax3.scatter(
                [tr.feat_slip_mean_rt],
                [tr.feat_susp_hf_rms_mm],
                facecolors="none",
                edgecolors=pal.crimson,
                marker="o",
                s=270,
                linewidths=1.9,
                zorder=7,
            )

        # Clean non-overlapping label offsets
        dx, dy = (7, 5)
        if tr.trace_id == "T08":
            dx, dy = (4, -13)
        elif tr.trace_id == "T06":
            dx, dy = (-20, 6)
        elif tr.trace_id == "T02":
            dx, dy = (7, 5)
        elif tr.trace_id == "T07":
            dx, dy = (-30, 8)
        elif tr.trace_id == "T10":
            dx, dy = (14, -5)
        elif tr.trace_id == "T04":
            dx, dy = (-30, 8)
        elif tr.trace_id == "T09":
            dx, dy = (14, 5)
        ax3.annotate(
            tr.trace_id,
            xy=(tr.feat_slip_mean_rt, tr.feat_susp_hf_rms_mm),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.2 if is_miss else 8.6,
            fontweight="bold" if is_miss else "normal",
            color=pal.crimson if is_miss else pal.text_secondary,
            zorder=8,
        )

    # Custom clean legend placed in open top-left space (above T07, zero dot occlusion!)
    leg_c = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=pal.cyan, markeredgecolor=pal.text_primary, markersize=8,
               label="嘉定黑冰 (5)" if zh else "Black ice (5)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=pal.orange, markeredgecolor=pal.text_primary, markersize=8.5,
               label="库姆塔格流沙 (5)" if zh else "Shifting sand (5)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=pal.crimson, markeredgewidth=1.9, markersize=10,
               label=f"仅轮速误判 {len(missed_ids)} 条" if zh else f"Wheel-only missed ({len(missed_ids)})"),
    ]
    ax3.legend(handles=leg_c, loc="upper left", ncol=3, fontsize=8.4, columnspacing=0.8, handletextpad=0.35)
    ax3.set_xlim(0.104, 0.224)
    ax3.set_ylim(0.0, max(3.95, max(tr.feat_susp_hf_rms_mm for tr in sand_tr) * 1.32))
    ax3.set_xlabel("实时轮速平均滑移 κ（0.5 s 窗）[-]" if zh else "Real-Time Mean Slip κ (0.5 s) [-]")
    ax3.set_ylabel("悬架高频垂向激励 RMS (15–95 Hz) [mm]" if zh else "Susp. HF Vertical RMS (15–95 Hz) [mm]")
    ax3.set_title("(c) 第 89 章 10 条合成轨迹留一验证：圈出仅轮速误判 4 条" if zh else "(c) Ch. 89 Synthetic 10-Trace LOO Space (4 Misses Circled)", loc="left")

    # --- Panel (d): Ch. 89 Disagreement Gate — 2 clean stacked strips (ZERO twin y-axis!) ---
    gs_d = gs[1, 1].subgridspec(2, 1, height_ratios=[1.35, 0.90], hspace=0.16)
    ax4a = fig.add_subplot(gs_d[0])
    ax4b = fig.add_subplot(gs_d[1], sharex=ax4a)
    _style_axes(ax4a, pal)
    _style_axes(ax4b, pal)

    # Top strip: Lateral excursion |Y|
    ax4a.axvline(exp_b.params.patch_entry_time_s, color=pal.text_muted, linestyle=":", linewidth=1.1)
    ax4a.axhline(1.75, color=pal.crimson, linestyle="--", linewidth=1.2,
                 label="路肩沟渠边界 1.75 m" if zh else "Ditch edge 1.75 m")
    ax4a.plot(
        gate.t,
        np.abs(gate.lateral_y_ungated_m),
        color=pal.silver,
        linestyle="--",
        linewidth=2.0,
        label=f"未降权误判 {gate.peak_abs_y_ungated_m:.2f} m（冲沟）" if zh else f"Ungated {gate.peak_abs_y_ungated_m:.2f} m (ditch)",
    )
    ax4a.plot(
        gate.t,
        np.abs(gate.lateral_y_gated_m),
        color=pal.orange,
        linewidth=2.45,
        label=f"苏然降权 {gate.peak_abs_y_gated_m:.2f} m（安全）" if zh else f"Gated {gate.peak_abs_y_gated_m:.2f} m (safe)",
    )
    ax4a.set_ylim(0.0, max(2.45, gate.peak_abs_y_ungated_m * 1.28))
    ax4a.set_ylabel("|Y| [m]")
    ax4a.tick_params(labelbottom=False)
    ax4a.legend(loc="upper left", fontsize=8.5)
    ax4a.set_title("(d) 第 89 章通道冲突降权门控（上：偏移 / 下：增益）" if zh else "(d) Ch. 89 Disagreement Gating (Excursion & Gain)", loc="left")

    # Bottom strip: Disagreement D(t) & Torque-split gain g(t)
    ax4b.axvline(exp_b.params.patch_entry_time_s, color=pal.text_muted, linestyle=":", linewidth=1.1)
    ax4b.plot(gate.t, gate.torque_gain_gated, color=pal.teal, linewidth=2.0,
              label=f"后轴分配增益 g(t) (min {gate.min_gated_gain:.2f})" if zh else f"Torque gain g(t) (min {gate.min_gated_gain:.2f})")
    ax4b.plot(gate.t, gate.disagreement, color=pal.amber, linestyle="-.", linewidth=1.6,
              label=f"通道冲突 D(t) (peak {gate.peak_disagreement:.2f})" if zh else f"Conflict D(t) (peak {gate.peak_disagreement:.2f})")
    ax4b.set_xlim(0.0, float(gate.t[-1]))
    ax4b.set_ylim(0.0, 1.54)
    ax4b.set_xlabel("时间 t [s]" if zh else "Time t [s]")
    ax4b.set_ylabel("D(t) / g(t)")
    ax4b.legend(loc="upper right", ncol=2, fontsize=8.1, columnspacing=0.9)

    note = (
        f"注：Ch.84 消除伸缩缝误刹的代价是真薄冰检出延迟由 {t_naive_ms:.0f} ms 增至 {t_align_ms:.0f} ms；Ch.89 胎肩温升滞后（0.5 s 仅 +0.30 °C，3 s 达 +1.27 °C）作慢通道复核。"
        if zh
        else f"Note: Ch.84 false-brake elimination trades +{dt_cost_ms:.0f} ms thin-ice latency ({t_naive_ms:.0f}→{t_align_ms:.0f} ms); Ch.89 thermal rise (+0.30°C@0.5s→+1.27°C@3s) acts as slow audit."
    )
    return _export(fig, output_path, pal, fmt=fmt, note=note)
