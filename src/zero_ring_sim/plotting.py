"""Publication-grade dark-theme plotting for zero-ring-sim (ZP-TR-01).

Visual System:
    - Deep carbon background : #0D1117 (panel #11161E)
    - Titanium silver lines  : #C9D1D9 / #8B949E
    - Flame orange highlight : #FF5A1F (Jingxing Zero-Point Racing (#77))
    - High-contrast accents  : #58A6FF (ice cyan), #F85149 (limit crimson), #3FB950 (safe teal)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from .cup37_control import Cup37Result
from .vehicle_dynamics import WHEEL_NAMES, SimulationResult

# Core palette
BG_DARK = "#0D1117"
PANEL_DARK = "#11161E"
GRID_COLOR = "#21262D"
SPINE_COLOR = "#30363D"
TEXT_PRIMARY = "#E6EDF3"
TITANIUM = "#C9D1D9"
SILVER_MUTED = "#8B949E"
FLAME_ORANGE = "#FF5A1F"
ICE_CYAN = "#58A6FF"
CRIMSON = "#F85149"
SAFE_TEAL = "#3FB950"
AMBER = "#D29922"

FOOTER_STAMP = "Jingxing Zero-Point Racing (#77)  |  zero-ring-sim  |  ZP-TR-01  |  https://zp77book.github.io/"


def configure_dark_style() -> None:
    """Apply unified dark carbon + titanium silver + flame orange matplotlib theme."""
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

    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": PANEL_DARK,
            "savefig.facecolor": BG_DARK,
            "savefig.edgecolor": BG_DARK,
            "text.color": TEXT_PRIMARY,
            "axes.labelcolor": TITANIUM,
            "axes.edgecolor": SPINE_COLOR,
            "axes.titlecolor": TEXT_PRIMARY,
            "xtick.color": SILVER_MUTED,
            "ytick.color": SILVER_MUTED,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "font.family": "sans-serif",
            "font.sans-serif": chosen,
            "axes.unicode_minus": False,
            "legend.facecolor": "#161B22",
            "legend.edgecolor": SPINE_COLOR,
            "legend.framealpha": 0.92,
            "legend.fontsize": 8.6,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "lines.antialiased": True,
        }
    )


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)


def _add_footer(fig: plt.Figure) -> None:
    fig.text(
        0.5,
        0.012,
        FOOTER_STAMP,
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=SILVER_MUTED,
        family="monospace",
    )


def plot_jiading_160kph_comparison(
    res_zr: SimulationResult,
    res_base: SimulationResult,
    output_path: Path | str,
    fault_time: float = 0.5,
    lane_half_width: float = 1.75,
) -> Path:
    """Generate fig01_jiading_160kph_comparison.png (4-panel comparison)."""
    configure_dark_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14.2, 9.4), dpi=300)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.065,
        right=0.965,
        top=0.865,
        bottom=0.085,
        wspace=0.23,
        hspace=0.33,
    )

    fig.suptitle(
        "ZERO-RING 1.0  |  嘉定 160 km/h 湿滑油膜碎冰右前轮失效数值仿真 (μ = 0.32)",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.962,
    )
    fig.text(
        0.5,
        0.920,
        f"Chapter 87 Benchmark · 1000 Hz 3-Wheel Sprung-Motor Torque Vectoring vs. Delayed Human Counter-Steer (FR Fault @ t = {fault_time:.2f} s)",
        ha="center",
        fontsize=9.6,
        color=SILVER_MUTED,
    )

    # --- Panel (a): Global X-Y Trajectory & Lane Corridor ---
    ax1 = fig.add_subplot(gs[0, 0])
    _style_axes(ax1)
    x_max = max(float(np.max(res_zr.x_pos)), float(np.max(res_base.x_pos)))
    ax1.axhspan(-lane_half_width, lane_half_width, color=SAFE_TEAL, alpha=0.055, label=f"{2 * lane_half_width:g} m Test Lane (±{lane_half_width:g} m)")
    ax1.axhline(lane_half_width, color=CRIMSON, linestyle="--", linewidth=1.1, alpha=0.85)
    ax1.axhline(-lane_half_width, color=CRIMSON, linestyle="--", linewidth=1.1, alpha=0.85, label=f"Lane Boundary (±{lane_half_width:g} m)")
    ax1.axhline(0.0, color=SPINE_COLOR, linestyle=":", linewidth=0.9)

    ax1.plot(
        res_base.x_pos,
        res_base.y_pos,
        color=TITANIUM,
        linestyle="--",
        linewidth=1.8,
        alpha=0.88,
        label=f"Driver (max |Y| = {res_base.max_abs_y:.2f} m, departed={res_base.lane_departed})",
    )
    ax1.plot(
        res_zr.x_pos,
        res_zr.y_pos,
        color=FLAME_ORANGE,
        linewidth=2.5,
        label=f"Zero-Ring 1.0 Active (max |Y| = {res_zr.max_abs_y:.2f} m)",
    )
    idx_f = int(np.argmin(np.abs(res_zr.t - fault_time)))
    ax1.scatter([res_zr.x_pos[idx_f]], [res_zr.y_pos[idx_f]], color=CRIMSON, s=46, zorder=6)
    ax1.annotate(
        f"FR Fault\n(t = {fault_time:.2f} s)",
        xy=(res_zr.x_pos[idx_f], res_zr.y_pos[idx_f]),
        xytext=(res_zr.x_pos[idx_f] + 18.0, 0.72),
        fontsize=8.3,
        color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
    )
    ax1.set_xlim(0.0, x_max * 1.02)
    ax1.set_ylim(-max(2.6, res_base.max_abs_y + 0.45), 2.15)
    ax1.set_xlabel("Longitudinal Position X [m]")
    ax1.set_ylabel("Lateral Position Y [m]")
    ax1.set_title("(a) 车辆平面轨迹与 3.5 m 车道边界 / Global Trajectory")
    ax1.legend(loc="upper right", fontsize=7.8)

    # --- Panel (b): Lateral Deviation |Y(t)| ---
    ax2 = fig.add_subplot(gs[0, 1])
    _style_axes(ax2)
    ax2.axvline(fault_time, color=CRIMSON, linestyle=":", linewidth=1.2, alpha=0.85)
    ax2.axhline(lane_half_width, color=CRIMSON, linestyle="--", linewidth=1.1, alpha=0.85, label=f"Lane Limit ({lane_half_width:g} m)")
    ax2.plot(
        res_base.t,
        np.abs(res_base.y_pos),
        color=TITANIUM,
        linestyle="--",
        linewidth=1.8,
        label="No Zero-Ring (Delayed Human Counter-Steer)",
    )
    ax2.plot(
        res_zr.t,
        np.abs(res_zr.y_pos),
        color=FLAME_ORANGE,
        linewidth=2.4,
        label="Zero-Ring 1.0 (1000 Hz 3-Wheel Allocation)",
    )
    peak_idx = int(np.argmax(np.abs(res_zr.y_pos)))
    ax2.scatter([res_zr.t[peak_idx]], [res_zr.max_abs_y], color=FLAME_ORANGE, s=44, zorder=6)
    ax2.annotate(
        f"Peak |Y| = {res_zr.max_abs_y:.3f} m\nFinal |Y| = {res_zr.final_abs_y:.3f} m",
        xy=(res_zr.t[peak_idx], res_zr.max_abs_y),
        xytext=(res_zr.t[peak_idx] + 0.55, 0.72),
        fontsize=8.6,
        fontweight="bold",
        color=FLAME_ORANGE,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#161B22", edgecolor=FLAME_ORANGE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=FLAME_ORANGE, lw=1.1),
    )
    ax2.set_xlim(0.0, float(res_zr.t[-1]))
    ax2.set_ylim(-0.05, max(2.55, res_base.max_abs_y + 0.35))
    ax2.set_xlabel("Time t [s]")
    ax2.set_ylabel("Absolute Lateral Deviation |Y| [m]")
    ax2.set_title(f"(b) 横向偏差收敛对比 / Lateral Offset Convergence ({res_zr.max_abs_y:.2f} m)")
    ax2.legend(loc="upper left", fontsize=8.0)

    # --- Panel (c): Yaw Rate r(t) ---
    ax3 = fig.add_subplot(gs[1, 0])
    _style_axes(ax3)
    ax3.axvline(fault_time, color=CRIMSON, linestyle=":", linewidth=1.2, alpha=0.85)
    ax3.axhline(0.0, color=SPINE_COLOR, linestyle="-", linewidth=0.8)
    ax3.plot(
        res_base.t,
        res_base.r,
        color=TITANIUM,
        linestyle="--",
        linewidth=1.8,
        label=f"No Zero-Ring (max |r| = {res_base.max_abs_yaw_rate:.3f} rad/s)",
    )
    ax3.plot(
        res_zr.t,
        res_zr.r,
        color=FLAME_ORANGE,
        linewidth=2.3,
        label=f"Zero-Ring 1.0 (max |r| = {res_zr.max_abs_yaw_rate:.3f} rad/s)",
    )
    ax3.fill_between(res_zr.t, 0.0, res_zr.r, color=FLAME_ORANGE, alpha=0.14)
    ax3.set_xlim(0.0, float(res_zr.t[-1]))
    ax3.set_xlabel("Time t [s]")
    ax3.set_ylabel("Yaw Rate r [rad/s]")
    ax3.set_title("(c) 横摆角速度响应 / Yaw Rate Stabilization")
    ax3.legend(loc="lower right", fontsize=8.1)

    # --- Panel (d): 3-Wheel Motor Torque Allocation ---
    ax4 = fig.add_subplot(gs[1, 1])
    _style_axes(ax4)
    ax4.axvline(fault_time, color=CRIMSON, linestyle=":", linewidth=1.2, alpha=0.85)
    ax4.axhline(0.0, color=SPINE_COLOR, linestyle="-", linewidth=0.8)
    wheel_styles = [
        (0, "FL (Left-Front Regen)", ICE_CYAN, "-", 1.9),
        (2, "RL (Left-Rear Regen)", TITANIUM, "-", 1.8),
        (3, "RR (Right-Rear Drive)", FLAME_ORANGE, "-", 2.2),
        (1, "FR (Faulted -> 0 N·m)", CRIMSON, "--", 1.3),
    ]
    for w_idx, lbl, col, ls, lw in wheel_styles:
        ax4.plot(res_zr.t, res_zr.t_motor[:, w_idx], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax4.text(
        0.98,
        0.07,
        f"Min Avg Margin = {res_zr.min_avg_margin:.1%}\n"
        f"Min Single-Wheel Margin = {res_zr.min_single_wheel_margin:.1%}",
        transform=ax4.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.1,
        color=SAFE_TEAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#161B22", edgecolor=SAFE_TEAL, alpha=0.85, lw=0.8),
    )
    ax4.set_xlim(0.0, float(res_zr.t[-1]))
    ax4.set_xlabel("Time t [s]")
    ax4.set_ylabel("Wheel Motor Torque T_m [N·m]")
    ax4.set_title("(d) 零环 1.0 剩余三轮 1000 Hz 扭矩矢量分配 / 3-Wheel Torque Vectoring")
    ax4.legend(loc="upper right", fontsize=7.9, ncol=2)

    _add_footer(fig)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_finland_140kph_friction_circle(
    res_fin: SimulationResult,
    output_path: Path | str,
    mu: float = 0.14,
    fault_time: float = 0.5,
) -> Path:
    """Generate fig02_finland_140kph_friction_circle.png (3-wheel circles + alarm)."""
    configure_dark_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14.4, 9.6), dpi=300)
    gs_outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.05, 1.08],
        left=0.06,
        right=0.955,
        top=0.835,
        bottom=0.085,
        hspace=0.34,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], wspace=0.25)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], wspace=0.25)

    fig.suptitle(
        "ZERO-RING 1.0  |  芬兰 140 km/h 极低附着强侧风超界压力测试 (μ = 0.14)",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.962,
    )
    fig.text(
        0.5,
        0.920,
        "Chapter 80 Over-Limit Test · Combined-Slip Friction Circle Saturation & Boundary Supervision · Honoring Professor Lin (林教授) Applicability Boundary '*'",
        ha="center",
        fontsize=9.4,
        color=SILVER_MUTED,
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    t_alarm = res_fin.boundary_alarm_time if res_fin.boundary_alarm_time is not None else fault_time
    post_f = res_fin.t >= fault_time
    pre_alarm = post_f & (res_fin.t <= t_alarm)
    post_alarm = res_fin.t >= t_alarm

    healthy_specs = [
        (0, "FL (Front-Left Healthy)", ICE_CYAN),
        (2, "RL (Rear-Left Healthy)", TITANIUM),
        (3, "RR (Rear-Right Healthy)", AMBER),
    ]

    for col_i, (w_idx, title_lbl, pre_col) in enumerate(healthy_specs):
        ax = fig.add_subplot(gs_top[0, col_i])
        ax.set_aspect("equal", adjustable="box")
        for sp in ax.spines.values():
            sp.set_color(SPINE_COLOR)

        f_lim = np.maximum(mu * res_fin.fz[:, w_idx], 1.0)
        nx = res_fin.fx_tire[:, w_idx] / f_lim
        ny = res_fin.fy_tire[:, w_idx] / f_lim

        # Unit physical friction circle & 94% allocator margin circle
        ax.fill(np.cos(theta), np.sin(theta), color="#161B22", alpha=0.85, zorder=0)
        ax.plot(np.cos(theta), np.sin(theta), color=CRIMSON, linestyle="--", linewidth=1.6, label="Physical Limit (ρ = 1.00)")
        ax.plot(0.94 * np.cos(theta), 0.94 * np.sin(theta), color=SILVER_MUTED, linestyle=":", linewidth=1.0, label="Allocator Margin (ρ = 0.94)")
        ax.axhline(0.0, color=GRID_COLOR, linewidth=0.8)
        ax.axvline(0.0, color=GRID_COLOR, linewidth=0.8)

        ax.plot(ny[pre_alarm], nx[pre_alarm], color=pre_col, linewidth=1.7, alpha=0.9, label="Fault -> Alarm")
        ax.plot(ny[post_alarm], nx[post_alarm], color=FLAME_ORANGE, linewidth=2.1, alpha=0.95, label="Saturated / Early Decel")

        idx_pk = int(np.argmax(res_fin.rho[post_f, w_idx])) + int(np.argmax(post_f))
        pk_rho = float(res_fin.rho[idx_pk, w_idx])
        ax.scatter([ny[idx_pk]], [nx[idx_pk]], color=FLAME_ORANGE, edgecolor=TEXT_PRIMARY, s=62, marker="*", zorder=7)
        ax.text(
            0.04,
            0.05,
            f"Peak ρ = {pk_rho:.3f}",
            transform=ax.transAxes,
            fontsize=8.6,
            fontweight="bold",
            color=FLAME_ORANGE if pk_rho >= 0.93 else TITANIUM,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_DARK, edgecolor=SPINE_COLOR, alpha=0.9),
        )
        ax.set_xlim(-1.18, 1.18)
        ax.set_ylim(-1.18, 1.18)
        ax.set_xlabel("Normalized Lateral Force Fy / (μ·Fz)")
        ax.set_ylabel("Normalized Longitudinal Fx / (μ·Fz)")
        ax.set_title(f"(a{col_i+1}) {title_lbl}")
        if col_i == 0:
            handles_fc, labels_fc = ax.get_legend_handles_labels()

    fig.legend(
        handles_fc,
        labels_fc,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.903),
        ncol=4,
        fontsize=8.2,
        frameon=True,
    )

    # --- Bottom-Left (b): Per-wheel utilization rho(t) & residual margin ---
    ax_b = fig.add_subplot(gs_bot[0, 0])
    _style_axes(ax_b)
    ax_b.axvline(fault_time, color=SILVER_MUTED, linestyle=":", linewidth=1.2, label="FR Fault (0.50 s)")
    ax_b.axhline(1.0, color=CRIMSON, linestyle="--", linewidth=1.3, label="Physical Tire Limit (ρ = 1.00)")
    ax_b.axhline(0.93, color=AMBER, linestyle=":", linewidth=1.1, label="Saturation Threshold (ρ = 0.93)")

    ax_b.plot(res_fin.t, res_fin.rho[:, 0], color=ICE_CYAN, linewidth=1.8, label="FL Utilization ρ_FL")
    ax_b.plot(res_fin.t, res_fin.rho[:, 2], color=TITANIUM, linewidth=1.7, label="RL Utilization ρ_RL")
    ax_b.plot(res_fin.t, res_fin.rho[:, 3], color=FLAME_ORANGE, linewidth=2.0, label="RR Utilization ρ_RR")
    ax_b.fill_between(
        res_fin.t,
        0.0,
        res_fin.residual_margin,
        color=SAFE_TEAL,
        alpha=0.14,
        label=f"Mean 3-Wheel Residual Margin (min {res_fin.min_residual_margin*100:.1f}%)",
    )
    ax_b.plot(res_fin.t, res_fin.residual_margin, color=SAFE_TEAL, linewidth=1.3, alpha=0.85)

    if res_fin.boundary_alarm_triggered and res_fin.boundary_alarm_time is not None:
        ta = res_fin.boundary_alarm_time
        ax_b.axvline(ta, color=FLAME_ORANGE, linestyle="-", linewidth=2.0)
        ax_b.annotate(
            f"* Boundary Triggered @ t = {ta:.3f} s\nFRICTION_CIRCLE_SATURATED\n  -> EARLY_DECEL_REQUEST",
            xy=(ta, 0.95),
            xytext=(ta + 0.52, 0.56),
            fontsize=8.3,
            fontweight="bold",
            color=FLAME_ORANGE,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#161B22", edgecolor=FLAME_ORANGE, lw=1.1),
            arrowprops=dict(arrowstyle="->", color=FLAME_ORANGE, lw=1.2),
        )

    ax_b.set_xlim(0.0, float(res_fin.t[-1]))
    ax_b.set_ylim(0.0, 1.12)
    ax_b.set_xlabel("Time t [s]")
    ax_b.set_ylabel("Friction Circle Utilization ρ & Margin [-]")
    ax_b.set_title("(b) 三轮摩擦圆利用率与残余裕度坍塌 / Saturation & Residual Margin")
    ax_b.legend(loc="lower right", fontsize=7.5, ncol=2)

    # --- Bottom-Right (c): Yaw Moment Demand vs Authority & Early Decel Speed ---
    ax_c = fig.add_subplot(gs_bot[0, 1])
    _style_axes(ax_c)
    ax_c.axvline(fault_time, color=SILVER_MUTED, linestyle=":", linewidth=1.2)
    if res_fin.boundary_alarm_triggered and res_fin.boundary_alarm_time is not None:
        ax_c.axvline(res_fin.boundary_alarm_time, color=FLAME_ORANGE, linestyle="-", linewidth=1.8)

    mz_req_abs = np.abs(res_fin.mz_cmd)
    ax_c.plot(res_fin.t, mz_req_abs, color=FLAME_ORANGE, linewidth=2.1, label="Required Yaw Moment |M_z,cmd|")
    ax_c.plot(res_fin.t, res_fin.mz_avail, color=TITANIUM, linewidth=1.8, label="Allocator yaw budget M_z,avail")
    ax_c.fill_between(
        res_fin.t,
        res_fin.mz_avail,
        mz_req_abs,
        where=mz_req_abs > res_fin.mz_avail,
        color=CRIMSON,
        alpha=0.25,
        label="Demand above budget",
    )
    ax_c.set_xlim(0.0, float(res_fin.t[-1]))
    ax_c.set_ylim(0.0, max(2600.0, float(np.max(mz_req_abs)) * 1.15))
    ax_c.set_xlabel("Time t [s]")
    ax_c.set_ylabel("Yaw Moment [N·m]")

    ax_c2 = ax_c.twinx()
    ax_c2.grid(False)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_color(ICE_CYAN)
    ax_c2.tick_params(axis="y", colors=ICE_CYAN)
    ax_c2.yaxis.label.set_color(ICE_CYAN)
    ax_c2.plot(
        res_fin.t,
        res_fin.vx * 3.6,
        color=ICE_CYAN,
        linestyle="--",
        linewidth=2.0,
        label=f"Vehicle Speed (140 -> {res_fin.final_speed_kph:.1f} km/h)",
    )
    ax_c2.set_ylabel("Longitudinal Speed v_x [km/h]")
    ax_c2.set_ylim(max(90.0, res_fin.final_speed_kph - 12.0), 148.0)

    # Combine legends cleanly
    handles1, labels1 = ax_c.get_legend_handles_labels()
    handles2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(handles1 + handles2, labels1 + labels2, loc="lower left", fontsize=7.6)
    ax_c.set_title("(c) 横摆力矩缺口与提前减速介入 / Authority Deficit & Early Decel")

    _add_footer(fig)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_cup37_force_control(
    res_cl: Cup37Result,
    res_ol: Cup37Result,
    output_path: Path | str,
    delta_crit_mm: float = 2.55,
) -> Path:
    """Generate fig03_cup37_force_control.png (4-panel sEMG-impedance benchmark)."""
    configure_dark_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14.2, 9.6), dpi=300)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.065,
        right=0.965,
        top=0.865,
        bottom=0.085,
        wspace=0.23,
        hspace=0.34,
    )

    fig.suptitle(
        "CUP #37  |  37 号薄壁纸杯五指肌电仿生手阻抗力控闭环仿真",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.962,
    )
    fig.text(
        0.5,
        0.920,
        f"Volume IV · Lin Yue (林越) · Causal sEMG + 1000 Hz Admittance/Impedance Control"
        f"    |    Freeboard {res_cl.freeboard_mm:.1f} mm    ·    Force ripple {res_cl.steady_force_p2p:.4f} N",
        ha="center",
        fontsize=9.5,
        color=SILVER_MUTED,
    )

    # --- Panel (a): Raw sEMG vs Filtered Envelope ---
    ax1 = fig.add_subplot(gs[0, 0])
    _style_axes(ax1)
    ax1.plot(res_cl.t, res_cl.semg_raw, color="#485363", linewidth=0.55, alpha=0.75, label="Raw sEMG (MUAP + 50 Hz Hum + Artifact)")
    ax1.plot(res_cl.t, res_cl.semg_env, color=ICE_CYAN, linewidth=2.0, label="Conditioned sEMG Envelope (Notch + BP + LPF)")
    ax1.axvspan(1.30, 2.40, color=SAFE_TEAL, alpha=0.09, label="Vertical Lift Phase (0 -> 0.14 m)")
    ax1.axvline(3.20, color=AMBER, linestyle=":", linewidth=1.2)
    ax1.axvline(4.65, color=AMBER, linestyle=":", linewidth=1.2, label="Forearm/Shoulder Micro-Jolts")
    ax1.set_xlim(0.0, float(res_cl.t[-1]))
    emg_peak = float(np.max(np.abs(res_cl.semg_raw))) * 1.1
    ax1.set_ylim(-emg_peak, emg_peak)
    ax1.set_xlabel("Time t [s]")
    ax1.set_ylabel("Normalized sEMG Signal [-]")
    ax1.set_title("(a) 表面肌电（sEMG）原始信号与实时滤波包络 / sEMG Filtering")
    ax1.legend(loc="lower right", fontsize=7.6)

    # --- Panel (b): Clamping Force in Narrow Safe Corridor ---
    ax2 = fig.add_subplot(gs[0, 1])
    _style_axes(ax2)
    f_buckle = float(res_cl.f_buckle_limit[0])
    ax2.axhline(f_buckle, color=CRIMSON, linestyle="--", linewidth=1.5, label=f"Buckling Limit ({f_buckle:.2f} N)")
    ax2.plot(res_cl.t, res_cl.f_slip_min, color=ICE_CYAN, linestyle="--", linewidth=1.4, label="Anti-Slip Lower Bound")
    ax2.fill_between(
        res_cl.t,
        res_cl.f_slip_min,
        f_buckle,
        where=res_cl.t >= 1.15,
        color=SAFE_TEAL,
        alpha=0.10,
        label=f"Safe corridor (min {f_buckle - np.max(res_cl.f_slip_min):.3f} N)",
    )
    ax2.plot(
        res_ol.t,
        res_ol.f_contact,
        color=TITANIUM,
        linestyle="--",
        linewidth=1.5,
        alpha=0.82,
        label=f"Open-Loop sEMG (buckle={res_ol.buckled})",
    )
    ax2.plot(
        res_cl.t,
        res_cl.f_contact,
        color=FLAME_ORANGE,
        linewidth=2.3,
        label=f"Closed-Loop (P2P {res_cl.steady_force_p2p:.3f} N)",
    )
    ax2.set_xlim(0.0, float(res_cl.t[-1]))
    ax2.set_ylim(0.0, 1.15 * max(res_cl.max_contact_force, res_ol.max_contact_force, f_buckle))
    ax2.set_xlabel("Time t [s]")
    ax2.set_ylabel("Normal Force per Side F_n [N]")
    ax2.set_title("(b) 窄安全窗口闭环夹持力收敛 / Force Control")
    ax2.legend(loc="lower left", fontsize=7.0)

    # Zoomed inset showing < 0.1 N fluctuation during lift + tremor + shoulder micro-jolts
    ax_ins = inset_axes(ax2, width="43%", height="38%", loc="lower right", borderpad=1.2)
    ax_ins.set_facecolor(BG_DARK)
    for sp in ax_ins.spines.values():
        sp.set_color(FLAME_ORANGE)
        sp.set_linewidth(0.9)
    mask_z = (res_cl.t >= 2.2) & (res_cl.t <= 5.8)
    target = float(np.median(res_cl.f_ref[mask_z]))
    span = max(0.09, float(np.max(np.abs(res_cl.f_contact[mask_z] - target))) * 1.1)
    ax_ins.axhspan(target - 0.05, target + 0.05, color=SAFE_TEAL, alpha=0.12)
    ax_ins.plot(res_cl.t[mask_z], res_cl.f_ref[mask_z], color=SILVER_MUTED, linestyle=":", linewidth=1.0)
    ax_ins.plot(res_cl.t[mask_z], res_cl.f_contact[mask_z], color=FLAME_ORANGE, linewidth=1.5)
    ax_ins.axvline(3.20, color=AMBER, linestyle=":", linewidth=0.9)
    ax_ins.axvline(4.65, color=AMBER, linestyle=":", linewidth=0.9)
    ax_ins.set_xlim(2.2, 5.8)
    ax_ins.set_ylim(target - span, target + span)
    ax_ins.tick_params(labelsize=6.8, colors=TITANIUM)
    ax_ins.set_title(f"Zoom: P2P={res_cl.steady_force_p2p:.3f} N | MaxErr={res_cl.steady_force_max_err:.3f} N", fontsize=7.1, color=FLAME_ORANGE, pad=2)

    # --- Panel (c): Thin-Wall Cup Indentation ("杯壁微凹停住") ---
    ax3 = fig.add_subplot(gs[1, 0])
    _style_axes(ax3)
    ax3.axhline(delta_crit_mm, color=CRIMSON, linestyle="--", linewidth=1.5, label=f"Critical Buckling Crease ({delta_crit_mm:.2f} mm)")
    ax3.plot(
        res_ol.t,
        res_ol.delta_wall_mm,
        color=TITANIUM,
        linestyle="--",
        linewidth=1.7,
        label=f"Open-Loop Baseline (max {res_ol.max_indentation_mm:.1f} mm)",
    )
    ax3.plot(
        res_cl.t,
        res_cl.delta_wall_mm,
        color=FLAME_ORANGE,
        linewidth=2.4,
        label=f"Closed-Loop (mean {res_cl.steady_indentation_mm:.2f} mm)",
    )
    ax3.fill_between(res_cl.t, 0.0, res_cl.delta_wall_mm, color=FLAME_ORANGE, alpha=0.13)
    ax3.text(
        0.98,
        0.54,
        "5-Finger Synergy Distribution:\nThumb 100%  |  Index 35%  |  Middle 30%\nRing 20%    |  Pinky 15%",
        transform=ax3.transAxes,
        ha="right",
        va="center",
        fontsize=7.9,
        color=TITANIUM,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#161B22", edgecolor=SPINE_COLOR, alpha=0.92),
    )
    ax3.set_xlim(0.0, float(res_cl.t[-1]))
    ax3.set_ylim(0.0, 1.15 * max(delta_crit_mm, res_ol.max_indentation_mm, res_cl.max_indentation_mm))
    ax3.set_xlabel("Time t [s]")
    ax3.set_ylabel("Cup Wall Radial Indentation δ_wall [mm]")
    ax3.set_title("(c) 薄壁纸杯凹陷变形与屈曲边界 / Wall indentation")
    ax3.legend(loc="upper left", fontsize=7.7)

    # --- Panel (d): 9/10 Warm Water Freeboard & Spill Verification ---
    ax4 = fig.add_subplot(gs[1, 1])
    _style_axes(ax4)
    ax4.axhline(res_cl.freeboard_mm, color=CRIMSON, linestyle="--", linewidth=1.6, label=f"Rim freeboard ({res_cl.freeboard_mm:.1f} mm Spill Limit)")
    top = 1.16 * max(res_ol.max_water_rise_mm, res_cl.max_water_rise_mm, res_cl.freeboard_mm)
    ax4.axhspan(res_cl.freeboard_mm, top, color=CRIMSON, alpha=0.10)
    ax4.plot(
        res_ol.t,
        res_ol.water_rise_mm,
        color=TITANIUM,
        linestyle="--",
        linewidth=1.7,
        label=f"Open loop · unconstrained {res_ol.max_water_rise_mm:.2f} mm · spill={res_ol.spilled}",
    )
    ax4.plot(
        res_cl.t,
        res_cl.water_rise_mm,
        color=FLAME_ORANGE,
        linewidth=2.4,
        label=f"Closed loop · peak {res_cl.max_water_rise_mm:.2f} mm · spill={res_cl.spilled}",
    )
    ax4.plot(
        res_cl.t,
        np.abs(res_cl.slosh_mm),
        color=ICE_CYAN,
        linewidth=1.3,
        alpha=0.85,
        label="Closed-loop slosh |η(t)|",
    )
    verdict_colour = CRIMSON if res_cl.spilled else SAFE_TEAL
    ax4.text(
        0.98,
        0.48,
        f"Closed-Loop Verdict:\nBuckled: {res_cl.buckled}  |  Slipped: {res_cl.slipped}\nSpilled: {res_cl.spilled}  (Margin: {res_cl.freeboard_mm - res_cl.max_water_rise_mm:.2f} mm)",
        transform=ax4.transAxes,
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=verdict_colour,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#161B22", edgecolor=verdict_colour, lw=0.9),
    )
    ax4.set_xlim(0.0, float(res_cl.t[-1]))
    ax4.set_ylim(0.0, top)
    ax4.set_xlabel("Time t [s]")
    ax4.set_ylabel("Rim Water Level Rise Δh_squeeze + |η| [mm]")
    ax4.set_title("(d) 液面等效抬升与溢出判定 / Equivalent rise and freeboard")
    ax4.legend(loc="upper left", fontsize=7.6)

    _add_footer(fig)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _export(fig, output_path):
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    _add_footer(fig)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_jeddah_34ms_crosswind(active, baseline, stress, nav, output_path: Path | str) -> Path:
    """Local fault response (a–c) and full-stage navigation (d) have distinct axes."""
    from .jeddah_storm import FAULT_TIME, LANE_HALF_WIDTH

    configure_dark_style()
    fig = plt.figure(figsize=(15, 9.4))
    grid = fig.add_gridspec(2, 2, left=.065, right=.958, top=.856, bottom=.117,
                           wspace=.25, hspace=.35)
    fig.suptitle(f"ZERO-RING 1.0   |   吉达黑风暴   /   Jeddah   ·   {active.wind_ms:g} m/s",
                 y=.966, size=16, weight="bold")
    fig.text(.5, .9, f"Ch. 93–98    /    {active.v0_kph:g} km/h    ·    μ = {active.mu:.2f}"
             f"    ·    FR loss at {FAULT_TIME:.2f} s    ·    1 kHz torque allocation"
             f"    ·    turbulence seed {active.seed}", ha="center", color=TITANIUM)
    a, b, c = [fig.add_subplot(grid[i, j]) for i, j in ((0, 0), (0, 1), (1, 0))]
    for ax in (a, b, c):
        _style_axes(ax)
        ax.set_xlim(0, active.t[-1])
        ax.axvline(FAULT_TIME, color=AMBER, lw=1.15, ls=":")
        ax.set_xlabel("Time  [s]")
    a.set_title("(a)  横向偏移  /  Lateral excursion", loc="left")
    a.axhspan(-LANE_HALF_WIDTH, LANE_HALF_WIDTH, color=SAFE_TEAL, alpha=.077)
    for sign in (-1, 1):
        a.axhline(sign * LANE_HALF_WIDTH, color=CRIMSON, lw=.95, ls="--")
    for run, colour, label in ((baseline, TITANIUM, "Delayed driver"),
                               (active, FLAME_ORANGE, "Zero-Ring")):
        a.plot(run.t, run.y_pos, color=colour, lw=2,
               label=f"{label}   |   peak {run.max_abs_y:.3f} m")
        b.plot(run.t, run.r, color=colour, lw=1.7, label=label)
    a.set_ylabel("Y  [m]")
    a.legend(loc="best")
    b.set_title("(b)  横摆响应与能量  /  Yaw and Lyapunov candidate", loc="left")
    b.set_ylabel("Yaw rate  [rad/s]")
    energy_ax = b.twinx()
    energy_ax.grid(False)
    energy_ax.set_ylabel("V(t)  [J]", color=AMBER)
    energy_ax.tick_params(axis="y", colors=AMBER)
    energy_ax.set_ylim(0, active.peak_energy * 1.6)
    energy_ax.plot(active.t, active.energy, lw=1.25, color=AMBER, ls="--",
                   label="V(t) · Zero-Ring")
    b.legend(handles=[*b.lines[1:], *energy_ax.lines], loc="best", fontsize=8)
    c.set_title("(c)  三轮驱动与再生  /  Delivered wheel torque", loc="left")
    c.axhline(0, color=SILVER_MUTED, lw=.8)
    for j, colour, ls in ((0, ICE_CYAN, "-"), (2, AMBER, "--"), (3, FLAME_ORANGE, "-")):
        c.plot(active.t, active.t_motor[:, j], color=colour, ls=ls, lw=1.6, label=WHEEL_NAMES[j])
    c.set_ylabel("Torque  [N·m]")
    c.legend(loc="best", ncol=3)
    pair = grid[1, 1].subgridspec(2, 1, hspace=.15)
    km = nav.distance_m / 1000
    link = km[nav.anchor_index]
    for j, axis in enumerate(("Along", "Across")):
        ax = fig.add_subplot(pair[j])
        _style_axes(ax)
        for error, sigma, colour, label in (
            (nav.pure_error, nav.pure_sigma, TITANIUM, "Odometry"),
            (nav.aided_error, nav.aided_sigma, FLAME_ORANGE, "Notes + fix"),
        ):
            ax.plot(km, error[:, j], color=colour, lw=1.25, label=label)
            ax.fill_between(km, error[:, j] - sigma[:, j], error[:, j] + sigma[:, j],
                            color=colour, alpha=.11, lw=0)
        ax.axvline(link, color=ICE_CYAN, lw=1.3, ls="--", label=f"Fix @ {link:g} km")
        ax.set_xlim(km[0], km[-1])
        ax.set_ylabel(f"{axis}  [m]")
        if j == 0:
            ax.set_title("(d)  航位误差  /  Route-frame errors ± 1σ", loc="left")
            ax.tick_params(labelbottom=False)
            ax.legend(loc="best", ncol=3, fontsize=7)
        else:
            ax.set_xlabel("Stage distance  [km]")
    alarm = (f"EARLY_DECEL_REQUEST at {stress.boundary_alarm_time:.3f} s"
             if stress.boundary_alarm_triggered else "no alarm")
    fig.text(.5, .052, f"Independent limit test   /   {stress.wind_ms:g} m/s   ·   {alarm}"
             f"   ·   peak |Y| = {stress.max_abs_y:.2f} m   ·   lane departed = {stress.lane_departed}",
             color=AMBER, ha="center", fontsize=9.3)
    return _export(fig, output_path)


def plot_operating_envelope(result, output_path: Path | str) -> Path:
    """Draw unsmoothed cell classifications and explicitly projected v1 coordinates."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from .operating_envelope import reference_points

    configure_dark_style()
    n = len(result.winds_ms)
    fig, axes = plt.subplots(1, n, figsize=(max(9, 5.1*n), 6.5), squeeze=False)
    fig.subplots_adjust(left=.06, right=.973, bottom=.234, top=.745, wspace=.16)
    fig.suptitle("ZERO-RING 1.0   |   * Operating Envelope   /   三轮降级适用边界",
                 fontsize=15.5, y=.958, weight="bold")
    fig.text(.5, .86, f"Professor Lin (林教授)    /    {result.regions.size:,} grid points"
             f"    ·    {2*result.regions.size:,} paired-policy runs    ·    seed {result.seed}",
             ha="center", color=TITANIUM)
    palette = ["#17584F", "#AE7726", "#7B343B"]
    labels = ["稳定收敛  /  Stable", "告警并降速收敛  /  Early decel", "越界  /  Outside envelope"]
    for i, (wind, ax) in enumerate(zip(result.winds_ms, axes[0])):
        ax.grid(False)
        ax.pcolormesh(result.speeds_kph, result.mus, result.regions[i],
                      cmap=ListedColormap(palette), vmin=-.5, vmax=2.5, shading="nearest")
        ax.set_axisbelow(False)
        ax.grid(True, lw=.5, color="white", alpha=.11)
        ax.set_title(f"({chr(97+i)})   {wind:g} m/s   ·   Base wind", loc="left",
                     color=TEXT_PRIMARY, pad=10, weight="bold")
        ax.set_xlabel("Entry speed  [km/h]")
        if i == 0:
            ax.set_ylabel("Adhesion  μ")
        for name, (speed, mu, magnitude) in reference_points().items():
            if i != np.argmin(abs(result.winds_ms - magnitude)):
                continue
            if not (result.speeds_kph[0] <= speed <= result.speeds_kph[-1]
                    and result.mus[0] <= mu <= result.mus[-1]):
                continue
            exact = np.isclose(magnitude, wind)
            ax.scatter(speed, mu, marker="o", s=82, linewidths=1.8,
                       edgecolors="white", facecolors=FLAME_ORANGE if exact else "none", zorder=4)
            align = "right" if speed > result.speeds_kph.mean() else "left"
            ax.annotate(f"{name.title()}   {speed:g} / {mu:.2f}\n{magnitude:g} m/s"
                        + (" peak" if name == "finland" else " base"),
                        xy=(speed, mu), xytext=(-10 if align == "right" else 10, 18),
                        textcoords="offset points", ha=align, va="bottom", color=TEXT_PRIMARY,
                        fontsize=8.4, bbox=dict(fc=BG_DARK, alpha=.88, ec="none", pad=4))
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(palette, labels)],
               ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .098),
               columnspacing=3, fontsize=9.4)
    fig.text(.5, .067, "空心点为速度与附着投影   /   Open markers project the v1 references onto the nearest wind slice."
             "   Grid colours use the Jeddah fault model.", color=SILVER_MUTED, ha="center", fontsize=9)
    return _export(fig, output_path)
