#!/usr/bin/env python3
"""Render Chapter 12 clean, title-free, publication-quality SVG figures directly
from verified sweeps in ``code/tgd/kernels.py`` (KV-outer ground truth).

Outputs directly into ``figures/``:
  - figures/ch12_f1_fan_in.svg          (broken-axis Fig. 12.3)
  - figures/ch12_f2_peakedness.svg      (stacked Fig. 12.4)
  - figures/ch12_f3_sram_absorption.svg (vertically stacked Fig. 12.5)

Usage:
    python3 code/tools/render_ch12_figures.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
CODE = ROOT / "code"
FIG = ROOT / "figures"

if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from tgd.kernels import verify_step8_parametric_sweeps

# Publication serif typography matched to 10.5pt TeX Gyre Pagella body text;
# svg.fonttype="path" ensures glyphs render identically without host font assumptions.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "STIX Two Text", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "svg.fonttype": "path",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.75,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "axes.labelcolor": "#111111",
    "legend.edgecolor": "#888888",
    "legend.framealpha": 0.96,
})

# Print-safe muted academic palette (distinguishable in color and grayscale via markers/dashes)
C_RED = "#9B2226"
C_AMBER = "#C2600A"
C_PURPLE = "#5A3E7A"
C_GREEN = "#2D6A4F"
C_BLUE = "#1D4E89"
C_CHARCOAL = "#2B2B2B"

HALO = dict(boxstyle="square,pad=0.16", fc="white", ec="none", alpha=0.94)


def style_axis(ax: plt.Axes, *, hide_bottom: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if hide_bottom:
        ax.spines["bottom"].set_visible(False)
    ax.grid(True, which="major", linestyle=":", linewidth=0.55, color="#B8B8B8", alpha=0.8)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.35, color="#DCDCDC", alpha=0.55)
    ax.tick_params(direction="out", length=3.8, width=0.75, labelsize=9.0)


def render_fig_11a(data: dict) -> Path:
    """Broken-axis F1 plot: no connecting lines across the y-axis break."""
    f1 = data["f1"]
    x = [1, 2, 4, 8]
    x_fail = x[1:]
    g_curve = f1["g_curve_dK_rel"]
    nq_curve = f1["nq_curve_dK_rel"]
    diag_curve = f1["diag_curve_dK_rel"]
    max_s4 = f1["max_step4_dK_rel"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1,
        figsize=(6.15, 4.55),
        sharex=True,
        gridspec_kw={"height_ratios": [2.65, 1.05], "hspace": 0.12},
    )

    # --- Top panel: failing regime [0.16, 1.03], x >= 2 only (no cross-break lines) ---
    ax_top.plot(x_fail, g_curve[1:], marker="o", ms=5.6, color=C_RED, linewidth=1.75,
                label=r"F1: $G$ sweep ($N_q = 1$)")
    ax_top.plot(x_fail, nq_curve[1:], marker="s", ms=5.2, mfc="white", mew=1.35,
                color=C_AMBER, linewidth=1.75, linestyle="--",
                label=r"F1: $N_q$ sweep ($G = 1$)")
    ax_top.plot(x_fail, diag_curve[1:], marker="^", ms=5.6, color=C_PURPLE, linewidth=1.75,
                linestyle="-.", label=r"F1: Diagonal ($G = N_q$)")

    ax_top.axhline(0.25, color="#555555", linestyle="--", linewidth=0.95)
    ax_top.text(1.02, 0.272, r"$\tau_1 = 0.25$", va="bottom", ha="left",
                fontsize=8.8, color="#222222", bbox=HALO)

    ax_top.axhline(0.55, color="#555555", linestyle="--", linewidth=0.95)
    ax_top.text(8.55, 0.522, r"$\tau_2 = 0.55$", va="top", ha="right",
                fontsize=8.8, color="#222222", bbox=HALO)

    ax_top.axhline(0.70, color="#666666", linestyle=":", linewidth=1.05)
    ax_top.text(1.02, 0.722, r"$\tau = 0.70$", va="bottom", ha="left",
                fontsize=8.8, color="#222222", bbox=HALO)

    ax_top.set_ylim(0.16, 1.03)
    ax_top.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    style_axis(ax_top, hide_bottom=True)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    # --- Bottom panel: log-scale baseline regime [3.5e-8, 4.5e-7], x = 1 marker only ---
    ax_bot.axhspan(
        1e-8, max_s4 * 1.45, color=C_GREEN, alpha=0.14,
        label=r"fp32-op ref. ($\leq 1.2 \times 10^{-7}$)",
    )
    ax_bot.axhline(max_s4, color=C_GREEN, linestyle=":", linewidth=1.2)
    # Single-point markers at x = 1 only (all three slices coincide at the blind spot)
    ax_bot.scatter([1], [g_curve[0]], marker="o", s=54, color=C_RED, zorder=6)
    ax_bot.scatter([1], [nq_curve[0]], marker="s", s=86, facecolors="none",
                   edgecolors=C_AMBER, linewidths=1.2, zorder=5)
    ax_bot.scatter([1], [diag_curve[0]], marker="^", s=34, color=C_PURPLE, zorder=7)

    ax_bot.annotate(
        r"Blind spot at $(1, 1)$: bitwise $0.0$ diff vs. fp32-op ref."
        "\n(lines omitted across 6-decade axis break)",
        xy=(1.05, g_curve[0] * 1.04),
        xytext=(1.75, 1.15e-7),
        va="center",
        ha="left",
        fontsize=8.4,
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8),
        bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="#888888", lw=0.6),
    )

    ax_bot.set_xscale("log", base=2)
    ax_bot.set_yscale("log")
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(["1", "2", "4", "8"])
    ax_bot.set_xlim(0.88, 9.0)
    ax_bot.set_ylim(3.5e-8, 4.5e-7)
    ax_bot.set_yticks([1e-7])
    ax_bot.set_yticklabels([r"$10^{-7}$"])
    ax_bot.yaxis.set_minor_formatter(plt.NullFormatter())
    style_axis(ax_bot)
    ax_bot.set_xlabel(r"Fan-in dimension ($G$, $N_q$, or $G = N_q$)", fontsize=9.8)

    # Diagonal axis-break marks on left spine between panels
    d = 0.012
    kwargs_top = dict(transform=ax_top.transAxes, color="#222222", clip_on=False, lw=0.9)
    ax_top.plot((-d, +d), (-d * 2.2, +d * 2.2), **kwargs_top)
    kwargs_bot = dict(transform=ax_bot.transAxes, color="#222222", clip_on=False, lw=0.9)
    ax_bot.plot((-d, +d), (1 - d * 5.8, 1 + d * 5.8), **kwargs_bot)

    fig.supylabel(r"Relative $\bar{K}$ error vs. R1", fontsize=9.8, x=0.015)
    handles1, labels1 = ax_top.get_legend_handles_labels()
    handles2, labels2 = ax_bot.get_legend_handles_labels()
    ax_top.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        fontsize=8.5,
        frameon=True,
        columnspacing=1.2,
    )

    fig.subplots_adjust(left=0.12, right=0.98, top=0.84, bottom=0.12)
    out_path = FIG / "ch12_f1_fan_in.svg"
    fig.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_path


def render_fig_11b(data: dict) -> Path:
    """Stacked F2 softmax peakedness cancellation figure with separated Q-bar/K-bar styling."""
    f2 = data["f2"]
    betas = f2["betas"]
    mean_p = f2["mean_max_p_curve"]
    f2_dq = f2["f2_dQ_rel_curve"]
    f2_dk = f2["f2_dK_rel_curve"]
    s4_dq = f2["production_dQ_rel_curve"]
    s4_dk = f2["production_dK_rel_curve"]

    # Slight multiplicative x-offsets for K-bar markers only (+/-3%) to prevent
    # marker occlusion while keeping lines on true beta coordinates.
    betas_q = [b * 0.97 for b in betas]
    betas_k = [b * 1.03 for b in betas]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.15, 5.0), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.0]}
    )

    ax1.plot(betas_q, f2_dq, marker="o", ms=5.4, color=C_RED, linewidth=1.8, zorder=4,
             label=r"F2 $\bar{Q}$ ($\mathrm{save\_O} = \mathrm{fp16}$)")
    ax1.plot(betas_k, f2_dk, marker="s", ms=5.0, mfc="white", mew=1.35, color=C_AMBER,
             linewidth=1.6, linestyle="--", zorder=5,
             label=r"F2 $\bar{K}$ ($\mathrm{save\_O} = \mathrm{fp16}$)")
    ax1.plot(betas_q, s4_dq, marker="^", ms=5.4, color=C_GREEN, linewidth=1.6,
             linestyle=":", zorder=4,
             label=r"fp32-op ref. $\bar{Q}$ ($\mathrm{save\_O} = \mathrm{fp32}$)")
    ax1.plot(betas_k, s4_dk, marker="v", ms=5.0, mfc="white", mew=1.3, color=C_BLUE,
             linewidth=1.55, linestyle="-.", zorder=5,
             label=r"fp32-op ref. $\bar{K}$ ($\mathrm{save\_O} = \mathrm{fp32}$)")

    ax1.axhline(2e-4, color="#555555", linestyle="--", linewidth=0.95)
    ax1.text(
        2.9, 1.40e-4,
        r"$\tau_1 = 2 \times 10^{-4}$ (crossed at $\beta = 1.0$)",
        va="top", ha="left", fontsize=8.5, color="#222222", bbox=HALO,
    )

    ax1.axhline(1e-3, color="#555555", linestyle="--", linewidth=0.95)
    ax1.text(
        0.24, 1.32e-3,
        r"$\tau_2 = 1 \times 10^{-3}$ (crossed at $\beta = 4.0$)",
        va="bottom", ha="left", fontsize=8.5, color="#222222", bbox=HALO,
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.20, 19.5)
    ax1.set_ylim(1.2e-8, 3.5e-2)
    ax1.set_ylabel("Relative gradient error vs. R1", fontsize=9.8)
    style_axis(ax1)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, ncol=2, columnspacing=0.9)

    ax1.text(
        0.02, 0.96,
        r"F2 $\bar{V}$ and forward $(O_{\mathrm{out}}, \mathrm{lse})$ bitwise equal to ref. ($\mathrm{rel\_err} \leq 5.5 \times 10^{-7}$)",
        transform=ax1.transAxes,
        fontsize=8.1,
        va="top",
        ha="left",
        bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="#999999", lw=0.55),
    )

    ax2.plot(betas, mean_p, marker="D", ms=4.8, color=C_CHARCOAL, linewidth=1.6)
    ax2.set_xscale("log")
    ax2.set_ylim(0.0, 1.06)
    ax2.set_ylabel(r"$\mathbb{E}_i[\max_s P_{is}]$", fontsize=9.6)
    ax2.set_xlabel(r"Inverse temperature / logit scale parameter $\beta = \gamma^2$", fontsize=9.8)
    ax2.set_xticks(betas)
    ax2.set_xticklabels([f"{b:g}" for b in betas])
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    style_axis(ax2)

    fig.tight_layout(pad=0.5, h_pad=0.5)
    out_path = FIG / "ch12_f2_peakedness.svg"
    fig.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_path


def render_fig_11c(data: dict) -> Path:
    """Vertically stacked full-width two-panel F3 figure with non-overlapping annotations."""
    f3 = data["f3"]
    bkv = f3["bkv_vals"]
    sram_s4 = f3["sram_step4_curve_kib"]
    sram_f3 = f3["sram_f3_curve_kib"]
    sram_r5 = f3["sram_r5_curve_kib"]

    alphas = f3["alphas"]
    f3_dv = f3["f3_tail_dV_rel_curve"]
    f3_dk = f3["f3_tail_dK_rel_curve"]
    s4_dv = f3["step4_tail_dV_rel_curve"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 7.0))

    # --- Top panel: Persistent Backward SRAM vs. Tile Size (KV-outer) ---
    ax1.plot(bkv, sram_s4, marker="o", ms=5.4, color=C_RED, linewidth=1.75,
             label="fp32-op ref. (fp32 KV accum)")
    ax1.plot(bkv, sram_f3, marker="s", ms=5.0, mfc="white", mew=1.35, color=C_AMBER,
             linewidth=1.75, linestyle="--", label="F3 (fp16 KV accum)")
    ax1.plot(bkv, sram_r5, marker="^", ms=5.4, color=C_GREEN, linewidth=1.7,
             linestyle=":", label="R5 (spilled fp32 KV)")

    ax1.axhline(163.0, color="#666666", linestyle=":", linewidth=1.05)
    ax1.text(31.0, 150.0, "A100 limit (163 KiB/block)", va="top", ha="left",
             fontsize=8.6, color="#333333", bbox=HALO)

    ax1.axhline(227.0, color="#222222", linestyle="--", linewidth=1.05)
    ax1.text(31.0, 240.0, "H100 limit (227 KiB/block)", va="bottom", ha="left",
             fontsize=8.6, color="#111111", bbox=HALO)

    # Relocate annotation box into open upper-middle-left whitespace, completely off R5 curve
    idx_192 = bkv.index(192)
    f3_192 = sram_f3[idx_192]
    s4_192 = sram_s4[idx_192]
    ax1.scatter([192], [f3_192], color=C_AMBER, s=62, zorder=6)
    ax1.annotate(
        f"F3 persistent fit at $B_{{kv}}=192$\n"
        f"({f3_192:.0f} KiB pers. $\\leq$ 227 KiB; 1-stg 256 KiB $\\rightarrow$ RF-split;\n"
        f"ref. {s4_192:.0f} KiB; exact caps: 151 vs. 227 keys)",
        xy=(192, f3_192 + 10.0),
        xytext=(34.0, 445.0),
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.85,
                        connectionstyle="arc3,rad=-0.12"),
        fontsize=8.0,
        bbox=dict(boxstyle="square,pad=0.28", fc="white", ec="#888888", lw=0.6),
    )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(bkv)
    ax1.set_xticklabels([str(b) for b in bkv])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(28, 600)
    ax1.set_ylim(0, 825)
    ax1.set_xlabel(r"Key/Value tile size $B_{kv}$ ($B_q = 32$, $d_h = 128$, KV-outer)", fontsize=9.6)
    ax1.set_ylabel("Persistent backward SRAM (KiB)", fontsize=9.6)
    ax1.set_title("(a) Persistent Backward SRAM vs. Tile Size", fontsize=10.0, fontweight="bold", pad=6)
    style_axis(ax1)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    # --- Bottom panel: Cross-Tile Dynamic Range Absorption ---
    alphas_v = [a * 1.05 for a in alphas]
    alphas_k = [a * 0.95 for a in alphas]
    ax2.plot(alphas_v, f3_dv, marker="o", ms=5.5, color=C_RED, linewidth=1.8, zorder=4,
             label=r"F3 tail $\bar{V}$ (fp16)")
    ax2.plot(alphas_k, f3_dk, marker="s", ms=5.0, mfc="white", mew=1.35, color=C_AMBER,
             linewidth=1.65, linestyle="--", zorder=5,
             label=r"F3 tail $\bar{K}$ (fp16)")
    ax2.plot(alphas, s4_dv, marker="^", ms=5.4, color=C_GREEN, linewidth=1.7,
             linestyle=":", zorder=4, label="fp32-op ref. / R5 (fp32)")

    ax2.axhline(0.02, color="#555555", linestyle="--", linewidth=0.95)
    ax2.text(
        1.25, 0.026,
        r"$\tau_1 = 0.02$ (crossed at $\alpha = 10^{-2}$)",
        va="bottom", ha="left", fontsize=8.7, color="#222222", bbox=HALO,
    )

    ax2.axhline(0.50, color="#555555", linestyle="--", linewidth=0.95)
    ax2.text(
        1.25, 0.65,
        r"$\tau_2 = 0.50$ (crossed at $\alpha = 10^{-3}$)",
        va="bottom", ha="left", fontsize=8.7, color="#222222", bbox=HALO,
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1.7, 4.5e-5)  # decreasing alpha to the right
    ax2.set_ylim(1.2e-7, 3.2)
    ax2.set_xlabel(r"Tail query scale $\alpha$ (relative to leading tile)", fontsize=9.6)
    ax2.set_ylabel("Relative tail gradient error vs. R1", fontsize=9.6)
    ax2.set_title("(b) Cross-Tile Dynamic Range Absorption", fontsize=10.0, fontweight="bold", pad=6)
    style_axis(ax2)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout(pad=0.85, h_pad=1.65)
    out_path = FIG / "ch12_f3_sram_absorption.svg"
    fig.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    print("Running verified sweeps from code/tgd/kernels.py...")
    sweeps = verify_step8_parametric_sweeps()

    for fn in (render_fig_11a, render_fig_11b, render_fig_11c):
        out_path = fn(sweeps)
        print(f"Rendered -> {out_path.relative_to(ROOT)}")

    print("All Chapter 12 figures successfully rendered.")


if __name__ == "__main__":
    main()
