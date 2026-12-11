#!/usr/bin/env python3
"""Render deterministic, grayscale-safe vector concept schematics and bar charts
for Chapter 1 and Chapter 12 directly into ``figures/``.

Outputs:
  - figures/ch01_canonical_block.svg          (Fig. 1.1: 29-ID decoder block + 4 merges)
  - figures/ch01_memory_accounts.svg          (Fig. 1.2: 4-account activation memory)
  - figures/ch12_memory_tiling_schematic.svg  (Fig. 12.1: HBM/SRAM tiers + 3D GEMM tiling)
  - figures/ch12_loop_nest_schematic.svg      (Fig. 12.2: KV-outer vs. Q-outer GQA loop nest)

Usage:
    python3 code/tools/render_concept_schematics.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
FIG = ROOT / "figures"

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

# Print-safe, color-blind-safe academic palette (distinct in grayscale via fill/hatch/border)
C_BLUE = "#1D4E89"
C_BLUE_BG = "#EBF2FA"
C_RED = "#9B2226"
C_RED_BG = "#FBECEC"
C_GREEN = "#2D6A4F"
C_GREEN_BG = "#EAF4EE"
C_AMBER = "#B85D00"
C_AMBER_BG = "#FDF3E7"
C_PURPLE = "#5A3E7A"
C_PURPLE_BG = "#F3EFF8"
C_GRAY_BG = "#F4F4F4"
C_DARK = "#222222"
C_MID = "#555555"


def _box(ax, x, y, w, h, title, sub="", *, fc="white", ec=C_DARK, lw=1.0,
         ls="-", title_fs=8.2, sub_fs=7.1, bold=True, pad=0.06,
         title_frac=0.66, sub_frac=0.30, linespacing=1.24, zorder=3):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(rect)
    cx = x + w / 2.0
    if sub:
        ax.text(cx, y + h * title_frac, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold else "normal",
                color=C_DARK, zorder=zorder + 1)
        ax.text(cx, y + h * sub_frac, sub, ha="center", va="center",
                fontsize=sub_fs, color=C_MID, linespacing=linespacing,
                zorder=zorder + 1)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold else "normal",
                color=C_DARK, zorder=zorder + 1)


def _arrow(ax, x1, y1, x2, y2, *, color=C_DARK, lw=1.0, ls="-", rad=0.0, zorder=2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
            shrinkA=0, shrinkB=0,
            connectionstyle=f"arc3,rad={rad}" if rad else "arc3,rad=0",
        ),
        zorder=zorder,
    )


def _merge_badge(ax, x, y, text, *, ha="center", fs=6.9, zorder=6):
    ax.text(
        x, y, text, ha=ha, va="center", fontsize=fs, fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.20", fc=C_RED_BG, ec=C_RED, lw=0.85),
        zorder=zorder,
    )


def render_ch01_canonical_block() -> Path:
    """Figure 1.1: Canonical 29-ID decoder block showing tensor shapes and 4 fan-out merges."""
    fig, ax = plt.subplots(figsize=(7.0, 8.55))
    ax.set_xlim(-0.25, 10.85)
    ax.set_ylim(-0.15, 12.80)
    ax.axis("off")

    # Outer block frame (Layer l in 0..L-1)
    block_frame = FancyBboxPatch(
        (0.20, 1.56), 10.25, 9.04,
        boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor="#FAFAFA", edgecolor="#777777", linewidth=0.9, linestyle="--", zorder=1,
    )
    ax.add_patch(block_frame)
    ax.text(0.45, 10.38, r"Decoder Block $\ell \in \{0, \dots, L-1\}$ (IDs 3–23)",
            ha="left", va="center", fontsize=8.4, fontweight="bold", color="#444444", zorder=2)

    # Top: Embedding Lookup (IDs 1-2)
    _box(ax, 2.15, 11.55, 5.7, 0.86,
         r"Embedding Lookup: $E$ (ID 1) $\rightarrow X_0$ (ID 2)",
         r"Tokens $x \in \{0,\dots,V-1\}^{B\times T} \;\longrightarrow\; X_0 \in \mathbb{R}^{B\times T\times d}$",
         fc=C_GRAY_BG, ec=C_DARK)

    # Residual highway (left rail x = 0.90) — cleanly above Decoder Block top border
    ax.plot([5.0, 5.0], [11.55, 11.10], color=C_DARK, lw=1.1, zorder=2)
    ax.plot([0.90, 5.0], [11.10, 11.10], color=C_BLUE, lw=1.35, zorder=2)
    _arrow(ax, 5.0, 11.10, 5.0, 10.04, color=C_DARK, lw=1.05)
    _merge_badge(ax, 2.25, 11.10, "Merge 1: residual fork (2-way)")

    # Attention Pre-RMSNorm (ID 3)
    _box(ax, 2.50, 9.22, 5.0, 0.74,
         r"Pre-RMSNorm 1: $N_\ell^{(1)} = \hat{u}_\ell^{(1)} \odot g_\ell^{(1)}$ (ID 3)",
         r"Shape $[B, T, d]$; saves $r_\ell^{(1)} \in \mathbb{R}^{B\times T\times 1}$",
         fc=C_BLUE_BG, ec=C_BLUE)

    # 3-way QKV fan-out (IDs 4-6)
    _arrow(ax, 5.0, 9.22, 2.85, 8.32, color=C_DARK, lw=0.95)
    _arrow(ax, 5.0, 9.22, 5.25, 8.32, color=C_DARK, lw=0.95)
    _arrow(ax, 5.0, 9.22, 7.65, 8.32, color=C_DARK, lw=0.95)
    _merge_badge(ax, 8.85, 8.86, "Merge 2: QKV\n(3-way)")

    _box(ax, 1.80, 7.52, 2.1, 0.72,
         r"$W_Q^{(\ell)}$ + RoPE", r"$Q_\ell^{(h)}$ (IDs 4–7)",
         fc=C_BLUE_BG, ec=C_BLUE, title_fs=8.0, sub_fs=7.0)
    _box(ax, 4.20, 7.52, 2.1, 0.72,
         r"$W_K^{(\ell)}$ + RoPE", r"$K_\ell^{(h)}$ (IDs 4–7)",
         fc=C_BLUE_BG, ec=C_BLUE, title_fs=8.0, sub_fs=7.0)
    _box(ax, 6.60, 7.52, 2.1, 0.72,
         r"$W_V^{(\ell)}$ (no RoPE)", r"$V_\ell^{(h)}$ (IDs 4–6)",
         fc=C_GRAY_BG, ec=C_DARK, title_fs=8.0, sub_fs=7.0)

    # Scaled Causal Self-Attention (IDs 8-11)
    _arrow(ax, 2.85, 7.52, 4.05, 6.94, color=C_DARK, lw=0.95)
    _arrow(ax, 5.25, 7.52, 5.25, 6.94, color=C_DARK, lw=0.95)
    _arrow(ax, 7.65, 7.52, 6.45, 6.94, color=C_DARK, lw=0.95)

    _box(ax, 1.95, 6.08, 6.6, 0.80,
         r"Causal Attention: $S = QK^\top/\sqrt{d_h} + M_{\mathrm{causal}},\; A = \mathrm{softmax}(S),\; O = AV$",
         r"IDs 8–11: $S, A \in [B, H, T, T]$ (or $\mathrm{lse} \in [B, H, T]$); concat $O_\ell \in [B, T, d]$",
         fc=C_AMBER_BG, ec=C_AMBER, title_fs=7.8, sub_fs=7.0)

    # W_O + Residual Add 1 (IDs 12-14)
    _arrow(ax, 5.25, 6.08, 5.25, 5.66, color=C_DARK, lw=1.0)
    _box(ax, 2.60, 5.02, 5.3, 0.58,
         r"Output Projection $Y_\ell = O_\ell W_O^{(\ell)}$ (IDs 12–13) $\rightarrow [B,T,d]$",
         fc=C_BLUE_BG, ec=C_BLUE, title_fs=7.9)

    # Residual rail down to R_l
    ax.plot([0.90, 0.90], [11.10, 4.50], color=C_BLUE, lw=1.35, zorder=2)
    _arrow(ax, 0.90, 4.50, 2.84, 4.50, color=C_BLUE, lw=1.35)
    _arrow(ax, 5.25, 5.02, 5.25, 4.82, color=C_DARK, lw=1.0)

    _box(ax, 2.92, 4.22, 4.65, 0.54,
         r"Residual Add 1: $R_\ell = X_\ell + Y_\ell$ (ID 14) $\in [B,T,d]$",
         fc=C_GREEN_BG, ec=C_GREEN, title_fs=8.0)

    # Residual rail 2 fork from R_l
    ax.plot([2.92, 0.90], [4.22, 4.22], color=C_GREEN, lw=1.35, zorder=2)
    ax.plot([0.90, 0.90], [4.22, 1.96], color=C_GREEN, lw=1.35, zorder=2)
    _merge_badge(ax, 1.72, 3.74, "Merge 3: residual\nfork (2-way)")

    # MLP Pre-RMSNorm (ID 15)
    _arrow(ax, 5.25, 4.22, 5.25, 4.02, color=C_DARK, lw=1.0)
    _box(ax, 2.85, 3.48, 4.80, 0.48,
         r"Pre-RMSNorm 2: $N_\ell^{(2)} = \hat{u}_\ell^{(2)} \odot g_\ell^{(2)}$ (ID 15)",
         fc=C_PURPLE_BG, ec=C_PURPLE, title_fs=7.9)

    # 2-way SwiGLU fan-out (IDs 16-22)
    _arrow(ax, 5.25, 3.48, 4.10, 3.16, color=C_DARK, lw=0.95)
    _arrow(ax, 5.25, 3.48, 6.40, 3.16, color=C_DARK, lw=0.95)
    # Cleanly positioned to the right with clear whitespace away from Pre-RMSNorm 2 and SwiGLU
    _merge_badge(ax, 9.15, 3.48, "Merge 4: SwiGLU\n(2-way)")

    _box(ax, 2.85, 2.62, 4.80, 0.48,
         r"SwiGLU: $D_\ell = \mathrm{SiLU}(N_\ell^{(2)} W_g) \odot (N_\ell^{(2)} W_u) \rightarrow F_\ell = D_\ell W_d$",
         fc=C_PURPLE_BG, ec=C_PURPLE, title_fs=7.3)
    ax.text(7.85, 2.84, r"$[B,T,d_{\mathrm{ff}}]$" + "\n(IDs 16–22)",
            ha="left", va="center", fontsize=6.9, color=C_MID)

    # Residual Add 2 (ID 23) — clean vertical breathing room below SwiGLU
    _arrow(ax, 0.90, 1.96, 2.84, 1.96, color=C_GREEN, lw=1.35)
    _arrow(ax, 5.25, 2.62, 5.25, 2.25, color=C_DARK, lw=0.95)
    _box(ax, 2.92, 1.73, 4.65, 0.46,
         r"Residual Add 2: $X_{\ell+1} = R_\ell + F_\ell$ (ID 23) $\in [B,T,d]$",
         fc=C_GREEN_BG, ec=C_GREEN, title_fs=8.0)

    # Bottom: Final RMSNorm, W_out, Masked CE Loss (IDs 24-29) — ample bottom clearance
    _arrow(ax, 5.25, 1.73, 5.25, 1.24, color=C_DARK, lw=1.1)
    _box(ax, 1.00, 0.16, 8.50, 1.00,
         r"Output Head: Final RMSNorm $N_f$ (ID 24) $\rightarrow Z = N_f W_{\mathrm{out}}$ (IDs 25–26) $\rightarrow \mathcal{L}$ (IDs 27–29)",
         r"Logits $Z \in [B, T, V]$; masked token-mean cross-entropy $\mathcal{L} \in \mathbb{R}$ ($n_{\mathrm{sup}} = \sum m_{b,t}$)",
         fc=C_GRAY_BG, ec=C_DARK, title_fs=7.7, sub_fs=7.0, title_frac=0.67, sub_frac=0.29)

    fig.tight_layout(pad=0.35)
    out_path = FIG / "ch01_canonical_block.svg"
    fig.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def render_ch01_memory_accounts() -> Path:
    """Figure 1.2: Four-account activation memory bar chart (134M and 7B, fp32 and bf16)."""
    labels = [
        r"$\mathcal{M}_{\mathrm{auto}}$" + "\nlive\nhooks",
        r"$\mathcal{M}_{\mathrm{tgd}}$" + "\nref.\ncache",
        r"$\mathcal{M}_{\Psi}$" + "\nanalytic\nvol.",
        r"$\mathcal{M}_{\mathrm{prod}}$" + "\nrecomp.\ncut",
    ]

    # Exact Phase 1 verified live-hook MiB -> GiB (divide by 1024)
    m134_fp32 = [16384.91 / 1024, 16576.00 / 1024, 14560.00 / 1024, 2332.50 / 1024]
    m134_bf16 = [8864.98 / 1024, 8288.00 / 1024, 7280.00 / 1024, 1168.50 / 1024]

    m7b_fp32 = [112821.08 / 1024, 111284.00 / 1024, 96948.00 / 1024, 16464.00 / 1024]
    m7b_bf16 = [62620.09 / 1024, 55642.00 / 1024, 48474.00 / 1024, 8240.00 / 1024]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.95))
    x = [0, 1, 2, 3]
    w = 0.35

    for ax, v32, v16, title, ymax, ratio_txt in [
        (ax1, m134_fp32, m134_bf16, "(a) 134M Config ($B=4, T=2048$)", 20.8,
         r"$\mathcal{M}_{\mathrm{auto}} / \mathcal{M}_{\mathrm{prod}}$:" + "\n" + r"$7.02\times$ (fp32), $7.59\times$ (bf16)"),
        (ax2, m7b_fp32, m7b_bf16, "(b) 7B Config ($B=1, T=4096$)", 138.0,
         r"$\mathcal{M}_{\mathrm{auto}} / \mathcal{M}_{\mathrm{prod}}$:" + "\n" + r"$6.85\times$ (fp32), $7.60\times$ (bf16)"),
    ]:
        b1 = ax.bar([i - w / 2 for i in x], v32, width=w, color=C_BLUE, edgecolor=C_DARK,
                    linewidth=0.7, label="fp32 (4 B/el)")
        b2 = ax.bar([i + w / 2 for i in x], v16, width=w, color=C_AMBER, edgecolor=C_DARK,
                    linewidth=0.7, hatch="///", label="bf16 (2 B/el; fp32 norm/RoPE)")

        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.015, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.5, color=C_DARK)
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.015, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.5, color=C_MID)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8, linespacing=1.12)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Activation memory (GiB)", fontsize=9.2)
        ax.set_title(title, fontsize=9.6, fontweight="bold", pad=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.55, color="#BDBDBD", alpha=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=8.4)

        ax.text(
            0.97, 0.94, ratio_txt, transform=ax.transAxes,
            ha="right", va="top", fontsize=7.8, color=C_DARK,
            bbox=dict(boxstyle="square,pad=0.26", fc="white", ec="#888888", lw=0.6),
        )

    # Single-GPU 80 GiB HBM reference line on 7B panel
    ax2.axhline(80.0, color=C_RED, linestyle="--", linewidth=1.0)
    ax2.text(3.42, 82.0, "80 GiB GPU HBM", ha="right", va="bottom",
             fontsize=7.7, color=C_RED, fontweight="bold")

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=2, fontsize=8.4, frameon=True)

    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.8)
    out_path = FIG / "ch01_memory_accounts.svg"
    fig.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out_path


def render_ch12_memory_tiling_schematic() -> Path:
    """Figure 12.1: Two-tier HBM/SRAM memory hierarchy + 3D (M, N, K) GEMM tiling schematic."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.85),
                                   gridspec_kw={"width_ratios": [1.14, 1.26]})

    # --- Panel (a): Two Memory Tiers (H100 SXM) ---
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("(a) H100 Two-Tier Memory Hierarchy", fontsize=9.4, fontweight="bold", pad=6)

    _box(ax1, 0.30, 0.40, 9.40, 2.35,
         "Off-Chip HBM (Device Main Memory)",
         "80 GiB capacity  |  3.35 TB/s (published)\nHolds full matrices A, B, C and activations",
         fc=C_GRAY_BG, ec=C_DARK, title_fs=8.0, sub_fs=6.9,
         title_frac=0.72, sub_frac=0.32)

    _box(ax1, 0.45, 4.25, 9.10, 2.30,
         "On-Chip SRAM (Shared Memory / CTA)",
         "227 KiB/block (228 KiB/SM)  |  ~30.92 TB/s est.\n9.23x faster, 367,921x smaller per SM",
         fc=C_BLUE_BG, ec=C_BLUE, title_fs=7.9, sub_fs=6.8,
         title_frac=0.72, sub_frac=0.32)

    _box(ax1, 0.70, 7.80, 8.60, 1.80,
         "Tensor Cores & Registers",
         "989 TFLOP/s bf16  |  Ridge ~295 FLOP/B",
         fc=C_GREEN_BG, ec=C_GREEN, title_fs=8.0, sub_fs=6.9,
         title_frac=0.66, sub_frac=0.30)

    _arrow(ax1, 3.3, 2.75, 3.3, 4.25, color=C_RED, lw=1.4)
    _arrow(ax1, 6.7, 4.25, 6.7, 2.75, color=C_RED, lw=1.4)
    ax1.text(5.0, 3.50, "HBM bus\n(bottleneck)", ha="center", va="center",
             fontsize=7.2, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none"))

    _arrow(ax1, 3.3, 6.55, 3.3, 7.80, color=C_BLUE, lw=1.3)
    _arrow(ax1, 6.7, 7.80, 6.7, 6.55, color=C_BLUE, lw=1.3)
    ax1.text(5.0, 7.18, r"$B_t\times$ reuse", ha="center", va="center",
             fontsize=7.3, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))

    # --- Panel (b): 3D (M, N, K) GEMM Tiling ---
    ax2.set_xlim(0, 11.8)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title(r"(b) 3D $(M, N, K)$ Tiling ($B_t \times B_t$ Working Set)", fontsize=9.4, fontweight="bold", pad=6)

    # Matrix A (M x K)
    ax2.add_patch(patches.Rectangle((0.35, 2.2), 3.0, 3.4, fc=C_GRAY_BG, ec=C_DARK, lw=0.9))
    ax2.add_patch(patches.Rectangle((1.45, 4.2), 0.9, 0.9, fc=C_BLUE_BG, ec=C_BLUE, lw=1.3))
    ax2.text(1.85, 5.90, r"$A \in \mathbb{R}^{M\times K}$", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.text(1.90, 4.65, r"$A_{\mathrm{tile}}$", ha="center", va="center", fontsize=7.2, color=C_BLUE, fontweight="bold")
    _arrow(ax2, 0.55, 3.6, 3.15, 3.6, color=C_MID, lw=0.9, ls="--")
    ax2.text(1.85, 3.22, r"$p_0 = 0 \dots K/B_t - 1$", ha="center", va="center", fontsize=6.9, color=C_MID)

    # Matrix B (K x N)
    ax2.add_patch(patches.Rectangle((4.15, 6.2), 3.0, 2.8, fc=C_GRAY_BG, ec=C_DARK, lw=0.9))
    ax2.add_patch(patches.Rectangle((5.55, 7.2), 0.9, 0.9, fc=C_AMBER_BG, ec=C_AMBER, lw=1.3))
    ax2.text(5.65, 9.18, r"$B \in \mathbb{R}^{K\times N}$", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.text(6.00, 7.65, r"$B_{\mathrm{tile}}$", ha="center", va="center", fontsize=7.2, color=C_AMBER, fontweight="bold")

    # Matrix C (M x N)
    ax2.add_patch(patches.Rectangle((4.15, 2.2), 3.0, 3.4, fc=C_GRAY_BG, ec=C_DARK, lw=0.9))
    ax2.add_patch(patches.Rectangle((5.55, 4.2), 0.9, 0.9, fc=C_GREEN_BG, ec=C_GREEN, lw=1.3))
    ax2.text(5.65, 1.85, r"$C = AB \in \mathbb{R}^{M\times N}$", ha="center", va="top", fontsize=8.0, fontweight="bold")
    ax2.text(6.00, 4.65, r"$C_{\mathrm{tile}}$", ha="center", va="center", fontsize=7.2, color=C_GREEN, fontweight="bold")

    # On-chip SRAM staging box on the right
    _box(ax2, 7.80, 3.0, 3.75, 4.9,
         "SRAM Working Set",
         r"$A_{\mathrm{tile}}, B_{\mathrm{tile}}$: $2 B_t^2 w_{\mathrm{el}}$" + "\n"
         + r"$C_{\mathrm{tile}}$ stays on chip" + "\n\n"
         + r"Per step: $B_t^3$ MACs" + "\n"
         + r"HBM cut: $\approx B_t\times$" + "\n"
         + r"Intensity: $\approx B_t / 2$",
         fc=C_BLUE_BG, ec=C_BLUE, title_fs=8.0, sub_fs=7.1,
         title_frac=0.84, sub_frac=0.40)

    _arrow(ax2, 2.35, 4.65, 5.55, 4.65, color=C_BLUE, lw=1.0, ls=":")
    _arrow(ax2, 6.00, 7.2, 6.00, 5.1, color=C_AMBER, lw=1.0, ls=":")
    _arrow(ax2, 6.45, 4.65, 7.80, 5.2, color=C_GREEN, lw=1.1)

    # Bottom summary note
    ax2.text(5.90, 0.55,
             r"Ceiling: $2 B_t^2 w_{\mathrm{el}} \leq 227\ \mathrm{KiB}$ (H100) / $163\ \mathrm{KiB}$ (A100)",
             ha="center", va="center", fontsize=7.6, color=C_DARK,
             bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="#888888", lw=0.6))

    fig.tight_layout(pad=0.40, w_pad=1.0)
    out_path = FIG / "ch12_memory_tiling_schematic.svg"
    fig.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out_path


def render_ch12_loop_nest_schematic() -> Path:
    """Figure 12.2: KV-outer vs. Q-outer GQA backward loop-nest and RMW schematic."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 6.0))

    for ax in (ax1, ax2):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10.6)
        ax.axis("off")

    # --- Panel (a): KV-outer / Q-inner (Reference, Group-Shared CTA) ---
    ax1.set_title("(a) KV-Outer / Q-Inner (Ref., Group-Shared)", fontsize=10.8, fontweight="bold", pad=8)

    _box(ax1, 0.18, 7.15, 9.64, 3.15,
         r"Outer Loop: $s_0 = 0 \dots N_{kv}-1$ (Pinned On Chip)",
         r"Stationary: $K_{\mathrm{tile}}, V_{\mathrm{tile}}$ (64 KiB fp16)"
         + "\n" + r"+ $\bar{K}_{\mathrm{tile}}, \bar{V}_{\mathrm{tile}}$ (128 KiB fp32)"
         + "\n" + r"Pers.: 192 KiB $\leq$ 227 KiB (RF-split); writes $\bar{K}, \bar{V}$ ONCE",
         fc=C_GREEN_BG, ec=C_GREEN, title_fs=9.7, sub_fs=8.6,
         title_frac=0.82, sub_frac=0.38, linespacing=1.32)

    _arrow(ax1, 5.0, 7.15, 5.0, 6.50, color=C_DARK, lw=1.25)

    _box(ax1, 0.18, 3.25, 9.64, 3.15,
         r"Inner Loop: causal $q_0$ & GQA heads $g \in \{0,\dots,G-1\}$",
         r"Streams $Q_{\mathrm{tile}}^{(g)}, \bar{O}_{\mathrm{tile}}^{(g)}, \mathrm{lse}, \Delta$ (pre-pass: 128.5 MiB)"
         + "\n" + r"Reconstructs $P_{\mathrm{tile}}^{(g)} = \exp(S_{\mathrm{tile}}^{(g)} - \mathrm{lse})$"
         + "\n" + r"Accumulates $\bar{K}_{\mathrm{tile}}, \bar{V}_{\mathrm{tile}}$ on chip (+= over $q_0, G=4$)",
         fc=C_BLUE_BG, ec=C_BLUE, title_fs=9.7, sub_fs=8.6,
         title_frac=0.82, sub_frac=0.38, linespacing=1.32)

    _arrow(ax1, 5.0, 3.25, 5.0, 2.60, color=C_RED, lw=1.35)

    _box(ax1, 0.18, 0.25, 9.64, 2.25,
         r"HBM RMW Target: $\bar{Q}_{\mathrm{tile}}^{(h_{kv}, g)}$",
         r"$\bar{Q}$ RMW traffic: 2,112.0 MiB (read + write)"
         + "\n" + r"Total bwd HBM at $(32,128)$: 3,889.0 MiB",
         fc=C_AMBER_BG, ec=C_AMBER, title_fs=9.7, sub_fs=8.7,
         title_frac=0.74, sub_frac=0.33, linespacing=1.32)

    # --- Panel (b): Q-outer / KV-inner (R4 Permuted Control) ---
    ax2.set_title("(b) Q-Outer / KV-Inner (R4 Permuted Control)", fontsize=10.8, fontweight="bold", pad=8)

    _box(ax2, 0.18, 7.15, 9.64, 3.15,
         r"Outer Loop: $q_0 = 0 \dots N_q-1$ (Pinned On Chip)",
         r"Stationary: $Q_{\mathrm{tile}}, \bar{O}_{\mathrm{tile}}, \bar{Q}_{\mathrm{tile}}$"
         + "\n" + r"(40 KiB single-head / 160 KiB group-shared)"
         + "\n" + r"Fuses $\Delta = \bar{O}\cdot O$ in registers (0 pre-pass); writes $\bar{Q}$ ONCE",
         fc=C_PURPLE_BG, ec=C_PURPLE, title_fs=9.7, sub_fs=8.6,
         title_frac=0.82, sub_frac=0.38, linespacing=1.32)

    _arrow(ax2, 5.0, 7.15, 5.0, 6.50, color=C_DARK, lw=1.25)

    _box(ax2, 0.18, 3.25, 9.64, 3.15,
         r"Inner Loop: causal keys $s_0 \leq \lfloor (q_0 B_q + B_q - 1)/B_{kv} \rfloor$",
         r"Streams $K_{\mathrm{tile}}, V_{\mathrm{tile}}$ from HBM"
         + "\n" + r"Reconstructs $P_{\mathrm{tile}}$ & accumulates $\bar{Q}_{\mathrm{tile}}$ on chip"
         + "\n" + r"Flushes partial $\bar{K}_{\mathrm{tile}}, \bar{V}_{\mathrm{tile}}$ to HBM every step",
         fc=C_BLUE_BG, ec=C_BLUE, title_fs=9.7, sub_fs=8.6,
         title_frac=0.82, sub_frac=0.38, linespacing=1.32)

    _arrow(ax2, 5.0, 3.25, 5.0, 2.60, color=C_RED, lw=1.35)

    _box(ax2, 0.18, 0.25, 9.64, 2.25,
         r"HBM RMW Target: $\bar{K}_{\mathrm{tile}}, \bar{V}_{\mathrm{tile}}$ (2x width)",
         r"Best: 4,607 MiB (1-hd 160,32; 1.18x) / 5,384.5 (grp)"
         + "\n" + r"Frozen $(32,128)$: 5,504.5 (grp) / 21,344.5 MiB (1-hd, 5.49x)",
         fc=C_RED_BG, ec=C_RED, title_fs=9.7, sub_fs=8.5,
         title_frac=0.74, sub_frac=0.33, linespacing=1.32)

    fig.tight_layout(pad=0.45, w_pad=1.2)
    out_path = FIG / "ch12_loop_nest_schematic.svg"
    fig.savefig(out_path, format="svg", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (
        render_ch01_canonical_block,
        render_ch01_memory_accounts,
        render_ch12_memory_tiling_schematic,
        render_ch12_loop_nest_schematic,
    ):
        out_path = fn()
        print(f"Rendered -> {out_path.relative_to(ROOT)}")
    print("All Chapter 1 and Chapter 12 concept schematics successfully rendered.")


if __name__ == "__main__":
    main()
