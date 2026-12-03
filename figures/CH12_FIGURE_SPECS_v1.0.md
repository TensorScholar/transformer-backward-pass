# Chapter 11 — Figure Specifications v1.0
## From Gradients to Generation
**Companion to `chapters/11_GPU_EXECUTION_v1.0.md` §11.6.5.B**

Specifications only. No image files are generated here. Every value below is a
value returned by, or asserted in, the verified sweeps
(`verify_step8_parametric_sweeps` in `code/tgd/kernels.py`, Section `[15]` of
`code/ch11/ch11_kernels_verify.py`). Nothing in a figure may use a number that is
not listed here or produced by those functions.

**Common conventions.** Vector output (SVG) matching the existing
`figures/chNN_*.svg` files; file names `ch11_f1_fan_in.svg`,
`ch11_f2_peakedness.svg`, `ch11_f3_sram_absorption.svg`. Logarithmic error axes
use base 10. Threshold lines are dashed and labelled with their $\tau$ value.
Interior crossings are marked with a filled marker at the first sweep point
whose value exceeds $\tau$, annotated with the sweep index. Production-kernel and
`R5` curves use one colour and `F1`/`F2`/`F3` curves another, consistently across
the three figures. Notation: $\bar Q,\bar K,\bar V$ for adjoints; $\Delta$ is not
plotted.

---

## Figure 11.A — `F1` fan-in sweep

**Title.** `F1` (`overwrite_assign`): error grows with query-head group size and
query-tile count.

**What is plotted.** Relative $\bar K$ error against `R1`, for `F1`, on three
one-parameter slices of the $(G,N_q)$ grid. The production kernel is shown as a
reference line.

**Axes / panels.** One panel. x-axis: sweep index with tick labels $1,2,4,8$,
shared by the three slices (axis label "$G$, $N_q$, or $G=N_q$"). y-axis:
$\bar K$ relative error, log scale, from $10^{-8}$ to $1$.

**Series (exact values).**

| Series | x = 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| `F1`, $G$ varies, $N_q=1$ | $9.340\times10^{-8}$ | $0.4163$ | $0.5800$ | $0.7052$ |
| `F1`, $N_q$ varies, $G=1$ | $9.340\times10^{-8}$ | $0.4676$ | $0.6738$ | $0.8024$ |
| `F1`, diagonal $G=N_q$ | $9.340\times10^{-8}$ | $0.6282$ | $0.8176$ | $0.9191$ |
| Production kernel, all 16 grid points | $\le 1.190\times10^{-7}$ (draw as a horizontal band) | | | |

**Annotated thresholds.** $\tau_1=0.25$ (dashed): crossed at index $1$ ($G=2$) on
the $G$ slice and index $1$ ($N_q=2$) on the $N_q$ slice. $\tau_2=0.65$ (dashed):
index $3$ ($G=8$) on the $G$ slice, index $2$ ($N_q=4$) on the $N_q$ slice.
$\tau=0.70$ (dashed): index $2$ ($G=N_q=4$) on the diagonal. Mark the shared
point $x=1$ with the label "bitwise equal to production kernel ($G=1,N_q=1$)".

**Data source.** `sweep_f1_fan_in_grid()` returns `g_curve_dK_rel`,
`nq_curve_dK_rel`, `diag_curve_dK_rel`, the full 16-point dictionary
`grid_f1_dK_rel`, the six `idx_*` crossing indices, and `max_step4_dK_rel`.

**Grid data.** The full 16-point table `grid_f1_dK_rel` is returned directly by the
sweep function. For Figure 11.A, the primary presentation plots the three 1D
slices ($G$ variation at $N_q=1$, $N_q$ variation at $G=1$, and the joint diagonal
$G=N_q$) against the production-kernel reference band, with the full grid available
for rendering a 2D heatmap or contour plot.

**Caption draft.** *With one query head per group and a single query tile the
overwrite is invisible, matching the production kernel bit for bit; the error
crosses $0.25$ by $G=2$ or $N_q=2$, and every threshold lies strictly inside the
tested range.*

---

## Figure 11.B — `F2` peakedness sweep

**Title.** `F2` (`save_O = fp16`): the error appears only as softmax rows sharpen.

**What is plotted.** Relative $\bar Q$ and $\bar K$ error of `F2` against `R1`, and
the production kernel's $\bar Q$ and $\bar K$ error, as the inputs are scaled to
make rows more peaked. The mean row-maximum probability is shown as a secondary
axis.

**Axes / panels.** Two stacked panels sharing the x-axis. x-axis: inverse
temperature $\beta\in\{0.25,1.0,2.25,4.0,6.25,9.0,16.0\}$ (log scale), with a
secondary tick row showing the scale $s=\sqrt\beta\in\{0.5,1,1.5,2,2.5,3,4\}$.
Top panel y-axis: relative error, log scale, $10^{-7}$ to $10^{-2}$. Bottom
panel y-axis: $\mathbb{E}_i[\max_j P_{ij}]$, linear, $0$ to $1$.

**Series (exact values).**

| $\beta$ | 0.25 | 1.0 | 2.25 | 4.0 | 6.25 | 9.0 | 16.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F2` $\bar Q$ | $4.341\text{e-}5$ | $2.973\text{e-}4$ | $8.676\text{e-}4$ | $1.438\text{e-}3$ | $2.673\text{e-}3$ | $3.673\text{e-}3$ | $4.555\text{e-}3$ |
| `F2` $\bar K$ | $4.515\text{e-}5$ | $2.595\text{e-}4$ | $7.571\text{e-}4$ | $1.313\text{e-}3$ | $2.463\text{e-}3$ | $3.437\text{e-}3$ | $4.246\text{e-}3$ |
| production $\bar Q$ | $1.053\text{e-}7$ | $2.354\text{e-}7$ | $6.234\text{e-}7$ | $1.240\text{e-}6$ | $2.134\text{e-}6$ | $3.049\text{e-}6$ | $5.184\text{e-}6$ |
| production $\bar K$ | $1.122\text{e-}7$ | $2.264\text{e-}7$ | $5.675\text{e-}7$ | $1.155\text{e-}6$ | $1.948\text{e-}6$ | $2.894\text{e-}6$ | $4.947\text{e-}6$ |
| $\mathbb{E}_i[\max_j P_{ij}]$ | $0.0594$ | $0.1514$ | $0.3864$ | $0.6124$ | $0.7481$ | $0.8260$ | $0.9040$ |

`F2` $\bar V$ is bitwise identical to the production kernel; if drawn at all, use a
single note "`F2` $\bar V$ and forward outputs identical (error $\le5.525\times10^{-7}$)"
rather than a curve.

**Annotated thresholds.** $\tau_1=2\times10^{-4}$ (dashed): both `F2` curves cross
at index $1$ ($\beta=1.0$). $\tau_2=10^{-3}$ (dashed): both cross at index $3$
($\beta=4.0$). Optionally shade the band below $5\times10^{-4}$ as "passes a
$5\times10^{-4}$ gradient check" at $\beta=0.25$ only.

**Data source.** `sweep_f2_peakedness()` returns `betas`, `mean_max_p_curve`,
`f2_dQ_rel_curve`, `f2_dK_rel_curve`, `f2_dV_rel_curve`, `production_dQ_rel_curve`,
`production_dK_rel_curve`, `step4_dQ_rel_curve`, and the four `idx_*` crossing indices.
Both production-kernel curves are returned directly by the sweep function without
requiring separate recomputation.

**Caption draft.** *`F2` passes a $5\times10^{-4}$ check on diffuse rows and crosses
$2\times10^{-4}$ and $10^{-3}$ at interior points as the rows sharpen, while the
production kernel stays below $10^{-5}$ throughout.*

---

## Figure 11.C — `F3` SRAM capacity and tail absorption

**Title.** `F3` (`kv_grad_accum = fp16`): the larger tile fits, and small gradients
are lost.

**What is plotted.** Left: persistent backward SRAM against $B_{kv}$ for the
production kernel, `F3` and `R5`. Right: tail $\bar V$ and $\bar K$ error against
the tail scale $\alpha$ for `F3`, and the tail $\bar V$ error for the production
kernel and `R5`.

**Axes / panels.** Two side-by-side panels.

*Left.* x-axis: $B_{kv}\in\{32,64,128,256,512\}$ (log$_2$ ticks). y-axis: SRAM in
KiB, linear, $0$ to $550$. Horizontal reference lines: A100 $164$ KB and H100
$228$ KB (published capacities).

| $B_{kv}$ | 32 | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|
| production (`fp32` accumulators) | 56.0 | 88.0 | 152.0 | 280.0 | 536.0 |
| `F3` (`fp16` accumulators) | 40.0 | 56.0 | 88.0 | 152.0 | 280.0 |
| `R5` (spilled `fp32`) | 24.0 | 24.0 | 24.0 | 24.0 | 24.0 |

Annotate: production crosses both lines at index $3$ ($B_{kv}=256$); `F3` crosses
both at index $4$ ($B_{kv}=512$); at $B_{kv}=256$ the `F3` point ($152.0$ KiB) lies
below both lines.

*Right.* x-axis: $\alpha\in\{1,10^{-1},10^{-2},10^{-3},10^{-4}\}$ (log scale,
decreasing to the right). y-axis: relative error, log scale, $10^{-7}$ to $1$.

| $\alpha$ | $1$ | $10^{-1}$ | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ |
|---|---:|---:|---:|---:|---:|
| `F3` tail $\bar V$ | $1.417\text{e-}3$ | $1.467\text{e-}2$ | $0.1327$ | $0.6030$ | $0.9357$ |
| `F3` tail $\bar K$ | $1.050\text{e-}3$ | $1.041\text{e-}2$ | $0.1030$ | $0.5409$ | $0.9177$ |
| production = `R5` tail $\bar V$ | $4.780\text{e-}7$ | $4.884\text{e-}6$ | $4.835\text{e-}5$ | $5.167\text{e-}4$ | $4.838\text{e-}3$ |

Production and `R5` are bitwise identical, so draw one curve labelled
"production kernel = `R5`".

**Annotated thresholds.** $\tau_1=0.02$ (dashed): `F3` tail $\bar V$ crosses at
index $2$ ($\alpha=10^{-2}$). $\tau_2=0.50$ (dashed): `F3` tail $\bar V$ crosses at
index $3$ ($\alpha=10^{-3}$) and tail $\bar K$ at index $3$ as well.

**Data source.** `sweep_f3_sram_and_absorption()` returns `bkv_vals`,
`sram_step4_curve_kib`, `sram_f3_curve_kib`, `sram_r5_curve_kib`, `idx_s4_h100`,
`idx_f3_h100`, `alphas`, `f3_tail_dV_rel_curve`, `f3_tail_dK_rel_curve`,
`step4_tail_dV_rel_curve`, `r5_tail_dV_rel_curve`, `idx_swamp_tau_002` and
`idx_swamp_tau_050`. The key `step4_*` in those names is the production kernel.

**Not plotted.** The diffuse $N_q$ accumulation sweep
(`f3_nq_dV_rel_curve`, crossing $\tau=1.4\times10^{-4}$ at index $1$) is verified
but is not part of this figure, to keep it to the two panels named in the section.

**Caption draft.** *Narrowing the accumulators lets $B_{kv}=256$ fit on both devices
($152.0$ KiB against $280.0$ KiB), but small tail gradients are absorbed once they
fall below the `fp16` roundoff; `R5` shows the loss comes from narrowing, not from
spilling.*
