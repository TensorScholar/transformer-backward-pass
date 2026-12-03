# The Transformer Backward Pass
### Derivations, Numerics, and Memory Contracts from Autograd to Tiled Attention

**Author:** Muhammad Atashi  
**License:** MIT (companion verification code and vector figures)

> **Scope & Publication Boundary:** This repository distributes executable verification scripts and vector figures only. No book manuscript chapters or Instructor-Only worked solutions are hosted publicly.

---

## Overview

This companion repository implements a single frozen 29-ID Pre-RMSNorm autoregressive Transformer decoder (Pre-RMSNorm, RoPE, SwiGLU, and Grouped-Query Attention) as a deterministic CPU PyTorch/NumPy **reference implementation** under `code/tgd/`, paired with standalone chapter verification scripts (`code/ch01/`–`code/ch17/`), a `pytest` reconciliation suite (`code/tests/`), and vector figures (`figures/`).

Hand-derived vector-Jacobian products (VJPs), memory-accounting formulas, and finite-precision failure analyses across the book are verified along three complementary axes (with exact per-module coverage tabulated below):

1. **Exact `float64` parity against PyTorch `autograd`** ($10^{-16}$–$10^{-10}$), including end-to-end `.backward()` differentiation across all 21 trainable parameter tensors of the integrated Chapter 17 decoder.
2. **Central finite-difference sweeps** ($\delta_{\text{fd}} \in \{10^{-4}, 3 \times 10^{-5}, 10^{-5}\}$, $10^{-12}$–$10^{-8}$).
3. **Negative-control silent-bug mutations** (`overwrite_assign`, dropped residual branches, square-shape transpose swaps, unrescaled online softmax, `save_O=fp16`, `kv_grad_accum=fp16`, `drop_gqa_group_sum`, and `wrong_rope_reverse_sign`).

---

## Quickstart & Installation

Audited on **Python 3.12.10** with **PyTorch 2.13.0** (`numpy 2.3.4`, `matplotlib 3.9.2`) on CPU. All 19 read-only verification scripts pass on CPU across `torch>=2.10,<2.16` with zero files written to disk.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

### Fast Read-Only CPU Verification (< 1 Minute, 18 Scripts + Pytest)

Runs 18 of the 19 read-only scripts (including Chapter 12 in `--reduced-canonical` mode and Chapter 17's end-to-end 21-tensor `.backward()` harness) in roughly 40 seconds on CPU with zero files written to disk:

```bash
export PYTHONDONTWRITEBYTECODE=1
for s in ch01/ch01_canonical_forward ch02/ch02_vjp_bridge ch03/ch03_tensor_chain \
         ch05/ch05_residual_contract ch06/ch06_verify ch06/ch06_two_head_verify \
         ch06/ch06_reverse_verify ch06/ch06_trace ch07/ch07_experiment_checks \
         ch08/ch08_optimizer_verify ch09/ch09_generation_verify ch10/ch10_numerics_verify \
         ch11/ch11_gqa_verify ch13/ch13_rope_verify ch14/ch14_quant_verify \
         ch15/ch15_lora_verify ch17/ch17_model_verify; do
  python3 "code/${s}.py" || exit 1
done
python3 code/ch12/ch12_kernels_verify.py --reduced-canonical
pytest -v code/tests/test_phase1_reconciliation.py
```

### Full Exhaustive CPU Suite (~3–6 Minutes)

- **Chapter 12 (default quickstart uses `--reduced-canonical`, < 5 s, 79 assertions):**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 code/ch12/ch12_kernels_verify.py --reduced-canonical
  ```
  Omit `--reduced-canonical` to also run the dense canonical `T=4096, d=2048` `fp64` reference allocation (**requires `> 8 GB` RAM** and takes **~3.1 minutes** on CPU).
- **Chapter 16 (19th read-only script — multi-step MoE routing sweeps, ~2.3 minutes on CPU):**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 code/ch16/ch16_moe_verify.py
  ```
  Together, all 19 read-only verification scripts (with `--reduced-canonical` on Ch. 12) finish in **~3 minutes** (`574 ok`, `2 expected skip`, `0 fail`).

### Disk-Writing Figure & CSV Generators (Run Separately)

Unlike the 19 read-only verification scripts above, the following scripts regenerate `.svg`/`.dot` diagrams or `.csv` training logs on disk:

- `code/ch04/ch04_graph_ledger.py` — verifies the 29-ID shape/cost ledger and writes `figures/ch04_shape_ledger.svg`.
- `code/ch06/ch06_graphs.py` — writes `figures/ch06_forward_graph.{dot,svg}` and `figures/ch06_backward_graph.{dot,svg}`.
- Six Chapter 7 training experiment generators (`code/ch07/ch07_attention_scaling.py`, `ch07_init_scale.py`, `ch07_clipping.py`, `ch07_normalization_fork.py`, `ch07_depth_residual.py`, `ch07_norm_sensitivity_v1_2.py`, built on shared library `ch07_training_harness.py`) — regenerate `code/ch07/*.csv`.
- `code/tools/render_ch12_figures.py` and `code/tools/regenerate_figures.py` — regenerate vector SVG figures under `figures/`.

---

## Chapter-to-Script Verification Map

| Ch | Topic | Script(s) (`code/chNN/`) | Mode | What Is Verified |
|---:|---|---|---|---|
| **1** | Canonical Forward Baseline & 4-Account Ledger | `ch01_canonical_forward.py` | Read-only | 29-ID decoder forward baseline, causality (`0.0`), `minimal_cut` pruning, exact per-tensor 4-account inventory (`11.96x` at 125M / `10.85x` at 7B; `116.49 GiB > 80 GiB` at 7B), activation-only vs. weight-plus-activation prefill intensity (`1,223.90` vs. `974.20 FLOP/B`) |
| **2** | Matrix-VJP Bridge | `ch02_vjp_bridge.py` | Read-only | Frobenius linear VJP rules under Convention C1, `autograd`, central FD, square-shape transpose-swap mutations |
| **3** | Arbitrary-Rank Tensor Chain Rule | `ch03_tensor_chain.py` | Read-only | Rank-agnostic VJPs for `SiLU`, broadcast-reduction duality, fan-out/fan-in accumulation, head permutations |
| **4** | Frozen Canonical Graph & Cost Model | `ch04_graph_ledger.py` | Writes SVG | 29-ID shape ledger, saved-tensor lifetimes, compute/traffic/intensity formulas (`figures/ch04_shape_ledger.svg`) |
| **5** | Residual Streams & Accumulation Contract | `ch05_residual_contract.py` | Read-only | Identity-path invariant I3 across blocks and $L$-layer stacks; single-block ($L = 1$ / block $0$) deletion visibility asymmetry |
| **6** | Complete 29-ID Decoder Reverse Pass | `ch06_verify.py`, `ch06_two_head_verify.py`, `ch06_reverse_verify.py`, `ch06_trace.py`; `ch06_graphs.py` *(writes SVG)* | 4 Read-only / 1 Writes SVG | Full hand-derived reverse pass ($H=1$ and $H=2$) vs. `autograd`, central FD, connected scalar trace, 7 deletion mutants |
| **7** | Training Dynamics & Failure Atlas | `ch07_experiment_checks.py`; 6 CSV generators (`ch07_attention_scaling.py`, `ch07_init_scale.py`, `ch07_clipping.py`, `ch07_normalization_fork.py`, `ch07_depth_residual.py`, `ch07_norm_sensitivity_v1_2.py`) + `ch07_training_harness.py` | 1 Read-only / 6 Write CSV | Reconciles all Chapter 7 tables against committed multi-seed CSV logs across scaling, init, Pre-RMSNorm, depth, and clipping |
| **8** | Optimizer Dynamics (`AdamW`) | `ch08_optimizer_verify.py` | Read-only | Step-0 scale invariance, step-100 moment history, $\varepsilon_{\text{adam}}$ saturation, parity with `torch.optim.AdamW` |
| **9** | Scaled Generation & KV Cache | `ch09_generation_verify.py` | Read-only | Prefill vs. decode arithmetic intensity (`0.49 FLOP/B` `fp32` cliff), published H100/A100 (`2.039 TB/s`)/M2 Max ridge points, KV-cache growth, greedy cached decode vs. full recomputation |
| **10** | IEEE-754 Precision & Numerics | `ch10_numerics_verify.py` | Read-only | `fp16`/`bf16`/`fp32`/`fp64` thresholds, variance cancellation vs. RMSNorm, $\ln 65{,}504$ overflow, shift-stabilized softmax, update swamping |
| **11** | Grouped-Query Attention | `ch11_gqa_verify.py` | Read-only | $4\times$ GQA / $32\times$ MQA KV savings, zero-copy `expand()` storage via `untyped_storage()`, exact broadcast-to-sum $\overline{K}, \overline{V}$ merge |
| **12** | Memory-Access Contracts, 3D Tiling & Tiled GQA Backpropagation | `ch12_kernels_verify.py --reduced-canonical` *(or full `T=4096`)* | Read-only | H100/A100 (`2.039 TB/s` SXM, `1.935 TB/s` PCIe) specs, 3D `(M, N, K)` GEMM tiling, idealized single-read (`65.0x` fwd, `38.2x`–`48.9x` fwd+bwd) vs. uncached tile-streamed (`4 G B_q/d_h`) traffic, guarded online softmax (`-inf` masked blocks), `KV`-outer vs. group-shared/single-head `Q`-outer `R4` & spilled `R5`, self-referenced $\mathcal{C}_{\text{num}}$, `F1`–`F3` Three-Contract proof (`F3@192` $N_{kv}=22$, strict interior crossings) |
| **13** | Rotary Position Embedding & Scaling | `ch13_rope_verify.py` | Read-only | Orthogonal rotation, translation invariance (`0.0`), backward adjoint $R_t^{\top}=R_t^{-1}=R_{-t}$ (`0.0`), 3-way implementation parity, linear vs. NTK scaling |
| **14** | Quantization | `ch14_quant_verify.py` | Read-only | Symmetric absmax and block-wise `INT8` post-training weight quantization and outlier isolation (`FP8`/`INT4`/`QAT` outside scope) |
| **15** | Parameter-Efficient Fine-Tuning (LoRA) | `ch15_lora_verify.py` | Read-only | Rank-$r$ LoRA forward/backward graphs, zero-init merge invariance, `float32` associativity ULP bounds, optimizer-state savings (single linear layer) |
| **16** | Mixture of Experts Routing *(Extension)* | `ch16_moe_verify.py` | Read-only | Active FLOPs vs. resident parameter memory, Switch load-balancing auxiliary-loss VJP (`< 1e-12`), multi-step routing sweeps |
| **17** | Final Synthesis *(Capstone)* | `ch17_model_verify.py` | Read-only | Integrated 91.3M-parameter GQA/RoPE/SwiGLU decoder: **end-to-end `.backward()` across all 21 parameter tensors** vs. `torch.autograd` (`2.196e-16`), 63 central FD probes (`3.948e-08`), hand-derived reverse primitives (`decoder_manual_backward`), negative-control mutations (`drop_gqa_group_sum`, `wrong_rope_reverse_sign`), memory accounting, and 20-token greedy decode parity |

---

## Verified Numerical Tolerances (Python 3.12.10, PyTorch 2.13.0)

| Verification Axis | Modules | Explicit Code Thresholds | Observed Results |
|---|---|---|---|
| **Manual vs. `autograd` (`fp64`)** | `ch02, ch03, ch05, ch06, ch11, ch12, ch13, ch16, ch17` | `< 1e-10` to `< 1e-13`; `0.0` (RoPE / GQA) | Ch 6 worst `9.886e-16` (`H=1`), `3.377e-16` (`H=2`); Ch 11 GQA `0.0`; Ch 12 `R3` vs. `R1` `<= 4.098e-16` rel (`<= 1.433e-15` at `T=4096`); Ch 13 `0.0`; Ch 16 aux `< 1e-12`; **Ch 17 21-tensor backward `2.196e-16`** |
| **Central Finite Differences** | `ch02, ch03, ch06, ch17` ($\delta_{\text{fd}} \in \{10^{-4}, 3{\times}10^{-5}, 10^{-5}\}$) | `< 5e-6` (`ch17`: `< 1e-6`) | Ch 2 worst `6.099e-12`; Ch 6 worst `4.023e-09` (`H=1`), `5.440e-09` (`H=2`); **Ch 17 (63 probes, 21 tensors) `3.948e-08`** |
| **Silent-Bug Mutation Controls** | `ch02, ch03, ch05, ch06, ch12, ch14, ch17` | `> 1e-6` to `> 0.80`; `> 500x` (`F2`/`F3`); `> 1e-2` (`ch17`) | Ch 6 deletions `0.5514`–`0.9968`; Ch 12 unrescaled `65.1%`, `F1` `0.8306` (`dK`) / `0.8616` (`dV`), `F2` `3.753e-03` (`1,259x`), `F3` tail `0.9296`; **Ch 17 `drop_gqa_group_sum` `0.4251`–`0.4362`, `wrong_rope_reverse_sign` `0.3834`–`0.4605`** |
| **Mixed Precision, `INT8` & LoRA** | `ch06, ch10, ch12, ch14, ch15` | `O < 2e-3`, grads `< 5e-5`; `< 100` ULPs; `INT8` isolation `0.0` | Ch 10 softmax `1.52e-05`; Ch 12 Prod sweep `O = 9.743e-04`, grads `1.823e-06`–`2.641e-06`, peaked `<= 2.981e-06`; Ch 14 `0.0`; Ch 15 `16.3`–`40.8` ULPs |
| **Causality, Decode & Accounting** | `ch01, ch04, ch09, ch11, ch12, ch17` | `0.0` causality / expand / counters; `< 1e-5`–`< 1e-4` decode | Ch 1 causality `0.0` (51 `ok`); Ch 11 `0.0`; Ch 12 `counter == analytic` (`112.5 MiB` save set, `192.0 KiB` SRAM, `3,889.0 MiB` `KV`-outer vs. `5,504.5` / `21,344.5 MiB` `R4`, `8,081.0 MiB` `R5`, `F2` fwd write `32.5 MiB`); Ch 17 decode `2.193e-05` |

---

## Repository Layout

| Path | Contents |
|---|---|
| `code/tgd/` | Shared reference implementation of the 29-ID decoder forward and reverse operators, memory-cost models, and instrumented tiled kernels |
| `code/ch01/`–`code/ch17/` | Per-chapter verification harnesses, committed multi-seed CSV fixtures (`ch07`), and reference logs |
| `code/tests/` | Pytest regression and accounting reconciliation suite (`test_phase1_reconciliation.py`) |
| `code/tools/` | Figure regeneration scripts (`render_ch12_figures.py`, `regenerate_figures.py`) |
| `figures/` | Vector SVG diagrams and Graphviz `.dot` sources |
| `.github/workflows/verify.yml` | CPU CI workflow running the 18 fast read-only verification scripts on every push and pull request |
| `CITATION.cff` | Machine-readable citation metadata |

---

## Explicit Scope Boundaries

- **CPU Reference Simulation Only:** Chapter 12 executes deterministic CPU PyTorch/NumPy reference implementations with exact tile-boundary byte counters evaluated against published NVIDIA H100 SXM (`228 KiB` SRAM/SM, `132` SMs, `3.35 TB/s` HBM) and A100 80GB SXM (`164 KiB` SRAM/SM, `108` SMs, `2.039 TB/s` HBM; PCIe `1.935 TB/s`) specifications. Compiled CUDA/Triton kernels, GPU hardware telemetry, and multi-node distributed training are excluded.
- **Quantization:** Chapter 14 covers symmetric absmax and block-wise `INT8` post-training weight quantization and outlier isolation only (`FP8`/`INT4`/`QAT`, asymmetric zero-point quantization, STE, and perplexity benchmarks lie outside scope).
- **Decoding, Scaling, and Adapters:** Chapters 9 and 17 verify greedy `argmax` decoding only (no sampling or speculative decoding); Chapter 13 verifies linear interpolation and NTK-aware base scaling only (no YaRN); Chapter 15 verifies a standalone `float32` linear LoRA layer (no QLoRA or multi-layer adapter runs).

---

## Citation & License

Licensed under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/CFF citation details.
