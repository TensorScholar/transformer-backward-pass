#!/usr/bin/env bash
# Full compute pass for the migrated /publish layout.
#
#   <root>/code/chNN/<script>.py     chapter scripts and their captured outputs
#   <root>/code/tgd/                 the shared implementation
#   <root>/code/tools/               this driver, the validator, the manifest
#   <root>/figures/                  SVGs and committed .dot sources
#   <root>/governance/               logs, manifests, specs, reader tests
#
# Records the interpreter and library versions actually used, because they are
# part of the result provenance: float64 reductions and float32 accumulation order
# are library-version sensitive at the trailing-digit level.
set -euo pipefail

TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$(dirname "$TOOLS_DIR")"
ROOT="$(dirname "$CODE")"
LOG="$ROOT/governance/COMPUTE_LOG_v1.2.txt"
PY="${PYTHON:-python3}"

# The complete verification suite: every chapter's verify script, then every
# chapter's gate script, in spine order across the unified 17-chapter book
# (slots 1-17).
SCRIPTS=(
  # --- Chapter 1: introduction and canonical forward ------------------
  ch01:ch01_canonical_forward
  ch01:ch01_gates
  # --- Chapter 2: the matrix VJP bridge ------------------------------
  ch02:ch02_vjp_bridge
  ch02:ch02_gates
  # --- Chapter 3: from scalars to tensors -----------------------------
  ch03:ch03_tensor_chain
  ch03:ch03_gates
  # --- Chapter 4: the canonical forward graph -------------------------
  ch04:ch04_graph_ledger
  ch04:ch04_gates
  # --- Chapter 5: the residual contract -------------------------------
  ch05:ch05_residual_contract
  ch05:ch05_gates
  # --- Chapter 6: the reverse pass ------------------------------------
  ch06:ch06_verify
  ch06:ch06_trace
  ch06:ch06_two_head_verify
  ch06:ch06_graphs
  ch06:ch06_reverse_verify
  ch06:ch06_gates
  # --- Chapter 7: training dynamics -----------------------------------
  ch07:ch07_attention_scaling
  ch07:ch07_init_scale
  ch07:ch07_clipping
  ch07:ch07_normalization_fork
  ch07:ch07_depth_residual
  ch07:ch07_norm_sensitivity_v1_2
  ch07:ch07_experiment_checks
  ch07:ch07_gates
  # --- Chapter 8: the optimizer ---------------------------------------
  ch08:ch08_optimizer_verify
  ch08:ch08_gates
  # --- Chapter 9: scaled generation -----------------------------------
  ch09:ch09_generation_verify
  ch09:ch09_gates
  # --- Chapter 10: precision and numerics -----------------------------
  ch10:ch10_numerics_verify
  ch10:ch10_gates
  # --- Chapter 11: grouped-query attention ----------------------------
  ch11:ch11_gqa_verify
  ch11:ch11_gates
  # --- Chapter 12: GPU execution --------------------------------------
  ch12:ch12_kernels_verify
  ch12:ch12_gates
  # --- Chapter 13: RoPE and context scaling ---------------------------
  ch13:ch13_rope_verify
  ch13:ch13_gates
  # --- Chapter 14: quantization ---------------------------------------
  ch14:ch14_quant_verify
  ch14:ch14_gates
  # --- Chapter 15: PEFT / LoRA ----------------------------------------
  ch15:ch15_lora_verify
  ch15:ch15_gates
  # --- Chapter 16: mixture of experts ---------------------------------
  ch16:ch16_moe_verify
  ch16:ch16_gates
  # --- Chapter 17: the final synthesis --------------------------------
  ch17:ch17_model_verify
  ch17:ch17_gates
)

# Figure regeneration. regenerate_figures.py rebuilds the Chapter 7 SVGs from
# the committed CSVs; render_ch12_figures.py rebuilds the three Chapter 12 SVGs
# from the verified sweeps in code/tgd/kernels.py.
FIGURES=(
  tools:regenerate_figures
  tools:render_ch12_figures
)

{
  echo "=== v1.2 COMPUTE LOG (publish layout) ==="
  echo "started_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "package_root: $ROOT"
  echo "host: $(uname -srm)"
  echo "reference_env: torch==2.10.0 pandas==2.2.3 matplotlib==3.10.8 (python 3.13.5)"
  echo "--- ACTUAL environment used for this run ---"
  "$PY" - <<'PYVER'
import sys
print("python:", sys.version.split()[0])
for m in ("torch", "pandas", "matplotlib"):
    try:
        print(f"{m}:", __import__(m).__version__)
    except Exception as exc:
        print(f"{m}: UNAVAILABLE ({exc})")
PYVER
  echo
  for entry in "${SCRIPTS[@]}"; do
    dir="${entry%%:*}"; name="${entry##*:}"
    echo "----- code/$dir/$name.py  [$(date -u +%H:%M:%SZ)] -----"
    # TBP_REDUCED_CANONICAL=1 skips only ch12's full T=4096 canonical tile
    # sweep (a ~4 GiB dense-materialisation pass) when the host cannot hold
    # it. Every other check runs at full shape. Unset on a large-memory host
    # to run everything: the scripts themselves are unchanged.
    if [ "${TBP_REDUCED_CANONICAL:-0}" = "1" ] && [ "$name" = "ch12_kernels_verify" ]; then
      TBP_REDUCED_CANONICAL=1 "$PY" "$CODE/$dir/$name.py"
    else
      "$PY" "$CODE/$dir/$name.py"
    fi
    echo
  done
  for entry in "${FIGURES[@]}"; do
    dir="${entry%%:*}"; name="${entry##*:}"
    echo "----- figures: code/$dir/$name.py  [$(date -u +%H:%M:%SZ)] -----"
    "$PY" "$CODE/$dir/$name.py"
    echo
  done
  echo "===== ALL SCRIPTS COMPLETED ====="
  echo "finished_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$LOG" 2>&1

echo "PIPELINE_OK  log=$LOG"
