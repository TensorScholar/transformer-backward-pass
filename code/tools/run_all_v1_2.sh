#!/usr/bin/env bash
# Full public companion compute pass.
#
#   <root>/code/chNN/   verification scripts, captured logs, and gate harnesses
#   <root>/code/tgd/   shared implementation
#   <root>/code/tools/ this driver, the validator, and figure generators
#   <root>/figures/    vector SVG and Graphviz artifacts
#
# The compute log is written under code/ and is intentionally excluded from
# source control because it contains timestamps, host details, and runtime
# durations.
set -euo pipefail

TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$(dirname "$TOOLS_DIR")"
ROOT="$(dirname "$CODE")"
LOG="$CODE/COMPUTE_LOG_v1.2.txt"
PY="${PYTHON:-python3}"

VERIFY_SCRIPTS=(
  ch01/ch01_canonical_forward
  ch02/ch02_vjp_bridge
  ch03/ch03_tensor_chain
  ch05/ch05_residual_contract
  ch06/ch06_verify
  ch06/ch06_two_head_verify
  ch06/ch06_reverse_verify
  ch06/ch06_trace
  ch07/ch07_experiment_checks
  ch08/ch08_optimizer_verify
  ch09/ch09_generation_verify
  ch10/ch10_numerics_verify
  ch11/ch11_gqa_verify
  ch12/ch12_kernels_verify
  ch13/ch13_rope_verify
  ch14/ch14_quant_verify
  ch15/ch15_lora_verify
  ch16/ch16_moe_verify
  ch17/ch17_model_verify
)

GATE_SCRIPTS=(
  ch01/ch01_gates
  ch02/ch02_gates
  ch03/ch03_gates
  ch04/ch04_gates
  ch05/ch05_gates
  ch06/ch06_gates
  ch07/ch07_gates
  ch08/ch08_gates
  ch09/ch09_gates
  ch10/ch10_gates
  ch11/ch11_gates
  ch12/ch12_gates
  ch13/ch13_gates
  ch14/ch14_gates
  ch15/ch15_gates
  ch16/ch16_gates
  ch17/ch17_gates
)

{
  echo "=== PUBLIC COMPANION COMPUTE LOG v1.2 ==="
  echo "started_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host: $(uname -srm)"
  echo "--- ACTUAL environment used for this run ---"
  "$PY" - <<'PYVER'
import sys
print("python:", sys.version.split()[0])
for module in ("torch", "numpy", "pandas", "matplotlib"):
    try:
        print(f"{module}:", __import__(module).__version__)
    except Exception as exc:
        print(f"{module}: UNAVAILABLE ({exc})")
PYVER
  echo

  for entry in "${VERIFY_SCRIPTS[@]}"; do
    echo "----- code/${entry}.py  [$(date -u +%H:%M:%SZ)] -----"
    if [ "${entry}" = "ch12/ch12_kernels_verify" ]; then
      "$PY" "$CODE/${entry}.py" --reduced-canonical
    else
      "$PY" "$CODE/${entry}.py"
    fi
    echo
  done

  for entry in "${GATE_SCRIPTS[@]}"; do
    echo "----- code/${entry}.py  [$(date -u +%H:%M:%SZ)] -----"
    "$PY" "$CODE/${entry}.py"
    echo
  done

  echo "----- pytest reconciliation suite -----"
  "$PY" -m pytest -q "$CODE/tests/test_phase1_reconciliation.py"
  echo

  echo "----- public package validator -----"
  "$PY" "$CODE/tools/validate_package_v1_2.py"
  echo

  echo "===== ALL PUBLIC COMPANION CHECKS COMPLETED ====="
  echo "finished_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$LOG" 2>&1

echo "PIPELINE_OK  log=$LOG"
