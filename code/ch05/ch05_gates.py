"""Chapter 5 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 5 -- residual streams and accumulation",
    script="code/ch05/ch05_residual_contract.py",
    captured_output="code/ch05/ch05_residual_contract_output_v1.0.txt",
    marker="CH05_RESIDUAL_CONTRACT_PASSED",
    shared_modules=("graph.py", "loss.py", "residual.py", "reverse.py",
                    "rmsnorm.py"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
