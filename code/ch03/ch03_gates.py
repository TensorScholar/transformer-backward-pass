"""Chapter 3 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 3 -- tensor chain rule and fan-in",
    script="code/ch03/ch03_tensor_chain.py",
    captured_output="code/ch03/ch03_tensor_chain_output_v1.0.txt",
    marker="CH03_TENSOR_CHAIN_PASSED",
    shared_modules=(),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
