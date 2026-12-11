"""Chapter 2 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 2 -- matrix vector-Jacobian products",
    script="code/ch02/ch02_vjp_bridge.py",
    captured_output="code/ch02/ch02_vjp_bridge_output_v1.0.txt",
    marker="CH02_VJP_BRIDGE_PASSED",
    shared_modules=(),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
