"""Chapter 8 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 8 -- optimizer dynamics",
    script="code/ch08/ch08_optimizer_verify.py",
    captured_output="code/ch08/ch08_optimizer_verify_output_v1.0.txt",
    marker="CH08_OPTIMIZER_VERIFY_PASSED",
    shared_modules=("optim.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
