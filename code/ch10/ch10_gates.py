"""Chapter 10 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 10 -- floating-point precision and numerics",
    script="code/ch10/ch10_numerics_verify.py",
    captured_output="code/ch10/ch10_numerics_verify_output_v1.0.txt",
    marker="CH10_NUMERICS_VERIFY_PASSED",
    shared_modules=("numerics.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
