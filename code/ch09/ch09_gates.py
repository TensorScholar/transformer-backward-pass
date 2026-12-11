"""Chapter 9 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 9 -- scaled generation and cache reuse",
    script="code/ch09/ch09_generation_verify.py",
    captured_output="code/ch09/ch09_generation_verify_output_v1.0.txt",
    marker="CH09_GENERATION_VERIFY_PASSED",
    shared_modules=("generation.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
