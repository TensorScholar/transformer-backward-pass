"""Chapter 11 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 11 -- grouped-query attention",
    script="code/ch11/ch11_gqa_verify.py",
    captured_output="code/ch11/ch11_gqa_verify_output_v1.0.txt",
    marker="CH11_GQA_VERIFY_PASSED",
    shared_modules=("gqa.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
