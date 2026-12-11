"""Chapter 13 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 13 -- rotary position embedding and context scaling",
    script="code/ch13/ch13_rope_verify.py",
    captured_output="code/ch13/ch13_rope_verify_output_v1.0.txt",
    marker="CH13_ROPE_VERIFY_PASSED",
    shared_modules=("rope.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
