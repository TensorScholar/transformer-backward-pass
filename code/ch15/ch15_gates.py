"""Chapter 15 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 15 -- parameter-efficient LoRA adapters",
    script="code/ch15/ch15_lora_verify.py",
    captured_output="code/ch15/ch15_lora_verify_output_v1.0.txt",
    marker="CH15_LORA_VERIFY_PASSED",
    shared_modules=("lora.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
