"""Chapter 17 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 17 -- integrated decoder and final synthesis",
    script="code/ch17/ch17_model_verify.py",
    captured_output="code/ch17/ch17_model_verify_output_v1.0.txt",
    marker="CH17_MODEL_VERIFY_PASSED",
    shared_modules=("loss.py", "model.py"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
