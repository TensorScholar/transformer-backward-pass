"""Chapter 6 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 6 -- complete reverse pass",
    script="code/ch06/ch06_verify.py",
    captured_output="code/ch06/ch06_verify_output_v1.2.txt",
    marker="ALL_CHECKS_PASSED",
    shared_modules=("graph.py", "loss.py", "reverse.py", "rmsnorm.py"),
    figure_files=("ch06_forward_graph.svg", "ch06_backward_graph.svg",
                  "ch06_branch_merge.svg"),
    figure_scripts=("code/ch06/ch06_graphs.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
