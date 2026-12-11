"""Chapter 1 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 1 -- canonical forward and memory accounting",
    script="code/ch01/ch01_canonical_forward.py",
    captured_output="code/ch01/ch01_canonical_forward_output_v1.0.txt",
    marker="CH01_CANONICAL_FORWARD_PASSED",
    shared_modules=("costs.py", "graph.py", "rmsnorm.py"),
    figure_files=("ch01_canonical_block.svg", "ch01_memory_accounts.svg"),
    figure_scripts=("code/tools/render_concept_schematics.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
