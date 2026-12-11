"""Chapter 4 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 4 -- canonical graph and shape ledger",
    script="code/ch04/ch04_graph_ledger.py",
    captured_output="code/ch04/ch04_graph_ledger_output_v1.0.txt",
    marker="CH04_GRAPH_LEDGER_PASSED",
    shared_modules=("attention.py", "costs.py", "graph.py", "ledger.py",
                    "residual.py", "rope.py", "rmsnorm.py"),
    figure_files=("ch04_shape_ledger.svg",),
    figure_scripts=("code/ch04/ch04_graph_ledger.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
