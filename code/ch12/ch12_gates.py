"""Chapter 12 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 12 -- tiled kernels and memory-access contracts",
    script="code/ch12/ch12_kernels_verify.py",
    captured_output="code/ch12/ch12_kernels_verify_output_v1.0.txt",
    marker="CH12_KERNELS_VERIFY_PASSED",
    shared_modules=("kernels.py",),
    figure_files=("ch12_f1_fan_in.svg", "ch12_f2_peakedness.svg",
                  "ch12_f3_sram_absorption.svg"),
    figure_scripts=("code/tools/render_ch12_figures.py",),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
