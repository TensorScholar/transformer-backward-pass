"""Chapter 7 gate configuration. Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/07_TRAINING_DYNAMICS_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH07_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch07/ch07_norm_sensitivity_v1_2.py",
    captured_output="code/ch07/ch07_norm_sensitivity_output_v1.2.txt",
    marker="All architectures have an interior argmin",

    not_applicable={},

    # G6: the thirteen figures this chapter embeds are regenerated from the
    # committed CSVs by a shared tool, not by the chapter's own verify script.
    # Naming the generating script lets the gate confirm that every figure is
    # committed output rather than a hand-made image.
    figure_scripts=["code/tools/regenerate_figures.py"],

    extra_symbols=["sigma", "g_k", "dtheta_k", "eta", "lam", "c", "V", "n_sup",
                   "m_0", "v_0", "rho", "n", "x", "y", "z", "S", "A", "O",
                   "T", "L", "d", "d_h", "d_ff", "H", "B"],

    intuition_probes={
        "SD is defined explicitly, not assumed":
            r"sample\s*standard deviation",
        "the chance anchor is given":
            r"ln 32|\\ln\s*V",
        "sample size stated per experiment":
            r"n\s*=\s*6|seeds \$n\$",
        "the divergence is reported, not trimmed":
            r"diverg",
        "the boundary-optimum trap is named":
            r"on the grid boundary|boundary.*optimum",
        "the depth dip is disclosed as a tie":
            r"statistical tie",
        "the residual-normalized reversal is reported":
            r"30% decline|declines",
        "a retracted claim is named as withdrawn":
            r"withdrawn",
    },

    expected_labels=["EMPIRICAL", "UNDER ASSUMPTIONS", "NOT ESTABLISHED"],

    g9_vacuous_because="",   # this chapter is all measured data: G9 must be met

    bracketed_sweeps=["normalization LR x init grid"],
    g11_note=("",),

    g12_note=("every figure is regenerated from a committed CSV by "
              "code/tools/regenerate_figures.py; the depth figure uses a "
              "zero-baseline axis with error bars, and the diverged cell is "
              "annotated rather than trimmed"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
