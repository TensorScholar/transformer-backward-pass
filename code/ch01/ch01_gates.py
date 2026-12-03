"""Chapter 1 gate configuration. Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/01_INTRODUCTION_AND_CANONICAL_FORWARD_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH01_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch01/ch01_canonical_forward.py",
    captured_output="code/ch01/ch01_canonical_forward_output_v1.0.txt",
    marker="CH01_CANONICAL_FORWARD_PASSED",

    not_applicable={
        "G6": "no plotted figure in Chapter 1; all baseline diagnostics are "
              "structured tables and verified ledger outputs",
        "G12": "no matplotlib/raster figures; axis truncation gate is vacuous",
    },

    extra_symbols=[
        "B", "T", "V", "d", "H", "d_h", "d_ff", "L", "b", "t", "s", "j", "i",
        "h", "k", "m", "q", "k", "u", "r", "v", "x", "y", "n_sup", "n_kv",
        "n_exp", "eps", "varepsilon", "Theta", "E", "W_Q", "W_K", "W_V", "W_O",
        "W_g", "W_u", "W_d", "W_out", "g", "gf", "g1", "g2", "X", "X_0", "X_1",
        "X_L", "N", "N_1", "N_2", "N_f", "Q", "K", "S", "A", "O", "Y", "R",
        "F", "G", "U", "D", "Z", "P", "M", "ell", "Phi", "Psi", "iota",
        "delta", "A_autograd", "D_prod", "T^*", "bar_X", "bar_Y", "bar_W",
        "bar_S", "bar_g", "bar_T", "bar_N", "bar_R", "H_q", "H_kv", "w_el",
        "Z_node", "delta_fd",
    ],

    intuition_probes={
        "autograd hides activation lifetimes and backward dominates memory":
            r"black-box autograd|two-to-one|11\.96",
        "three-way merge and two-way merge identified":
            r"three-way merge|two-way merge",
        "divisor uses d_h rather than d":
            r"1/\\sqrt\{d_h\}|d_h = d / H",
        "same-shape adjoint invariant":
            r"same-shape|exact tensor shape",
        "what chapter does not establish is explicit":
            r"What this chapter does not establish",
    },

    expected_labels=["IDENTITY", "EMPIRICAL", "NOT ESTABLISHED"],

    g9_vacuous_because=(
        "every quantity in Chapter 1 is a closed-form parameter/byte/FLOP "
        "identity or a single deterministic fixed-seed float64/float32/bfloat16 "
        "run against torch; no Monte Carlo dispersion across seeds is fitted"),

    bracketed_sweeps=[],
    g11_note=("no hyperparameter sweep in Chapter 1; scale contrasts compare "
              "fixed reference architectures"),

    g12_note="no figures in Chapter 1",
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
