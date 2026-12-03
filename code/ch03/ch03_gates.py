"""Chapter 3 gate configuration. Logic lives in `tgd/gates.py`.

Usage:  python ch03_gates.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Resolve imports for the migrated layout: a chapter script lives at
# <root>/code/chNN/ and needs its own directory (for sibling imports) and
# <root>/code (where the shared `tgd` package lives).
_HERE = Path(__file__).resolve()
for _p in (_HERE.parent, _HERE.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


sys.path.insert(0, str(Path(__file__).resolve().parent))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],   # <root>
    chapter="chapters/03_FROM_SCALARS_TO_TENSORS_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH03_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch03/ch03_tensor_chain.py",
    captured_output="code/ch03/ch03_tensor_chain_output_v1.0.txt",
    marker="CH03_TENSOR_CHAIN_PASSED",

    not_applicable={
        "G6": "no figure: this chapter's content is a rules table and "
              "elementary arithmetic, neither of which has an axis to truncate",
    },

    extra_symbols=["X", "Y", "S", "A", "B", "D", "Q", "K", "V", "N_1",
                   "W_Q", "W_K", "W_V", "g", "u", "r", "x", "y", "dX", "dY",
                   "dS", "dW", "dA", "dG", "dD", "Y_bar", "X_bar", "A_bar",
                   "S_bar", "D_bar", "G_bar", "bar_S", "bar_a", "bar_A",
                   "Y^1h", "diag"],

    intuition_probes={
        "fan-in omission trains on a strictly incomplete objective":
            r"incomplete objective",
        "a shape check certifies much less than it appears to":
            r"[Cc]ertifies much less|shape check cannot see|stay inside the "
            r"shape budget",
        "the elementwise sign error has the right shape":
            r"correct shape",
        "the softmax fan-in is invisible to shapes":
            r"invisible to a shape check|shapes give no hint",
    },

    expected_labels=["IDENTITY"],

    g9_vacuous_because=(
        "every quantity is a shape, a hand-computable integer product, or an "
        "exactly reproducible float64 result; the error magnitudes quoted for "
        "the wrong variants are deterministic outputs of a fixed seed, not "
        "estimates from a distribution"),

    bracketed_sweeps=[],
    g11_note=("no sweep: this chapter reports deterministic relative errors "
              "for named wrong variants, not a parameter search, so there is "
              "no optimum to bracket"),

    g12_note=("no figure exists, so no axis can be truncated"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
