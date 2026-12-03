"""Chapter 2 gate configuration. Logic lives in `tgd/gates.py`.

Usage:  python ch02_gates.py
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
    chapter="chapters/02_MATRIX_VJP_BRIDGE_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH02_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch02/ch02_vjp_bridge.py",
    captured_output="code/ch02/ch02_vjp_bridge_output_v1.0.txt",
    marker="CH02_VJP_BRIDGE_PASSED",

    not_applicable={
        # G6: this chapter has no figure. The "where did the transpose go"
        # material is a worked numeric table, which is the right medium for a
        # four-term hand calculation and has no axis to truncate.
        "G6": "no figure: the worked 2x2 is a table, which cannot have a "
              "truncated axis",
    },

    # G2 does not apply in the usual sense: this chapter is the one place in
    # Part I that legitimately defines a linear map from scratch, because it is
    # the chapter that derives the rule. It still does not reimplement the
    # canonical graph.
    extra_symbols=["X", "W", "Y", "Y_bar", "G", "A", "D", "L_lj"],

    intuition_probes={
        "the transpose is forced by index algebra, not convention":
            r"[Ii]ndex algebra|produced[s]? the transpose|why the transpose",
        "row index selects a ROW of W, not a column": r"selects a \*?row",
        "square shapes hide the mistake": r"silen",
        "the transpose falls on the OTHER factor": r"[Oo]ther.{0,3} factor",
    },

    expected_labels=["IDENTITY"],

    g9_vacuous_because=(
        "every value is a shape, a hand-checkable integer product, or an "
        "exactly reproducible float64 result; nothing is sampled from a "
        "distribution, so no variance exists to disclose"),

    bracketed_sweeps=[],
    g11_note=("no sweep in this chapter, so no optimum to bracket; the nearest "
              "thing to a parameter study is the finite-difference epsilon "
              "sweep, whose minimum is a predicted analytic quantity rather "
              "than a searched one, and the chapter says so"),

    g12_note=("no figure exists, so there is no axis to truncate; the only "
              "numeric material is a hand-computed 2x2 table"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
