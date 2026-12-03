"""Chapter 4 gate configuration.

All gate logic lives in `tgd/gates.py`; this file is only the declaration of what
this chapter is and which gates apply to it. Writing the checks per chapter would
let eighteen checkers drift apart, which is trap T16.

Usage:  python ch04_gates.py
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
    chapter="chapters/04_CANONICAL_GRAPH_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH04_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch04/ch04_graph_ledger.py",
    captured_output="code/ch04/ch04_graph_ledger_output_v1.0.txt",
    marker="CH04_GRAPH_LEDGER_PASSED",

    # G7 in reduced form: this chapter has no reverse pass, so instead of finite
    # differences it asserts the structural invariants and runs four mutation
    # controls against the shape checker. Full G7 arrives with the reverse.
    not_applicable={},

    extra_symbols=[],

    # G5: presence of an explanation, not its quality.
    intuition_probes={
        "masked A_bar is nonzero": r"nonzero",
        "1/sqrt(d_h) is not 1/sqrt(d)": r"sqrt\{d_h\}",
        "iota = 2 d_h is T-independent": r"[Ii]ndependent of",
        "the identity path is not a derivation": r"[Nn]o\s*\n?\s*Jacobian",
        "a masked probability is structurally zero": r"structurally",
    },

    expected_labels=["IDENTITY"],

    # G9: nothing here is measured, so there is no variance to disclose. The
    # chapter must say so, and a human must agree the gate is vacuous.
    g9_vacuous_because=(
        "every quantity is a shape, a closed form, or exactly reproducible in "
        "float64; no sampled distribution, so no variance exists to disclose"),

    # G11: the only sweep is over T and is strictly monotone, so it has no
    # optimum to bracket.
    bracketed_sweeps=[],
    g11_note=("the only sweep is over T, is strictly monotone, and has no "
              "optimum to bracket; the script asserts the monotonicity rather "
              "than asserting a location, and the chapter says so"),

    # G12: the one figure is a generated text ledger with no axes; the T sweep is
    # a table, so truncation is impossible.
    g12_note=("the only figure is a generated text ledger with no axes and the "
              "T-sweep is a table, so no axis can be truncated"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
