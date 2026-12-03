"""Chapter 5 gate configuration. Logic lives in `tgd/gates.py`."""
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
    chapter="chapters/05_RESIDUAL_CONTRACT_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH05_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch05/ch05_residual_contract.py",
    captured_output="code/ch05/ch05_residual_contract_output_v1.0.txt",
    marker="CH05_RESIDUAL_CONTRACT_PASSED",

    not_applicable={
        "G6": "no figure: this chapter's content is a rules table, two "
              "closed-form equations, and a measured parameter-count ranking, "
              "none of which has an axis",
    },

    extra_symbols=["x", "y", "f", "g", "J", "dx", "dZ", "W", "G", "B"],

    intuition_probes={
        "'exactly' means bitwise, not approximately":
            r"[Bb]itwise|bit-for-bit",
        "a representative sample is exactly what hides a small blast radius":
            r"representative",
        "identity paths compose while branch paths accumulate":
            r"[Ii]dentity paths compose|[Cc]ompose; branch",
        "the ranking is an inversion, not a ranking":
            r"inversion",
    },

    expected_labels=["IDENTITY"],

    g9_vacuous_because=(
        "every quantity is a shape, a bitwise equality, or a deterministic "
        "float64 relative error from a fixed seed; the parameter counts in the "
        "blast-radius table are exact set cardinalities, not estimates"),

    bracketed_sweeps=[],
    g11_note=("no sweep: the chapter's only ranking is an exact ordering of "
              "integer parameter counts, so there is no optimum to bracket"),

    g12_note="no figure exists, so no axis can be truncated",
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
