"""Chapter 10 gate configuration. Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/10_PRECISION_AND_NUMERICS_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH10_EXERCISE_SOLUTIONS_v1.1.md",
    script="code/ch10/ch10_numerics_verify.py",
    captured_output="code/ch10/ch10_numerics_verify_output_v1.0.txt",
    marker="CH10_NUMERICS_VERIFY_PASSED",

    not_applicable={
        "G6": "no figure: the content is algebra, a threshold table and a set of "
              "measured scalar failures, none of which has an axis",
    },

    extra_symbols=["mu", "sigma", "u", "p", "j", "x", "y", "theta", "dtheta",
                   "W", "dW", "Var", "M", "c", "n", "d", "d_h", "d_ff", "H",
                   "L", "V", "B", "g", "eps", "E", "R", "S", "A", "Z", "p_i",
                   "x_i", "Delta_theta_k", "theta_k"],

    intuition_probes={
        "range and precision are a fixed bit budget":
            r"fixed budget|under-funded",
        "the variance is quantized to the ulp of mu^2":
            r"quantis|z|quantized to the float16 ulp",
        "accuracy is lost long before correctness breaks":
            r"last\\*?\\s?\\*?\\s?thing to happen|slow drift",
        "the zero-centred route returns a second moment, not a variance":
            r"terrible.{0,3} estimate of the|only a \\*variance\\* estimate when",
        "removing cancellation does not remove overflow":
            r"does not remove overflow|more visible",
        "swamping makes it worse for large weights":
            r"larger the weight, the larger the update that can\\n?vanish|"
            r"larger the weight",
        "no exception and no warning":
            r"no exception|none prints a warning",
    },

    expected_labels=["IDENTITY", "EMPIRICAL", "NOT ESTABLISHED"],

    g9_vacuous_because=(
        "every threshold is an exact IEEE binary16 property computed by a "
        "deterministic search on stated synthetic inputs; there is no sampled "
        "distribution and therefore no variance to disclose"),

    bracketed_sweeps=[],
    g11_note=("no sweep for a minimum: the sweeps here are over mu/sigma and over "
              "|W|, and they locate boundaries rather than optima"),

    g12_note="no figure exists, so no axis can be truncated",
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
