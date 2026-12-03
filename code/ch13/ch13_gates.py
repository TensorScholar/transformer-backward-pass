"""Chapter 13 gate configuration. Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/13_ROPE_AND_SCALING_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH13_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch13/ch13_rope_verify.py",
    captured_output="code/ch13/ch13_rope_verify_output_v1.0.txt",
    marker="CH13_ROPE_VERIFY_PASSED",

    not_applicable={
        "G6": "no figure: the content is exact byte counts, ULP measurements and "
              "closed-form identities, none of which has a plottable axis that "
              "would not mislead",
    },

    extra_symbols=["theta", "base", "alpha", "delta", "phi", "psi", "m", "n",
                   "R_t", "R_m", "R_n", "R", "Q_bar", "f", "S", "z", "c", "s",
                   "d_h", "j", "t", "T", "V"],

    intuition_probes={
        "a wrong rotation sign is still a perfect rotation":
            r"still a (perfect )?rotation|is a perfect rotation|norm.preserving",
        "why relative position removes order sensitivity":
            r"function on \*?sets|invariant under simultaneous reordering|"
            r"has no order",
        "why the block-diagonal matrix is never built":
            r"never built|never form any matrix|is never built",
        "the angle error grows because the angle is a product":
            r"multiplied by \\$t\\$|proportional to \\$t\\$|scales up the error|"
            r"why a relative error becomes a context-length problem",
        "why the extrapolation cliff is numerical and not algebraic":
            r"does not degrade|algebraic degradation|no algebraic degradation",
        "why linear interpolation destroys local structure":
            r"destroys adjacent tokens|adjacent tokens|squish",
        "why NTK-aware leaves the fast pairs alone":
            r"left alone|untouched|fast pairs",
        "why scaling the angles is linear interpolation":
            r"bitwise identical|bit-for-bit|IS linear interpolation",
        "the reverse rotates by the same angle with the opposite sign":
            r"same angle table|opposite sign|by \\$-\\theta\\$",
        "interpolation is not free at range either":
            r"neither fixes the long range|neither is free",
    },

    expected_labels=["IDENTITY", "EMPIRICAL", "NOT ESTABLISHED"],

    # G9 is NOT vacuous and must not be declared so. The scaling deviations in
    # section 13.7 are means over random (q, k) draws and carry sampling error.
    # An earlier version of this config set g9_vacuous_because, and the gate then
    # passed on the strength of the phrase "closed form" appearing in an unrelated
    # table in 14.7 -- a checker reporting a vacuity justification the author
    # never wrote. The chapter now discloses the protocol, the sample count and
    # the measured across-seed sample standard deviation, and the gate is left to
    # check for that disclosure rather than for an excuse.
    g9_vacuous_because="",

    bracketed_sweeps=[],

    g11_note=("no sweep for a minimum: the position sweep reports an error that "
              "grows monotonically in position and the distance sweep reports a "
              "deviation against a fixed reference, so neither looks for an "
              "optimum and neither has an interior point to bracket"),

    g12_note=("no figure exists, so no axis can be truncated; the position sweep "
              "is reported on a log-free integer axis with every probed position "
              "listed explicitly rather than sampled"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))