"""Chapter 14 gate configuration. Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/14_QUANTIZATION_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH14_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch14/ch14_quant_verify.py",
    captured_output="code/ch14/ch14_quant_verify_output_v1.0.txt",
    marker="CH14_QUANT_VERIFY_PASSED",

    not_applicable={
        "G6": "no figure: the content is exact byte counts, a closed-form MSE "
              "bound and MSE ratios, none of which has an axis that could be "
              "plotted without implying a trend the measurements do not show",
    },

    extra_symbols=["W", "w", "kappa", "n", "g_q", "Delta", "W_hat", "W_q",
                   "Phi", "Psi", "iota", "d", "d_h", "d_kv", "L", "B", "V",
                   "e", "H_q", "H_kv", "T", "N", "alpha", "MSE", "f"],

    intuition_probes={
        "why one element can dictate the resolution of all others":
            r"no exponent|uniform grid|single largest weight|squeezed into",
        "why the int8 speed-up is exact rather than an estimate":
            r"exactly 2\.000|contains no learning|not an estimate",
        "why group scales are not free":
            r"forfeit|6\.25%|storing it costs bytes|0\.970",
        "why float16 beats int8 as a baseline":
            r"carries an exponent|honest baseline|2,690|never free",
        "why block-wise also wins on the clean tensor":
            r"tighter scale|per-block maximum is a tighter|3\.25",
        "why the isolation claim is differential, not absolute":
            r"differential|rounding error exists in every block|4,096 of 4,096|"
            r"category error",
        "why the int8 step grows when kappa shrinks":
            r"Delta = 1/\\kappa|grows by the same factor|grows by exactly",
        "why group size is a trade and not a free win":
            r"genuine trade|not a free win|move in opposite directions",
        "that the KV cache is not fixed by weight quantization":
            r"does not\s*\n?\s*\*?\*?touch the KV cache|co-dominant|"
            r"does not solve a KV-bound decode",
        "that the closed form is a real testable prediction":
            r"closed form|0\.125|0\.12",
    },

    expected_labels=["IDENTITY", "EMPIRICAL", "NOT ESTABLISHED"],

    # G9 is not vacuous and is not declared so. The MSEs are means over 262,144
    # sampled elements, so they carry sampling error. The protocol is disclosed
    # in the chapter: the matrix is a fixed standard normal draw at a stated
    # seed, the reference is float32 rather than float64, and (14.1) is a closed
    # form that the measurement must match -- so the reported error is dominated
    # by the quantization grid, not by the sampling, and the chapter says so.
    g9_vacuous_because="",

    bracketed_sweeps=[],

    g11_note=("the g_q sweep has NO interior optimum in the reported metric -- "
              "MSE is monotonically decreasing in g_q, so there is nothing to "
              "bracket. Section 14.5 says so explicitly and 14.8 states that "
              "bracketing an optimum would require a quality metric this "
              "chapter does not measure. The sweep is read for monotonicity only, "
              "which is the honest treatment of a monotone curve"),

    g12_note=("no figure exists, so no axis can be truncated; every measured "
              "quantity is an exact count or a mean over the whole tensor, and "
              "the outlier is placed at a named index rather than sampled"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))