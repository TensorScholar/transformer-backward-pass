"""Chapter 9 gate configuration. Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/09_SCALED_GENERATION_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH09_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch09/ch09_generation_verify.py",
    captured_output="code/ch09/ch09_generation_verify_output_v1.0.txt",
    marker="CH09_GENERATION_VERIFY_PASSED",

    not_applicable={
        "G6": "no figure: the content is arithmetic, a measured latency table "
              "and a derived intensity, none of which has an axis to truncate",
    },

    extra_symbols=["T_p", "T_max", "n", "t", "d", "d_h", "d_ff", "H", "L",
                   "B", "V", "Phi", "Psi", "iota", "M", "n_kv", "g_kv", "d_kv",
                   "K_cache", "V_cache", "O_h", "S_t", "A_t", "E", "x", "N_f",
                   "W_Q", "W_K", "W_V", "W_O", "W_g", "W_u", "W_d", "W_out",
                   "e", "m", "i"],

    intuition_probes={
        "the redundancy is about dependence, not arithmetic":
            r"not in the \\*arithmetic\\*, it is in the|dependence",
        "RoPE must use the absolute position":
            r"[Aa]bsolute position|position 0",
        "the cache is preallocated to avoid reallocation":
            r"preallocat",
        "a 1-row query still yields an n-column score":
            r"n\) columns, not a matrix|dot product with each of the \$n\$",
        "you must read the whole matrix for one row":
            r"pay for the whole matrix|one row of use",
        "intensity is utilization not total cost":
            r"utilization, not|does not make prefill cheap",
        "head count is absent from the cache formula":
            r"absent.*H|does not appear, because",
    },

    expected_labels=["IDENTITY", "EMPIRICAL"],

    g9_vacuous_because=(
        "the intensities and the cache footprint are closed forms in the shape "
        "ledger, and the latency figures are best-of-three wall-clock timings on "
        "a fixed machine rather than averages over seeds; there is no sampled "
        "distribution and therefore no variance to disclose. The ridge points are "
        "labelled vendor specifications, not measurements, and are used only to "
        "bracket an inequality"),

    bracketed_sweeps=[],
    g11_note=("no sweep for a minimum: the sweep here is over context length and "
              "reports a trend, not an optimum, so there is nothing to bracket"),

    g12_note="no figure exists, so no axis can be truncated",
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
