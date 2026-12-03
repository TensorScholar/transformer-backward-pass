"""Chapter 8 gate configuration. Logic lives in `tgd.gates`.

Chapter 8 is a derivation-and-measurement chapter, not a statistical one: its
numbers are deterministic float32 comparisons, so G9 is vacuous and G11 has no
sweeps to bracket. Its surprises are all about the optimizer's arithmetic.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/08_THE_OPTIMIZER_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH08_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch08/ch08_optimizer_verify.py",
    captured_output="code/ch08/ch08_optimizer_verify_output_v1.0.txt",
    marker="CH08_OPTIMIZER_VERIFY_PASSED",

    not_applicable={
        "G6": "no figure: this chapter's content is algebra and a table of "
              "measured ratios, neither of which has an axis to truncate",
    },

    extra_symbols=["g_k", "Delta_theta_k", "eta", "lam", "c", "beta_1",
                   "beta_2", "eps_adam", "m_k", "v_k", "m_hat", "v_hat",
                   "m_hat_k", "v_hat_k", "m_0", "v_0", "g_0", "theta_k",
                   "rho_k", "g", "a_i", "s", "delta", "N", "k", "i"],

    intuition_probes={
        "the zero initialization of the accumulators is load-bearing":
            r"starts at zero|m_0 = v_0 = 0",
        "bias correction is not cosmetic":
            r"not cosmetic|why the bias correction",
        "the invariance is per-coordinate, not per-tensor":
            r"per parameter, not per tensor|elementwise",
        "decoupled decay regularizes zero-gradient coordinates":
            r"even when their gradient is zero|zero gradient still decay|"
            r"decay does not",
        "epsilon is a ceiling, not only a divide guard":
            r"upper bound on the per-parameter step|division by zero",
        "the saturation is a beta_2 property, not a law":
            r"property of \\\\beta_2|effective memory",
        "a spike is damped, not annihilated":
            r"spikes are annihilated|damped.{0,3}not annihilated",
    },

    expected_labels=["IDENTITY"],

    g9_vacuous_because=(
        "every quantity is an exact algebraic identity or a deterministic float32 "
        "comparison between two implementations on fixed inputs; there is no "
        "sampled distribution, no seed, and therefore no variance to disclose"),

    bracketed_sweeps=[],
    g11_note=("no sweep: the tables are exact evaluations at named step counts "
              "and scale factors, not a parameter search, so there is no optimum "
              "to bracket"),

    g12_note="no figure exists, so no axis can be truncated",
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
