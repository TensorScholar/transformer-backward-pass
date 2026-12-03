"""Chapter 11 gate configuration (Grouped-Query Attention). Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/11_GROUPED_QUERY_ATTENTION_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH11_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch11/ch11_gqa_verify.py",
    captured_output="code/ch11/ch11_gqa_verify_output_v1.0.txt",
    marker="CH11_GQA_VERIFY_PASSED",

    not_applicable={
        "G6": "no figure: the content is exact byte counts, an allocation table "
              "and an identity, none of which has an axis to truncate",
    },

    extra_symbols=["B", "T", "d", "d_model", "d_h", "d_kv", "H_q", "H_kv",
                   "G", "K", "V", "Q", "k", "h", "g", "e", "L", "N",
                   "Psi", "Psi_cache", "k_bar", "v_bar", "q_bar", "K_bar",
                   "V_bar", "Q_bar", "dO", "p", "scores", "ctx", "G_q", "D"],

    intuition_probes={
        "the saving is a constant factor, not asymptotic":
            r"no regime where|constant factor of \\$G\\$|asymptotic",
        "only the fixed-width convention saves nothing":
            r"alternative convention.*same size|exactly the same size|cache is identical under MHA",
        "the merge is exact, not approximate":
            r"exactly zero|exact\\*?\\s?\\*?\\s?identity|an \\*identity\\*",
        "reshape silently copies the view":
            r"reshape.{0,3}copies|at the first `reshape`|silently undoes",
        "only storage size distinguishes a view from a copy":
            r"only the storage size distinguishes",
        "MQA wins memory but loses capacity":
            r"oversubscribed|over-subscribed",
    },

    expected_labels=["IDENTITY", "EMPIRICAL", "NOT ESTABLISHED"],

    g9_vacuous_because=(
        "cache footprints are exact byte counts and the broadcast allocation is "
        "an exact storage measurement; there is no sampled distribution and no "
        "seed, so there is no variance to disclose"),

    bracketed_sweeps=[],
    g11_note=("no sweep for a minimum: the H_kv sweep reports a monotone "
              "reduction proportional to G, and the group-size sweep reports a "
              "capacity share, so neither looks for an optimum"),

    g12_note="no figure exists, so no axis can be truncated",
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
