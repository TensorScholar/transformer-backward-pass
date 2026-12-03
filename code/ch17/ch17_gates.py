"""Chapter 17 gate configuration. Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/17_FINAL_SYNTHESIS_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH17_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch17/ch17_model_verify.py",
    captured_output="code/ch17/ch17_model_verify_output_v1.0.txt",
    marker="CH17_MODEL_VERIFY_PASSED",

    not_applicable={
        "G6": "no figure: every quantity here is an exact byte or MAC count, a "
              "measured latency on one machine, or a prefill/decode deviation "
              "-- and a latency plot across one configuration would imply a "
              "scaling claim the chapter does not make",
    },

    extra_symbols=["d", "L", "H", "H_kv", "d_h", "d_ff", "V", "N", "B", "T",
                   "G", "e", "K", "n_exp", "X", "Y", "Z", "E", "O", "R", "F",
                   "N1", "N2", "Nf", "Q", "K_h", "V_h", "A", "S", "Qf", "Kr",
                   "O5", "Q5", "Kb", "Vb", "x", "y", "b", "g1", "g2", "gf",
                   "W_Q", "W_K", "W_V", "W_O", "W_g", "W_u", "W_d", "W_out",
                   "W_route", "X0", "Xp", "X_bar", "m", "v", "p", "t", "h",
                   "i", "j", "k", "v", "l", "pos", "n", "MiB", "GB"],

    intuition_probes={
        "why the grouped projections are new shapes":
            r"new shapes|cannot reuse.*verbatim|narrows to",
        "why GQA at G=1 being bitwise matters":
            r"bitwise.*canonical|identical floating-point expression|no approximation",
        "why batch-major vs head-major mixing is silent":
            r"silent.*transposition|wrong bytes in wrong slots|surfaces.*later",
        "why the cache saving is exactly H over H_kv":
            r"exactly.*H/H_kv|5\.0|structural.*fewer heads",
        "why weights dominating means bandwidth story":
            r"93\.6%|weights dominate|weights-bandwidth story|rank-1 update",
        "why agreement proves the cache logic":
            r"share primitives but not control flow|proves.*rather than restating",
        "why the wrong-position check makes agreement non-vacuous":
            r"7\.49|non-vacuous|classic silent incremental bug",
        "why tok/s contains nothing beyond bytes over seconds":
            r"contains no information|quotient, not a finding|restatement.*byte table",
        "why intensity confirms rather than revises":
            r"confirms.*rather than revises|same regime|survived contact",
        "why achieved bandwidth is joint model-machine":
            r"joint.*model.*machine|not a specification peak|without.*machine.*not a measurement",
        "why greedy makes token equality the right check":
            r"deterministic.*token-for-token|distributionally|total-variation",
        "that integration reuses rather than reimplements":
            r"reimplements nothing|already owned|owned elsewhere|would be a defect",
    },

    expected_labels=["IDENTITY", "EMPIRICAL", "NOT ESTABLISHED"],

    # G9 is not vacuous. Wall-clock latency is stochastic across runs (scheduler
    # noise), so the chapter states best-of-N, the machine, and that timing
    # moves a few percent run to run while byte counts and ratios do not move
    # at all. Sample counts are stated (n = 256 tokens for routing-adjacent
    # checks inherited by reference; T = 2048 for the memory table).
    g9_vacuous_because="",

    bracketed_sweeps=[],

    g11_note=("no sweep for any optimum: the chapter reports one configuration "
              "at one batch size on one machine, with no parameter varied and "
              "therefore nothing to bracket. Section 17.7 states the missing "
              "sweeps (batch, shapes, machines) as gaps rather than implying "
              "them"),

    g12_note=("no figure exists, so no axis can be truncated; the latency table "
              "reports one wall-clock number with its machine, not a curve"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))