"""Chapter 16 gate configuration. Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/16_MOE_ROUTING_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH16_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch16/ch16_moe_verify.py",
    captured_output="code/ch16/ch16_moe_verify_output_v1.0.txt",
    marker="CH16_MOE_VERIFY_PASSED",

    not_applicable={
        "G6": "no figure: every quantity here is an exact FLOP or byte count, "
              "an exact gradient identity, or a routing statistic over hundreds "
              "of tokens -- and the routing trace over steps is reported as a "
              "table rather than a plot so no trend can be read off an axis",
    },

    extra_symbols=["n_exp", "a", "W_route", "pi", "S", "K", "T", "f_a", "zeta",
                   "gamma", "d", "d_ff", "e", "D", "W_g", "W_u", "W_d", "x",
                   "y", "z", "k", "t", "b", "u", "w", "n", "m", "v", "L_aux"],

    intuition_probes={
        "why bytes rise while FLOPs fall":
            r"stops at memory|resident.*whether or not|decoupling is between",
        "why the router is structurally free":
            r"structurally free|0\.13%|0\.0325%|the experts are the whole bill",
        "why the gate is not renormalised":
            r"not renormalised|destroys.*credit|credit assignment|share.within",
        "why the gradient pushes from both sides":
            r"both sides|comparative|pushes.*down.*pushes.*up|over.represented",
        "why the uniform value is K not 1":
            r"top-1 special|general costume|exactly (K|2\.0)|equals one",
        "why the bound needs calibration":
            r"needs calibration|false.*unconditional|opposite one-hots|by luck",
        "why no monopoly was measured":
            r"no monopoly|not manufactured|reported, not manufactured",
        "why the fast router concentrates":
            r"outruns the experts|starve experts before|real force",
        "why the aux loss is swamped at high speed":
            r"swamped|must be scaled|fixed.*gamma",
        "why monopoly needs scale":
            r"needs scale|Horizon|irreversibility|combinatorics|redundancy",
        "why a generalist plus specialists is rational":
            r"generalist.*specialist|rational|best on average|best generalist",
        "that experts are not named E":
            r"NOT named E|embedding matrix|collision this book does not carry",
    },

    expected_labels=["IDENTITY", "EMPIRICAL", "NOT ESTABLISHED"],

    # G9 is not vacuous. The routing statistics are measured over T=256 tokens
    # and the concentration numbers are stochastic draws, so the chapter states
    # the token count, the step count, the learning rates and the seeds -- and,
    # more strongly, reports the router-speed boundary (three speed ratios) so
    # the concentration claim is a measured function rather than a point.
    g9_vacuous_because="",

    bracketed_sweeps=[],

    g11_note=("the router-speed sweep has NO interior optimum in the reported "
              "metric -- top share rises monotonically with router speed, so "
              "there is nothing to bracket. Section 16.4 reports it as a "
              "boundary of the phenomenon (how far the loop can drive it), not "
              "as an optimisation, and 17.8 states what would be needed to "
              "bracket anything"),

    g12_note=("no figure exists, so no axis can be truncated; the routing trace "
              "is a table of three probed steps with every count listed, and "
              "the speed sweep lists all three ratios explicitly"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))