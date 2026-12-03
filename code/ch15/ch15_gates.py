"""Chapter 15 gate configuration. Logic lives in `tgd.gates`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="chapters/15_PEFT_LORA_v1.0.md",
    contract="governance/24_NOTATION_CONTRACT_v1.0.md",
    solutions="chapters/solutions/CH15_EXERCISE_SOLUTIONS_v1.0.md",
    script="code/ch15/ch15_lora_verify.py",
    captured_output="code/ch15/ch15_lora_verify_output_v1.0.txt",
    marker="CH15_LORA_VERIFY_PASSED",

    not_applicable={
        "G6": "no figure: every quantity here is an exact byte count, an exact "
              "MAC count or a measured ULP difference, and plotting any of them "
              "would imply a trend across a single matrix shape",
    },

    extra_symbols=["W", "W_eff", "W_down", "W_up", "Delta_W", "r", "d_in",
                   "d_out", "m", "v", "W_bar", "x", "y", "b", "u", "n", "gamma",
                   "z", "A", "B", "bar_x", "eps_adam", "beta_1", "beta_2"],

    intuition_probes={
        "why Adam state is two moments not one":
            r"two moments|second moment|understates the (saving|opportunity)",
        "why LoRA does not shrink the model":
            r"does not shrink the model|frozen base.*resident|PEFT does not shrink",
        "why the total saving is far below the parameter ratio":
            r"honest content of this section|Read the first four rows",
        "why the two totals are asymmetric":
            r"asymmetric|distinct tensors|counted once",
        "why the forward pass is not bitwise equal":
            r"not bitwise equal|asserting a bug|theorem about reals",
        "why per-element relative error is the wrong metric":
            r"wrong metric|manufactures an enormous ratio|near-zero reference",
        "why the merge has no adjoint merge":
            r"merge-free|structurally|no merge at all",
        "why the merge amortises after exactly r tokens":
            r"amortis|after exactly \\$r\\$|pays for itself after",
        "what rank r physically is":
            r"rank of the learned update|bottleneck|project.{0,3}into .{0,3}\\$r\\$",
        "why zero init is a correctness requirement":
            r"not a convenience|correctness requirement|exactly the base model",
        "why the bias is frozen under LoRA":
            r"bias is frozen|bias.*frozen|241",
        "why saving r does not help the total":
            r"quote the total|not the parameter count|larger .{0,3}\\$r\\$",
    },

    expected_labels=["IDENTITY", "EMPIRICAL", "NOT ESTABLISHED"],

    # G9 is not vacuous. The ULP differences are measured over batches of random
    # inputs and the 10-step loss traces are stochastic draws, so the chapter
    # discloses n, the seed and the fact that the step-1 loss is identical in
    # both runs BY CONSTRUCTION (zero init), which is the strongest form the
    # claim can take.
    g9_vacuous_because="",

    bracketed_sweeps=[],

    g11_note=("the r sweep has NO interior optimum in the reported metric -- "
              "optimizer state is 8*r*(d_in+d_out), linear and increasing in r, "
              "so there is nothing to bracket. Section 15.5 says so explicitly "
              "and 16.7 states that bracketing an optimum needs a quality metric "
              "this chapter does not measure. The sweep is read for monotonicity "
              "only"),

    g12_note=("no figure exists, so no axis can be truncated; every axis in this "
              "chapter is a shape parameter reported at full integer precision, "
              "and the byte counts are exact rather than sampled"),
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))