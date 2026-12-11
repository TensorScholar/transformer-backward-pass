"""Chapter 7 public companion gate configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tgd.gates import GateConfig, run_gates

CFG = GateConfig(
    root=Path(__file__).resolve().parents[2],
    chapter="Chapter 7 -- training dynamics and experiment fixtures",
    script="code/ch07/ch07_experiment_checks.py",
    captured_output="code/ch07/ch07_experiment_checks_output_v1.2.txt",
    marker="CH07_EXPERIMENT_CHECKS_PASSED",
    shared_modules=(),
    figure_files=(
        "ch07_attention_entropy.svg",
        "ch07_attention_score_std.svg",
        "ch07_clipping_frequency.svg",
        "ch07_depth_early_gradients.svg",
        "ch07_depth_normalized_adjoints.svg",
        "ch07_depth_residual.svg",
        "ch07_init_scale_loss.svg",
        "ch07_init_scale_residual_rms.svg",
        "ch07_init_scale_update_norm.svg",
        "ch07_init_scale_update_ratio.svg",
        "ch07_init_scale_update_ratio_by_group.svg",
        "ch07_norm_placement.svg",
        "ch07_norm_sensitivity.svg",
        "ch07_normalization_fork.svg",
    ),
    figure_scripts=("code/tools/regenerate_figures.py",),
    csv_files=(
        "ch07_attention_scaling_results.csv",
        "ch07_clipping_results.csv",
        "ch07_depth_residual_results_v1.2.csv",
        "ch07_init_scale_results.csv",
        "ch07_norm_sensitivity_results_v1.2.csv",
        "ch07_normalization_fork_results.csv",
    ),
    required_csv_columns={
        "ch07_attention_scaling_results.csv": (
            "d_h", "variant", "score_std", "normalized_entropy",
        ),
        "ch07_clipping_results.csv": (
            "condition", "step", "clip_fraction", "grad_norm_postclip",
        ),
        "ch07_depth_residual_results_v1.2.csv": (
            "depth", "embedding_output_grad_rms",
            "block0_after_ffn_grad_rms", "global_param_grad_norm",
            "last_resid_rms",
        ),
        "ch07_init_scale_results.csv": (
            "init_std", "step", "loss", "weight_norm", "update_to_weight",
        ),
        "ch07_norm_sensitivity_results_v1.2.csv": (
            "kind", "arch", "init_std", "lr", "seed", "val_loss_postupdate",
        ),
        "ch07_normalization_fork_results.csv": (
            "condition", "step", "val_loss_postupdate",
        ),
    },
)

if __name__ == "__main__":
    sys.exit(run_gates(CFG))
