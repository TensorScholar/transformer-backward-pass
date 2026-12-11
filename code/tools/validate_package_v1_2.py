"""Validate the public companion repository layout.

This validator checks the artifacts that are actually published:

* all 17 verification scripts and captured logs are present;
* each captured log contains its declared success marker and substantive checks;
* the shared implementation and figure generators are present;
* the Chapter 7 CSV fixtures are non-empty and have required columns;
* every committed vector figure is present;
* no tracked public artifact contains a machine-local path or private-layout
  reference.

It does not claim to validate scientific correctness.  The numerical work is
checked by the chapter harnesses and the pytest reconciliation suite.

Usage:  python code/tools/validate_package_v1_2.py
Exit code 0 and the marker ALL_CHECKS_PASSED on success.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
FIG = ROOT / "figures"

problems: list[str] = []
notes: list[str] = []


def require(rel: str) -> bool:
    path = ROOT / rel
    if not path.exists():
        problems.append(f"MISSING: {rel}")
        return False
    return True


# ------------------------------------------------------------- 1. presence ---
CHAPTERS: tuple[tuple[str, str, str], ...] = (
    ("ch01", "ch01_canonical_forward", "CH01_CANONICAL_FORWARD_PASSED"),
    ("ch02", "ch02_vjp_bridge", "CH02_VJP_BRIDGE_PASSED"),
    ("ch03", "ch03_tensor_chain", "CH03_TENSOR_CHAIN_PASSED"),
    ("ch04", "ch04_graph_ledger", "CH04_GRAPH_LEDGER_PASSED"),
    ("ch05", "ch05_residual_contract", "CH05_RESIDUAL_CONTRACT_PASSED"),
    ("ch06", "ch06_verify", "ALL_CHECKS_PASSED"),
    ("ch07", "ch07_experiment_checks", "CH07_EXPERIMENT_CHECKS_PASSED"),
    ("ch08", "ch08_optimizer_verify", "CH08_OPTIMIZER_VERIFY_PASSED"),
    ("ch09", "ch09_generation_verify", "CH09_GENERATION_VERIFY_PASSED"),
    ("ch10", "ch10_numerics_verify", "CH10_NUMERICS_VERIFY_PASSED"),
    ("ch11", "ch11_gqa_verify", "CH11_GQA_VERIFY_PASSED"),
    ("ch12", "ch12_kernels_verify", "CH12_KERNELS_VERIFY_PASSED"),
    ("ch13", "ch13_rope_verify", "CH13_ROPE_VERIFY_PASSED"),
    ("ch14", "ch14_quant_verify", "CH14_QUANT_VERIFY_PASSED"),
    ("ch15", "ch15_lora_verify", "CH15_LORA_VERIFY_PASSED"),
    ("ch16", "ch16_moe_verify", "CH16_MOE_VERIFY_PASSED"),
    ("ch17", "ch17_model_verify", "CH17_MODEL_VERIFY_PASSED"),
)

REQUIRED = [
    "README.md",
    "CITATION.cff",
    "LICENSE",
    "requirements.txt",
    ".github/workflows/verify.yml",
    "code/tgd/__init__.py",
    "code/tgd/gates.py",
    "code/tools/run_all_v1_2.sh",
    "code/tools/build_manifest_v1_2.py",
    "code/tools/regenerate_figures.py",
    "code/tools/render_ch12_figures.py",
    "code/tools/render_concept_schematics.py",
    "code/tools/validate_package_v1_2.py",
    "code/tests/test_phase1_reconciliation.py",
    "figures/CH12_FIGURE_SPECS_v1.0.md",
]

for chapter, script, _marker in CHAPTERS:
    REQUIRED.extend((
        f"code/{chapter}/{script}.py",
        f"code/{chapter}/{chapter}_gates.py",
    ))

for rel in REQUIRED:
    require(rel)

# --------------------------------------------------- 2. captured gate logs ---
for chapter, _script, marker in CHAPTERS:
    require(f"code/{chapter}/{chapter}_gates_output_v1.0.txt")

# ------------------------------------------ 3. captured verification logs ---
for chapter, script, marker in CHAPTERS:
    candidates = sorted((CODE / chapter).glob(f"{script}_output*.txt"))
    if not candidates:
        problems.append(f"MISSING OUTPUT: code/{chapter}/{script}_output*.txt")
        continue
    output = candidates[0]
    text = output.read_text()
    if marker not in text:
        problems.append(
            f"MARKER ABSENT: {output.relative_to(ROOT).as_posix()} "
            f"does not contain {marker!r}"
        )
    n_checks = sum(1 for line in text.splitlines() if re.match(r"^\s*ok\b", line))
    if n_checks == 0:
        problems.append(
            f"NO CHECKS: {output.relative_to(ROOT).as_posix()} has no successful "
            "assertion lines"
        )
    notes.append(
        f"{output.relative_to(ROOT).as_posix()}: marker present, "
        f"{n_checks} successful checks"
    )

# ------------------------------------------------- 4. shared implementation ---
for path in sorted((CODE / "tgd").glob("*.py")):
    if not path.read_text().strip():
        problems.append(f"EMPTY SOURCE: {path.relative_to(ROOT).as_posix()}")
notes.append(f"shared implementation: {len(list((CODE / 'tgd').glob('*.py')))} modules")

# --------------------------------------------------------- 5. CSV structure ---
CSV_COLUMNS = {
    "ch07_attention_scaling_results.csv": (
        "d_h", "variant", "score_std", "normalized_entropy",
    ),
    "ch07_init_scale_results.csv": (
        "init_std", "step", "loss", "weight_norm", "update_to_weight",
    ),
    "ch07_clipping_results.csv": (
        "condition", "step", "clip_fraction", "grad_norm_postclip",
    ),
    "ch07_normalization_fork_results.csv": (
        "condition", "step", "val_loss_postupdate",
    ),
    "ch07_depth_residual_results_v1.2.csv": (
        "depth", "embedding_output_grad_rms", "block0_after_ffn_grad_rms",
        "global_param_grad_norm", "last_resid_rms",
    ),
    "ch07_norm_sensitivity_results_v1.2.csv": (
        "kind", "arch", "init_std", "lr", "seed", "val_loss_postupdate",
    ),
}

for name, required_columns in CSV_COLUMNS.items():
    path = CODE / "ch07" / name
    if not path.exists():
        problems.append(f"MISSING CSV: code/ch07/{name}")
        continue
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        problems.append(f"EMPTY CSV: code/ch07/{name}")
        continue
    header = rows[0]
    absent = [column for column in required_columns if column not in header]
    if absent:
        problems.append(f"CSV {name}: missing column(s) {absent}")
    if len(rows) < 2:
        problems.append(f"CSV {name}: no data rows")
    notes.append(f"code/ch07/{name}: {len(rows) - 1} data rows")

# ------------------------------------------------------------- 6. figures ---
svg_files = sorted(FIG.glob("*.svg"))
if not svg_files:
    problems.append("MISSING FIGURES: no SVG artifacts found")
for path in svg_files:
    text = path.read_text()
    if "<svg" not in text or "</svg>" not in text:
        problems.append(f"INVALID SVG: {path.relative_to(ROOT).as_posix()}")
notes.append(f"figures: {len(svg_files)} SVG artifacts")

# ---------------------------------------------- 7. public-layout hygiene ---
FORBIDDEN = (
    (re.compile(re.escape("/" + "Us" + "ers/")), "machine-local absolute path"),
    (re.compile(re.escape("/" + "ho" + "me/")), "machine-local absolute path"),
    (re.compile(re.escape("chap" + "ters/")), "private text directory"),
    (re.compile(re.escape("solu" + "tions/")), "private worked-answer directory"),
    (re.compile(re.escape("gover" + "nance/")), "private review directory"),
    (re.compile(re.escape("submission" + "_pkg/")), "private submission directory"),
    (re.compile(re.escape("Master" + "_Prospectus")), "private document name"),
    (re.compile(re.escape("Book" + "_Proposal")), "private document name"),
    (re.compile(re.escape("Sample" + "_Chapters")), "private document name"),
    (re.compile(re.escape("SN" + "_BPF")), "private document name"),
    (re.compile(re.escape("Mohammad" + " Atashi")), "incorrect author spelling"),
)

public_files: list[Path] = []
for base in (ROOT / ".github", CODE, FIG):
    if base.exists():
        public_files.extend(path for path in base.rglob("*") if path.is_file())
for name in ("CITATION.cff", "LICENSE", "README.md", "requirements.txt"):
    path = ROOT / name
    if path.exists():
        public_files.append(path)

for path in sorted(set(public_files)):
    rel = path.relative_to(ROOT)
    if any(part in {".git", "__pycache__", ".pytest_cache"} for part in rel.parts):
        continue
    if path.name == ".DS_Store" or path.suffix in {".pyc", ".pyo"}:
        continue
    try:
        text = path.read_text()
    except UnicodeDecodeError:
        continue
    for pattern, label in FORBIDDEN:
        match = pattern.search(text)
        if match:
            line = text.count("\n", 0, match.start()) + 1
            problems.append(
                f"FORBIDDEN MATCH: {rel.as_posix()}:{line} ({label})"
            )

# ------------------------------------------------------------------ report ---
for note in notes:
    print(f"NOTE {note}")
if problems:
    for problem in problems:
        print(f"FAIL {problem}")
    print(f"\nVALIDATION FAILED ({len(problems)} problem(s))")
    sys.exit(1)

print("ALL_CHECKS_PASSED")
