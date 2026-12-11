"""Public companion artifact gates shared by all chapter harnesses.

The public repository contains executable verification code, captured logs, CSV
fixtures, and vector figures.  It deliberately does not contain the long-form
text or worked answers that accompany the book.  The gates therefore inspect
only artifacts that are present in this repository:

* the verification script and its captured output;
* the shared implementation modules used by the script;
* committed figures and their generating scripts;
* committed CSV fixtures and required columns;
* a machine-local hygiene scan of every tracked public artifact.

One shared implementation is used by all 17 chapter gate scripts so the rules
cannot drift between chapters.  A chapter supplies a :class:`GateConfig` and
calls :func:`run_gates`.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GateConfig:
    """Public artifacts associated with one chapter's verification harness."""

    root: Path
    chapter: str
    script: str
    captured_output: str
    marker: str
    shared_modules: tuple[str, ...] = ()
    figure_files: tuple[str, ...] = ()
    figure_scripts: tuple[str, ...] = ()
    csv_files: tuple[str, ...] = ()
    required_csv_columns: dict[str, tuple[str, ...]] = field(default_factory=dict)
    not_applicable: dict[str, str] = field(default_factory=dict)


#: Tokens that must not occur in tracked public artifacts.  The literals are
#: assembled from fragments so this checker does not itself create a match.
FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (re.escape("/" + "Us" + "ers/"), "machine-local absolute path"),
    (re.escape("/" + "ho" + "me/"), "machine-local absolute path"),
    (re.escape("chap" + "ters/"), "private text directory"),
    (re.escape("solu" + "tions/"), "private worked-answer directory"),
    (re.escape("gover" + "nance/"), "private review directory"),
    (re.escape("submission" + "_pkg/"), "private submission directory"),
    (re.escape("Master" + "_Prospectus"), "private document name"),
    (re.escape("Book" + "_Proposal"), "private document name"),
    (re.escape("Sample" + "_Chapters"), "private document name"),
    (re.escape("SN" + "_BPF"), "private document name"),
    (re.escape("Mohammad" + " Atashi"), "incorrect author spelling"),
)

TRACKED_SUFFIXES = {".cff", ".dot", ".md", ".py", ".sh", ".svg", ".txt", ".yaml", ".yml"}
TRACKED_NAMES = {"LICENSE", "requirements.txt"}


def _read(root: Path, rel: str | None) -> str:
    if not rel:
        return ""
    path = root / rel
    return path.read_text() if path.exists() else ""


def _count_checks(out: str) -> int:
    """Count explicit successful checks in a captured verification log."""
    return sum(1 for line in out.splitlines() if re.match(r"^\s*ok\b", line))


def _public_files(root: Path) -> list[Path]:
    """Return tracked-like public files without invoking Git.

    The gate must work in an exported source tree as well as a checkout, so it
    scans the known public roots directly and ignores transient files.
    """
    candidates: list[Path] = []
    for rel in (".github", "code", "figures"):
        base = root / rel
        if base.exists():
            candidates.extend(p for p in base.rglob("*") if p.is_file())
    for name in ("CITATION.cff", "LICENSE", "README.md", "requirements.txt"):
        path = root / name
        if path.exists():
            candidates.append(path)

    def keep(path: Path) -> bool:
        rel = path.relative_to(root)
        if any(part in {".git", "__pycache__", ".pytest_cache"} for part in rel.parts):
            return False
        if path.name == ".DS_Store" or path.suffix in {".pyc", ".pyo"}:
            return False
        return path.suffix.lower() in TRACKED_SUFFIXES or path.name in TRACKED_NAMES

    return sorted(set(candidates))


def _hygiene_findings(root: Path) -> list[tuple[str, str]]:
    findings: list[tuple[str, str]] = []
    for path in _public_files(root):
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for pattern, label in FORBIDDEN_PATTERNS:
            for match in re.finditer(pattern, text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append((f"{path.relative_to(root).as_posix()}:{line}", label))
    return findings


def run_gates(cfg: GateConfig) -> int:
    """Check the public artifacts declared by ``cfg`` and print a report."""
    rows: list[tuple[str, str, str]] = []

    def result(gate: str, status: str, detail: str) -> None:
        rows.append((gate, status, detail))

    def skip(gate: str) -> bool:
        if gate in cfg.not_applicable:
            result(gate, "N/A", cfg.not_applicable[gate])
            return True
        return False

    script_path = cfg.root / cfg.script
    output_path = cfg.root / cfg.captured_output
    script_text = _read(cfg.root, cfg.script)
    output_text = _read(cfg.root, cfg.captured_output)

    # ---- G1: verification source ------------------------------------------
    if not skip("G1"):
        if not script_path.exists():
            result("G1", "FAIL", f"verification script absent: {cfg.script}")
        elif not script_text.strip():
            result("G1", "FAIL", f"verification script is empty: {cfg.script}")
        else:
            result("G1", "PASS", f"verification source present: {cfg.script}")

    # ---- G2: captured verification output ---------------------------------
    if not skip("G2"):
        if not output_path.exists():
            result("G2", "FAIL", f"captured output absent: {cfg.captured_output}")
        elif cfg.marker not in output_text:
            result("G2", "FAIL",
                   f"success marker {cfg.marker!r} absent from {cfg.captured_output}")
        else:
            result("G2", "PASS",
                   f"captured output present with marker {cfg.marker!r}")

    # ---- G3: substantive checks -------------------------------------------
    if not skip("G3"):
        n_checks = _count_checks(output_text)
        if n_checks:
            result("G3", "PASS", f"{n_checks} successful checks captured")
        else:
            result("G3", "FAIL", "captured output contains no successful checks")

    # ---- G4: shared implementation ----------------------------------------
    if not skip("G4"):
        missing = [name for name in cfg.shared_modules
                   if not (cfg.root / "code" / "tgd" / name).is_file()]
        if missing:
            result("G4", "FAIL", f"shared module(s) absent: {missing}")
        elif cfg.shared_modules:
            result("G4", "PASS",
                   f"{len(cfg.shared_modules)} shared module(s) present: "
                   + ", ".join(cfg.shared_modules))
        else:
            result("G4", "N/A", "chapter harness is self-contained")

    # ---- G5: committed figures and generators ------------------------------
    if not skip("G5"):
        missing_figs = [name for name in cfg.figure_files
                        if not (cfg.root / "figures" / name).is_file()]
        missing_gens = [name for name in cfg.figure_scripts
                        if not (cfg.root / name).is_file()]
        if missing_figs or missing_gens:
            result("G5", "FAIL",
                   f"figure artifact(s) absent: figures={missing_figs}, "
                   f"generators={missing_gens}")
        elif cfg.figure_files:
            result("G5", "PASS",
                   f"{len(cfg.figure_files)} figure(s) and "
                   f"{len(cfg.figure_scripts)} generator(s) present")
        else:
            result("G5", "N/A", "chapter owns no vector figure")

    # ---- G6: committed CSV fixtures ----------------------------------------
    if not skip("G6"):
        missing_csv = [name for name in cfg.csv_files
                       if not (cfg.root / "code" / "ch07" / name).is_file()]
        bad_columns: list[str] = []
        for name, required in cfg.required_csv_columns.items():
            path = cfg.root / "code" / "ch07" / name
            if not path.exists():
                continue
            header = path.read_text().splitlines()[0].split(",") if path.read_text().strip() else []
            absent = [column for column in required if column not in header]
            if absent:
                bad_columns.append(f"{name}: {absent}")
        if missing_csv or bad_columns:
            result("G6", "FAIL",
                   f"CSV artifact(s) absent: {missing_csv}; "
                   f"missing columns: {bad_columns}")
        elif cfg.csv_files:
            result("G6", "PASS",
                   f"{len(cfg.csv_files)} CSV fixture(s) present with required columns")
        else:
            result("G6", "N/A", "chapter owns no CSV fixture")

    # ---- G7: machine-local and private-layout hygiene ----------------------
    if not skip("G7"):
        findings = _hygiene_findings(cfg.root)
        if findings:
            shown = "; ".join(f"{where} ({why})" for where, why in findings[:8])
            extra = "" if len(findings) <= 8 else f"; and {len(findings) - 8} more"
            result("G7", "FAIL", f"{len(findings)} forbidden match(es): {shown}{extra}")
        else:
            result("G7", "PASS", "no machine-local or private-layout strings found")

    # ---- report -------------------------------------------------------------
    print("=" * 74)
    print(f"Public companion gate report -- {cfg.chapter}")
    print("=" * 74)
    marks = {"PASS": "PASS ", "FAIL": "FAIL ", "N/A": "N/A  "}
    for gate, status, detail in rows:
        print(f"{marks[status]} {gate:5s} {detail}")

    n_fail = sum(status == "FAIL" for _, status, _ in rows)
    n_pass = sum(status == "PASS" for _, status, _ in rows)
    n_na = sum(status == "N/A" for _, status, _ in rows)
    print()
    print(f"{n_pass} pass, {n_na} n/a, {n_fail} fail")
    if n_fail:
        print(f"\n{cfg.chapter}: PUBLIC COMPANION GATES FAILED")
        return 1
    print(f"\n{cfg.chapter}: PUBLIC COMPANION GATES PASSED")
    return 0


def main() -> None:  # pragma: no cover - configuration lives per chapter
    print(__doc__)
    print("\nThis module is the shared implementation. A chapter supplies a "
          "GateConfig and calls run_gates(cfg).")
    sys.exit(0)


if __name__ == "__main__":  # pragma: no cover
    main()
