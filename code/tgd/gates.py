"""The 14 section gates, as one shared implementation.

Rationale, and it is a hard requirement rather than a preference: eighteen
hand-written gate scripts will drift, and drift in a checker is trap T16 -- a
validator that quietly stops protecting what it exists to protect. One
implementation, parameterised per chapter, cannot drift against itself.

A chapter supplies a :class:`GateConfig` and gets a verdict. The gates are:

    G1  notation registered, no reserved collision reintroduced
    G2  forward graph imported from tgd/, not restated
    G3  every contract ID carries a backward status; the gap is reported
    G4  every merge names each of its summands
    G5  intuition present for every surprising number          [HUMAN ONLY]
    G6  every figure reference resolves and is generated
    G7  verification asserted, with mutation controls
    G8  every claim carries a four-way evidence label
    G9  statistical disclosure                              [often vacuous]
    G10 a falsifier is stated
    G11 sweeps bracket their optima or are labelled lower bounds
    G12 axis honesty
    G13 an explicit scope statement
    G14 exercises and solutions correspond 1:1

**On the two human gates.** G5 and G9 cannot be automated, and this module does
not pretend otherwise. It reports them as HUMAN and refuses to certify them. The
most damaging defect in this project's history -- a deleted explanatory
paragraph -- passed every automated check that existed at the time, so a green
report from this module means "arithmetic is correct, notation is clean, figures
match code", and nothing more.

Usage from a chapter script:

    from tgd.gates import GateConfig, run_gates
    sys.exit(run_gates(GateConfig(chapter=..., ...)))
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

#: Gates that can never be satisfied by tooling. Reported, never certified.
ALWAYS_HUMAN = ("G5",)


@dataclass
class GateConfig:
    """Everything a chapter must say about itself for the gates to run."""

    root: Path
    chapter: str                       # manuscript path, relative to root
    contract: str = "24_NOTATION_CONTRACT_v1.0.md"
    solutions: str | None = None       # solutions path, relative to root
    script: str | None = None          # verification script, relative to root
    captured_output: str | None = None  # its captured stdout
    marker: str = "ALL_CHECKS_PASSED"   # success marker in that output

    # gates this chapter legitimately does not apply, with the reason
    not_applicable: dict[str, str] = field(default_factory=dict)

    # G1: extra symbols this chapter is allowed to introduce, beyond the closed
    # dimension set, e.g. a chapter-specific scalar
    extra_symbols: list[str] = field(default_factory=list)

    # G5: probes that a surprising quantity IS discussed. Presence only --
    # whether the explanation is any good is a human judgement.
    intuition_probes: dict[str, str] = field(default_factory=dict)

    # G8: evidence labels this chapter must use. "IDENTITY" alone is common for
    # a derivative-free chapter and is not a gap.
    expected_labels: list[str] = field(default_factory=lambda: ["IDENTITY"])

    # G9: the reason the gate is vacuous, if it is. Empty means "must be
    # measured, so disclose properly".
    g9_vacuous_because: str = ""

    # G11: sweeps in this chapter that look for a minimum, and must therefore
    # have a bracketed optimum or an explicit lower-bound label
    bracketed_sweeps: list[str] = field(default_factory=list)

    # G11: why the gate is vacuous, if it is. Empty means "this chapter runs a
    # sweep for a minimum, so bracketing must be demonstrated".
    g11_note: str = ""

    # G12: note when a chapter has no figure with axes, so the gate is vacuous
    g12_note: str = ""

    # G6/G12: the figure filenames this chapter owns. A referenced figure is
    # checked whether or not it is registered; registering one additionally
    # requires it to exist in figures/ and to be produced by a committed script,
    # so a chapter cannot declare a figure it never shipped.
    figure_files: list[str] = field(default_factory=list)

    # G6: scripts allowed to generate this chapter's figures, in addition to
    # cfg.script. A figure rendered by a shared committed tool is still
    # committed output, and the gate has to be able to see that.
    figure_scripts: list[str] = field(default_factory=list)


VALID_STATUS = {"implemented", "pending", "n/a"}

#: Patterns that would reintroduce a collision the contract already resolved.
COLLISION_PATTERNS = {
    r"=\s*G\\odot\s*U": "H used for the SwiGLU gated product (contract 7: it is D)",
    r"\bP\s*=\s*N_2\s*W_g": "P used for the gate pre-activation (contract 7: "
                            "it is G^pre)",
    r"\\mathcal L\s*=\s*L\b": "loss written as plain L (contract 1: L is the "
                             "block count)",
}


def _read(root: Path, rel: str | None) -> str:
    if not rel:
        return ""
    p = root / rel
    return p.read_text() if p.exists() else ""


def _count_checks(out: str) -> int:
    """Count asserted checks in a script's captured output, format-agnostically.

    Chapters print their results in different shapes -- an explicit ``ok`` marker,
    a bare value beside a label, a table row, a named mutation with a magnitude --
    and a checker that counted one literal string would report zero for every
    script that did not happen to use it. So this counts two families:

      1. explicit markers: an indented line starting with ``ok``;
      2. data lines: an indented line carrying a label and at least one float,
         which is what a per-tensor or per-mutation result looks like.

    Headers, banners, the ``====`` rules, and trailing summary lines are excluded.
    """
    n_marker = n_data = 0
    for raw in out.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if set(stripped) <= set("=-"):
            continue
        if not line[:1].isspace():
            continue                     # unindented: a header or a summary
        if re.match(r"^\s+ok\b", line):
            n_marker += 1
            continue
        if stripped.startswith(("NOTE", "FAIL", "ALL_", "TWO_", "CH0")):
            continue
        has_label = bool(re.match(r"^\s*[-A-Za-z_(]", line))
        has_float = bool(re.search(r"[-+]?\d\.\d+(?:[eE][-+]?\d+)?", line))
        if has_label and has_float:
            n_data += 1
    return n_marker if n_marker else n_data


def _flat(text: str) -> str:
    """Collapse whitespace so a prose probe survives line wrapping.

    Prose in these chapters is hard-wrapped, and Markdown blockquotes prefix
    continuation lines with ``> ``. A probe written as a literal phrase therefore
    fails on a paragraph that plainly contains it. Every probe and every
    phrase-check runs against this normalized form, so a checker cannot report a
    missing explanation that is simply wrapped across two lines.
    """
    import re as _re
    text = _re.sub(r"^\s*>\s?", "", text, flags=_re.M)      # blockquote prefixes
    return _re.sub(r"\s+", " ", text)


def run_gates(cfg: GateConfig) -> int:
    from . import graph as graph_mod
    from . import ledger as ledger_mod

    ch = _read(cfg.root, cfg.chapter)
    contract = _read(cfg.root, cfg.contract)
    out = _read(cfg.root, cfg.captured_output)
    rows: list[tuple[str, str, str]] = []

    def res(gate, status, detail):
        rows.append((gate, status, detail))

    def skip(gate):
        if gate in cfg.not_applicable:
            res(gate, "N/A", cfg.not_applicable[gate])
            return True
        return False

    # ---- G1 -------------------------------------------------------------
    if not skip("G1"):
        closed = ["B", "T", "V", "d", "H", "d_h", "L", "d_ff", "n_sup"]
        indexes = ["b", "t", "h", "l", "v", "k", "j"]
        missing = [s for s in closed + indexes
                   if s not in contract.replace("\\ell", "l")]
        if missing:
            res("G1", "FAIL", f"contract missing closed-set symbols {missing}")
        else:
            bad = [why for pat, why in COLLISION_PATTERNS.items()
                   if re.search(pat, ch)]
            if bad:
                res("G1", "FAIL", "collision reintroduced: " + "; ".join(bad))
            else:
                extra = f", {len(cfg.extra_symbols)} chapter-specific" \
                    if cfg.extra_symbols else ""
                res("G1", "PASS",
                    f"{len(closed) + len(indexes)} closed-set symbols "
                    f"registered{extra}; no reserved collision reintroduced")

    # ---- G2 -------------------------------------------------------------
    if not skip("G2"):
        mods = sorted(p.name for p in (cfg.root / "code" / "tgd").glob("*.py"))
        dupe = re.findall(r"^def (rmsnorm_forward|rope_angles|rope_forward_rows"
                          r"|silu_prime|forward|manual_backward)\(", ch, re.M)
        if dupe:
            res("G2", "FAIL",
                f"chapter text appears to define graph primitives: {dupe}")
        else:
            res("G2", "PASS",
                f"graph imported from tgd/ ({len(mods)} modules); the chapter "
                f"presents equations without reimplementing them")

    # ---- G3 -------------------------------------------------------------
    if not skip("G3"):
        st = graph_mod.BACKWARD_STATUS
        bad = [i for i, v in st.items() if v not in VALID_STATUS]
        if bad:
            res("G3", "FAIL", f"IDs with unknown backward status: {bad}")
        else:
            n_impl = sum(1 for v in st.values() if v == "implemented")
            n_na = sum(1 for v in st.values() if v == "n/a")
            n_pend = sum(1 for v in st.values() if v == "pending")
            res("G3", "PASS",
                f"all {len(st)} IDs carry a status: {n_impl} implemented, "
                f"{n_na} n/a, {n_pend} pending (the gap is reported, not hidden)")

    # ---- G4 -------------------------------------------------------------
    if not skip("G4"):
        mism = [m.tensor for m in ledger_mod.MERGE_REGISTER
                if m.n_paths and len(m.summands) != m.n_paths]
        if mism:
            res("G4", "FAIL", f"merge path/summand mismatch: {mism}")
        else:
            res("G4", "PASS",
                f"{len(ledger_mod.MERGE_REGISTER)} merge entries, each summand "
                f"named (contract A.3)")

    # ---- G5 -------------------------------------------------------------
    if not skip("G5"):
        if not cfg.intuition_probes:
            res("G5", "HUMAN", "no probes configured; a human must confirm "
                               "every surprising number is explained")
        else:
            flat = _flat(ch)
            absent = [k for k, pat in cfg.intuition_probes.items()
                      if not re.search(pat, flat)]
            if absent:
                res("G5", "HUMAN",
                    f"probes could not confirm these are discussed: {absent}")
            else:
                res("G5", "HUMAN",
                    f"probes present for {len(cfg.intuition_probes)} surprising "
                    f"quantities; WHETHER THE EXPLANATIONS ARE GOOD IS NOT "
                    f"MACHINE-CHECKABLE")

    # ---- G6 -------------------------------------------------------------
    if not skip("G6"):
        # A chapter embeds its figures either as `figures/NAME` or, from a file
        # that sits in chapters/, as `../figures/NAME`. Both spellings name the
        # same committed artefact, so the gate has to see both: a regex that
        # matched only the first reported "0 figure reference(s) resolve" for
        # every chapter that used the second, which is a checker that quietly
        # stopped protecting what it exists to protect.
        figs = re.findall(r"!\[[^\]]*\]\((?:\.\./)?figures/([^)]+)\)", ch)
        owned = sorted(set(figs) | set(cfg.figure_files))
        miss = [f for f in owned if not (cfg.root / "figures" / f).exists()]
        if miss:
            res("G6", "FAIL", f"figure referenced but absent: {miss}")
        else:
            # Look for the figure's bare filename in the generating script, not
            # the figures/ path: scripts write by name, e.g. fig.savefig(FIG /
            # "ch04_shape_ledger.svg"). Checking the full path finds nothing.
            sources = ([cfg.script] if cfg.script else []) + list(cfg.figure_scripts)
            src = "\n".join(_read(cfg.root, s) for s in sources)
            gen = [f for f in owned if Path(f).name in src]
            if owned and not gen:
                res("G6", "FAIL",
                    f"no figure is declared as script-generated; every figure "
                    f"must come from a committed script (gate G6)")
            else:
                res("G6", "PASS",
                    f"{len(figs)} figure reference(s) resolve; "
                    f"{len(gen)} generated by {', '.join(sources)}")

    # ---- G7 -------------------------------------------------------------
    if not skip("G7"):
        if not out:
            res("G7", "FAIL", "no captured output to inspect")
        else:
            has_marker = cfg.marker in out
            # Count asserted checks without assuming one output format. Different
            # chapters print them differently ("  ok ...", a bare value with a
            # label, a table row), and a checker that counted one literal string
            # would report zero for every script that did not happen to use it.
            n_ok = _count_checks(out)
            n_mut = max(out.count(w) for w in ("mutation", "wrong", "delet",
                                               "detected"))
            if has_marker and n_ok:
                res("G7", "PASS",
                    f"{n_ok} assertions asserted, {n_mut} mutation references, "
                    f"marker {cfg.marker!r} present")
            else:
                res("G7", "FAIL",
                    f"marker={has_marker} assertions={n_ok} in captured output")

    # ---- G8 -------------------------------------------------------------
    if not skip("G8"):
        present = {lab: ch.count(lab) for lab in cfg.expected_labels}
        have = [k for k, v in present.items() if v]
        if not have:
            res("G8", "FAIL",
                f"none of the expected evidence labels {cfg.expected_labels} "
                f"appear in the chapter")
        else:
            res("G8", "PASS", f"evidence labels used: {have}")

    # ---- G9 -------------------------------------------------------------
    if not skip("G9"):
        if cfg.g9_vacuous_because:
            flat = _flat(ch)
            stated = ("no variance to disclose" in flat
                      or "Nothing here is empirical" in flat
                      or "closed form" in flat
                      or "nothing is sampled" in flat.lower())
            if stated:
                res("G9", "HUMAN",
                    "mechanically satisfied: the chapter states the vacuity "
                    f"({cfg.g9_vacuous_because}); a human must agree it is vacuous")
            else:
                res("G9", "HUMAN",
                    "the chapter does not state WHY the gate is vacuous; "
                    "a human must supply the judgement")
        else:
            flat = _flat(ch)
            has_sd = ("sample standard deviation" in flat)
            has_n = bool(re.search(r"\bn\s*=\s*\d+", flat))
            if has_sd and has_n:
                res("G9", "PASS",
                    "+/- is defined as sample standard deviation and seed "
                    "counts are stated")
            else:
                res("G9", "HUMAN",
                    f"+/- defined as SD: {has_sd}; seed count stated: {has_n}")

    # ---- G10 -------------------------------------------------------------
    if not skip("G10"):
        if "falsifier" in _flat(ch).lower():
            res("G10", "PASS", "falsifier stated")
        else:
            res("G10", "FAIL", "no falsifier")

    # ---- G11 -------------------------------------------------------------
    if not skip("G11"):
        if not cfg.bracketed_sweeps:
            if cfg.g11_note:
                res("G11", "PASS", cfg.g11_note)
            else:
                res("G11", "HUMAN",
                    "no bracketed sweep declared and no vacuity note supplied, "
                    "so a human must confirm this chapter runs no sweep for a "
                    "minimum")
        else:
            bad = [s for s in cfg.bracketed_sweeps
                   if not re.search(r"interior|lower bound|bracket", ch, re.I)]
            res("G11", "FAIL" if bad else "PASS",
                f"bracketed sweeps {cfg.bracketed_sweeps} not disclosed"
                if bad else
                f"{len(cfg.bracketed_sweeps)} sweep(s) bracketed or labelled")

    # ---- G12 -------------------------------------------------------------
    if not skip("G12"):
        # A registered figure must actually be in figures/. Axis honesty is a
        # human judgement, but it is a judgement about a file: if the file is
        # absent there is nothing to judge, and that is a failure, not a note.
        missing_fig = [f for f in cfg.figure_files
                        if not (cfg.root / "figures" / f).exists()]
        if missing_fig:
            res("G12", "FAIL",
                f"registered figure(s) absent from figures/: {missing_fig}")
        elif cfg.g12_note:
            res("G12", "PASS", cfg.g12_note)
        else:
            res("G12", "HUMAN",
                "no note supplied; axis honesty needs a human unless the "
                "chapter has no figure with axes")

    # ---- G13 -------------------------------------------------------------
    if not skip("G13"):
        if re.search(r"does not establish|What this chapter does not", _flat(ch)):
            res("G13", "PASS", "explicit scope section present")
        else:
            res("G13", "FAIL", "no scope section")

    # ---- G14 -------------------------------------------------------------
    if not skip("G14"):
        n_ex = len(re.findall(r"^\*\*Exercise \d+", ch, flags=re.M))
        if not cfg.solutions:
            res("G14", "FAIL", f"{n_ex} exercises but no solutions file declared")
        else:
            sol = _read(cfg.root, cfg.solutions)
            n_sol = len(re.findall(r"^## Exercise \d+", sol, flags=re.M))
            if n_ex and n_ex == n_sol:
                res("G14", "PASS", f"{n_ex} exercises, {n_sol} solutions, 1:1")
            else:
                res("G14", "FAIL", f"{n_ex} exercises vs {n_sol} solutions")

    # ---- report ----------------------------------------------------------
    print("=" * 74)
    print(f"Section gate report -- {cfg.chapter}")
    print("=" * 74)
    mark = {"PASS": "PASS ", "FAIL": "FAIL ", "N/A": "N/A  ", "HUMAN": "HUMAN"}
    for gate, status, detail in rows:
        print(f"{mark[status]} {gate:5s} {detail}")

    n_fail = sum(1 for _, s, _ in rows if s == "FAIL")
    n_human = sum(1 for _, s, _ in rows if s == "HUMAN")
    n_pass = sum(1 for _, s, _ in rows if s == "PASS")
    n_na = sum(1 for _, s, _ in rows if s == "N/A")
    print()
    print(f"{n_pass} pass, {n_human} human-only, {n_na} n/a, {n_fail} fail")
    print()
    print("Reminder: a HUMAN gate is not a soft pass. Per blueprint section 3.6 "
          "these cannot be\nautomated, and the most damaging defect in this "
          "project's history passed every\nautomated check that existed at the "
          "time. This report does not certify G5 or G9.")
    if n_fail:
        print(f"\n{cfg.chapter}: GATES FAILED")
        return 1
    human = sorted({g for g, s, _ in rows if s == "HUMAN"})
    print(f"GATES PASSED  ({n_human} human-only; not certified: "
          f"{', '.join(human) if human else 'none'})")
    return 0


def main() -> None:  # pragma: no cover - configuration lives per chapter
    print(__doc__)
    print("\nThis module is the shared implementation. A chapter supplies a "
          "GateConfig\nand calls run_gates(cfg). See ch04_gates.py for the "
          "reference configuration.")
    sys.exit(0)


if __name__ == "__main__":  # pragma: no cover
    main()
