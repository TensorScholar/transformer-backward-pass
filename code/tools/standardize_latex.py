"""LaTeX house-style conversion for Chapters 2-5.

Converts the older delimiters to the publication style adopted for Chapter 6:

    \\( ... \\)   ->  $ ... $
    \\[ ... \\]   ->  $$ ... $$

Chapter 6 is already in the target style and is deliberately not touched.

THE TRAP THIS SCRIPT EXISTS TO AVOID
-------------------------------------
A display-math delimiter `\\[` and a LaTeX row-break spacing command `\\\\[4pt]`
are the *same three characters followed by a bracket* at different offsets:

    \\[4pt]        is a line break inside an equation
    \\[           is an opening display delimiter

A naive string replacement of `\\[` -> `$$` silently rewrites every row break
into `$$4pt]`, which destroys the equation and does not raise. Two chapters in
this package contain `\\\\[Npt]` row breaks (Ch02 one, Ch05 one), so the naive
version would have corrupted real content while reporting success.

The fix: protect `\\\\[` before substituting, and restore afterwards. The script
verifies, and refuses to write unless:
  * inline delimiters are balanced before and after
  * display delimiters are balanced before and after, counted with row breaks
    excluded
  * the row-break count is unchanged
  * the target file contained no bare `$` beforehand (so nothing can be
    double-escaped)
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # <root>
CHAPTERS = ROOT / "chapters"
SOLUTIONS = CHAPTERS / "solutions"

# Row-break spacing: \\[4pt], \\[2pt], \\[1ex], \\[6pt] and friends.
ROWBREAK = re.compile(r"\\\\\[[0-9]+(?:pt|ex|em)\]")
SENTINEL = "\x00ROWBREAK\x00"


def census(s: str) -> dict[str, int]:
    t = ROWBREAK.sub("", s)
    return {
        "inline_open": t.count(r"\("),
        "inline_close": t.count(r"\)"),
        "display_open": t.count(r"\["),
        "display_close": t.count(r"\]"),
        "dollars": t.count("$"),
        "rowbreaks": len(ROWBREAK.findall(s)),
    }


def convert(text: str) -> str:
    # 1. hide row breaks, remembering exactly what was hidden
    held: list[str] = []

    def _hide(m: re.Match) -> str:
        held.append(m.group(0))
        return f"\x00{len(held) - 1}\x00"

    text = ROWBREAK.sub(_hide, text)
    # 2. display delimiters first (they contain no backslash-paren sequences)
    text = text.replace(r"\[", "$$").replace(r"\]", "$$")
    # 3. inline delimiters
    text = text.replace(r"\(", "$").replace(r"\)", "$")
    # 4. restore row breaks VERBATIM. Restoring a bare "\\[" instead of the
    #    original "\\[4pt]" silently discards the spacing, which changes the
    #    rendered equation without changing any delimiter count.
    for i, original in enumerate(held):
        text = text.replace(f"\x00{i}\x00", original)
    return text


def main() -> int:
    # Every chapter and solution document, except the reverse-pass chapter,
    # which is already in the target style and is left alone.
    # Every chapter and solution document except the two already authored in the
    # target style, which are left alone.
    ALREADY = {"01_INTRODUCTION_AND_CANONICAL_FORWARD_v1.0.md",
               "02_MATRIX_VJP_BRIDGE_v1.0.md",
               "03_FROM_SCALARS_TO_TENSORS_v1.0.md",
               "04_CANONICAL_GRAPH_v1.0.md",
               "05_RESIDUAL_CONTRACT_v1.0.md",
               "06_THE_REVERSE_PASS_v1.0.md", "07_TRAINING_DYNAMICS_v1.0.md",
               "08_THE_OPTIMIZER_v1.0.md", "09_SCALED_GENERATION_v1.0.md",
               "10_PRECISION_AND_NUMERICS_v1.0.md",
               "11_GPU_EXECUTION_v1.0.md",
               "12_GROUPED_QUERY_ATTENTION_v1.0.md",
               "13_ROPE_AND_SCALING_v1.0.md",
               "14_QUANTIZATION_v1.0.md",
               "15_PEFT_LORA_v1.0.md",
               "16_MOE_ROUTING_v1.0.md",
               "17_FINAL_SYNTHESIS_v1.0.md"}
    targets = sorted(p for p in CHAPTERS.glob("*.md")
                     if p.name not in ALREADY)
    targets += sorted(p for p in SOLUTIONS.glob("*.md")
                      if p.name not in ALREADY)
    if not targets:
        print("no target files found", file=sys.stderr)
        return 1

    print(f"targets: {len(targets)}\n")
    hdr = f"{'file':<46} {'inline':>9} {'display':>8} {'rowbrk':>7} {'$':>5}"
    print(hdr)
    print("-" * len(hdr))

    failures: list[str] = []
    for p in targets:
        before = p.read_text()
        cb = census(before)

        already = (cb["inline_open"] == 0 and cb["display_open"] == 0
                   and cb["inline_close"] == 0 and cb["display_close"] == 0)
        if already:
            print(f"  {p.name:<44} {'--':>9} {'--':>8} {cb['rowbreaks']:>7} "
                  f"{cb['dollars']:>5}   already compliant, skipped")
            continue
        if cb["dollars"]:
            failures.append(f"{p.name}: has {cb['dollars']} bare $ alongside "
                            f"{cb['inline_open']} old inline delimiters - "
                            f"refusing to guess which is which")
            continue
        if cb["inline_open"] != cb["inline_close"]:
            failures.append(f"{p.name}: inline unbalanced before conversion")
            continue
        if cb["display_open"] != cb["display_close"]:
            failures.append(f"{p.name}: display unbalanced before conversion")
            continue

        after = convert(before)
        ca = census(after)

        # verify
        if ca["inline_open"] != 0 or ca["inline_close"] != 0:
            failures.append(f"{p.name}: inline delimiters survive conversion")
            continue
        if ca["display_open"] != 0 or ca["display_close"] != 0:
            failures.append(f"{p.name}: display delimiters survive conversion")
            continue
        # A display delimiter becomes "$$" -- TWO dollars -- so a display block
        # contributes four, while an inline span contributes two. Getting this
        # wrong made the checker reject correct output on six of eight files.
        expect_dollars = 2 * cb["inline_open"] + 4 * cb["display_open"]
        if ca["dollars"] != expect_dollars:
            failures.append(f"{p.name}: dollar count {ca['dollars']} != "
                            f"expected {expect_dollars}")
            continue
        if ca["rowbreaks"] != cb["rowbreaks"]:
            failures.append(f"{p.name}: row breaks lost "
                            f"({cb['rowbreaks']} -> {ca['rowbreaks']})")
            continue
        # and the row-break SPACING must survive verbatim, not merely the count
        if ROWBREAK.findall(before) != ROWBREAK.findall(after):
            failures.append(f"{p.name}: row-break spacing altered")
            continue

        p.write_text(after)
        print(f"  {p.name:<44} {cb['inline_open']:>4}->{ca['inline_open']:<4}"
              f" {cb['display_open']:>3}->{ca['display_open']:<4}"
              f" {cb['rowbreaks']:>7} {ca['dollars']:>5}")

    print()
    if failures:
        print("ABORTED - nothing unsafe was written for these files:")
        for f in failures:
            print(f"  {f}")
        return 1
    print("all files converted; delimiters balanced, row breaks preserved")
    return 0


if __name__ == "__main__":
    sys.exit(main())