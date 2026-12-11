"""Generate a SHA-256 manifest for the public companion artifacts.

The manifest excludes itself and transient files.  Its default output is
``code/SHA256SUMS_v1.2.txt`` inside the public repository.  Pass
``--output PATH`` to write elsewhere.

Usage:  python code/tools/build_manifest_v1_2.py
Verify:  shasum -a 256 -c code/SHA256SUMS_v1.2.txt
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_NAME = "SHA256SUMS_v1.2.txt"
PUBLIC_DIRS = (".github", "code", "figures")
PUBLIC_FILES = ("CITATION.cff", "LICENSE", "README.md", "requirements.txt")
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
SKIP_NAMES = {MANIFEST_NAME, "COMPUTE_LOG_v1.2.txt", ".DS_Store"}
SKIP_SUFFIX = {".pyc", ".pyo"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root: Path) -> list[Path]:
    """Collect only artifacts that belong to the public companion layout."""
    candidates: list[Path] = []
    for rel in PUBLIC_DIRS:
        base = root / rel
        if base.exists():
            candidates.extend(p for p in base.rglob("*") if p.is_file())
    for name in PUBLIC_FILES:
        path = root / name
        if path.is_file():
            candidates.append(path)

    files: list[Path] = []
    for path in sorted(set(candidates)):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIX:
            continue
        files.append(path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "code" / MANIFEST_NAME,
        help="manifest destination (default: code/SHA256SUMS_v1.2.txt)",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.name == MANIFEST_NAME:
        output = output.parent / MANIFEST_NAME

    files = [path for path in collect(ROOT) if path.resolve() != output]
    lines = [
        "# SHA-256 manifest for the public companion repository",
        f"# files: {len(files)}",
        "# verify with: shasum -a 256 -c code/SHA256SUMS_v1.2.txt",
        f"# {MANIFEST_NAME} excludes itself by construction",
    ]
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f"{sha256(path)}  ./{rel}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    try:
        shown = output.relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(output)
    print(f"wrote {shown} ({len(files)} entries, self-excluded)")


if __name__ == "__main__":
    main()
