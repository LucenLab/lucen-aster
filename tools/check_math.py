"""Check how the Markdown documents write mathematics (GitHub's LaTeX support).

House rule: inline math is $`...`$, display math is a fenced ```math block, and no math appears in
a heading. The check reports, per file and line:

- errors (exit 1): a `$` that is not part of $`...`$ outside code; unbalanced $` and `$ on a line;
  math in a heading; a `|` inside inline math on a table row (it would split the cell);
- warnings (with --strict, exit 1): Unicode mathematical symbols left in running text outside
  math, code, headings, link text and image alt text, which usually mark an unconverted expression.

    python tools/check_math.py [--strict] [files...]     # default: every tracked Markdown file

Frozen records (the sealed P08 documents, everything under results/) are skipped.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ("results/", "docs/protocols/P08_seal.md", "docs/protocols/P08_blind_rehearsal.md",
          "docs/protocols/P08_generator_brief.md", "docs/protocols/P08_reveal/")
INLINE = re.compile(r"\$`.*?`\$")
CODE = re.compile(r"(`+)(?!\$).*?\1")
LINKTEXT = re.compile(r"!?\[[^\]]*\](\([^)]*\))?")
# Greek letters (not the micro sign of µm), roots, norms, super- and subscript digits, relations
SYMBOLS = re.compile("[Α-Ωα-ωϑϕϵℓ√‖²³"
                     "⁰-₟≤≥±∂∝⊥∞∑∫≈→]")


def tracked() -> list:
    out = subprocess.run(["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for p in out.splitlines() if p and not p.startswith(FROZEN) and (ROOT / p).exists()]


def check(path: str) -> tuple:
    errors, warnings = [], []
    fence = None
    for n, line in enumerate((ROOT / path).read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            fence = None if fence else stripped[:3]
            continue
        if fence or line.startswith("    ") and not stripped.startswith(("-", "*", "|")) and not re.match(r"\s*\d+\.", line):
            continue                                                 # inside a code or math block
        if line.count("$`") != line.count("`$"):
            errors.append((n, "unbalanced $` and `$"))
        if line.lstrip().startswith("#") and "$`" in line:
            errors.append((n, "math in a heading"))
        if stripped.startswith("|") and any("|" in m[2:-2] for m in INLINE.findall(line)):
            errors.append((n, "a | inside inline math on a table row; use \\lvert, \\rvert, \\lVert, \\rVert or \\mid"))
        rest = INLINE.sub(" ", line)
        rest = CODE.sub(" ", rest)
        if "$" in rest.replace("<span>$</span>", ""):
            errors.append((n, "a $ outside $`...`$: write inline math as $`...`$, a literal dollar as <span>$</span>"))
        if line.lstrip().startswith("#"):
            continue
        rest = LINKTEXT.sub(" ", rest)
        rest = re.sub("m[²³]", "m", rest)                    # units: cm², mm³
        found = sorted(set(SYMBOLS.findall(rest)))
        if found:
            warnings.append((n, "symbols outside math: " + " ".join(found)))
    return errors, warnings


def main(argv: list) -> int:
    strict = "--strict" in argv
    files = [a for a in argv if not a.startswith("--")] or tracked()
    failed = False
    for path in files:
        errors, warnings = check(path)
        for n, msg in errors:
            print(f"{path}:{n}: error: {msg}")
        for n, msg in warnings:
            print(f"{path}:{n}: warning: {msg}")
        failed |= bool(errors) or (strict and bool(warnings))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")    # Greek letters on any console
    sys.exit(main(sys.argv[1:]))
