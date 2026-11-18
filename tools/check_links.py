"""Check the relative links of every tracked Markdown file: each [text](target) and
![alt](target) whose target is a path in the repository must exist, and an anchor (#section) must
name a heading of the Markdown file it points into (GitHub's heading slugs).

    python tools/check_links.py            # exit 1 if a link is broken

Frozen records (the sealed P08 documents, everything under results/) are reported but do not
fail the check: they describe the repository as it was when they were written.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ("results/", "docs/protocols/P08_seal.md", "docs/protocols/P08_blind_rehearsal.md",
          "docs/protocols/P08_generator_brief.md", "docs/protocols/P08_reveal/")
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def tracked_markdown() -> list:
    out = subprocess.run(["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line and (ROOT / line).exists()]   # skip tracked files deleted locally


def slugs(md: Path) -> set:
    """The anchors GitHub gives the headings of ``md``: markup dropped, lower case, punctuation
    other than '-' and '_' removed, spaces to hyphens; repeats get -1, -2, ..."""
    text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)
    seen, out = {}, set()
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", text, flags=re.M):
        s = re.sub(r"[^\w\- ]", "", heading.replace("`", "").replace("*", "").strip().lower()).replace(" ", "-")
        n = seen.get(s, 0)
        out.add(s if n == 0 else f"{s}-{n}")
        seen[s] = n + 1
    return out


def broken(path: str) -> list:
    text = (ROOT / path).read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.S)                  # links inside code blocks are examples
    bad = []
    for target in LINK.findall(text):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target):
            continue                                                 # a URL or a mail address
        file_part, _, anchor = target.partition("#")
        dest = (ROOT / path).parent.joinpath(file_part).resolve() if file_part else (ROOT / path)
        if not dest.exists():
            bad.append(target)
        elif anchor and dest.suffix == ".md" and anchor not in slugs(dest):
            bad.append(target)
    return bad


def main() -> int:
    failed = False
    for path in tracked_markdown():
        bad = broken(path)
        if not bad:
            continue
        frozen = path.startswith(FROZEN)
        failed |= not frozen
        for target in bad:
            print(f"{'frozen ' if frozen else ''}{path}: {target}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")    # Greek letters on any console
    sys.exit(main())
