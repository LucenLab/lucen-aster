"""Seal a P08 rehearsal: a nonce held outside the repository, and the seed it gives with a commit.

Before the freeze commit:   python tools/seal.py --nonce PATH
    creates PATH with 32 bytes of os.urandom if it does not exist, and prints only the SHA-256 of
    those bytes (to be committed with the freeze). Run again, it prints the same hash.
After the freeze commit:    python tools/seal.py --nonce PATH --commit HASH
    prints the generator's seed, SHA-256(nonce bytes || the commit hash as ASCII), in hex.

The nonce is never printed and never written anywhere but PATH, which must lie outside every git
work tree (no ancestor holds ``.git``) and outside the tree that holds this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

NONCE_BYTES = 32


def _refuse(msg: str) -> None:
    print(f"seal: {msg}", file=sys.stderr)
    sys.exit(2)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nonce", required=True, help="path of the nonce, outside the repository")
    p.add_argument("--commit", help="full hash of the freeze commit (40 or 64 hex digits)")
    args = p.parse_args(argv)
    path = Path(args.nonce).resolve()
    here = Path(__file__).resolve().parents[1]
    if here == path or here in path.parents or any((d / ".git").exists() for d in path.parents):
        _refuse(f"{args.nonce} is inside a repository; the nonce is kept outside it")
    if args.commit is not None:
        commit = args.commit.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            _refuse("--commit takes the full hexadecimal hash of the freeze commit")
        if not path.is_file():
            _refuse(f"no nonce at {args.nonce}: it is made, and its hash committed, before the freeze")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(os.urandom(NONCE_BYTES))
    nonce = path.read_bytes()
    if len(nonce) != NONCE_BYTES:
        _refuse(f"{args.nonce} does not hold {NONCE_BYTES} bytes")
    if args.commit is None:
        print(hashlib.sha256(nonce).hexdigest())
    else:
        print(hashlib.sha256(nonce + commit.encode("ascii")).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
