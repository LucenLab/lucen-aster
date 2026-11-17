"""Config hash -> output directory; refuses silent overwrite (invariant 10).

The hash is over the RESOLVED config (base + every ``extends`` diff, all
defaults filled), the seed list, and the package version -- so a tuned run
is visibly a different run, and a code change is a different run.
results/<hash>/ is write-once: :func:`allocate` raises if it exists. There
is no --force flag on purpose. If you need to re-run, change something.

Top-level keys beginning with ``_`` are bookkeeping (source path) and are excluded
from the hash; a nested key of that form is hashed like any other.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import yaml

import asterism


class ResultExists(FileExistsError):
    """results/<hash>/ already exists. Write-once means write once."""


def _deep_merge(base: dict, diff: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in diff.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_config(path: str | Path) -> dict:
    """Load ``path``, recursively apply ``extends`` (relative to the file), deep-merge.

    One key is not merged: a child's ``sweep:`` block REPLACES its parent's. Sweep axes are
    not inherited -- a child that names three axes runs three, not those plus the parent's
    (E2_harmonic over E2_calibration was 216 cells for an intended 12)."""
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent is not None:
        base = resolve_config(path.parent / parent)
        if "sweep" in cfg:
            base.pop("sweep", None)
        cfg = _deep_merge(base, cfg)
    cfg["_source"] = str(path)
    conv = cfg.get("db_convention")
    if conv is not None and conv != asterism.units.DB_CONVENTION:
        raise ValueError(f"{path}: db_convention {conv!r} != asterism.units.DB_CONVENTION")
    return cfg


def seeds(cfg: dict) -> list:
    run = cfg.get("run", {})
    base, n = int(run.get("seed_base", 0)), int(run.get("seeds", 1))
    return list(range(base, base + n))


UNHASHED_RUN_KEYS = ("n_workers",)   # parallelism cannot change a result (sweep.py), so it must not change a hash


def _hashable(cfg: dict) -> dict:
    out = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    if isinstance(out.get("run"), dict):
        out["run"] = {k: v for k, v in out["run"].items() if k not in UNHASHED_RUN_KEYS}
    return out


def config_hash(cfg: dict) -> str:
    payload = {"config": _hashable(cfg), "seeds": seeds(cfg), "asterism": asterism.__version__}
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def _git_line() -> str:
    """Commit SHA (+dirty) or an explicit statement that there is no provenance.

    Dirty means the code or configs differ from the commit. results/ is excluded: the run's
    own directory exists, untracked, by the time this is called, so counting it marked every
    run dirty, including one started from a clean tree."""
    try:
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", ":(top)", ":(top,exclude)results"],
                                        text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "git unavailable"
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        sha = "UNBORN (no commits yet -- this run has no code provenance)"
    return f"git {sha}{' (dirty)' if dirty else ''}"


def env_dump() -> str:
    lines = [f"python {sys.version.split()[0]} {platform.platform()}", f"asterism {asterism.__version__}"]
    for mod in ("numpy", "scipy", "pint", "yaml"):
        try:
            m = __import__(mod)
            lines.append(f"{mod} {getattr(m, '__version__', '?')}")
        except ImportError:
            lines.append(f"{mod} missing")
    lines.append(_git_line())
    lines.append("blas_threads " + ",".join(f"{k}={os.environ.get(k, 'unset')}" for k in
                                           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")))
    lines.append(f"affinity {os.environ.get('ASTERISM_AFFINITY', 'unset')}")
    return "\n".join(lines) + "\n"


def result_dir(cfg: dict, root: str | Path = "results") -> Path:
    return Path(root) / config_hash(cfg)


def allocate(cfg: dict, root: str | Path = "results") -> Path:
    """Create results/<hash>/ with config.yaml, seeds.json, env.txt. Raises if it exists."""
    d = result_dir(cfg, root)
    if d.exists():
        raise ResultExists(f"{d} exists; results are write-once (invariant 10). Change the config.")
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(_hashable(cfg), sort_keys=True), encoding="utf-8")
    (d / "seeds.json").write_text(json.dumps(seeds(cfg)), encoding="utf-8")
    (d / "env.txt").write_text(env_dump(), encoding="utf-8")
    (d / "figures").mkdir()
    return d
