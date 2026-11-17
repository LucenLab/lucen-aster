"""Single entry point.

    python experiments/run.py configs/experiments/E1_psf_metrology.yaml
    python experiments/run.py configs/experiments/E3_depth_vs_snr.yaml --sweep

Resolves the config, checks the hash is unclaimed, runs the experiment into
a staging directory, then moves it to results/<hash>/ -- so a run that dies
or is not built yet leaves no half-written hash behind. Exit codes: 0 ran
(pass or fail -- a failed pass condition is a result), 2 not built yet,
3 hash already exists.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

# One BLAS thread, set before numpy is first imported: an already-loaded BLAS ignores these,
# and a run in this process (--workers 1, a non-sweep experiment) must give the same bytes
# as a pooled one (invariant 9). sweep.pin_blas_threads repeats it for the pool's workers.
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np                                                 # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asterism import NotBuiltYet                                   # noqa: E402
from asterism.report.claims import READINGS                        # noqa: E402
from experiments.library import EXPERIMENTS                        # noqa: E402
from experiments.registry import (allocate, config_hash,  # noqa: E402
                                  resolve_config, result_dir, seeds)


def pin_cpus(spec: str) -> None:
    """Restrict this process (and, by inheritance, its pool workers) to the given CPUs."""
    cpus = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)
    else:
        import ctypes
        mask = sum(1 << c for c in cpus)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = ctypes.c_int
        if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask):
            raise OSError(f"SetProcessAffinityMask failed (error {ctypes.get_last_error() or k32.GetLastError()})")
    os.environ["ASTERISM_AFFINITY"] = spec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--root", default=str(ROOT / "results"))
    ap.add_argument("--sweep", action="store_true",
                    help="(kept for compatibility) experiments with a sweep: block run it themselves")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel sweep cells (default run.n_workers); never changes a result or a hash")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved config and hash only")
    ap.add_argument("--affinity", default=None,
                    help="pin this process and every worker to these logical CPUs, e.g. 0-7 or 0,2,4,6 "
                         "(hybrid CPUs: keep sweeps on the performance cores); recorded in env.txt")
    a = ap.parse_args(argv)
    if a.affinity:
        pin_cpus(a.affinity)

    cfg = resolve_config(a.config)
    reading = cfg.get("reading")                 # docs/ASSUMPTIONS.md: the model the run is judged under
    if reading is not None and reading not in READINGS:
        print(f"unknown reading {reading!r}; known: {READINGS}", file=sys.stderr)
        return 1
    cfg["_workers"] = int(a.workers) if a.workers else int(cfg.get("run", {}).get("n_workers", 1))
    h = config_hash(cfg)
    if a.dry_run:
        print(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, indent=2, default=str))
        print(f"hash {h}")
        return 0

    final = result_dir(cfg, a.root)
    if final.exists():
        print(f"refusing: {final} exists (invariant 10)", file=sys.stderr)
        return 3

    # A staging directory from an interrupted sweep is kept: finished cells resume.
    staging = Path(a.root) / f".staging-{h}"
    if staging.exists() and "sweep" not in cfg:
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    exp = cfg.get("experiment")
    if exp not in EXPERIMENTS:
        print(f"unknown experiment {exp!r}; known: {sorted(EXPERIMENTS)}", file=sys.stderr)
        shutil.rmtree(staging)
        return 1

    rng = np.random.default_rng(seeds(cfg))
    try:
        metrics = EXPERIMENTS[exp](cfg, staging, rng)
    except NotBuiltYet as e:
        print(f"{exp}: {e}", file=sys.stderr)
        shutil.rmtree(staging)
        return 2

    metrics.setdefault("experiment", exp)
    metrics.setdefault("name", cfg.get("name"))
    metrics.setdefault("hash", h)
    if reading is not None:                      # only a config that names a reading tags its metrics
        metrics.setdefault("reading", str(reading))
    (staging / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

    d = allocate(cfg, root=a.root)              # writes config.yaml, seeds.json, env.txt
    for p in staging.iterdir():
        shutil.move(str(p), str(d / p.name))
    staging.rmdir()
    print(f"{exp} {cfg.get('name')} -> {d}  passed={metrics.get('passed')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
