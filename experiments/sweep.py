"""Parallel sweep driver: expands ``sweep:`` into cells, checkpointed, resumable.

Each cell is a full config (the base with one value per swept key) and gets
its own hash under <run>/cells/<cell-hash>/, so a partially completed sweep
resumes by skipping cells whose metrics.json exists. The pool runs one task
per (cell, seed), so the wall time of a sweep is set by its slowest seed, not
by its slowest cell; the parent writes a cell's directory once all of its
seeds are back, always in seed order: config.yaml and raw.npz first and
metrics.json LAST via os.replace, so a half-written cell is never mistaken
for a finished one. Cells never overwrite (invariant 10).

Determinism (invariant 9): every seed draws from its own default_rng(seed)
inside the worker, a cell is assembled in the fixed seed order and results
are gathered from disk in the fixed cell order, and BLAS threads are pinned
to one per worker before the pool starts -- multi-threaded reduction order is
the real threat to bitwise reproducibility. The pool uses the spawn start
method on every platform: a forked worker inherits the parent's already
initialised BLAS thread pool, so the pin would not reach it on Linux.
Parallelism therefore cannot change a result, which is why run.n_workers is
excluded from the config hash (registry.py).
"""

from __future__ import annotations

import copy
import itertools
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

BLAS_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def expand(spec: dict) -> list:
    """{"a.b": [1, 2], "c": {"start": 0, "stop": 1, "step": 0.5}} -> list of {key: value} cells."""
    axes = []
    for key, vals in spec.items():
        if isinstance(vals, dict):
            vals = np.arange(vals["start"], vals["stop"] + vals["step"] / 2, vals["step"]).tolist()
        axes.append([(key, v) for v in vals])
    return [dict(cell) for cell in itertools.product(*axes)]


def set_path(cfg: dict, dotted: str, value) -> dict:
    d = cfg
    *head, last = dotted.split(".")
    for k in head:
        d = d.setdefault(k, {})
    d[last] = value
    return cfg


def cells_of(cfg: dict) -> list:
    """[(cell, cell_cfg)] with the swept values applied; ``_cell`` is bookkeeping (unhashed)."""
    base = {k: v for k, v in cfg.items() if k != "sweep"}
    out = []
    for cell in expand(cfg.get("sweep", {})):
        cc = copy.deepcopy(base)
        for k, v in cell.items():
            set_path(cc, k, copy.deepcopy(v))
        cc["_cell"] = cell
        out.append((cell, cc))
    return out


def pin_blas_threads() -> None:
    for k in BLAS_ENV:
        os.environ[k] = "1"


def run_seed_task(cell_cfg: dict, seed: int, body: str = "experiments.ladder") -> tuple:
    """(record, arrays) for one seed of one cell. Top-level so the pool can pickle it.
    ``body`` names the module providing ``run_seed(cfg, seed)`` and ``summarise(records)``."""
    import importlib

    return importlib.import_module(body).run_seed(cell_cfg, seed)


def write_cell(cell_cfg: dict, cell_dir: str, results: list, body: str = "experiments.ladder") -> dict:
    """Write one cell's directory from its per-seed ``(record, arrays)``, given in seed order."""
    import importlib

    from experiments.registry import _hashable, seeds

    summarise = importlib.import_module(body).summarise
    d = Path(cell_dir)
    d.mkdir(parents=True, exist_ok=True)
    records, raw = [], {}
    for s, (rec, arrays) in zip(seeds(cell_cfg), results, strict=True):
        records.append(rec)
        for k, v in arrays.items():
            raw[f"seed{s}_{k}"] = v
    (d / "config.yaml").write_text(yaml.safe_dump(_hashable(cell_cfg), sort_keys=True), encoding="utf-8")
    np.savez(d / "raw.npz", **raw)
    metrics = {"cell": cell_cfg.get("_cell", {}), "summary": summarise(records), "records": records}
    tmp = d / "metrics.json.tmp"
    tmp.write_text(json.dumps(metrics, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, d / "metrics.json")
    return metrics["summary"]


def run_cell(cell_cfg: dict, cell_dir: str, body: str = "experiments.ladder") -> dict:
    """Run every seed of one cell in this process and write its directory."""
    from experiments.registry import seeds

    return write_cell(cell_cfg, cell_dir, [run_seed_task(cell_cfg, s, body) for s in seeds(cell_cfg)], body)


def run_sweep(cfg: dict, outdir, n_workers: int = 1, body: str = "experiments.ladder") -> dict:
    from experiments.registry import config_hash, seeds

    outdir = Path(outdir)
    cells_dir = outdir / "cells"
    cells = [(cell, cc, cells_dir / config_hash(cc)) for cell, cc in cells_of(cfg)]
    todo = [(cc, d) for _, cc, d in cells if not (d / "metrics.json").exists()]
    tasks = [(i, s) for i, (cc, _) in enumerate(todo) for s in seeds(cc)]
    pin_blas_threads()                     # before the pool: spawned workers inherit the environment
    if n_workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context("spawn")      # not fork: see the module docstring
        with ProcessPoolExecutor(max_workers=min(int(n_workers), len(tasks)), mp_context=ctx) as ex:
            futures = {ex.submit(run_seed_task, todo[i][0], s, body): (i, s) for i, s in tasks}
            done: dict = {i: {} for i in range(len(todo))}
            for f in as_completed(futures):
                i, s = futures[f]
                done[i][s] = f.result()    # re-raise worker exceptions here
                cc, d = todo[i]
                if len(done[i]) == len(seeds(cc)):      # the cell is complete: checkpoint it now
                    write_cell(cc, str(d), [done[i][k] for k in seeds(cc)], body)
                    del done[i]
    else:
        for cc, d in todo:
            run_cell(cc, str(d), body)
    out = []
    for cell, cc, d in cells:
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        out.append({"cell": cell, "hash": d.name, "summary": m["summary"], "records": m["records"]})
    return {"swept": list(cfg.get("sweep", {}).keys()), "n_cells": len(cells), "n_resumed": len(cells) - len(todo),
            "n_workers": int(n_workers), "blas_threads": 1, "cells": out}
