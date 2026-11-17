"""Track ``skull``: the estimator on wave-simulated skull data, and calibration that varies
across the field. Experiment bodies E20 (how many unknowns represent a skull), E22 (the
estimator given models of rising order) and E23 (a calibration field fitted to pilots);
experiments/library.py picks ``BODIES`` up by itself.

The per-seed work is in experiments/skull_models.py (E20), skull_seed.py (E22) and
fieldcal_seed.py (E23). All three read their skulls through asterism.fullwave.tabulate, which
costs seconds per skull, so a run keeps a cache of solved tables: in the directory named by the
environment variable ASTERISM_FULLWAVE_CACHE if it is set (several runs then share one), else in
``<run>/tables``, removed when the run ends so that no result directory carries matrices. The
cache cannot change a number (tests/test_tabulate.py) and is therefore, like the worker count,
not part of a config's hash: it travels in the unhashed key ``_fullwave_cache``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from asterism.fullwave import tabulate as tb

from .registry import seeds as seed_list
from .skull_models import BARS

REFERENCE_TOL = 2e-2        # the brief: the solver's free-space field is forward.steering within this, per entry
MIDNODE_TOL = 1e-3          # the brief: the table's spline is the solver between nodes within this of the two-way matrix


def _cache(outdir) -> tuple:
    """(directory of solved tables, whether it is this run's own and goes when the run ends)."""
    shared = os.environ.get("ASTERISM_FULLWAVE_CACHE")
    return (shared, False) if shared else (str(Path(outdir) / "tables"), True)


def _workers(cfg: dict) -> int:
    return int(cfg.get("_workers", cfg["run"].get("n_workers", 1)))


def table_checks(cfg: dict) -> dict:
    """What the table is taken to be, measured at this config's operating point on its first seed
    and its base skull (the sweep left out): the solver's free-space field is the harness's
    steering, and between two nodes the table's cubic spline is the solver."""
    base = {k: v for k, v in cfg.items() if k != "sweep"}
    seed = seed_list(base)[0]
    cache = base.get("_fullwave_cache")
    r = tb.responses(base, seed, cache=cache)
    A = tb.steering(base, r.element_x_um, r.x_um, float(r.depths_um[0]))
    ref = float(np.max(np.abs(tb.reference_as_steering(base, r) - A) / np.abs(A)))
    mid = tb.midnode_error(base, seed, cache=cache)
    sk = base["fullwave"]["skull"]
    case = {"seed": int(seed), "kind": str(sk["kind"]), "thickness_mm": float(sk["thickness_mm"])}
    return {"reference_as_steering": {"measured": ref, "tolerance": REFERENCE_TOL, "passed": bool(ref <= REFERENCE_TOL), **case},
            "midnode_spline": {"measured": mid, "tolerance": MIDNODE_TOL, "passed": bool(mid <= MIDNODE_TOL), **case}}


def e20_skull_model_order(cfg, outdir: Path, rng) -> dict:
    """Sweep skull kind x thickness over seeds; per skull the two-way error of every model
    against its number of unknowns and the smallest model under each bar. Judges no claim and
    has no pass mark on the models: ``passed`` is that every cell ran and the table checks hold."""
    from experiments.sweep import run_sweep

    cache, own = _cache(outdir)
    cfg = {**cfg, "_fullwave_cache": cache}
    try:
        sweep = run_sweep(cfg, outdir, n_workers=_workers(cfg), body="experiments.skull_models")
        cells = [{"cell": c["cell"], "hash": c["hash"], **c["summary"]} for c in sweep["cells"]]
        checks = table_checks(cfg)
    finally:
        if own:
            shutil.rmtree(cache, ignore_errors=True)
    return {"passed": bool(cells) and all(c["passed"] for c in checks.values()),
            "bars": list(BARS), "cells": cells, "checks": checks,
            "claims": {}, "supports": [], "refutes": [], "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


BODIES = {"E20": e20_skull_model_order}
