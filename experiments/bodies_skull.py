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


def _fits(cfg: dict, outdir: Path) -> dict:
    """Fit every model once per skull and seed before an estimator sweep asks for them cell by
    cell: E20's body over the skull axes alone, written to ``<run>/models`` (it is E20 on this
    run's skulls and seeds, and says what the models the estimator was given could represent)."""
    from experiments.sweep import run_sweep

    axes = {k: v for k, v in cfg.get("sweep", {}).items() if k.startswith("fullwave.") and k != "fullwave.model"}
    return run_sweep({**cfg, "sweep": axes}, Path(outdir) / "models", n_workers=_workers(cfg), body="experiments.skull_models")


def e22_fullwave_estimator(cfg, outdir: Path, rng) -> dict:
    """The estimator on wave-simulated skull data, given the models of E20 as its operator
    (experiments/skull_seed.py). Two statements were fixed before any run:

    m5_lone                  with the table itself as the model, a lone source's rms error over
                             its bound is within 1.10 and no false feature appears. Judged on the
                             lone-source cells pooled (one source, model M5, every skull, null
                             and SNR): sixteen seeds give an rms to 18 %, the pool to a few.
    below_m5_modelled_null   every modelled-null cell with a model below M5 is expected to fail
                             at 8 nm clutter. A cell fails if it does not hold against the cell
                             with the true table on the same data (skull_seed.holds: depth within
                             0.5 level, at most 0.2 more false features per seed).

    ``passed`` is the first; the second is reported with its exceptions. Judges no claim."""
    from experiments.skull_seed import FALSE_MARGIN, LONE_RMS_OVER_CRB, holds, lone_config
    from experiments.sweep import run_sweep

    cache, own = _cache(outdir)
    cfg = {**cfg, "_fullwave_cache": cache}
    try:
        fits = _fits(cfg, outdir)
        ladder = run_sweep(cfg, Path(outdir) / "ladder", n_workers=_workers(cfg), body="experiments.skull_seed")
        lone = run_sweep(lone_config(cfg), Path(outdir) / "lone", n_workers=_workers(cfg), body="experiments.skull_seed")
    finally:
        if own:
            shutil.rmtree(cache, ignore_errors=True)
    cells = [{"axes": c["cell"], "hash": c["hash"], **c["summary"]} for c in ladder["cells"]]
    lone_cells = [{"axes": c["cell"], "hash": c["hash"], **c["summary"]} for c in lone["cells"]]

    z = np.array([v for c in lone_cells for v in c["level0_error_over_crb"]], dtype=float)
    lone_false = float(sum(c["false_features_per_seed"] * c["n_seeds"] for c in lone_cells))
    located = float(np.mean([c["level0_located_fraction"] for c in lone_cells])) if lone_cells else float("nan")
    rms = float(np.sqrt(np.mean(z**2))) if z.size else float("nan")
    worst = float(np.nanmax([c["level0_rms_error_over_crb"] for c in lone_cells])) if lone_cells else float("nan")
    m5_lone = {"rms_error_over_crb": rms, "bound": LONE_RMS_OVER_CRB, "n": int(z.size), "located_fraction": located,
               "false_features": lone_false, "worst_cell_rms_over_crb": worst,
               "passed": bool(z.size and rms <= LONE_RMS_OVER_CRB and lone_false == 0 and located == 1.0)}

    def key(c: dict) -> tuple:
        return (c["kind"], c["thickness_mm"], c["rho_agg_db"])

    truth = {key(c): c for c in cells if c["model"] == "M5" and c["null"] == "truth"}
    for c in cells:
        ref = truth.get(key(c))
        c["holds"] = None if ref is None else holds(c, ref)
    below = [c for c in cells if c["model"] != "M5" and c["null"] == "model" and c["holds"] is not None]
    not_failed = [{"kind": c["kind"], "thickness_mm": c["thickness_mm"], "model": c["model"], "rho_agg_db": c["rho_agg_db"],
                   "ell_realised_mean": c["ell_realised_mean"], "false_features_per_seed": c["false_features_per_seed"]}
                  for c in below if c["holds"]]
    marks = {"m5_lone": m5_lone,
             "below_m5_modelled_null": {"n_cells": len(below), "n_failed": len(below) - len(not_failed), "not_failed": not_failed,
                                        "every_cell_failed": bool(below) and not not_failed, "false_margin": FALSE_MARGIN}}
    return {"passed": bool(cells) and m5_lone["passed"], "marks": marks, "cells": cells, "lone": lone_cells,
            "models": [{"cell": c["cell"], "hash": c["hash"], **c["summary"]} for c in fits["cells"]],
            "not_done": ["range gates of 4 and 16 us on two skulls (the brief: if time allows): the gated matrix needs the "
                         "transfer table at some thirty frequencies per skull (asterism.fullwave.broadband); not built here"],
            "claims": {}, "supports": [], "refutes": [], "violation_allowed": False,
            "sweep": {k: v for k, v in ladder.items() if k != "cells"}}


BODIES = {"E20": e20_skull_model_order, "E22": e22_fullwave_estimator}
