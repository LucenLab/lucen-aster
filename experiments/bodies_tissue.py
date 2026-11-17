"""Bodies of the tissue track (E15-E19): the estimator on scatterers that are displaced.

Every config here carries ``reading: tissue`` (docs/ASSUMPTIONS.md). Registered by
experiments/library.py through ``BODIES``.
"""

from __future__ import annotations

from pathlib import Path


def _workers(cfg: dict) -> int:
    return int(cfg.get("_workers", cfg["run"].get("n_workers", 1)))


def e17_tissue_feature(cfg, outdir: Path, rng) -> dict:
    """One displaced patch of speckle and every template a receiver could fit it with
    (experiments/e17_seed.py). Judges no claim; evaluates the gate G2 and names the template the
    ladder (E18) is to use, by the rule fixed in the config."""
    from experiments import e17_seed
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=_workers(cfg), body="experiments.e17_seed")
    cells = [{"axes": c["cell"], "hash": c["hash"], "summary": c["summary"]} for c in sweep["cells"]]
    return {"passed": bool(cells) and all(c["summary"].get("n_seeds", 0) > 0 for c in cells), "cells": cells,
            "gate": e17_seed.evaluate_gate(cfg, cells), "claims": {}, "supports": [], "refutes": [],
            "violation_allowed": False, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


BODIES = {"E17": e17_tissue_feature}
