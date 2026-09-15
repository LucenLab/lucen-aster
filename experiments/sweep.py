"""Parallel sweep driver: expands ``sweep:`` into cells, checkpointed, resumable.

Each cell is a full config (the base with one value per swept key) and gets
its own hash under results/<experiment-hash>/cells/<cell-hash>/, so a
partially completed sweep resumes by skipping cells whose metrics.json
exists. Cells never overwrite (invariant 10).
"""

from __future__ import annotations

import itertools

import numpy as np

from asterism import NotBuiltYet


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


def run_sweep(cfg: dict, outdir, n_workers: int = 1) -> dict:
    raise NotBuiltYet("experiments.sweep.run_sweep", step=3)
