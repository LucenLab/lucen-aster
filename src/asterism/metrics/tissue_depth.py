"""Scoring a peel on tissue.

Two things differ from the harness's ladders (metrics/depth.py). A displaced patch of speckle is
not one point: the peel may explain it with several nearby displaced points, a CLUSTER, and a
cluster is one feature. And how well a patch is seen depends on the reflectivity inside it, so
a level can be missed in one seed and found in the next with nothing wrong: depth is a fraction
per level, not a count of consecutive peels.

Rules, fixed before any tissue ladder was run (configs/experiments/E18_tissue_ladder.yaml):

* a peel belongs to the nearest patch if it lies within ``ATTRIBUTION_RADIUS_W`` widths of its
  centre (patches are at least six widths apart, so this is unambiguous); otherwise it is a
  false feature;
* a patch is located when a peel that belongs to it lies within max(w / 10, extent / 2) of its
  centre;
* ``depth_50`` is the number of levels, counted from the coarsest, located in at least half the
  seeds, stopping at the first level that is not.
"""

from __future__ import annotations

import numpy as np

ATTRIBUTION_RADIUS_W = 1.5


def tolerance_um(w_um: float, extent_um: float) -> float:
    return max(float(w_um) / 10.0, float(extent_um) / 2.0)


def score(peel_um, truth_um, levels, extents_um, w_um: float, radius_w: float = ATTRIBUTION_RADIUS_W) -> dict:
    """One seed. ``truth_um``, ``levels``, ``extents_um`` describe the patches (any order);
    ``peel_um`` the accepted features in peel order. Lists in the result are ordered by level."""
    peel = np.atleast_1d(np.asarray(peel_um, dtype=float))
    truth = np.atleast_1d(np.asarray(truth_um, dtype=float))
    order = np.argsort(np.asarray(levels))
    owner = np.full(peel.size, -1, dtype=int)
    if truth.size:
        for k, x in enumerate(peel):
            i = int(np.argmin(np.abs(truth - x)))
            if abs(truth[i] - x) <= float(radius_w) * float(w_um):
                owner[k] = i
    located, cluster, nearest = [], [], []
    for i in order:
        mine = peel[owner == i]
        tol = tolerance_um(w_um, np.asarray(extents_um, dtype=float)[i])
        err = mine - truth[i]
        located.append(bool(mine.size and np.min(np.abs(err)) <= tol))
        cluster.append(int(mine.size))
        nearest.append(float(err[int(np.argmin(np.abs(err)))]) if mine.size else float("nan"))
    consecutive = 0
    for ok in located:
        if not ok:
            break
        consecutive += 1
    return {"located": located, "cluster_size": cluster, "nearest_error_um": nearest,
            "n_false": int(np.sum(owner < 0)), "false_x_um": [float(x) for x in peel[owner < 0]],
            "ell_consecutive": int(consecutive), "n_located": int(sum(located))}


def located_fraction(located_by_seed: list) -> list:
    """Per level: the share of seeds in which it was located."""
    a = np.asarray(located_by_seed, dtype=float)
    return [float(v) for v in a.mean(axis=0)] if a.size else []


def depth_50(fractions: list) -> int:
    n = 0
    for f in fractions:
        if not f >= 0.5:
            break
        n += 1
    return n
