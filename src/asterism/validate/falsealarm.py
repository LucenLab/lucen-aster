"""K = 0 scenes: what the peel finds when there is nothing to find (E6).

The measured rate at the operating gate is the number the gate must be set
against; gate_z_db in configs/base.yaml is a placeholder until E6 runs.
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.stats import chi2


def rate_ci(counts) -> dict:
    """{"rate", "ci95", "n_scenes", "n_features"} from per-scene false-feature counts.

    The interval is the exact (Garwood) 95 % Poisson interval on the total count, divided by
    the number of scenes: with zero features found it is [0, 3.69 / n], never [0, 0]."""
    counts = np.asarray(counts, dtype=float)
    n, k = int(counts.size), int(round(float(counts.sum())))
    if n == 0:
        return {"rate": float("nan"), "ci95": [float("nan"), float("nan")], "n_scenes": 0, "n_features": 0}
    lo = 0.0 if k == 0 else float(chi2.ppf(0.025, 2 * k)) / 2
    hi = float(chi2.ppf(0.975, 2 * k + 2)) / 2
    return {"rate": k / n, "ci95": [lo / n, hi / n], "n_scenes": n, "n_features": k}


def false_feature_rate(cfg: dict, gate_z_db: float, n_scenes: int, rng: np.random.Generator) -> dict:
    """{"rate": features per scene, "ci95": (lo, hi), "n_scenes": n}.

    The serial reference: ``n_scenes`` empty scenes (clutter and noise only) through the
    same assembly and peel as every ladder run, seeds drawn from ``rng``. E6 runs the same
    thing through the sweep driver, one cell per gate."""
    from experiments.ladder import run_seed          # the harness layer: needs the repo root on sys.path

    c = copy.deepcopy(cfg)
    c["scene"]["n_levels"] = 0
    c["estimator"]["gate_z_db"] = float(gate_z_db)
    seeds = rng.integers(0, 2**31 - 1, size=int(n_scenes))
    return rate_ci([run_seed(c, int(s))[0]["n_peeled"] for s in seeds])
