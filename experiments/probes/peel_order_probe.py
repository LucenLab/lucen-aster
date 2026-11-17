"""Does the order of the peel matter?  Evidence order against centroids first.

The redesign probe's staged idea: fit and subtract the centroids before the edges, which lose
most of their energy to the null. The harness peels by evidence (the strongest isolated peak
of any kind). This runs the scorecard's mixed cases both ways and prints depth, false features
and wrong kinds. Not a config: ``estimator.kind_order`` is an experimental switch, default
``evidence``.

    PYTHONPATH=src:. python experiments/probes/peel_order_probe.py [n_workers]
"""

from __future__ import annotations

import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CASES = ("mixed_greedy_72", "mixed_refit_48", "mixed_refit_60", "mixed_refit_72")
ORDERS = ("evidence", "centroid_first")


def job(args: tuple) -> tuple:
    import asterism.units  # noqa: F401
    from experiments import scorecard
    from experiments.registry import resolve_config, seeds
    from experiments.sweep import set_path

    case, order, seed = args
    cfg = resolve_config(ROOT / "configs" / "experiments" / "S0_scorecard.yaml")
    set_path(cfg, scorecard.CASE_AXIS, case)
    cfg["estimator"]["kind_order"] = order
    if seed is None:
        return seeds(cfg)
    rec, _ = scorecard.run_seed(cfg, seed)
    return case, order, rec["ell_realised"], rec["n_false_features"], rec["n_wrong_kind"], len(rec["kind_swaps"])


if __name__ == "__main__":
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    seed_list = job((CASES[0], ORDERS[0], None))
    jobs = [(c, o, s) for c in CASES for o in ORDERS for s in copy.copy(seed_list)]
    with ProcessPoolExecutor(n_workers) as ex:
        res = list(ex.map(job, jobs))
    print("| case | order | depth of 6 | false features per seed | right place, wrong kind | kind swaps |")
    print("| --- | --- | --- | --- | --- | --- |")
    for c in CASES:
        for o in ORDERS:
            rows = np.array([r[2:] for r in res if r[0] == c and r[1] == o], dtype=float)
            print(f"| {c} | {o} | {rows[:, 0].mean():.2f} | {rows[:, 1].mean():.2f} | {rows[:, 2].mean():.2f} | {rows[:, 3].mean():.2f} |")
