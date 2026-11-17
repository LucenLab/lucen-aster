"""Compare two scorecard runs, case by case.

    python experiments/compare.py results/<hash A> results/<hash B>

For every case present in both runs: mean depth, false features per seed and seconds per seed
(A -> B), the paired difference in depth with a 95 % interval from resampling the seeds the two
runs share, and the share of each true kind located within w/10. A case is flagged when the
depth interval excludes zero or the false-feature rate moves by more than its interval.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

N_BOOT = 2000


def load(run_dir) -> dict:
    """{case: records} for a scorecard results directory."""
    out = {}
    for f in sorted(Path(run_dir).glob("cells/*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        out[m["cell"]["scorecard.case"]] = m["records"]
    return out


def _false(r: dict) -> int:
    err = np.asarray(r["position_error_um"], dtype=float)
    return int(r["n_peeled"]) - (int(np.sum(np.abs(err) <= r["w_um"] / 10)) if err.size else 0)


def _located(records: list) -> dict:
    by: dict = {}
    for r in records:
        truth, peel = np.asarray(r["truth_x_um"], dtype=float), np.asarray(r["peel_x_um"], dtype=float)
        for j, kind in enumerate(r["truth_kind"]):
            hit = bool(peel.size and np.min(np.abs(peel - truth[j])) <= r["w_um"] / 10)
            by.setdefault(str(kind), []).append(hit)
    return {k: float(np.mean(v)) for k, v in sorted(by.items())}


def _paired_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple:
    """Mean of b - a over paired seeds, with a 95 % percentile interval."""
    d = b - a
    if d.size < 2:
        return float(d.mean()) if d.size else float("nan"), (float("nan"), float("nan"))
    idx = rng.integers(0, d.size, size=(N_BOOT, d.size))
    means = d[idx].mean(axis=1)
    return float(d.mean()), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def compare(run_a, run_b) -> list:
    """One row per shared case. Deterministic: the bootstrap generator is fixed."""
    A, B = load(run_a), load(run_b)
    rng = np.random.default_rng(0)
    rows = []
    for case in sorted(c for c in A if c in B):       # by name: cell hashes (and so glob order) change with the version
        ra = {r["seed"]: r for r in A[case]}
        rb = {r["seed"]: r for r in B[case]}
        seeds = sorted(set(ra) & set(rb))
        ell_a = np.array([ra[s]["ell_realised"] for s in seeds], dtype=float)
        ell_b = np.array([rb[s]["ell_realised"] for s in seeds], dtype=float)
        f_a = np.array([_false(ra[s]) for s in seeds], dtype=float)
        f_b = np.array([_false(rb[s]) for s in seeds], dtype=float)
        d_ell, ci_ell = _paired_ci(ell_a, ell_b, rng)
        d_f, ci_f = _paired_ci(f_a, f_b, rng)
        rows.append({
            "case": case, "n_seeds": len(seeds),
            "ell": (float(ell_a.mean()), float(ell_b.mean())), "d_ell": d_ell, "d_ell_ci95": ci_ell,
            "false": (float(f_a.mean()), float(f_b.mean())), "d_false": d_f, "d_false_ci95": ci_f,
            "located": (_located([ra[s] for s in seeds]), _located([rb[s] for s in seeds])),
            "seconds": (float(np.mean([ra[s].get("seconds", np.nan) for s in seeds])),
                        float(np.mean([rb[s].get("seconds", np.nan) for s in seeds]))),
            "changed": bool((ci_ell[0] > 0 or ci_ell[1] < 0) or (ci_f[0] > 0 or ci_f[1] < 0)),
        })
    return rows


def render(rows: list, name_a: str = "A", name_b: str = "B") -> str:
    out = [f"| case | depth {name_a} -> {name_b} | change (95 %) | false/seed {name_a} -> {name_b} | located by kind {name_a} -> {name_b} | s/seed |",
           "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        kinds = sorted(set(r["located"][0]) | set(r["located"][1]))
        loc = ", ".join(f"{k} {r['located'][0].get(k, float('nan')):.2f} -> {r['located'][1].get(k, float('nan')):.2f}" for k in kinds) or "-"
        flag = " **" if r["changed"] else ""
        out.append(f"| {r['case']}{flag} | {r['ell'][0]:.2f} -> {r['ell'][1]:.2f} | {r['d_ell']:+.2f} ({r['d_ell_ci95'][0]:+.2f} to {r['d_ell_ci95'][1]:+.2f}) "
                   f"| {r['false'][0]:.2f} -> {r['false'][1]:.2f} | {loc} | {r['seconds'][0]:.1f} -> {r['seconds'][1]:.1f} |")
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    print(render(compare(a, b), a.name, b.name))
