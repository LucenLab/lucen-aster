"""Centroid and boundary precision versus the Cramer-Rao bound.

Reported separately, never combined, never called resolution. The parity
claim (C.3.1) predicts boundary precision is independent of unknown PSF
broadening; the sweep over skull.gain_lognormal_sigma is where that is
checked.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..units import Q_, Quantity


def empirical_std(estimates: Quantity, truth: Quantity) -> Quantity:
    """RMS position error over seeds, as a [length] Quantity."""
    e = (estimates - truth).to("um").magnitude
    return Q_(float(np.sqrt(np.mean(np.abs(e) ** 2))), "um")


def crb_ratio(estimates: Quantity, truth: Quantity, crb_std: Quantity) -> float:
    """empirical / CRB. Invariant 5: <= 1.10 in the noise-limited single-source regime."""
    return float((empirical_std(estimates, truth) / crb_std).to("dimensionless").magnitude)


def _stats(rows: list) -> dict:
    """{n, rms_um, crb_um, ratio} for [(error_um, crb_std_um), ...]."""
    if not rows:
        return {"n": 0, "rms_um": float("nan"), "crb_um": float("nan"), "ratio": float("nan")}
    err = Q_(np.array([e for e, _ in rows], dtype=float), "um")
    rms = float(empirical_std(err, Q_(0.0, "um")).to("um").magnitude)
    crb = np.array([s for _, s in rows if s is not None and np.isfinite(s) and s > 0], dtype=float)
    bound = float(np.sqrt(np.mean(crb**2))) if crb.size else float("nan")
    return {"n": len(rows), "rms_um": rms, "crb_um": bound, "ratio": rms / bound if bound > 0 else float("nan")}


def precision_table(results_dir) -> dict:
    """Centroid and boundary precision per operating point, from a results directory.

    One point per sweep cell of a ladder run (E3, E4, E5): for every correctly localised peel
    (within w/10 of a truth), the position error and the fit's own CRB, grouped by the KIND
    OF THE TRUE PRIMITIVE -- centroid, boundary and blob are reported separately and never
    combined. ``level0`` restricts each kind to the strongest primitive, which is the closest
    a ladder comes to the appendix's isolated source. A peel further than w/10 from every
    truth is a false feature, not an imprecise one, and is not counted here."""
    d = Path(results_dir)
    points = []
    for f in sorted((d / "cells").glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        recs = m.get("records", [])
        if not recs or "position_error_um" not in recs[0]:
            continue
        by: dict = {}
        for r in recs:
            truth = np.asarray(r["truth_x_um"], dtype=float)
            if not truth.size:
                continue
            tol = float(r["w_um"]) / 10
            for x, e, s in zip(r["peel_x_um"], r["position_error_um"], r["position_std_um"]):
                if e is None or not np.isfinite(e) or abs(e) > tol:
                    continue
                j = int(np.argmin(np.abs(truth - x)))
                by.setdefault(str(r["truth_kind"][j]), []).append((float(e), s, int(r["truth_level"][j])))
        points.append({
            "cell": m.get("cell", {}), "hash": f.parent.name,
            "rho_agg_db": float(recs[0]["rho_agg_db"]), "w_um": float(recs[0]["w_um"]), "n_seeds": len(recs),
            "kinds": {k: {**_stats([(e, s) for e, s, _ in v]),
                          "level0": _stats([(e, s) for e, s, lv in v if lv == 0])} for k, v in sorted(by.items())},
        })
    return {"run": d.name, "points": points}
