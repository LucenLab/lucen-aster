"""The scorecard's per-seed body (experiment S0): a fixed set of scenes, run before and
after every estimator change.

A case is a named set of dotted-key overrides on the scorecard config (``scorecard.cases``);
the sweep's one axis is ``scorecard.case``. Each seed goes through the ordinary ladder body
(:mod:`experiments.ladder`), so a case measures exactly what E3 / E5 / E6 / E8 measure, on a
scene family small enough to re-run in minutes. Nothing here judges a claim.

``seconds`` in a record is wall time and is the one field that is not reproducible.
"""

from __future__ import annotations

import copy
import time

import numpy as np

from .ladder import run_seed as ladder_seed
from .ladder import summarise as ladder_summary
from .sweep import set_path

CASE_AXIS = "scorecard.case"


def case_config(cfg: dict) -> dict:
    """The config of the case named by ``scorecard.case``: the base with that case's overrides."""
    sc = cfg["scorecard"]
    name = sc.get("case")
    if name not in sc["cases"]:
        raise ValueError(f"scorecard.case {name!r} is not one of {sorted(sc['cases'])}")
    cc = copy.deepcopy(cfg)
    for key, value in sc["cases"][name].items():
        set_path(cc, key, copy.deepcopy(value))
    return cc


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw) for one seed of one case: the ladder record plus the case name and wall time."""
    cc = case_config(cfg)
    t0 = time.perf_counter()
    rec, raw = ladder_seed(cc, seed)
    rec["seconds"] = float(time.perf_counter() - t0)
    rec["case"] = cfg["scorecard"]["case"]
    return rec, raw


def n_correct(record: dict) -> int:
    """Peels within w/10 of a truth. With no truth (an empty scene) every peel is a false feature."""
    err = np.asarray(record["position_error_um"], dtype=float)
    return int(np.sum(np.abs(err) <= record["w_um"] / 10)) if err.size else 0


def kind_table(records: list) -> dict:
    """Per TRUE kind: how many primitives, the share located (a peel within w/10), and the RMS
    error and RMS CRB of those located -- centroid, boundary and blob never combined."""
    by: dict = {}
    for r in records:
        truth = np.asarray(r["truth_x_um"], dtype=float)
        peel = np.asarray(r["peel_x_um"], dtype=float)
        tol = r["w_um"] / 10
        for j, kind in enumerate(r["truth_kind"]):
            d = by.setdefault(str(kind), {"n": 0, "err": [], "crb": []})
            d["n"] += 1
            if not peel.size:
                continue
            i = int(np.argmin(np.abs(peel - truth[j])))
            if abs(peel[i] - truth[j]) <= tol:
                d["err"].append(float(peel[i] - truth[j]))
                s = r["position_std_um"][i]
                if s is not None and np.isfinite(s) and s > 0:
                    d["crb"].append(float(s))
    out = {}
    for kind, d in sorted(by.items()):
        rms = float(np.sqrt(np.mean(np.square(d["err"])))) if d["err"] else float("nan")
        crb = float(np.sqrt(np.mean(np.square(d["crb"])))) if d["crb"] else float("nan")
        out[kind] = {"n": d["n"], "located": len(d["err"]) / d["n"], "rms_um": rms, "crb_um": crb,
                     "rms_over_crb": rms / crb if crb > 0 else float("nan")}
    return out


def summarise(records: list) -> dict:
    """The ladder summary plus what a comparison needs: false features, per-kind location, time."""
    s = ladder_summary(records)
    false = [int(r["n_peeled"]) - n_correct(r) for r in records]
    stops = [r["stop_reason"] for r in records]
    s.update({
        "case": records[0]["case"] if records else None,
        "false_features_per_seed": float(np.mean(false)) if records else float("nan"),
        "false_features": false,
        "peels_per_seed": float(np.mean([r["n_peeled"] for r in records])) if records else float("nan"),
        "kinds": kind_table(records),
        "stop_counts": {k: stops.count(k) for k in sorted(set(stops))},
        "seconds_per_seed": float(np.mean([r["seconds"] for r in records])) if records else float("nan"),
    })
    return s
