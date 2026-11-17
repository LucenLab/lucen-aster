"""Bodies of the tissue track (E15-E19): the estimator on scatterers that are displaced.

Every config here carries ``reading: tissue`` (docs/ASSUMPTIONS.md). Registered by
experiments/library.py through ``BODIES``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _workers(cfg: dict) -> int:
    return int(cfg.get("_workers", cfg["run"].get("n_workers", 1)))


def e15_tissue_plumbing(cfg, outdir: Path, rng) -> dict:
    """The reduced frames and the lock-in on courses against the scatterers, the time-domain
    synthesiser and an explicit regression (experiments/e15_seed.py). Must pass."""
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=_workers(cfg), body="experiments.e15_seed")
    (cell,) = sweep["cells"]
    return {**cell["summary"], "claims": {}, "supports": [], "refutes": [], "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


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


def _ladder_cells(cfg, outdir: Path) -> tuple:
    """(sweep, cells): the tissue ladder's cells with their summaries and, per seed, the few
    numbers a gate pairs between cells (the seed, level 0's realised SNR after the null, what
    the null left of the clutter, the false features)."""
    from experiments.sweep import run_sweep

    sweep = run_sweep(cfg, outdir, n_workers=_workers(cfg), body="experiments.tissue_ladder")
    cells = []
    for c in sweep["cells"]:
        recs = c["records"]
        cells.append({"axes": c["cell"], "hash": c["hash"], **c["summary"],
                      "per_seed": {"seed": [int(r["seed"]) for r in recs],
                                   "mf0_db": [float(r["mf_db"][0]) if r["mf_db"] else None for r in recs],
                                   "leak_db": [float(r["clutter_leak_snr_db"]) for r in recs],
                                   "n_false": [int(r["n_false"]) for r in recs]}})
    return sweep, cells


def _same(a, b) -> bool:
    return abs(a - b) < 1e-9 if isinstance(a, float) or isinstance(b, float) else a == b


def _cell(cfg: dict, cells: list, **want) -> dict | None:
    """The cell whose axes hold ``want``. A wanted key that is not a sweep axis is the same in
    every cell: it must then be what the config itself says, or there is no such cell."""
    swept = set(cfg.get("sweep", {}) or {})
    for key, value in want.items():
        if key in swept:
            continue
        node = cfg
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node is None or not _same(node, value):
            return None
    on_axes = {k: v for k, v in want.items() if k in swept}
    return next((c for c in cells if all(_same(c["axes"][k], v) for k, v in on_axes.items())), None)


def evaluate_g1(cfg: dict, cells: list) -> dict:
    """Gate G1, conditions a-d (configs/experiments/E16_learned_null.yaml), on each cell the
    config names: the learned null against the known-scatterer null on the same seeds."""
    g = cfg["gate"]
    arm = str(g.get("arm", "learned"))
    out = {"name": "G1", "arm": arm, "evaluated": True, "by_held_blocks": {}}
    for held in g["held_blocks"]:
        want = {"tissue.clutter_held_blocks": int(held), "tissue.locked_fraction": float(g["locked_fraction"]),
                "noise.rho_agg_db": float(g["rho_agg_db"])}
        L, K = _cell(cfg, cells, **{"tissue.clutter_null": arm}, **want), _cell(cfg, cells, **{"tissue.clutter_null": "known"}, **want)
        if L is None or K is None:
            return {"name": "G1", "arm": arm, "evaluated": False, "why": f"no {arm} / known cell for {want}"}
        leak = L["per_seed"]["leak_db"]
        known = dict(zip(K["per_seed"]["seed"], K["per_seed"]["mf0_db"]))
        paired = [known[s] - v for s, v in zip(L["per_seed"]["seed"], L["per_seed"]["mf0_db"]) if s in known]
        a = int(np.sum(np.asarray(leak) <= float(g["leak_max_db"])))
        b = float(np.median(paired)) if paired else float("nan")
        c = float(K["summed_located_fraction"] - L["summed_located_fraction"])
        d = float(L["false_features_per_seed"] - K["false_features_per_seed"])
        res = {"a_leak": {"seeds_under": a, "of": len(leak), "needed": int(g["leak_seeds_min"]), "worst_db": float(max(leak)),
                          "ok": bool(a >= int(g["leak_seeds_min"]))},
               "b_cost": {"median_extra_db": b, "allowed": float(g["cost_max_db"]), "ok": bool(b <= float(g["cost_max_db"]))},
               "c_located": {"shortfall": c, "allowed": float(g["located_shortfall_max"]),
                             "learned": float(L["summed_located_fraction"]), "known": float(K["summed_located_fraction"]),
                             "ok": bool(c <= float(g["located_shortfall_max"]))},
               "d_false": {"excess_per_seed": d, "allowed": float(g["false_excess_max"]),
                           "learned": float(L["false_features_per_seed"]), "known": float(K["false_features_per_seed"]),
                           "ok": bool(d <= float(g["false_excess_max"]))}}
        res["passed"] = bool(all(v["ok"] for v in res.values()))
        out["by_held_blocks"][str(int(held))] = res
    out["passed_a_to_d"] = bool(all(v["passed"] for v in out["by_held_blocks"].values()))
    return out


def evaluate_empty(cfg: dict, cells: list) -> dict:
    g = cfg["gate"]
    rows = [{"held_blocks": c["axes"].get("tissue.clutter_held_blocks"), "false_per_seed": float(c["false_features_per_seed"]),
             "ok": bool(c["false_features_per_seed"] <= float(g["false_per_seed_max"]))}
            for c in cells if c["axes"].get("tissue.clutter_null") == g["arm"]]
    return {"name": g["name"], "evaluated": bool(rows), "allowed": float(g["false_per_seed_max"]), "cells": rows,
            "passed": bool(rows) and all(r["ok"] for r in rows)}


def e16_learned_null(cfg, outdir: Path, rng) -> dict:
    """The tissue ladder behind a null that is known, learned, carrier-built or modelled
    (experiments/tissue_ladder.py). Judges no claim; evaluates the gate its config names."""
    sweep, cells = _ladder_cells(cfg, outdir)
    name = str(cfg.get("gate", {}).get("name", "none"))
    gate = evaluate_g1(cfg, cells) if name == "G1" else evaluate_empty(cfg, cells) if name == "G1-empty" else {"name": name, "evaluated": False}
    return {"passed": bool(cells) and all(c["n_seeds"] > 0 for c in cells), "cells": cells, "gate": gate, "claims": {},
            "supports": [], "refutes": [], "violation_allowed": False, "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


def e18_tissue_ladder(cfg, outdir: Path, rng) -> dict:
    """The ladder on speckle and on the sheet against SNR. Checks the two predicted costs of a
    level and judges, under the tissue reading, the octave rate and the discovery floor on the
    cell the config names."""
    from experiments.library import QUOTED, _claim, _listed

    sweep, cells = _ladder_cells(cfg, outdir)
    j = cfg["judge"]
    tol = float(j["slope_tolerance_db"])
    ref = _cell(cfg, cells, **{"tissue.medium": j["medium"], "tissue.clutter_null": j["clutter_null"], "noise.rho_agg_db": float(j["floor_rho_agg_db"])})
    sheet = _cell(cfg, cells, **{"tissue.medium": "sheet", "tissue.clutter_null": j["clutter_null"], "noise.rho_agg_db": float(j["floor_rho_agg_db"])})
    predictions, claims = {}, {}
    if ref is not None:
        s = ref["db_per_level_raw"]
        predictions["speckle_raw_db_per_level"] = {"predicted": 9.03, "tolerance": tol, **s, "within": bool(abs(s["value"] - 9.03) <= tol)}
        m = ref["db_per_level_mf"]
        claims["C3-octave-rate"] = _claim(QUOTED["C3-octave-rate"], m["value"], m["ci95"],
                                          f"the fall per level of a patch's rms amplitude after the null, on speckle, known null, "
                                          f"{ref['n_seeds']} seeds; before the null it is {s['value']:.2f} dB")
        w_um, lo, hi = float(ref["w_um"]), *ref["n_located_ci95"]
        depth = float(ref["n_located_mean"])
        claims["C4-discovery-floor"] = _claim(QUOTED["C4-discovery-floor"], w_um / 2.0**depth, [w_um / 2.0**hi, w_um / 2.0**lo],
                                              f"measured w {w_um:.0f} um over 2**(mean number of levels located, {depth:.2f} of "
                                              f"{ref['n_levels']}) at {float(j['floor_rho_agg_db']):g} dB on speckle; gamma 0.5 assumed; "
                                              f"depth_50 = {ref['depth_50']}")
    if sheet is not None:
        s = sheet["db_per_level_raw_from_2"]
        predictions["sheet_raw_db_per_level_from_level_2"] = {"predicted": 12.04, "tolerance": tol, **s,
                                                              "within": bool(abs(s["value"] - 12.04) <= tol)}
    claims = _listed(claims, cfg)
    return {"passed": bool(cells) and all(c["n_seeds"] > 0 for c in cells), "cells": cells, "predictions": predictions,
            "claims": claims, "supports": [k for k, v in claims.items() if v["agrees"]],
            "refutes": [k for k, v in claims.items() if not v["agrees"]], "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


def e19_time_axis(cfg, outdir: Path, rng) -> dict:
    """The tissue ladder on what a lock-in returns from blocks in which the medium moves with the
    heart and with breathing (experiments/e19_seed.py). One case per cell; each is set beside
    the case named ``time_axis.reference``. Judges no claim."""
    from experiments.e19_seed import CASE_AXIS
    from experiments.sweep import run_sweep

    if CASE_AXIS not in cfg.get("sweep", {}):
        raise ValueError(f"E19 needs {CASE_AXIS} in the sweep")
    sweep = run_sweep(cfg, outdir, n_workers=_workers(cfg), body="experiments.e19_seed")
    cells = [{"axes": c["cell"], "hash": c["hash"], **c["summary"]} for c in sweep["cells"]]
    ta = cfg["time_axis"]
    ref = next((c for c in cells if c.get("case") == ta["reference"]), None)
    comparison = {}
    if ref is not None:
        for c in cells:
            short = float(ref["summed_located_fraction"] - c["summed_located_fraction"])
            excess = float(c["false_features_per_seed"] - ref["false_features_per_seed"])
            comparison[c["case"]] = {"located_shortfall": short, "false_excess_per_seed": excess,
                                     "within": bool(short <= float(ta["located_shortfall_max"]) and excess <= float(ta["false_excess_max"])),
                                     "leak_db_mean": c["clutter_leak_snr_db_mean"], "height_error_rms_nm": c["height_error_rms_nm"],
                                     "height_error_over_sigma": c["height_error_over_sigma"]}
    return {"passed": bool(cells) and all(c["n_seeds"] > 0 for c in cells), "cells": cells, "comparison": comparison,
            "claims": {}, "supports": [], "refutes": [], "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


BODIES = {"E15": e15_tissue_plumbing, "E16": e16_learned_null, "E17": e17_tissue_feature, "E18": e18_tissue_ladder,
          "E19": e19_time_axis}
