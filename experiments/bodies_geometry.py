"""The geometry track's experiment bodies (picked up by experiments/library._register_tracks).

E26  the precision of a border in two lateral dimensions (experiments/border_seed.py), which
     judges C4-boundary-precision by a rule fixed before any run:

       (a) fits attain the bound: rms error / CRB in [0.9, 1.1] in EVERY cell. This is the run's
           pass condition (``passed``), not part of the claim.
       (b) under the per-cell SNR reading the exponent of sigma_e in L, least squares on the
           logarithms over the seven lengths 2.5-20 mm, is -0.5 +- 0.05. Judged on the
           Monte-Carlo RMS errors of the reference group (phase unknown, modelled null, 50 um
           transition); the bound's exponent and a bootstrap interval are reported beside it.
       (c) the quoted 0.32 um lies in the 95 % interval of the RMS error at the reference cell:
           L = 10 mm, 48.3 dB per cell, on the axis, phase unknown, with the null (two-sided).

     The claim agrees only if (b) and (c) both hold. Nothing is judged unless the config lists
     the claim, runs at 48.3 dB and has all seven lengths of the reference group.

E25  depth (experiments/depth_seed.py): what a source off the focal plane does to the
     focal-plane estimator (a finding: where the residue crosses the gate), what a fit in x and
     z delivers (pass mark: rms / CRB <= 1.10 on each axis in every cell), and an off-plane
     scatterer through the channel path against the x-z operator (pass mark: 1e-6). Judges no
     claim.

Nothing here imports experiments.library at module level: library imports this module.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from asterism.units import amplitude_ratio_from_db

from . import depth_seed
from .border_seed import N_BOOT
from .forward_data2d import require_dim2

CLAIM = "C4-boundary-precision"
LENGTH_AXIS = "border.length_mm"
GROUP_AXES = ("border.snr", "border.phase", "border.clutter_null", "border.transition_um")
REFERENCE = {"border.snr": "per_cell", "border.phase": "unknown", "border.clutter_null": "modelled",
             "border.transition_um": 50.0}
REFERENCE_LENGTH_MM = 10.0
LENGTHS_MM = (2.5, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0)
EXPONENT, EXPONENT_TOL = -0.5, 0.05           # (b)
ATTAIN = (0.9, 1.1)                           # (a)
RHO_DB = 48.3                                 # (c): the operating SNR the quoted figure is for
C_E_APPENDIX = 0.5
W_APPENDIX_UM = 654.0


def exponent(lengths, values) -> float:
    """Least-squares slope of log(values) on log(lengths)."""
    x, y = np.log(np.asarray(lengths, dtype=float)), np.log(np.asarray(values, dtype=float))
    if x.size < 2:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def exponent_interval(lengths, errors_by_length: list, n_boot: int = N_BOOT) -> list:
    """[2.5, 97.5] percentiles of the exponent of the RMS error under the bootstrap of
    border_seed.rms_interval, applied to every length at once: the screens of a seed are the
    same in every cell, so they are resampled jointly (when every length has as many); the draws
    of each length separately."""
    E = [np.asarray(e, dtype=float) for e in errors_by_length]
    if len(E) < 2 or any(e.ndim != 2 or not e.size for e in E):
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(0)
    joint = len({e.shape[0] for e in E}) == 1
    seeds = rng.integers(0, E[0].shape[0], size=(int(n_boot), E[0].shape[0])) if joint else None
    rms = np.empty((int(n_boot), len(E)))
    for k, e in enumerate(E):
        S, D = e.shape
        s = seeds if joint else rng.integers(0, S, size=(int(n_boot), S))
        d = rng.integers(0, D, size=(int(n_boot), S, D))
        rms[:, k] = np.sqrt(np.mean(e[s[:, :, None], d] ** 2, axis=(1, 2)))
    x = np.log(np.asarray(lengths, dtype=float))
    slopes = (np.log(rms) @ (x - x.mean())) / float(np.sum((x - x.mean()) ** 2))
    return [float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))]


def _axis(cell: dict, cfg: dict, key: str):
    """A cell's value on an axis: swept, or the config's own."""
    v = cell["axes"].get(key, (cfg.get("border") or {}).get(key.split(".", 1)[1]))
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def judge_border(cells: list, cfg: dict) -> dict:
    """Groups, attainment and the claim from E26's cell summaries (each with its ``axes`` and,
    for the exponent's interval, ``errors_by_seed``). Pure: no run, no files."""
    from experiments.library import QUOTED, _listed            # late: library imports this module

    rho = float(amplitude_ratio_from_db(float(cfg["noise"]["rho_agg_db"])))
    grouped: dict = {}
    for c in cells:
        grouped.setdefault(tuple(_axis(c, cfg, k) for k in GROUP_AXES), []).append((_axis(c, cfg, LENGTH_AXIS), c))
    groups, reference = [], None
    for key, items in grouped.items():
        items.sort(key=lambda t: t[0])
        L = [t[0] for t in items]
        cs = [t[1] for t in items]
        rms, crb = [c["rms_error_um"] for c in cs], [c["crb_rms_um"] for c in cs]
        g = {
            "axes": dict(zip(GROUP_AXES, key)),
            "lengths_mm": [c["axes"].get(LENGTH_AXIS, v) for v, c in items],
            "cells": [c["hash"] for c in cs],
            "rms_error_um": rms, "rms_error_ci95": [c["rms_error_ci95"] for c in cs],
            "crb_rms_um": crb, "rms_over_crb": [c["rms_over_crb"] for c in cs],
            "C_e": [c.get("C_e") for c in cs], "C_e_bound": [c.get("C_e_bound") for c in cs],
            "w_um": cs[0].get("w_um"),
            "exponent": exponent(L, rms),                        # of the Monte-Carlo RMS error: the judged one
            "exponent_ci95": exponent_interval(L, [c.get("errors_by_seed", []) for c in cs]),
            "exponent_bound": exponent(L, crb),
            "exponent_low_half": exponent(L[: (len(L) + 1) // 2], rms[: (len(L) + 1) // 2]),
            "exponent_high_half": exponent(L[len(L) // 2:], rms[len(L) // 2:]),
        }
        groups.append(g)
        if all(key[i] == REFERENCE[k] for i, k in enumerate(GROUP_AXES)):
            reference = (g, L, cs)

    ratios = np.array([c["rms_over_crb"] for c in cells], dtype=float)
    within = (ratios >= ATTAIN[0]) & (ratios <= ATTAIN[1])
    worst = int(np.argmax(np.abs(ratios - 1.0))) if ratios.size else None
    attainment = {"n_cells": int(ratios.size), "n_within": int(within.sum()), "bounds": list(ATTAIN),
                  "worst": float(ratios[worst]) if worst is not None else float("nan"),
                  "worst_cell": cells[worst]["axes"] if worst is not None else None,
                  "min": float(ratios.min()) if ratios.size else float("nan"),
                  "max": float(ratios.max()) if ratios.size else float("nan")}

    claims, exponent_holds, quoted_in = {}, None, None
    judged = (reference is not None and abs(float(cfg["noise"]["rho_agg_db"]) - RHO_DB) < 1e-6
              and len(reference[1]) == len(LENGTHS_MM) and np.allclose(reference[1], LENGTHS_MM))
    if judged:
        g, L, cs = reference
        ref = cs[L.index(REFERENCE_LENGTH_MM)]
        quoted = QUOTED[CLAIM]
        lo, hi = ref["rms_error_ci95"]
        exponent_holds = bool(abs(g["exponent"] - EXPONENT) <= EXPONENT_TOL + 1e-12)
        quoted_in = bool(np.isfinite(ref["rms_error_um"]) and lo <= quoted <= hi)
        w = float(ref["w_um"])
        formula = C_E_APPENDIX * w / (rho * np.sqrt(1000.0 * REFERENCE_LENGTH_MM / w))
        claims[CLAIM] = {
            "quoted": quoted, "measured": ref["rms_error_um"], "ci95": [lo, hi],
            "agrees": bool(exponent_holds and quoted_in),
            "note": f"measured = RMS error (um) of the offset of a {REFERENCE_LENGTH_MM:g} mm border, one side of a known "
                    f"region about 3 w wide, on the axis at {RHO_DB:g} dB PER RESOLUTION CELL (w = {w:.0f} um), phase "
                    f"unknown, through the 2-D modelled null, {ref['n_draws']} fits started within w of the truth "
                    f"(rms / CRB {ref['rms_over_crb']:.3f}); interval: screens and draws resampled. Agrees only if the "
                    f"quoted figure lies in it AND the exponent of the RMS error in L over {LENGTHS_MM[0]:g}-"
                    f"{LENGTHS_MM[-1]:g} mm is {EXPONENT:g} +- {EXPONENT_TOL:g}: measured {g['exponent']:.3f} "
                    f"(interval {g['exponent_ci95'][0]:.3f} to {g['exponent_ci95'][1]:.3f}; the bound's "
                    f"{g['exponent_bound']:.3f}). C_e = sigma_e rho sqrt(L / w) / w = {ref['C_e']:.3f} with the measured "
                    f"w (appendix {C_E_APPENDIX:g}); the appendix's formula gives {formula:.2f} um at this w and "
                    f"{quoted:g} um at its own {W_APPENDIX_UM:g} um"}
    claims = _listed(claims, cfg)
    return {
        "groups": groups,
        "reference_group": reference[0] if reference is not None else None,
        "attainment": attainment, "attained": bool(ratios.size and within.all()),
        "exponent_holds": exponent_holds if claims else None,
        "quoted_in_interval": quoted_in if claims else None,
        "claims": claims,
        "supports": [k for k, c in claims.items() if c["agrees"]],
        "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
    }


def e26_border_precision(cfg, outdir: Path, rng) -> dict:
    """E26: bound and Monte-Carlo precision of a known border against L, the SNR reading, the
    phase, the null and the transition width; C4-boundary-precision by the rule above."""
    from experiments.sweep import run_sweep

    require_dim2(cfg)
    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.border_seed")
    cells = [{"axes": c["cell"], "hash": c["hash"], **c["summary"],
              "errors_by_seed": [r["errors_um"] for r in c["records"]]} for c in sweep["cells"]]
    judged = judge_border(cells, cfg)
    for c in cells:
        del c["errors_by_seed"]                          # the draws stay in the cell files
    return {"passed": judged["attained"], "cells": cells, **judged, "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}


# ---- E25: depth ----------------------------------------------------------------------------------

XZ_ATTAIN = 1.10                              # x-z fit: rms / CRB on each axis
DESIGN_ESTIMATES = {"gate_crossing_mm_at_48.3_db": 0.22, "mismatch_per_mm": 0.17, "bias_per_dz_at_10_mm": 0.21}
SMALL_DZ_MM = 1.0                             # slopes "per mm of dz" are read on 0 < dz <= this


def gate_crossing(dz_mm, residue_db, gate_db: float):
    """The dz at which a residue curve first exceeds the gate: 0.0 if it starts above it, None
    if it never does, else interpolated between the two sweep points that bracket the gate --
    linearly in log(dz) (a residue grows as a power of dz), linearly in dz from dz = 0 or from a
    point that is not finite."""
    dz, res = np.asarray(dz_mm, dtype=float), np.asarray(residue_db, dtype=float)
    above = np.flatnonzero(res > gate_db)
    if not above.size:
        return None
    i = int(above[0])
    if i == 0:
        return 0.0
    lo, hi = float(res[i - 1]), float(res[i])
    if not np.isfinite(lo):
        return float(dz[i])
    f = (gate_db - lo) / (hi - lo)
    if dz[i - 1] <= 0:
        return float(dz[i - 1] + f * (dz[i] - dz[i - 1]))
    return float(dz[i - 1] * (dz[i] / dz[i - 1]) ** f)


def _slope_through_origin(x, y) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    return float(np.sum(x[ok] * y[ok]) / np.sum(x[ok] ** 2)) if ok.any() else float("nan")


def _focal_report(cells: list, cfg: dict) -> dict:
    """Curves against dz for every (SNR, lateral position): residue, bias, loss, mismatch, and
    where the residue crosses the gate."""
    d = cfg["depth"]
    grouped: dict = {}
    for c in cells:
        key = (float(c["axes"].get("noise.rho_agg_db", cfg["noise"]["rho_agg_db"])),
               float(c["axes"].get("depth.x_mm", d["x_mm"])))
        grouped.setdefault(key, []).append(c)
    curves = []
    for (rho, x_mm), cs in sorted(grouped.items()):
        cs.sort(key=lambda c: c["dz_mm"])
        dz = [c["dz_mm"] for c in cs]
        gate = float(cs[0]["gate_z_db"])
        small = [c for c in cs if 0 < c["dz_mm"] <= SMALL_DZ_MM]
        curves.append({
            "rho_agg_db": rho, "x_mm": x_mm, "gate_z_db": gate,
            "dz_mm": [c["axes"].get("depth.dz_mm", c["dz_mm"]) for c in cs], "cells": [c["hash"] for c in cs],
            "located_fraction": [c["located_fraction"] for c in cs],
            "residue_db_mean": [c["residue_db_mean"] for c in cs],
            "residue_db_p05": [c["residue_db_p05"] for c in cs], "residue_db_p95": [c["residue_db_p95"] for c in cs],
            "above_gate_fraction": [c["above_gate_fraction"] for c in cs],
            "residue_db_noise_free": [c["noise_free"]["residue_db_mean"] for c in cs],
            "bias_um": [c["bias_um"] for c in cs], "bias_se_um": [c["bias_se_um"] for c in cs],
            "rms_error_um": [c["rms_error_um"] for c in cs], "crb_rms_um": [c["crb_rms_um"] for c in cs],
            "loss_db_mean": [c["loss_db_mean"] for c in cs],
            "loss_db_noise_free": [c["noise_free"]["loss_db_mean"] for c in cs],
            "mismatch_noise_free": [c["noise_free"]["mismatch_mean"] for c in cs],
            "bias_um_noise_free": [c["noise_free"]["error_um_mean"] for c in cs],
            # the findings
            "gate_crossing_mm": gate_crossing(dz, [c["residue_db_mean"] for c in cs], gate),
            "gate_crossing_noise_free_mm": gate_crossing(dz, [c["noise_free"]["residue_db_mean"] for c in cs], gate),
            "half_above_gate_mm": gate_crossing(dz, [c["above_gate_fraction"] for c in cs], 0.5),
            "mismatch_per_mm": _slope_through_origin([c["dz_mm"] for c in small],
                                                     [c["noise_free"]["mismatch_mean"] for c in small]),
            "bias_um_per_mm": _slope_through_origin([c["dz_mm"] for c in small],
                                                    [c["noise_free"]["error_um_mean"] for c in small]),
        })
    return {"cells": cells, "curves": curves, "estimate_mm": DESIGN_ESTIMATES["gate_crossing_mm_at_48.3_db"],
            "design_estimates": DESIGN_ESTIMATES}


def _xz_report(cells: list) -> dict:
    """The pass mark is on EVERY fitted draw. The same ratio over the fits that reported
    convergence is reported beside it and judges nothing: it says whether a miss is the bound's
    or the search's (fit2d's coordinate search on a lobe that is tilted in x and z off the axis)."""
    ratios = [(c["rms_over_crb"][a], c["axes"], a) for c in cells for a in ("x", "z")]
    worst = max(ratios, key=lambda t: t[0]) if ratios else (float("nan"), None, None)
    conv = [c["rms_over_crb_converged"][a] for c in cells for a in ("x", "z")]
    return {"cells": cells, "bound": XZ_ATTAIN,
            "attained": bool(ratios and all(r[0] <= XZ_ATTAIN for r in ratios)),
            "worst": {"rms_over_crb": float(worst[0]), "axis": worst[2], "cell": worst[1]},
            "n_within": int(sum(r[0] <= XZ_ATTAIN for r in ratios)), "n_ratios": len(ratios),
            "converged_fits_only": {"worst": float(max(conv)) if conv else float("nan"),
                                    "n_within": int(sum(v <= XZ_ATTAIN for v in conv)),
                                    "cells_with_unconverged_fits": [c["axes"] for c in cells
                                                                    if c["seeds_with_unconverged_fits"]]}}


def e25_depth(cfg, outdir: Path, rng) -> dict:
    """E25: the focal-plane estimator on an off-plane source, a fit in x and z, and the channel
    path off the plane. Judges no claim."""
    from experiments.sweep import run_sweep

    workers = int(cfg.get("_workers", cfg["run"].get("n_workers", 1)))
    base = {k: v for k, v in cfg.items() if k != "sweep"}
    arms = {}
    for arm in depth_seed.ARMS:
        sub = copy.deepcopy(base)
        sub["depth"]["arm"] = arm
        sub["sweep"] = copy.deepcopy(cfg["depth"][arm]["sweep"])
        sweep = run_sweep(sub, Path(outdir) / arm, n_workers=workers, body="experiments.depth_seed")
        arms[arm] = ([{"axes": c["cell"], "hash": c["hash"], **c["summary"]} for c in sweep["cells"]],
                     {k: v for k, v in sweep.items() if k != "cells"})
    focal = _focal_report(arms["focal_plane"][0], cfg)
    xz = _xz_report(arms["xz_fit"][0])
    channel = depth_seed.channel_plumbing(cfg, rng)
    return {"passed": bool(xz["attained"] and channel["passed"]),
            "focal_plane": {**focal, "sweep": arms["focal_plane"][1]},
            "xz_fit": {**xz, "sweep": arms["xz_fit"][1]},
            "channel": channel, "axial": depth_seed.axial_report(cfg),
            "claims": {}, "supports": [], "refutes": [], "violation_allowed": False}


BODIES = {"E25": e25_depth, "E26": e26_border_precision}
