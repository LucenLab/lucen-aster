"""E14: what the clutter null costs a point source on a patch (D1-null-cost-patch), and a
small centroid ladder in two dimensions.

The appendix (D.1) counts modes: the clutter takes N_c = A pi k_c**2 of the N_s = A pi k_max**2
signal modes, so the null costs -10 log10(1 - N_c / N_s) = 0.238 dB on a 20 x 20 mm patch,
whatever its area. That is exact for a signal spread evenly over the signal subspace. This
experiment measures what it is for a point source, node by node:

    f_j = sum_k |<B_k, E_j>|**2 / ||E_j||**2        the power fraction of node j's point response
                                                    inside the clutter span (B: the whitener's basis)

    cost_j = -10 log10(1 - f_j)                     a POWER ratio, as the appendix's figure is

THE JUDGED NUMBER, fixed before any of it was measured (docs/design/two_d_design.md, section 5): the
patch-averaged cost -10 log10(1 - mean_j f_j) over all quadrature nodes of the patch, on the
ungained geometry, averaged over ``null_cost.draws`` aperture layouts, against the quoted
0.238 dB with a tolerance of +- ``null_cost.tolerance_db`` (0.1 dB). The interval reported
with it is the 95 % t-interval over the draws; the verdict is the tolerance test on the mean.

Reported beside it, never judged: the cost on the axis and at the four corners, the map's
range, two other ways of averaging, and ONE-AXIS ARMS around the reference cell
(``null_cost.arms``: patch size, k_c, element count, aperture shape, element gains,
quadrature step) -- each arm is a sweep whose cells are aperture draws, and every arm
contains the reference cell, which is therefore computed once and found again by its hash.
Its cells are under ``<run>/null_cost/cells``.

The second half is the ladder: ``sweep`` (rho_agg) x ``run.seeds`` scenes through
experiments/ladder2d.py (cells under ``<run>/ladder/cells``), read as mean depth against
SNR. It judges nothing (a few dozen scenes); it says whether the 1-D cost of a level,
6.02 dB at gamma 0.5, carries over.

This module is also the per-draw sweep body of the first half (``run_seed``, ``summarise``):
a "seed" is an aperture layout.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from asterism.estimator import detect2d
from asterism.estimator.whiten import null_cost_db
from asterism.estimator.whiten2d import build_whitener
from asterism.forward.clutter import mode_count
from asterism.forward.skull import sample_screen
from asterism.geometry.na import k_max
from asterism.metrics.discovery import db_per_octave, discovery_curve
from asterism.units import Q_

from .forward_data2d import acoustics, build_aperture, operator_for, patch_half_um, require_dim2

CLAIM = "D1-null-cost-patch"
RHO_AXIS = "noise.rho_agg_db"
MAP_BLOCKS = 20                    # the loss map is kept block-averaged on at most 20 x 20 blocks
RADIAL_BINS = 8
STATS = ("mean_db", "mean_fraction", "mean_of_db", "weighted_db", "on_axis_db", "worst_corner_db",
         "best_corner_db", "max_db", "min_db", "p05_db", "p50_db", "p95_db")


def cost_db(fraction):
    """-10 log10(1 - f): the cost in dB of losing the POWER fraction f. Not an SNR: the
    appendix's 0.238 dB is this function of N_c / N_s (whiten.null_cost_db)."""
    return -10.0 * np.log10(1.0 - np.asarray(fraction, dtype=float))


def loss_fraction(operator, whitener) -> np.ndarray:
    """(N,) power fraction of each node's point response inside the whitener's null."""
    C = detect2d.basis_coefficients(operator, whitener)
    return np.sum(np.abs(C) ** 2, axis=1) / operator.node_norm2


def point_loss_fraction(operator, whitener, x_um: float, y_um: float) -> float:
    """The same fraction at a continuous position, by direct projection."""
    E = operator.point_response(x_um, y_um)
    t = whitener.apply_model(E)
    return float(1.0 - np.real(np.vdot(t, t)) / np.real(np.vdot(E, E)))


def _block_means(img: np.ndarray, blocks: int) -> np.ndarray:
    """Means of ``img`` over at most ``blocks`` x ``blocks`` contiguous blocks."""
    out = img
    for axis in (0, 1):
        n = out.shape[axis]
        edges = np.unique(np.linspace(0, n, min(blocks, n) + 1).astype(int))
        sums = np.add.reduceat(out, edges[:-1], axis=axis)
        counts = np.diff(edges).astype(float)
        out = sums / (counts[:, None] if axis == 0 else counts[None, :])
    return out


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw) for one aperture draw: the loss map of the cell's patch, band and aperture."""
    require_dim2(cfg)
    lam, z, na = acoustics(cfg)
    ap = build_aperture({**cfg, "array": {**cfg["array"], "layout_seed": int(seed)}}, lam, z, na)
    op = operator_for(cfg, ap, lam, z)
    M, Q = op.shape
    screen = str(cfg["null_cost"].get("screen", "ungained"))
    if screen == "lognormal":
        s = sample_screen(1, M, Q, float(cfg["skull"]["gain_lognormal_sigma"]), np.random.default_rng([int(seed), 1]))
        op = op.with_gains(s.gain_tx[0], s.gain_rx[0])
    elif screen != "ungained":
        raise ValueError(f"null_cost.screen {screen!r} is not one of ungained, lognormal")
    k_c = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm")
    kmax = k_max(lam, na)
    W = build_whitener(op, k_c, kmax)

    f = loss_fraction(op, W)
    db = cost_db(f)
    hx, hy = patch_half_um(cfg)
    corners = [float(cost_db(point_loss_fraction(op, W, sx * hx, sy * hy))) for sx in (-1, 1) for sy in (-1, 1)]
    r = np.hypot(op.grid[:, 0], op.grid[:, 1])
    edges = np.linspace(0.0, float(np.hypot(hx, hy)), RADIAL_BINS + 1)
    which = np.clip(np.digitize(r, edges) - 1, 0, RADIAL_BINS - 1)
    radial = [float(cost_db(f[which == b].mean())) if np.any(which == b) else None for b in range(RADIAL_BINS)]

    area = Q_(4.0 * hx * hy, "um**2")
    n_c_formula, n_s_formula = mode_count(k_c, area), mode_count(kmax, area)
    n_pairs = M * (M + 1) // 2 if op.aperture_tx is op.aperture_rx else M * Q
    record = {
        "draw": int(seed),
        "n_elements": int(M),
        "n_nodes": int(op.n_nodes),
        "n_clutter_modes": int(W.n_clutter_modes),
        "n_clutter_formula": float(n_c_formula),
        "n_signal_formula": float(n_s_formula),
        "formula_db": float(null_cost_db(n_c_formula, n_s_formula)),          # the appendix's own counts
        "formula_grid_db": float(null_cost_db(W.n_clutter_modes, n_s_formula)),   # the grid's clutter count
        "pairs_floor_db": float(null_cost_db(W.n_clutter_modes, n_pairs)),    # N_c of the distinct Tx-Rx pairs
        "mean_db": float(cost_db(f.mean())),                                   # THE JUDGED STATISTIC
        "mean_fraction": float(f.mean()),
        "mean_of_db": float(db.mean()),
        "weighted_db": float(cost_db(np.sum(f * op.node_norm2) / np.sum(op.node_norm2))),
        "on_axis_db": float(cost_db(point_loss_fraction(op, W, 0.0, 0.0))),
        "corner_db": corners,
        "worst_corner_db": float(max(corners)),
        "best_corner_db": float(min(corners)),
        "max_db": float(db.max()),
        "min_db": float(db.min()),
        "p05_db": float(np.percentile(db, 5)),
        "p50_db": float(np.percentile(db, 50)),
        "p95_db": float(np.percentile(db, 95)),
        "radial_r_mm": [float(0.5e-3 * (edges[b] + edges[b + 1])) for b in range(RADIAL_BINS)],
        "radial_db": radial,
    }
    raw = {"loss_fraction_blocks": _block_means(f.reshape(op.grid_shape), MAP_BLOCKS)}
    return record, raw


def _interval(values) -> dict:
    """Mean, sd and the 95 % t-interval of the mean over draws."""
    from scipy.stats import t as student

    v = np.asarray(values, dtype=float)
    n = int(v.size)
    mean = float(v.mean()) if n else float("nan")
    if n < 2:
        return {"mean": mean, "sd": float("nan"), "ci95": [float("nan"), float("nan")], "n": n}
    sd = float(v.std(ddof=1))
    half = float(student.ppf(0.975, n - 1)) * sd / np.sqrt(n)
    return {"mean": mean, "sd": sd, "ci95": [mean - half, mean + half], "n": n}


def summarise(records: list) -> dict:
    """Cell-level summary over aperture draws: every statistic with its interval."""
    out = {k: _interval([r[k] for r in records]) for k in STATS}
    first = records[0]
    out.update({
        "n_draws": len(records),
        "n_elements": first["n_elements"], "n_nodes": first["n_nodes"],
        "n_clutter_modes": first["n_clutter_modes"], "n_clutter_formula": first["n_clutter_formula"],
        "n_signal_formula": first["n_signal_formula"], "formula_db": first["formula_db"],
        "formula_grid_db": first["formula_grid_db"], "pairs_floor_db": first["pairs_floor_db"],
        "radial_r_mm": first["radial_r_mm"],
        "radial_db": [float(np.mean([r["radial_db"][b] for r in records])) if all(r["radial_db"][b] is not None for r in records)
                      else None for b in range(RADIAL_BINS)],
    })
    return out


def _get_path(cfg: dict, dotted: str):
    d = cfg
    for k in dotted.split("."):
        d = d[k]
    return d


def signal_spectrum(cfg: dict, seed: int, nodes_per_side: int = 50) -> dict:
    """How many dimensions the point responses of the patch occupy: eigenvalues of the Gram of
    unit-norm point responses on a coarse lattice (``nodes_per_side``**2 nodes; the Gram of
    rank-1 matrices is the entry-wise product of the two one-way Grams). A diagnostic for the
    mode-count argument, not a judged number: the count depends on the threshold."""
    lam, z, na = acoustics(cfg)
    ap = build_aperture({**cfg, "array": {**cfg["array"], "layout_seed": int(seed)}}, lam, z, na)
    hx, _ = patch_half_um(cfg)
    coarse = copy.deepcopy(cfg)
    coarse.setdefault("operator", {})["quadrature_um"] = 2.0 * hx / nodes_per_side
    op = operator_for(coarse, ap, lam, z)
    G = (op.A_tx.conj().T @ op.A_tx) * (op.A_rx.conj().T @ op.A_rx)
    d = np.sqrt(np.real(np.diag(G)))
    lam_ = np.linalg.eigvalsh(G / np.outer(d, d))[::-1]
    lam_ = np.clip(lam_, 0.0, None) / np.sum(np.clip(lam_, 0.0, None))
    return {"n_nodes": int(op.n_nodes), "spacing_um": float(op.dx),
            "rank_1e-2": int(np.sum(lam_ > 1e-2 * lam_[0])), "rank_1e-4": int(np.sum(lam_ > 1e-4 * lam_[0])),
            "rank_1e-8": int(np.sum(lam_ > 1e-8 * lam_[0])),
            "participation": float(1.0 / np.sum(lam_ ** 2)),
            "largest_over_mean_of_formula": float(lam_[0] * mode_count(k_max(lam, na), Q_(4.0 * hx * hx, "um**2")))}


def _ladder(cfg: dict, outdir: Path, workers: int) -> dict:
    """The small 2-D ladder: mean depth per rho, and the cost of a level from its slope."""
    from experiments.sweep import run_sweep

    if RHO_AXIS not in cfg.get("sweep", {}):
        raise ValueError(f"{cfg.get('name')}: the ladder needs {RHO_AXIS} in the sweep")
    sweep = run_sweep(cfg, Path(outdir) / "ladder", n_workers=workers, body="experiments.ladder2d")
    cells = sorted(sweep["cells"], key=lambda c: float(c["cell"][RHO_AXIS]))
    rho = np.array([float(c["cell"][RHO_AXIS]) for c in cells])
    ell = np.array([c["summary"]["ell_realised"] for c in cells], dtype=float)          # (n_rho, n_seeds)
    n_levels = int(cfg["scene"]["n_levels"])
    gamma = float(cfg["scene"].get("gamma", 0.5))
    curve = discovery_curve(ell, rho, n_levels=n_levels)
    gate = float(cfg["estimator"]["gate_z_db"])

    def expected(rate: float, tie: float = 0.02) -> list:
        """Mean depth if level l is found once rho - rate * l clears the gate: one per level
        above it, one half for a level exactly on it (within ``tie`` levels). The reading the
        design fixed for 6.02 and 12.04 dB; it ignores where on the patch a level sits."""
        out = []
        for r in rho:
            margin = (r - gate) / rate
            out.append(float(sum(1.0 if margin - lv > tie else 0.5 if abs(margin - lv) <= tie else 0.0
                                 for lv in range(n_levels))))
        return out

    rows = [{"rho_agg_db": float(r), "hash": c["hash"], "ell_mean": c["summary"]["ell_realised_mean"],
             "ell_sd": c["summary"]["ell_realised_sd"], "ell": c["summary"]["ell_realised"],
             "false_features_per_seed": c["summary"]["false_features_per_seed"],
             "mean_abs_error_um": c["summary"]["mean_abs_error_um"],
             "stop_counts": c["summary"]["stop_counts"],
             "n_peeled_mean": float(np.mean([rec["n_peeled"] for rec in c["records"]])),
             "mean_null_loss_db_level0": c["summary"]["mean_null_loss_db_level0"]}
            for r, c in zip(rho, cells)]
    recs = [rec for c in cells for rec in c["records"]]
    return {
        "rows": rows, "n_levels": n_levels, "gamma": gamma, "n_seeds": int(ell.shape[1]),
        "w_um": float(np.mean([rec["w_um"] for rec in recs])),
        "w_worst_um": float(np.mean([rec["w_worst_um"] for rec in recs])),
        "n_clutter_modes": int(recs[0]["n_clutter_modes"]), "n_nodes": int(recs[0]["n_nodes"]),
        "mean_ell": curve["mean_ell"], "p_discovery": curve["p_discovery"],
        "rho50_db": curve["rho50_db"], "n_crossings": curve["n_crossings"],
        "db_per_level": curve["db_per_level"], "db_per_level_ci95": curve["db_per_level_ci95"],
        "db_per_level_secondary": curve["db_per_level_secondary"],
        "db_per_level_secondary_ci95": curve["db_per_level_secondary_ci95"],
        "predicted_db_per_level": {"appendix": db_per_octave(gamma), "srf_independent": db_per_octave(gamma, conditioning_term=False)},
        "expected_mean_ell": {"srf_independent": expected(db_per_octave(gamma, conditioning_term=False)),
                              "appendix": expected(db_per_octave(gamma))},
        "sweep": {k: v for k, v in sweep.items() if k != "cells"},
    }


def e14_null_cost_2d(cfg, outdir: Path, rng) -> dict:
    """E14: the null cost of a centroid on the patch against D.1's 0.238 dB, and a 2-D ladder."""
    from experiments.library import QUOTED, _listed            # late: library imports this module
    from experiments.sweep import run_sweep

    require_dim2(cfg)
    nc = cfg["null_cost"]
    workers = int(cfg.get("_workers", cfg["run"].get("n_workers", 1)))
    draws, draw_base, tol = int(nc["draws"]), int(nc.get("draw_base", 0)), float(nc["tolerance_db"])
    base = {k: v for k, v in cfg.items() if k != "sweep"}

    # 1. the null-cost study: one sweep per arm, each containing the reference cell
    arms, ref, ref_hash = {}, None, None
    for axis, values in nc["arms"].items():
        here = _get_path(cfg, axis)
        if here not in values:
            raise ValueError(f"null_cost.arms[{axis}] must contain the reference value {here!r}")
        sub = {**copy.deepcopy(base), "sweep": {axis: list(values)},
               "run": {**base["run"], "seeds": draws, "seed_base": draw_base}}
        sweep = run_sweep(sub, Path(outdir) / "null_cost", n_workers=workers, body="experiments.null_cost2d")
        arms[axis] = [{"value": c["cell"][axis], "hash": c["hash"], "reference": c["cell"][axis] == here, **c["summary"]}
                      for c in sweep["cells"]]
        cell = next(c for c in sweep["cells"] if c["cell"][axis] == here)
        if ref_hash is not None and cell["hash"] != ref_hash:
            raise ValueError(f"the reference cell of arm {axis} is not the reference cell of the other arms "
                             "(a value written as 20 in one place and 20.0 in another hashes differently)")
        ref, ref_hash = cell["summary"], cell["hash"]
    if ref is None:
        raise ValueError("null_cost.arms is empty: there is no reference cell")

    # 2. the judgement
    quoted = QUOTED[CLAIM]
    measured, ci = ref["mean_db"]["mean"], ref["mean_db"]["ci95"]
    agrees = bool(np.isfinite(measured) and abs(measured - quoted) <= tol)
    straddles = bool(ci[0] < quoted - tol < ci[1] or ci[0] < quoted + tol < ci[1])
    claims = {CLAIM: {
        "quoted": quoted, "measured": measured, "ci95": ci, "agrees": agrees,
        "note": f"measured = patch-averaged power loss of a point source through the 2-D clutter null, "
                f"-10 log10(1 - mean f) over {ref['n_nodes']} nodes, mean of {ref['n_draws']} aperture draws "
                f"(interval: 95 % over draws); agrees if within {tol:g} dB of the quoted figure, fixed in advance"
                f"{'; the interval crosses a tolerance edge' if straddles else ''}. On axis "
                f"{ref['on_axis_db']['mean']:.2f} dB, worst corner {ref['worst_corner_db']['mean']:.2f} dB; the mode count "
                f"alone gives {ref['formula_db']:.3f} dB with the appendix's counts ({ref['n_clutter_formula']:.1f} of "
                f"{ref['n_signal_formula']:.0f}) and {ref['formula_grid_db']:.3f} dB with the {ref['n_clutter_modes']} "
                f"modes of the periodic patch"}}
    claims = _listed(claims, cfg)

    # 3. diagnostics and the ladder
    spectrum = signal_spectrum(cfg, draw_base, int(nc.get("spectrum_nodes", 50)))
    ladder = _ladder(cfg, outdir, workers)
    return {
        "passed": bool(np.isfinite(measured)) and bool(ladder["rows"]),
        "reference": {"hash": ref_hash, "tolerance_db": tol, "quoted_db": quoted,
                      "difference_db": float(measured - quoted), **ref},
        "arms": arms,
        "signal_spectrum": spectrum,
        "ladder": ladder,
        "claims": claims,
        "supports": [k for k, c in claims.items() if c["agrees"]],
        "refutes": [k for k, c in claims.items() if not c["agrees"] and np.isfinite(c["measured"])],
        "violation_allowed": False,
    }
