"""The per-seed ladder body on a patch: assemble, peel, score (the sibling of ladder.py).

Same record, with positions as (x, y) pairs and every distance Euclidean: a peel is correct
within w/10 of an unclaimed truth, a false feature is a peel further than w/10 from every
truth. The peel is the greedy one (no split guard, no refit: stage 1); the switches are read
from ``estimator.*`` as in 1-D and an unsupported one raises.

Returns a JSON-serialisable record plus the small raw arrays; nothing in either depends on
wall time, so a pooled sweep writes the bytes a serial one does.
"""

from __future__ import annotations

import numpy as np

from asterism.estimator.fit2d import nulled_model
from asterism.estimator.peel import PeelConfig
from asterism.estimator.peel2d import peel
from asterism.metrics.depth2d import deepest_level, ell_realised
from asterism.units import db_from_amplitude_ratio

from .forward_data2d import assemble, sha256


def peel_config(cfg: dict) -> PeelConfig:
    est, sc = cfg["estimator"], cfg["scene"]
    variant = str(est.get("variant", "greedy"))
    if variant != "greedy":
        raise NotImplementedError(f"estimator.variant {variant!r}: the 2-D peel is the greedy one (stage 1)")
    return PeelConfig(
        gate_z_db=float(est["gate_z_db"]),
        ell_max=int(est["ell_max"]),
        refit=bool(est.get("refit", False)),
        split_guard=bool(est.get("split_guard", False)),
        on_reject=str(est.get("on_reject", "stop")),
        project_accepted_gains=bool(est.get("project_accepted_gains", False)),
        kinds=tuple(str(k) for k in sc["kinds"]),
    )


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw) for one seed. ``raw`` holds arrays for raw.npz."""
    fd = assemble(cfg, seed)
    pc = peel_config(cfg)
    tr = peel(fd.Y, fd.op_est, fd.whitener, fd.grid, fd.sigma, fd.w, pc)

    truth = fd.scene.positions()
    truth_um = truth.to("um").magnitude
    levels = fd.scene.levels()
    peeled = tr.positions()
    peeled_um = peeled.to("um").magnitude
    errors = []                                   # per peel: (dx, dy) to the nearest truth
    for p in peeled_um:
        if truth_um.shape[0]:
            j = int(np.argmin(np.hypot(truth_um[:, 0] - p[0], truth_um[:, 1] - p[1])))
            errors.append([float(p[0] - truth_um[j, 0]), float(p[1] - truth_um[j, 1])])
        else:
            errors.append([float("nan"), float("nan")])
    dist = [float(np.hypot(*e)) for e in errors]
    w_um = float(fd.w.to("um").magnitude)

    r_final = fd.whitener.apply(fd.Y)
    for f in tr.fits:
        r_final = r_final - nulled_model(f, fd.op_est, fd.whitener)

    record = {
        "seed": int(seed),
        "ell_realised": int(ell_realised(peeled, truth, fd.w)) if truth_um.shape[0] else 0,
        "deepest_level": int(deepest_level(peeled, truth, levels, fd.w)) if truth_um.shape[0] else -1,
        "n_peeled": int(tr.ell),
        "n_false_features": int(np.sum(np.asarray(dist) > w_um / 10)) if dist else 0,
        "n_levels": int(truth_um.shape[0]),
        "ceiling_hit": tr.stop_reason == "ell_max",
        "stop_reason": tr.stop_reason,
        "truth_xy_um": truth_um.tolist(),
        "truth_level": levels.tolist(),
        "truth_kind": fd.scene.kinds(),
        "truth_amplitude_nm": np.abs(fd.scene.amplitudes()).tolist(),
        "peel_xy_um": peeled_um.tolist(),
        "peel_amplitude_nm": [float(abs(f.theta.amplitude)) for f in tr.fits],
        "position_error_um": errors,
        "position_distance_um": dist,
        "position_std_um": [[float(v) for v in f.position_std.to("um").magnitude] for f in tr.fits],
        "score": [float(f.score) for f in tr.fits],
        "converged": [bool(f.converged) for f in tr.fits],
        "evidence_db": [float(db_from_amplitude_ratio(f.evidence)) if f.evidence > 0 else None for f in tr.fits],
        "residual_snr_db": [float(v) for v in tr.residual_snr_db],
        "orthogonality": [[float(v) for v in o] for o in tr.orthogonality],
        "rho_agg_db": fd.rho_agg_db,
        "measured_rho_agg_db": fd.measured_rho_agg_db,
        "sigma": float(fd.sigma),
        "w_um": w_um,
        "w_worst_um": float(fd.w_profile.worst.to("um").magnitude),
        "min_gap_local_w": float(fd.scene.min_gap_local_w()),
        "implied_gamma": fd.scene.implied_gamma,
        "null_loss_db": fd.null_loss_db,
        "mf_snr_db": fd.mf_snr_db,
        "sensitivity_db": fd.sensitivity_db,
        "clutter_leak_snr_db": fd.clutter_leak_snr_db,
        "clutter_to_level0_db": fd.clutter_to_level0_db,
        "n_clutter_modes": int(fd.whitener.n_clutter_modes),
        "null_cost_db": float(fd.whitener.null_cost_db),
        "n_nodes": int(fd.op_est.n_nodes),
        "variant": "greedy",
        "split_guard": bool(pc.split_guard),
        "refit": bool(pc.refit),
        "sha256_Y": sha256(fd.Y),
        "sha256_residual": sha256(r_final),
    }
    raw = {"truth_xy_um": truth_um, "truth_level": levels, "peel_xy_um": peeled_um,
           "residual_snr_db": np.asarray(tr.residual_snr_db, dtype=float)}
    if bool(cfg["run"].get("save_raw_matrices", False)):
        raw.update({"Y": fd.Y, "Y_signal": fd.Y_signal, "residual": r_final})
    return record, raw


def summarise(records: list) -> dict:
    """Cell-level summary of per-seed records (the keys of ladder.summarise)."""
    ell = np.array([r["ell_realised"] for r in records], dtype=float)
    dist = [d for r in records for d in r["position_distance_um"]]
    lvl0 = [r["null_loss_db"][int(np.argmin(r["truth_level"]))] for r in records if r["null_loss_db"]]
    stops = [r["stop_reason"] for r in records]
    return {
        "n_seeds": len(records),
        "ell_realised_mean": float(ell.mean()) if ell.size else float("nan"),
        "ell_realised_sd": float(ell.std(ddof=1)) if ell.size > 1 else float("nan"),
        "ell_realised": ell.astype(int).tolist(),
        "ceiling_hit_fraction": float(np.mean([r["ceiling_hit"] for r in records])) if records else 0.0,
        "n_levels": int(records[0]["n_levels"]) if records else 0,
        "stop_reasons": sorted(set(stops)),
        "stop_counts": {k: stops.count(k) for k in sorted(set(stops))},
        "false_features_per_seed": float(np.mean([r["n_false_features"] for r in records])) if records else float("nan"),
        "mean_abs_error_um": float(np.mean(dist)) if dist else float("nan"),
        "mean_null_loss_db_level0": float(np.mean(lvl0)) if lvl0 else float("nan"),
    }
