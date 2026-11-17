"""The per-seed body shared by E3, E4 (and E6 with an empty scene): assemble, peel, score.

Returns a JSON-serialisable record plus the small raw arrays. The estimator switches
(refit, split guard, rejection policy, width treatment) come from ``estimator.*`` and are
recorded in every record.
"""

from __future__ import annotations

import numpy as np

from asterism.estimator.fit import nulled_model
from asterism.estimator.peel import PeelConfig, PeelTrace, peel
from asterism.forward.primitives import position
from asterism.metrics.depth import deepest_level, ell_realised
from asterism.units import Q_

from .forward_data import assemble, sha256


def peel_config(cfg: dict) -> PeelConfig:
    est, sc = cfg["estimator"], cfg["scene"]
    variant = str(est.get("variant", "greedy"))
    return PeelConfig(
        gate_z_db=float(est["gate_z_db"]),
        ell_max=int(est["ell_max"]),
        refit=bool(est.get("refit", False)) or variant == "refit",
        refit_max_passes=int(est.get("refit_max_passes", 5)),
        split_guard=bool(est.get("split_guard", False)),
        on_reject=str(est.get("on_reject", "stop")),
        project_accepted_gains=bool(est.get("project_accepted_gains", False)),
        width_nuisance=str(est.get("width_nuisance", "none")),
        kind_reselect=bool(est.get("kind_reselect", False)),
        kinds=tuple(str(k) for k in sc["kinds"]),
        widths={"boundary": Q_(float(sc.get("boundary_sigma_um", 50.0)), "um"),
                "blob": Q_(float(sc.get("blob_width_um", 300.0)), "um")},
    )


def oracle_peel(fd, pc: PeelConfig):
    """E5's oracle branch: every true primitive, strongest first, refined jointly from its
    true position (refit.joint_refit with the truth as the starting fits). Sources whose
    fitted evidence falls below the gate are not counted: the bound is "positions known",
    not "gate ignored"."""
    from asterism.estimator import fit as fitmod
    from asterism.estimator.refit import joint_refit
    from asterism.units import amplitude_ratio_from_db

    tr = PeelTrace()
    prims = sorted(fd.scene.primitives, key=lambda p: p.level)
    if not prims:
        tr.stop_reason = "oracle: empty scene"
        return tr
    fits0 = [fitmod.Fit(theta=p, position_std=Q_(float("nan"), "um"), loglik=0.0, converged=True, n_evaluations=0)
             for p in prims]
    res = joint_refit(fd.Y, fits0, fd.op_est, fd.whitener, fd.sigma, fd.w, max_passes=pc.refit_max_passes, grid=fd.grid,
                      width_nuisance=pc.width_nuisance)
    gate = float(amplitude_ratio_from_db(pc.gate_z_db))
    kept = []
    for f in res.fits:
        if f.evidence < gate:
            break
        kept.append(f)
    tr.fits = kept
    tr.refit_passes.append(res.passes)
    tr.refit_shifts_um.append(res.shifts_um)
    tr.stop_reason = "oracle: gate" if len(kept) < len(res.fits) else "oracle: all levels"
    return tr


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw) for one seed. ``raw`` holds arrays for raw.npz."""
    fd = assemble(cfg, seed)
    pc = peel_config(cfg)
    variant = str(cfg["estimator"].get("variant", "greedy"))
    if variant == "oracle_position":
        tr = oracle_peel(fd, pc)
    else:
        tr = peel(fd.Y, fd.op_est, fd.whitener, fd.grid, fd.sigma, fd.w, pc)

    truth = fd.scene.positions()
    truth_um = truth.to("um").magnitude
    levels = fd.scene.levels()
    peeled = tr.positions()
    peeled_um = peeled.to("um").magnitude
    errors = [float(x - truth_um[np.argmin(np.abs(truth_um - x))]) if truth_um.size else float("nan")
              for x in peeled_um]
    peel_kinds = [type(f.theta).__name__.lower() for f in tr.fits]
    truth_kinds = fd.scene.kinds()
    tol_um = float(fd.w.to("um").magnitude) / 10
    # a feature in the right place (within w/10 of a truth) named as another kind
    wrong_kind = [bool(truth_um.size and abs(e) <= tol_um and k != truth_kinds[int(np.argmin(np.abs(truth_um - x)))])
                  for x, e, k in zip(peeled_um, errors, peel_kinds)]

    r_final = fd.whitener.apply(fd.Y)
    for f in tr.fits:
        r_final = r_final - nulled_model(f, fd.op_est, fd.whitener)

    record = {
        "seed": int(seed),
        "ell_realised": int(ell_realised(peeled, truth, fd.w)) if truth_um.size else 0,
        "deepest_level": int(deepest_level(peeled, truth, levels, fd.w)) if truth_um.size else -1,
        "n_peeled": int(tr.ell),
        "n_false_features": int(np.sum(np.abs(np.asarray(errors, dtype=float)) > float(fd.w.to("um").magnitude) / 10)) if errors else 0,
        "n_levels": int(truth_um.size),
        "ceiling_hit": tr.stop_reason == "ell_max",
        "stop_reason": tr.stop_reason,
        "truth_x_um": truth_um.tolist(),
        "truth_level": levels.tolist(),
        "truth_kind": truth_kinds,
        "truth_amplitude_nm": np.abs(fd.scene.amplitudes()).tolist(),
        "peel_x_um": peeled_um.tolist(),
        "peel_kind": peel_kinds,
        "n_wrong_kind": int(sum(wrong_kind)),
        "kind_swaps": [[int(n), int(k), a, b, float(g)] for n, k, a, b, g in tr.kind_swaps],
        "peel_amplitude_nm": [float(abs(getattr(f.theta, "amplitude", getattr(f.theta, "A", 0)))) for f in tr.fits],
        "position_error_um": errors,
        "position_std_um": [float(f.position_std.to("um").magnitude) for f in tr.fits],
        "score": [float(f.score) for f in tr.fits],
        "converged": [bool(f.converged) for f in tr.fits],
        "residual_snr_db": [float(v) for v in tr.residual_snr_db],
        "orthogonality": [[float(v) for v in o] for o in tr.orthogonality],
        "rho_agg_db": fd.rho_agg_db,
        "measured_rho_agg_db": fd.measured_rho_agg_db,
        "sigma": float(fd.sigma),
        "w_um": float(fd.w.to("um").magnitude),
        "w_worst_um": float(fd.w_profile.worst.to("um").magnitude),
        "min_gap_local_w": float(fd.scene.min_gap_local_w()),
        "implied_gamma": fd.scene.implied_gamma,
        "null_loss_db": fd.null_loss_db,
        "mf_snr_db": fd.mf_snr_db,
        "sensitivity_db": fd.sensitivity_db,
        "clutter_leak_snr_db": fd.clutter_leak_snr_db,
        "n_clutter_modes": int(fd.whitener.n_clutter_modes),
        "null_cost_db": float(fd.whitener.null_cost_db),
        "variant": variant,
        "split_guard": bool(pc.split_guard),
        "on_reject": pc.on_reject,
        "refit": bool(pc.refit),
        "width_nuisance": pc.width_nuisance,
        "kind_reselect": bool(pc.kind_reselect),
        "guard_verdicts": [{"accept": v.accept, "reason": v.reason, "llr": float(v.llr) if np.isfinite(v.llr) else None,
                            "penalty": float(v.penalty)} for v in tr.guard],
        "n_suppressed": len(tr.suppressed),
        "refit_passes": [int(p) for p in tr.refit_passes],
        "null_dims": [int(d) for d in tr.null_dims],
        "sha256_Y": sha256(fd.Y),
        "sha256_residual": sha256(r_final),
    }
    raw = {"truth_x_um": truth_um, "truth_level": levels, "peel_x_um": peeled_um,
           "residual_snr_db": np.asarray(tr.residual_snr_db, dtype=float)}
    if bool(cfg["run"].get("save_raw_matrices", False)):
        raw.update({"Y": fd.Y, "Y_signal": fd.Y_signal, "residual": r_final})
    return record, raw


def summarise(records: list) -> dict:
    """Cell-level summary of per-seed records."""
    ell = np.array([r["ell_realised"] for r in records], dtype=float)
    return {
        "n_seeds": len(records),
        "ell_realised_mean": float(ell.mean()) if ell.size else float("nan"),
        "ell_realised_sd": float(ell.std(ddof=1)) if ell.size > 1 else float("nan"),
        "ell_realised": ell.astype(int).tolist(),
        "ceiling_hit_fraction": float(np.mean([r["ceiling_hit"] for r in records])) if records else 0.0,
        "n_levels": int(records[0]["n_levels"]) if records else 0,
        "stop_reasons": sorted({r["stop_reason"] for r in records}),
        "mean_abs_error_um": float(np.mean([abs(e) for r in records for e in r["position_error_um"]])) if any(r["position_error_um"] for r in records) else float("nan"),
        "mean_null_loss_db_level0": float(np.mean([r["null_loss_db"][int(np.argmin(r["truth_level"]))] for r in records if r["null_loss_db"]])) if any(r["null_loss_db"] for r in records) else float("nan"),
    }
