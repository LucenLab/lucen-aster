"""E22's per-seed body: the estimator on data generated through a wave-simulated skull.

No estimator had been run on full-wave data: E13 measured operator errors, and every ladder so
far was peeled behind a screen the harness drew itself. Here one seed is one synthetic skull of
E13 (the seed draws it) and one scene behind it:

  truth      the harness's steering times the skull's transfer table on the ROI nodes
             (asterism.fullwave.tabulate; forward.transfer.TransferField): sources, the 8 nm
             band-limited clutter and the noise all go through it.
  model      what the estimator is given as its operator: one of the calibration models of E20
             (``fullwave.model``: M0 free space ... M5 the table itself), fitted to the TRUE
             table (experiments/skull_models.py). The model's error is what it cannot represent;
             nothing here is estimated from pilots (that is E23).
  null       ``estimator.null``: ``model`` (the modelled null on the estimator's operator: the
             clutter comes through wherever the model is wrong) | ``truth`` (the null built from
             the true operator: the ideal of a null learned from the data, which holds the
             clutter exactly and nothing of the model).
  peel       experiments/ladder.py: the peel with the joint refit, scored as everywhere else.

The data of a seed are the same bytes for every model and null: sigma is solved for the level-0
source through the true operator and the true null, and the scene, clutter and noise come from
their own stream of the seed (the skull has the seed's first).

Scored twice: strictly (a feature further than w / 10 from every truth is false), and after
registration (validate/remount.register finds the one rigid offset that puts the most features
on a truth; a model that only displaces the image as a whole is then forgiven, a model that
stretches it is not). The level-0 source's error over its bound, the peak of what is left when
the peel stops, and the noise-free template residue of the level-0 source through the null in
use (experiments/mismatch_data.py::template_residue) say why a cell fails.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from asterism.calibration.residual import model_residue
from asterism.estimator import detect
from asterism.estimator.whiten import build_whitener
from asterism.forward.clutter import sample_field
from asterism.forward.noise import measured_rho_agg_db, sample, sigma_for_rho_agg
from asterism.forward.primitives import generate_scene, position
from asterism.forward.transfer import TransferField
from asterism.fullwave import tabulate as tb
from asterism.geometry.na import k_max
from asterism.metrics.depth import ell_realised
from asterism.units import Q_
from asterism.validate.remount import register

from .forward_data import ForwardData, acoustics, build_aperture, operator_for, sha256, w_profile_for
from .ladder import estimate, peel_config
from .mismatch_data import template_residue
from .skull_models import models_for, with_case

NULLS = ("model", "truth")
DATA_STREAM = 22                 # scene, clutter and noise draw from default_rng([seed, DATA_STREAM]); the skull from seed
LONE_RMS_OVER_CRB = 1.10         # the brief: with the table itself a lone source's rms error is within this of its bound
DEPTH_MARGIN = 0.5               # a cell holds if its depth is within this many levels of the reference cell ...
FALSE_MARGIN = 0.2               # ... and it has at most this many more false features per seed


@dataclass
class SkullData(ForwardData):
    model: str = "M5"
    null: str = "truth"
    table: np.ndarray = None             # (M, N) the skull's transfer on the nodes
    model_table: np.ndarray = None       # (M, N) the estimator's
    table_x_um: np.ndarray = None
    n_model_unknowns: int = 0


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.reshape(-1)
    return v / np.linalg.norm(v)


def skull_operators(cfg: dict, seed: int, model: str | None) -> tuple:
    """(nominal operator, true operator, responses, Model or None, (w profile, lam, na)): the
    harness's operator on the solver's ROI nodes, and the same behind the skull of ``seed``."""
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    w_prof, _ = w_profile_for(cfg, ap, lam, z, na)
    op0 = operator_for(cfg, ap, lam, z)
    if model is None:                         # the table alone: no model is fitted (E23 brings its own)
        r, models = tb.responses(with_case(cfg), seed, cache=cfg.get("_fullwave_cache")), {}
    else:
        r, _, models = models_for(cfg, seed, only=[model])
    if op0.grid.shape != r.x_um.shape or not np.allclose(op0.grid, r.x_um, rtol=0, atol=1e-6):
        raise ValueError("the operator's nodes are not the table's: operator.quadrature_um must equal "
                         "fullwave.roi_point_um, over the same scene.roi_mm")
    if model is not None and model not in models:
        raise ValueError(f"fullwave.model {model!r} is not one of this config's models")
    op_true = op0.with_gains(TransferField.from_table(r.x_um, r.T))
    return op0, op_true, r, (models[model] if model is not None else None), (w_prof, lam, na)


def assemble_skull(cfg: dict, seed: int) -> SkullData:
    """Forward data for one seed (module docstring). Draw order: scene, clutter, noise."""
    cfg = with_case(cfg)
    null = str(cfg["estimator"].get("null", "truth"))
    if null not in NULLS:
        raise ValueError(f"estimator.null must be one of {NULLS} here, got {null!r}")
    name = str(cfg["fullwave"].get("model", "M5"))
    op0, op_true, r, model, (w_prof, lam, na) = skull_operators(cfg, seed, name)
    op_est = op_true if name == "M5" else op0.with_gains(TransferField.from_table(r.x_um, model.table))
    w = w_prof.at(Q_(0.0, "um"))
    grid = Q_(op0.grid, "um")
    kc, kmax = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm"), k_max(lam, na)
    rng = np.random.default_rng([int(seed), DATA_STREAM])

    scene = generate_scene(cfg, w, rng, w_profile=w_prof)
    Y_clutter = op_true.response(sample_field(grid, kc, Q_(float(cfg["clutter"]["amplitude_nm"]), "nm"), rng).magnitude[0])
    prims = list(scene.primitives)
    ref = min(prims, key=lambda p: p.level)
    W_true = build_whitener(op_true, kc, kmax)
    whitener = W_true if (null == "truth" or op_est is op_true) else build_whitener(op_est, kc, kmax)
    Y0 = op_true.K(ref)
    rho = float(cfg["noise"]["rho_agg_db"])
    sigma = sigma_for_rho_agg(_unit(W_true.apply_model(op_true.K(op_true.unit_amplitude(ref)))), Y0, rho)
    noise = sample(Y0.shape, sigma, rng)
    Y_signal = sum((op_true.K(p) for p in prims), np.zeros(Y0.shape, dtype=complex))
    Y = Y_signal + Y_clutter + noise

    measured = measured_rho_agg_db(_unit(whitener.apply_model(op_est.K(op_est.unit_amplitude(ref)))), Y0, sigma)
    leak = float("-inf")
    through = whitener.apply(Y_clutter)
    if np.linalg.norm(through) > 1e-10 * np.linalg.norm(Y_clutter):
        leak = float(detect.residual_snr_db(whitener.apply(through), op_est, whitener, grid, sigma))
    return SkullData(Y=Y, Y_signal=Y_signal, noise=noise, sigma=float(sigma), rho_agg_db=rho,
                     measured_rho_agg_db=float(measured), scene=scene, op_true=op_true, op_est=op_est, whitener=whitener,
                     grid=grid, w=w, w_profile=w_prof, reference=ref, clutter_leak_snr_db=leak,
                     model=name, null=null, table=r.T, model_table=model.table, table_x_um=r.x_um,
                     n_model_unknowns=int(model.n_unknowns))


def false_registered(peeled_um, truth_um, w_um: float, max_shift_um: float) -> int:
    """Features further than w / 10 from every truth once one rigid offset of the whole image,
    found from the two lists alone (validate/remount.register), has been taken out."""
    peeled, truth = np.asarray(peeled_um, dtype=float), np.asarray(truth_um, dtype=float)
    if not peeled.size:
        return 0
    if not truth.size:
        return int(peeled.size)
    d = float(register(Q_(truth, "um"), Q_(peeled, "um"), Q_(float(w_um), "um"), Q_(float(max_shift_um), "um")).to("um").magnitude)
    return int(np.sum(np.min(np.abs(peeled[:, None] - (truth[None, :] + d)), axis=1) > w_um / 10.0))


def score(fd, tr, op_used, max_shift_w: float) -> dict:
    """What a peel on ``fd`` found, scored against the scene (shared with E23)."""
    truth_um = fd.scene.positions().to("um").magnitude
    levels = fd.scene.levels()
    peeled = tr.positions()
    peeled_um = peeled.to("um").magnitude
    w_um = float(fd.w.to("um").magnitude)
    errors = [float(x - truth_um[np.argmin(np.abs(truth_um - x))]) for x in peeled_um]
    stds = [float(f.position_std.to("um").magnitude) for f in tr.fits]
    x0 = float(position(fd.reference).to("um").magnitude)
    hit = [i for i, x in enumerate(peeled_um) if abs(x - x0) <= w_um / 10.0]
    over_crb = float((peeled_um[hit[0]] - x0) / stds[hit[0]]) if hit and stds[hit[0]] > 0 else float("nan")
    return {"ell_realised": int(ell_realised(peeled, fd.scene.positions(), fd.w)), "n_levels": int(truth_um.size),
            "n_peeled": int(tr.ell), "n_false_features": int(np.sum(np.abs(np.asarray(errors)) > w_um / 10.0)) if errors else 0,
            "n_false_registered": false_registered(peeled_um, truth_um, w_um, float(max_shift_w) * w_um),
            "stop_reason": tr.stop_reason, "truth_x_um": truth_um.tolist(), "truth_level": levels.tolist(),
            "peel_x_um": peeled_um.tolist(), "position_error_um": errors, "position_std_um": stds,
            "level0_located": bool(hit), "level0_error_over_crb": over_crb,
            "residue_peak_db": float(tr.residual_snr_db[-1]) if tr.residual_snr_db else float("nan"),
            "model_error_level0": float(model_residue(op_used, fd.op_true, x0)),
            "w_um": w_um, "sigma": float(fd.sigma)}


def run_seed(cfg: dict, seed: int) -> tuple:
    cfg = with_case(cfg)
    fd = assemble_skull(cfg, seed)
    tr, op_used, W_used, _ = estimate(cfg, fd, peel_config(cfg))
    sk = cfg["fullwave"]["skull"]
    template = template_residue(fd, fd.reference)
    record = {"seed": int(seed), "kind": str(sk["kind"]), "thickness_mm": float(sk["thickness_mm"]),
              "model": fd.model, "null": fd.null, "n_model_unknowns": fd.n_model_unknowns,
              "rho_agg_db": fd.rho_agg_db, "measured_rho_agg_db": fd.measured_rho_agg_db,
              **score(fd, tr, op_used, float(cfg.get("score", {}).get("register_max_shift_w", 2.0))),
              "template": {k: float(v) for k, v in template.items()},
              "clutter_leak_snr_db": fd.clutter_leak_snr_db, "n_clutter_modes": int(W_used.n_clutter_modes),
              "sha256_Y": sha256(fd.Y)}
    return record, {"truth_x_um": np.asarray(record["truth_x_um"]), "peel_x_um": np.asarray(record["peel_x_um"])}


def _mean(records: list, key: str, sub: str | None = None) -> float:
    v = np.array([(r[key][sub] if sub else r[key]) for r in records], dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def summarise(records: list) -> dict:
    if not records:
        return {"n_seeds": 0}
    r0 = records[0]
    ell = np.array([r["ell_realised"] for r in records], dtype=float)
    z = np.array([r["level0_error_over_crb"] for r in records], dtype=float)
    z = z[np.isfinite(z)]
    stops = [r["stop_reason"] for r in records]
    return {"n_seeds": len(records), "kind": r0["kind"], "thickness_mm": r0["thickness_mm"], "model": r0["model"],
            "null": r0["null"], "n_model_unknowns": int(np.max([r["n_model_unknowns"] for r in records])),
            "rho_agg_db": r0["rho_agg_db"], "n_levels": int(r0["n_levels"]),
            "ell_realised_mean": float(ell.mean()), "ell_realised_sd": float(ell.std(ddof=1)) if ell.size > 1 else float("nan"),
            "false_features_per_seed": _mean(records, "n_false_features"),
            "false_registered_per_seed": _mean(records, "n_false_registered"),
            "level0_located_fraction": float(np.mean([r["level0_located"] for r in records])),
            "level0_mean_error_over_crb": float(z.mean()) if z.size else float("nan"),
            "level0_rms_error_over_crb": float(np.sqrt(np.mean(z**2))) if z.size else float("nan"),
            "level0_error_over_crb": [float(v) for v in z],
            "residue_peak_db": _mean(records, "residue_peak_db"),
            "template_eps_r": _mean(records, "template", "eps_r"),
            "template_shift_over_crb": float(np.mean([abs(r["template"]["shift_um"]) / r["template"]["crb_um"] for r in records])),
            "template_residue_peak_db": _mean(records, "template", "residue_peak_db"),
            "model_error_level0": _mean(records, "model_error_level0"),
            "clutter_leak_snr_db": _mean(records, "clutter_leak_snr_db"),
            "measured_rho_agg_db": _mean(records, "measured_rho_agg_db"),
            "stop_reasons": {s: stops.count(s) for s in sorted(set(stops))}}


def holds(cell: dict, reference: dict) -> bool:
    """A cell holds against its reference (the same data peeled with the true field) if its depth
    is within DEPTH_MARGIN of the reference's and it has at most FALSE_MARGIN more false features
    per seed, scored strictly."""
    return bool(cell["ell_realised_mean"] >= reference["ell_realised_mean"] - DEPTH_MARGIN
                and cell["false_features_per_seed"] <= reference["false_features_per_seed"] + FALSE_MARGIN)


def lone_config(cfg: dict) -> dict:
    """The lone-source sweep of E22: one source, the table itself as the model, every other axis kept."""
    out = copy.deepcopy(cfg)
    out["scene"]["n_levels"] = 1
    out["sweep"] = {**out.get("sweep", {}), "fullwave.model": ["M5"]}
    return out
