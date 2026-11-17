"""The per-seed body of E21 and E24: one ladder behind a hardware error, peeled and scored.

One seed is ``mismatch_data.assemble_mismatch`` (the truth through a transfer, the null named
by ``estimator.null``), the peel of ``ladder.estimate``, and three kinds of score:

  strict       as everywhere else: a peel further than w / 10 from every truth is a false feature
  registered   the same after the rigid offset between the truth and the peeled list is taken
               out (``validate.remount.register``, up to REGISTER_MAX_W w): what a registration
               against fiducials or another mount would forgive
  first order  ``mismatch_data.template_residue`` on every true primitive, noise-free and alone:
               the nulled template residue eps_r, the position shift no noise average removes,
               and the peak the residue of that primitive shows on the estimator's map

The error size is ``mismatch.size``, or, when ``mismatch.step`` is set, the step-th of
``mismatch.steps`` sizes log-spaced over a factor ``mismatch.span`` about ``mismatch.centre``
(a number, or a table by family, then null, then clutter rms in nm): the sweep axis is the step,
so every family, null and clutter level gets a ladder of sizes around ITS expected threshold.
"""

from __future__ import annotations

import copy

import numpy as np

from asterism.calibration.residual import model_residue
from asterism.metrics.depth import ell_realised
from asterism.units import Q_
from asterism.validate.remount import register

from .forward_data import sha256
from .ladder import estimate, peel_config
from .mismatch_data import assemble_mismatch, template_residue

REGISTER_MAX_W = 0.5         # the rigid offset a registration may take out, in two-way widths
LEVEL0_REACH_W = 0.5         # the level-0 feature is the peel nearest its truth, within this many w


def error_size(cfg: dict) -> float:
    """``mismatch.size``, or the ``mismatch.step``-th size of the ladder (module docstring)."""
    mm = cfg.get("mismatch", {}) or {}
    step = mm.get("step")
    if step is None:
        return float(mm.get("size", 0.0) or 0.0)
    centre = mm["centre"]
    for key in (str(mm.get("family", "none")), str(cfg["estimator"].get("null", "model")),
                f"{float(cfg['clutter']['amplitude_nm']):g}"):
        if isinstance(centre, dict):
            centre = centre[key]
    n = int(mm.get("steps", 8))
    return float(centre) * float(mm.get("span", 100.0)) ** ((float(step) - (n - 1) / 2) / (n - 1))


def resolved(cfg: dict) -> dict:
    """``cfg`` with ``mismatch.size`` filled in from the step ladder."""
    out = copy.deepcopy(cfg)
    out.setdefault("mismatch", {})["size"] = error_size(cfg)
    return out


def _nearest(truth_um: np.ndarray, x_um: np.ndarray) -> list:
    return [float(x - truth_um[np.argmin(np.abs(truth_um - x))]) for x in x_um]


def score_positions(truth_um, peeled_um, w_um: float) -> dict:
    """Depth and false features of a peeled list (in peel order) against the truth, strictly and
    after the rigid offset between the two lists is registered out."""
    truth_um, peeled_um = np.asarray(truth_um, dtype=float), np.asarray(peeled_um, dtype=float)
    truth, w = Q_(truth_um, "um"), Q_(float(w_um), "um")
    tol = float(w_um) / 10
    errors = _nearest(truth_um, peeled_um)
    shift = (float(register(truth, Q_(peeled_um, "um"), w, Q_(REGISTER_MAX_W * float(w_um), "um")).to("um").magnitude)
             if peeled_um.size else 0.0)
    errors_reg = _nearest(truth_um, peeled_um - shift)
    return {"ell_realised": int(ell_realised(Q_(peeled_um, "um"), truth, w)) if peeled_um.size else 0,
            "ell_registered": int(ell_realised(Q_(peeled_um - shift, "um"), truth, w)) if peeled_um.size else 0,
            "n_false_features": int(np.sum(np.abs(errors) > tol)) if errors else 0,
            "n_false_registered": int(np.sum(np.abs(errors_reg) > tol)) if errors_reg else 0,
            "registered_offset_um": shift, "position_error_um": errors}


def run_seed(cfg: dict, seed: int) -> tuple:
    cfg = resolved(cfg)
    fd = assemble_mismatch(cfg, seed)
    pc = peel_config(cfg)
    tr, _, W_used, _ = estimate(cfg, fd, pc)

    truth_um, levels = fd.scene.positions().to("um").magnitude, fd.scene.levels()
    peeled_um = tr.positions().to("um").magnitude
    w_um = float(fd.w.to("um").magnitude)
    score = score_positions(truth_um, peeled_um, w_um)

    # level 0: the peel nearest its truth (the strongest source; an operator error moves it)
    i0 = int(np.argmin(levels))
    x0 = float(truth_um[i0])
    j0 = int(np.argmin(np.abs(peeled_um - x0))) if peeled_um.size else -1
    found0 = j0 >= 0 and abs(peeled_um[j0] - x0) <= LEVEL0_REACH_W * w_um
    first = [template_residue(fd, p) for p in fd.scene.primitives]
    res0 = first[i0]
    # the same fit with the clutter in: what the null lets through moves the fit as well (a diagnostic;
    # the shift the bias is judged against is the template's alone, fixed before the first run)
    with_clutter = template_residue(fd, fd.scene.primitives[i0], extra=fd.Y - fd.Y_signal - fd.noise)

    record = {
        "seed": int(seed), "family": fd.family, "size": float(fd.size), "null": fd.null, "calibrate": fd.calibrate,
        "rho_agg_db": float(fd.rho_agg_db), "clutter_nm": float(cfg["clutter"]["amplitude_nm"]),
        "n_levels": int(truth_um.size), "n_peeled": int(tr.ell), **score,
        "stop_reason": tr.stop_reason,
        "truth_x_um": truth_um.tolist(), "truth_level": levels.tolist(), "peel_x_um": peeled_um.tolist(),
        "position_std_um": [float(f.position_std.to("um").magnitude) for f in tr.fits],
        "level0_x_um": x0, "level0_found": bool(found0),
        "level0_error_um": float(peeled_um[j0] - x0) if found0 else None,
        "level0_std_um": float(tr.fits[j0].position_std.to("um").magnitude) if found0 else None,
        "level0_shift_um": float(res0["shift_um"]), "level0_crb_um": float(res0["crb_um"]),
        "level0_shift_with_clutter_um": float(with_clutter["shift_um"]),
        "eps_r": float(res0["eps_r"]), "eps_r_worst": float(max(r["eps_r"] for r in first)),
        "shift_um": [float(r["shift_um"]) for r in first],
        "template_peak_db": float(max(r["residue_peak_db"] for r in first)),
        "residue_peak_db": float(tr.residual_snr_db[-1]) if tr.residual_snr_db else float("nan"),
        "model_residue": float(model_residue(fd.op_est, fd.op_true, x0)),
        "amplitude_ratio": float(res0["amplitude_ratio"]),
        "clutter_leak_snr_db": float(fd.clutter_leak_snr_db), "measured_rho_agg_db": float(fd.measured_rho_agg_db),
        "n_clutter_modes": int(W_used.n_clutter_modes), "w_um": w_um, "sigma": float(fd.sigma),
        "sha256_Y": sha256(fd.Y),
    }
    return record, {"truth_x_um": truth_um, "peel_x_um": peeled_um}


def _mean(values) -> float:
    v = np.array([x for x in values if x is not None], dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def summarise(records: list) -> dict:
    """Cell summary. The level-0 bias is the mean signed error of the level-0 feature over the
    seeds that found it; ``bias_minus_shift`` is the mean of (error - noise-free shift) over the
    same seeds with its standard error: the prediction is that it is zero."""
    if not records:
        return {"n_seeds": 0}
    ell = np.array([r["ell_realised"] for r in records], dtype=float)
    found = [r for r in records if r["level0_found"]]
    err = np.array([r["level0_error_um"] for r in found], dtype=float)
    diff = err - np.array([r["level0_shift_um"] for r in found], dtype=float)
    with_clutter = [r.get("level0_shift_with_clutter_um") for r in found]
    diff_c = err - np.array(with_clutter, dtype=float) if found and None not in with_clutter else np.zeros(0)

    def se(v):
        return float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")

    crb = _mean(r["level0_std_um"] for r in found)
    bias = float(err.mean()) if err.size else float("nan")
    return {
        "n_seeds": len(records), "n_levels": int(records[0]["n_levels"]),
        "family": records[0]["family"], "size": float(records[0]["size"]), "null": records[0]["null"],
        "calibrate": records[0]["calibrate"], "rho_agg_db": records[0].get("rho_agg_db"),
        "clutter_nm": records[0].get("clutter_nm"),
        "ell_realised_mean": float(ell.mean()), "ell_realised_sd": float(ell.std(ddof=1)) if ell.size > 1 else float("nan"),
        "ell_realised": ell.astype(int).tolist(),
        "ell_registered_mean": _mean(r["ell_registered"] for r in records),
        "false_features_per_seed": _mean(r["n_false_features"] for r in records),
        "false_registered_per_seed": _mean(r["n_false_registered"] for r in records),
        "registered_offset_um": _mean(r["registered_offset_um"] for r in records),
        "level0_found": len(found) / len(records),
        "level0_bias_um": bias, "level0_bias_se_um": se(err), "level0_crb_um": crb,
        "level0_bias_over_crb": float(bias / crb) if np.isfinite(crb) and crb > 0 else float("nan"),
        "level0_rms_um": float(np.sqrt(np.mean(err**2))) if err.size else float("nan"),
        "level0_shift_um": _mean(r["level0_shift_um"] for r in found),
        "level0_abs_shift_um": _mean(abs(r["level0_shift_um"]) for r in records),
        "level0_abs_shift_over_crb": _mean(abs(r["level0_shift_um"]) / r["level0_crb_um"] for r in records),
        "bias_minus_shift_um": float(diff.mean()) if diff.size else float("nan"), "bias_minus_shift_se_um": se(diff),
        "bias_minus_shift_with_clutter_um": float(diff_c.mean()) if diff_c.size else float("nan"),
        "bias_minus_shift_with_clutter_se_um": se(diff_c),
        "eps_r": _mean(r["eps_r"] for r in records), "eps_r_worst": _mean(r["eps_r_worst"] for r in records),
        "model_residue": _mean(r["model_residue"] for r in records),
        "residue_peak_db": _mean(r["residue_peak_db"] for r in records),
        "template_peak_db": _mean(r["template_peak_db"] for r in records),
        "clutter_leak_snr_db": _mean(r["clutter_leak_snr_db"] for r in records),
        "measured_rho_agg_db": _mean(r["measured_rho_agg_db"] for r in records),
        "stop_reasons": sorted({r["stop_reason"] for r in records}),
    }
