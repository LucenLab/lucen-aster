"""E11, channel plumbing: does the existing operator describe what a front end produces for
bright static scatterers? (docs/design/measurement_chain.md, question (a).) Must pass.

The harness's forward data are a displacement taken as a source strength. Read as static
reflectivity they are a medium: each centroid a point scatterer of reflectivity A, the
clutter a sheet of reflectivity density c(x) per um. That medium goes through the
independent path -- time-domain traces (``asterism.synth``), then the front end
(``asterism.acquisition``) -- and must give the same matrix, the same two-way width and the
same peel as the direct path:

  width    profile(x) = |<Y(0), Y(x)>| / |Y(0)|**2 with every Y from the channel path (ungained,
           as in E1), half-maximum crossings by root finding: within W_REL_TOL of E1's 1084 um.
  static   one scatterer against ``Operator.K`` without and with the gate, and a 12 nm axial
           shift against the displacement kernel, at the experiment's size.
  ladder   per seed: ``forward_data.assemble`` (direct), the same scene and clutter through
           the channel path with the direct path's matrix noise added, both peeled with the same
           estimator: same sequence (count, stop reason) and every position within
           POSITION_TOL_CRB of a CRB of the direct path's.

Tolerances were fixed before the code was written. A failure is a result: it is traced to
this path or to ``forward.operator`` and reported, not tuned away.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from asterism.acquisition import frontend
from asterism.estimator.peel import peel
from asterism.estimator.whiten import clutter_basis
from asterism.forward.clutter import band_modes
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.primitives import Centroid, amplitude, position
from asterism.forward.psf import measure_psf
from asterism.forward.skull import sample_screen
from asterism.metrics.depth import ell_realised
from asterism.synth.scatter import combine, displaced, isolated, sheet
from asterism.units import Q_

from .channel_data import acquisition, channel_matrix
from .forward_data import acoustics, assemble, build_aperture, operator_for, sha256
from .ladder import peel_config

E1_W_PATCH_UM = 1084.0          # E1, run cda352e0c61c: patch operating point, 128 elements, layout_seed 0
W_REL_TOL = 0.005               # channel-path width against E1's
POSITION_TOL_CRB = 0.1          # channel-path peel positions against the direct path's, in CRB
STATIC_TOL = 1e-9               # static scatterer, no gate
GATED_TOL = 1e-6                # static scatterer, gated
SHIFT_TOL = 1e-6                # 12 nm shift against the displacement kernel
FIELD_TOL = 1e-9                # the clutter field recovered from the direct path's matrix


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _is_patch_point(cfg: dict) -> bool:
    ac, ar = cfg["acoustics"], cfg["array"]
    return (float(ac["frequency_mhz"]) == 2.0 and float(ac["na"]) == 0.30 and float(ac["focal_depth_mm"]) == 40.0
            and int(ar["n_elements"]) == 128 and int(ar.get("layout_seed", 0)) == 0
            and str(ar.get("kind", "random_sparse")) == "random_sparse")


def channel_width(cfg: dict) -> dict:
    """Two-way FWHM through the channel path, beside the direct path's (E1's definition)."""
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    acq = acquisition(cfg)
    Y0 = channel_matrix(acq, ap, isolated(Q_(0.0, "um"), z))
    n0 = float(np.real(np.vdot(Y0, Y0)))
    evaluations = [0]

    def above_half(x_um: float) -> float:
        evaluations[0] += 1
        return abs(np.vdot(Y0, channel_matrix(acq, ap, isolated(Q_(float(x_um), "um"), z)))) / n0 - 0.5

    reach = 1.02 * float(lam.to("um").magnitude) * float(z.to("um").magnitude) / float(ap.extent.to("um").magnitude)
    right = brentq(above_half, 0.0, reach, xtol=1e-3)
    left = brentq(above_half, -reach, 0.0, xtol=1e-3)
    w_channel = float(right - left)

    half = 12.0 * float(cfg["acoustics"]["w_paraxial_um"])
    rep = measure_psf(ap, ap, Q_([0.0, 0.0, z.to("um").magnitude], "um"), lam, Q_(np.linspace(-half, half, 12001), "um"), na)
    w_direct = float(rep.w_2way.to("um").magnitude)
    ref = E1_W_PATCH_UM if _is_patch_point(cfg) else None
    against = ref if ref is not None else w_direct
    return {"w_channel_um": w_channel, "w_direct_um": w_direct, "e1_reference_um": ref,
            "rel_to_e1": None if ref is None else w_channel / ref - 1.0,
            "rel_to_direct": w_channel / w_direct - 1.0, "tolerance": W_REL_TOL,
            "channel_evaluations": evaluations[0],
            "passed": bool(abs(w_channel / against - 1.0) <= W_REL_TOL)}


def static_plumbing(cfg: dict, rng: np.random.Generator) -> dict:
    """The three matrix-level must-pass numbers at this config's size, through one drawn screen."""
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    acq = acquisition(cfg)
    n = ap.n_elements
    screen = sample_screen(1, n, n, float(cfg["skull"]["gain_lognormal_sigma"]), rng)
    op = operator_for(cfg, ap, lam, z).with_gains(screen.gain_tx[0], screen.gain_rx[0])
    chi = 0.7 - 0.2j
    shift_nm = 12.0
    rows = []
    for x_um in (0.0, 10000.0, 20000.0):
        rest = isolated(Q_(x_um, "um"), z, chi=chi)
        K = op.K(Centroid(Q_(x_um, "um"), chi, 0))
        ungated = channel_matrix(acq, ap, rest, op.gain_tx, op.gain_rx, gated=False)
        gated = channel_matrix(acq, ap, rest, op.gain_tx, op.gain_rx)
        moved = channel_matrix(acq, ap, displaced(rest, Q_([0.0, 0.0, shift_nm], "nm")), op.gain_tx, op.gain_rx)
        dY = frontend.lock_in(np.stack([gated, moved]), [0.0, 1.0])
        mid = DisplacementOperator(dataclasses.replace(op, focal_depth=z + Q_(shift_nm / 2, "nm")), h=Q_(shift_nm / 2, "nm"))
        s = np.linalg.svd(dY, compute_uv=False)
        rows.append({"x_um": x_um, "static_ungated_rel": _rel(ungated, K), "static_gated_rel": _rel(gated, K),
                     "shift_rel": _rel(dY, mid.K(Centroid(Q_(x_um, "um"), shift_nm * chi, 0))),
                     "shift_over_rest": float(np.linalg.norm(dY) / np.linalg.norm(K)),
                     "shift_s2_over_s1": float(s[1] / s[0]), "shift_s3_over_s1": float(s[2] / s[0])})
    worst = {k: float(max(r[k] for r in rows)) for k in ("static_ungated_rel", "static_gated_rel", "shift_rel")}
    return {"rows": rows, "worst": worst,
            "tolerances": {"static_ungated_rel": STATIC_TOL, "static_gated_rel": GATED_TOL, "shift_rel": SHIFT_TOL},
            "passed": bool(worst["static_ungated_rel"] <= STATIC_TOL and worst["static_gated_rel"] <= GATED_TOL
                           and worst["shift_rel"] <= SHIFT_TOL)}


def recover_field(fd, cfg: dict) -> tuple:
    """(field in nm on the grid, relative misfit): the clutter field of a direct-path assembly,
    which keeps the matrix but not the field. The 21 mode coefficients are solved from
    Y - Y_signal - noise through the true operator."""
    k_c = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm")
    Y_clutter = fd.Y - fd.Y_signal - fd.noise
    B = clutter_basis(fd.grid, k_c, fd.op_true)
    coef = np.linalg.lstsq(B, Y_clutter.reshape(-1), rcond=None)[0]
    field = np.real(coef) @ band_modes(fd.grid, k_c)
    return field, _rel(fd.op_true.response(field), Y_clutter)


def _trace_summary(tr) -> dict:
    return {"x_um": [float(position(f.theta).to("um").magnitude) for f in tr.fits],
            "crb_um": [float(f.position_std.to("um").magnitude) for f in tr.fits],
            "amplitude": [float(abs(amplitude(f.theta))) for f in tr.fits],
            "kind": [type(f.theta).__name__.lower() for f in tr.fits],
            "stop_reason": tr.stop_reason,
            "residual_snr_db": [float(v) for v in tr.residual_snr_db]}


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw) for one seed: the direct ladder and the same ladder through the channel path."""
    if [str(k) for k in cfg["scene"]["kinds"]] != ["centroid"]:
        raise ValueError("E11 is a centroid-only ladder: a blob or an edge has no reflectivity reading "
                         "(their amplitude convention normalises the sheet away)")
    if int(cfg["skull"].get("spatial_modes", 0) or 0) != 0:
        raise ValueError("E11 needs a flat screen: the synthesiser takes one gain per element")
    fd = assemble(cfg, seed)
    acq = acquisition(cfg)
    op = fd.op_true
    ap, z = op.aperture_tx, op.focal_depth
    prims = list(fd.scene.primitives)

    field, field_rel = recover_field(fd, cfg)
    if field_rel > FIELD_TOL:
        raise AssertionError(f"clutter field recovered to {field_rel:.2e} only (tolerance {FIELD_TOL:g})")
    clutter_medium = sheet(fd.grid, z, density=field)
    static = fd.Y - fd.noise                                   # the direct path's noise-free matrix
    if prims:
        points = isolated(fd.scene.positions(), z, chi=fd.scene.amplitudes())
        signal_rel = _rel(channel_matrix(acq, ap, points, op.gain_tx, op.gain_rx), fd.Y_signal)
        medium = combine(points, clutter_medium)
    else:
        signal_rel, medium = 0.0, clutter_medium
    Y_static = channel_matrix(acq, ap, medium, op.gain_tx, op.gain_rx)
    matrix_rel = _rel(Y_static, static)
    Y_channel = Y_static + fd.noise                            # the matrix noise is shared

    pc = peel_config(cfg)
    direct = peel(fd.Y, fd.op_est, fd.whitener, fd.grid, fd.sigma, fd.w, pc)
    channel = peel(Y_channel, fd.op_est, fd.whitener, fd.grid, fd.sigma, fd.w, pc)
    d, c = _trace_summary(direct), _trace_summary(channel)
    paired = min(len(d["x_um"]), len(c["x_um"]))
    dx_crb = [abs(c["x_um"][i] - d["x_um"][i]) / d["crb_um"][i] for i in range(paired)]
    same = bool(len(d["x_um"]) == len(c["x_um"]) and d["kind"] == c["kind"] and d["stop_reason"] == c["stop_reason"])
    within = bool(all(v <= POSITION_TOL_CRB for v in dx_crb))
    truth = fd.scene.positions()

    record = {
        "seed": int(seed),
        "same_sequence": same,
        "positions_within_tolerance": within,
        "passed": bool(same and within),
        "max_dx_over_crb": float(max(dx_crb)) if dx_crb else 0.0,
        "dx_over_crb": [float(v) for v in dx_crb],
        "n_peeled_direct": len(d["x_um"]), "n_peeled_channel": len(c["x_um"]),
        "ell_realised_direct": int(ell_realised(direct.positions(), truth, fd.w)) if prims else 0,
        "ell_realised_channel": int(ell_realised(channel.positions(), truth, fd.w)) if prims else 0,
        "direct": d, "channel": c,
        "matrix_rel": matrix_rel,                              # channel-path static matrix against the direct one
        "signal_rel": signal_rel,                              # the centroids alone
        "field_recovery_rel": field_rel,
        "clutter_over_signal": float(np.linalg.norm(static - fd.Y_signal) / np.linalg.norm(fd.Y_signal)) if prims else float("inf"),
        "matrix_error_over_sigma": float(np.max(np.abs(Y_static - static)) / fd.sigma),
        "sigma": float(fd.sigma), "rho_agg_db": fd.rho_agg_db, "w_um": float(fd.w.to("um").magnitude),
        "n_scatterers": int(medium.n), "n_samples": acq.n_samples,
        "sha256_Y_direct": sha256(fd.Y), "sha256_Y_channel": sha256(Y_channel),
    }
    raw = {"x_direct_um": np.asarray(d["x_um"], dtype=float), "x_channel_um": np.asarray(c["x_um"], dtype=float),
           "crb_direct_um": np.asarray(d["crb_um"], dtype=float)}
    return record, raw


def summarise(records: list) -> dict:
    if not records:
        return {"n_seeds": 0, "passed": False}
    return {
        "n_seeds": len(records),
        "passed": bool(all(r["passed"] for r in records)),
        "same_sequence_fraction": float(np.mean([r["same_sequence"] for r in records])),
        "positions_within_tolerance_fraction": float(np.mean([r["positions_within_tolerance"] for r in records])),
        "max_dx_over_crb": float(max(r["max_dx_over_crb"] for r in records)),
        "position_tolerance_crb": POSITION_TOL_CRB,
        "max_matrix_rel": float(max(r["matrix_rel"] for r in records)),
        "max_signal_rel": float(max(r["signal_rel"] for r in records)),
        "max_matrix_error_over_sigma": float(max(r["matrix_error_over_sigma"] for r in records)),
        "mean_peels_direct": float(np.mean([r["n_peeled_direct"] for r in records])),
        "mean_peels_channel": float(np.mean([r["n_peeled_channel"] for r in records])),
        "ell_realised_direct": [int(r["ell_realised_direct"]) for r in records],
        "ell_realised_channel": [int(r["ell_realised_channel"]) for r in records],
        "failed_seeds": [int(r["seed"]) for r in records if not r["passed"]],
    }


def e11_channel_plumbing(cfg, outdir: Path, rng) -> dict:
    """The registered body: width and static plumbing once, then the ladder over the seeds."""
    from experiments.sweep import run_sweep

    width = channel_width(cfg)
    static = static_plumbing(cfg, rng)
    sweep = run_sweep(cfg, outdir, n_workers=int(cfg.get("_workers", cfg["run"].get("n_workers", 1))),
                      body="experiments.e11_seed")
    cell = sweep["cells"][0]                       # no sweep block: one cell, every seed in it
    ladder = cell["summary"]
    return {"passed": bool(width["passed"] and static["passed"] and ladder["passed"]),
            "width": width, "static": static, "ladder": ladder, "cell": cell["hash"],
            "claims": {}, "supports": [], "refutes": [], "violation_allowed": False,
            "sweep": {k: v for k, v in sweep.items() if k != "cells"}}
