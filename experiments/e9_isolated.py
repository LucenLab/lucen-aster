"""E9's per-seed body: one primitive alone on the patch. Three questions a ladder cannot answer.

A ladder's level-0 error is the ladder bias (other sources' ghosts), not the precision of the
instrument, and its depth says nothing about what an unknown width costs. So these three
claims of the appendix are judged on a scene with exactly one primitive (``e9.mode``):

precision   C.4, "isolated-source centroid precision 1.57 um" at 48 dB. One primitive of
            ``scene.kinds[0]`` at ``e9.x_mm`` (jittered by +-e9.jitter_um so that it does not
            sit on a quadrature node), a fresh screen, clutter and noise per seed, one peel:
            the error of the fit, with its CRB.
eps_floor   C.3.3, "reaching 5 um needs eps_cal = 1.9e-3 at p = 1". The same scene at an SNR
            where noise is out of the picture (``noise.rho_agg_db`` 84: CRB 0.02 um), against
            ``calibration.epsilon_cal``, with and without clutter and with and without the leak
            projection: what is left is the floor a calibration error puts under the position.
parity      C.3.1, "unknown contrast and unknown PSF broadening are exactly orthogonal to
            edge position and cost 0.00 dB". No data are drawn: for one screen per seed and a
            line of positions across the ROI, the position CRB of an edge (and of a blob) after
            the null, with the nuisances the claim names known and unknown. Costs are ratios of
            standard deviations in dB. Real parameters throughout: contrast A is one real
            number in the appendix's edge model; the harness fits a COMPLEX amplitude (an
            unknown carrier phase), and that cost is reported beside the claim's.
width       What the instrument can say about SIZE. No data: the Cramer-Rao bound on the width
            of a blob (and on the sigma of an edge) when position and complex amplitude are
            unknown too, for a line of true widths, at the SNRs of ``e9.rho_db_list`` (the
            feature's own nulled matched-filter SNR). A width whose bound is a third of itself
            or more cannot be told from a point; the bound is the best any estimator can do.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from asterism.constants import DISPLACEMENT_MEDIAN
from asterism.estimator.peel import peel
from asterism.forward.primitives import Blob, Boundary, Centroid, Scene, kind_of, position
from asterism.units import Q_

from .forward_data import acoustics, assemble, build_aperture, sha256, w_profile_for
from .ladder import peel_config

PARITY_SETS = {                       # nuisance parameters beside the position, by name
    "known": (),
    "contrast": ("A_re",),
    "contrast_and_width": ("A_re", "width"),
    "complex_contrast": ("A_re", "A_im"),
    "complex_contrast_and_width": ("A_re", "A_im", "width"),
}


def primitive(cfg: dict, kind: str, x_um: float, A: complex = None):
    sc = cfg["scene"]
    A = complex(DISPLACEMENT_MEDIAN.to("nm").magnitude) if A is None else complex(A)
    pos = Q_(float(x_um), "um")
    if kind == "centroid":
        return Centroid(pos, A, 0)
    if kind == "blob":
        return Blob(pos, Q_(float(sc.get("blob_width_um", 300.0)), "um"), A, 0)
    if kind == "boundary":
        return Boundary(pos, Q_(float(sc.get("boundary_sigma_um", 50.0)), "um"), A, 0j, 0)
    raise ValueError(f"unknown kind {kind!r}")


def lone_scene(cfg: dict, prim) -> Scene:
    lam, z, na = acoustics(cfg)
    w_prof, _ = w_profile_for(cfg, build_aperture(cfg, lam, z, na), lam, z, na)
    return Scene((prim,), w_prof.at(Q_(0.0, "um")), None, w_prof)


# ---- precision and eps_floor: one primitive, one peel ---------------------------------------

def _fit_seed(cfg: dict, seed: int) -> tuple:
    e9 = cfg["e9"]
    kind = str(cfg["scene"]["kinds"][0])
    rng = np.random.default_rng([int(seed), 9])
    jitter = float(e9.get("jitter_um", 500.0))
    x_true = 1000.0 * float(e9.get("x_mm", 0.0)) + float(rng.uniform(-jitter, jitter))
    phase = float(rng.uniform(0.0, 2 * np.pi))
    prim = primitive(cfg, kind, x_true, float(DISPLACEMENT_MEDIAN.to("nm").magnitude) * np.exp(1j * phase))
    fd = assemble(cfg, int(seed), scene=lone_scene(cfg, prim), mount_seed=int(seed))
    pc = dataclasses.replace(peel_config(cfg), ell_max=1)
    tr = peel(fd.Y, fd.op_est, fd.whitener, fd.grid, fd.sigma, fd.w, pc)
    tol = float(fd.w.to("um").magnitude) / 10
    rec = {"seed": int(seed), "kind": kind, "x_true_um": x_true, "w_um": float(fd.w.to("um").magnitude),
           "rho_agg_db": fd.rho_agg_db, "sigma": float(fd.sigma), "mf_snr_db": fd.mf_snr_db[0],
           "null_loss_db": fd.null_loss_db[0], "clutter_leak_snr_db": fd.clutter_leak_snr_db,
           "n_peeled": int(tr.ell), "stop_reason": tr.stop_reason, "sha256_Y": sha256(fd.Y)}
    if tr.ell:
        f = tr.fits[0]
        err = float(position(f.theta).to("um").magnitude) - x_true
        rec.update({"error_um": err, "crb_um": float(f.position_std.to("um").magnitude), "fitted_kind": kind_of(f.theta),
                    "evidence_db": float(20 * np.log10(max(f.evidence, 1e-300))), "located": bool(abs(err) <= tol)})
    else:
        rec.update({"error_um": float("nan"), "crb_um": float("nan"), "fitted_kind": None,
                    "evidence_db": float("nan"), "located": False})
    return rec, {"error_um": np.array([rec["error_um"]])}


# ---- parity: CRBs with and without the nuisances, no data ------------------------------------

def crb_costs(d_x: np.ndarray, columns: dict) -> dict:
    """Position standard deviation, relative to everything else known, in dB, for each nuisance
    set of PARITY_SETS. Real parameters: F_ij = Re<d_i, d_j> (the common 2 / sigma^2 cancels)."""
    d = d_x.reshape(-1)
    f_xx = float(np.real(np.vdot(d, d)))

    def var_x(names: tuple) -> float:
        """1 / (Schur complement of the nuisance block); inf when the nuisances span the
        position direction (the position is then not identifiable)."""
        if not names:
            return 1.0 / f_xx
        N = np.stack([columns[n].reshape(-1) for n in names], axis=1)
        f_xn = np.real(N.conj().T @ d)
        schur = f_xx - float(f_xn @ np.linalg.pinv(np.real(N.conj().T @ N)) @ f_xn)
        return float("inf") if schur <= 1e-12 * f_xx else 1.0 / schur

    base = var_x(())
    return {name: float(10 * np.log10(var_x(names) / base)) for name, names in PARITY_SETS.items()}


def _parity_seed(cfg: dict, seed: int) -> tuple:
    e9 = cfg["e9"]
    xs = [1000.0 * float(x) for x in e9["x_mm_list"]]
    fd = assemble(cfg, int(seed), scene=lone_scene(cfg, primitive(cfg, "centroid", 0.0)), mount_seed=int(seed))
    op, W = fd.op_est, fd.whitener
    rows = []
    for kind in e9.get("kinds", ["boundary", "blob"]):
        for x in xs:
            unit = op.unit_amplitude(primitive(cfg, kind, x))
            t = W.apply_model(op.K(unit))
            cols = {"A_re": t, "A_im": 1j * t, "width": W.apply_model(op.dK_dwidth(unit))}
            raw = op.K(unit)
            rows.append({"kind": kind, "x_um": x, "cost_db": crb_costs(W.apply_model(op.dK_dx(unit)), cols),
                         # the same without the null: what the geometry alone does to the parity
                         "cost_db_no_null": crb_costs(op.dK_dx(unit), {"A_re": raw, "A_im": 1j * raw, "width": op.dK_dwidth(unit)})})
    return {"seed": int(seed), "rows": rows}, {}


def width_bound(op, W, theta, rho_db: float) -> tuple:
    """(bound on the width, bound on the position with the width unknown), both in um, for the
    primitive ``theta`` at a nulled matched-filter SNR of ``rho_db``: real parameters x, width,
    Re A, Im A; Fisher matrix 2 Re<d_i, d_j> / sigma^2 with sigma set by the SNR."""
    unit = op.unit_amplitude(theta)
    t = W.apply_model(op.K(unit)).reshape(-1)
    cols = [W.apply_model(op.dK_dx(unit)).reshape(-1), W.apply_model(op.dK_dwidth(unit)).reshape(-1), t, 1j * t]
    D = np.stack(cols, axis=1)
    sigma2 = float(np.real(np.vdot(t, t))) / 10 ** (rho_db / 10.0)          # ||t|| / sigma = rho
    cov = np.linalg.pinv(2.0 * np.real(D.conj().T @ D) / sigma2)
    return float(np.sqrt(cov[1, 1])), float(np.sqrt(cov[0, 0]))


def _width_seed(cfg: dict, seed: int) -> tuple:
    e9 = cfg["e9"]
    fd = assemble(cfg, int(seed), scene=lone_scene(cfg, primitive(cfg, "centroid", 0.0)), mount_seed=int(seed))
    op, W = fd.op_est, fd.whitener
    rows = []
    for kind, widths in (("blob", e9["blob_widths_um"]), ("boundary", e9["edge_sigmas_um"])):
        for width in widths:
            for x_mm in e9["x_mm_list"]:
                theta = (Blob(Q_(1000.0 * float(x_mm), "um"), Q_(float(width), "um"), 1.0 + 0j, 0) if kind == "blob"
                         else Boundary(Q_(1000.0 * float(x_mm), "um"), Q_(float(width), "um"), 1.0 + 0j, 0j, 0))
                for rho in e9["rho_db_list"]:
                    sw, sx = width_bound(op, W, theta, float(rho))
                    rows.append({"kind": kind, "width_um": float(width), "x_um": 1000.0 * float(x_mm), "rho_db": float(rho),
                                 "width_bound_um": sw, "position_bound_um": sx})
    return {"seed": int(seed), "w_um": float(fd.w.to("um").magnitude), "rows": rows}, {}


def run_seed(cfg: dict, seed: int) -> tuple:
    mode = str(cfg["e9"]["mode"])
    if mode == "parity":
        return _parity_seed(cfg, seed)
    if mode == "width":
        return _width_seed(cfg, seed)
    if mode in ("precision", "eps_floor"):
        return _fit_seed(cfg, seed)
    raise ValueError(f"unknown e9.mode {mode!r}")


# ---- cell summaries ---------------------------------------------------------------------------

def _rms_ci(err: np.ndarray, n_boot: int = 2000) -> tuple:
    """(RMS, [2.5, 97.5] percentiles from resampling seeds with a fixed generator)."""
    if not err.size:
        return float("nan"), [float("nan"), float("nan")]
    idx = np.random.default_rng(0).integers(0, err.size, size=(int(n_boot), err.size))
    boot = np.sqrt(np.mean(err[idx] ** 2, axis=1))
    return float(np.sqrt(np.mean(err**2))), [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def summarise(records: list) -> dict:
    if not records:
        return {"n_seeds": 0}
    if "rows" in records[0] and "width_bound_um" in records[0]["rows"][0]:     # width: mean bound over screens
        out = []
        for i, r0 in enumerate(records[0]["rows"]):
            sw = float(np.mean([r["rows"][i]["width_bound_um"] for r in records]))
            out.append({**{k: r0[k] for k in ("kind", "width_um", "x_um", "rho_db")}, "width_bound_um": sw,
                        "relative_width_bound": sw / r0["width_um"],
                        "position_bound_um": float(np.mean([r["rows"][i]["position_bound_um"] for r in records]))})
        return {"n_seeds": len(records), "w_um": records[0]["w_um"], "rows": out}
    if "rows" in records[0]:                                   # parity: mean cost over screens, per kind and position
        out = []
        for i, r0 in enumerate(records[0]["rows"]):
            entry = {"kind": r0["kind"], "x_um": r0["x_um"]}
            for key in ("cost_db", "cost_db_no_null"):
                entry[key] = {name: float(np.mean([r["rows"][i][key][name] for r in records])) for name in PARITY_SETS}
                entry[key + "_max"] = {name: float(np.max([r["rows"][i][key][name] for r in records])) for name in PARITY_SETS}
            out.append(entry)
        return {"n_seeds": len(records), "rows": out}
    located = np.array([r["located"] for r in records], dtype=bool)
    err = np.array([r["error_um"] for r in records], dtype=float)
    crb = np.array([r["crb_um"] for r in records], dtype=float)
    rms, ci = _rms_ci(err[located])
    return {"n_seeds": len(records), "kind": records[0]["kind"],
            "located_fraction": float(located.mean()),
            "rms_error_um": rms, "rms_error_ci95": ci,
            "bias_um": float(err[located].mean()) if located.any() else float("nan"),
            "median_abs_error_um": float(np.median(np.abs(err[located]))) if located.any() else float("nan"),
            "crb_rms_um": float(np.sqrt(np.mean(crb[located] ** 2))) if located.any() else float("nan"),
            "rms_over_crb": float(rms / np.sqrt(np.mean(crb[located] ** 2))) if located.any() else float("nan"),
            "rms_error_all_peels_um": float(np.sqrt(np.nanmean(err**2))) if np.isfinite(err).any() else float("nan"),
            "mf_snr_db_mean": float(np.mean([r["mf_snr_db"] for r in records])),
            "clutter_leak_snr_db_mean": float(np.mean([r["clutter_leak_snr_db"] for r in records
                                                       if np.isfinite(r["clutter_leak_snr_db"])] or [float("-inf")]))}
