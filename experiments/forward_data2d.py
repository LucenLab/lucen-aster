"""Forward data for one seed on a patch: the draw order of forward_data.py in two dimensions.

    scene -> screen -> eps_cal gains -> clutter -> noise       (all from default_rng(seed))

Everything a reader of ``forward_data.assemble`` expects holds here: sigma is solved from the
SNR definition for the level-0 primitive ALONE (invariant 6, asserted on every assembly); the
estimator sees ``op_est`` and a whitener built from it; the data are generated with
``op_true``; the diagnostics per primitive are the null loss, the nulled matched-filter SNR
and the off-axis sensitivity.

What differs: the aperture is a 2-D layout in the z = 0 plane (``array.shape``: disc |
square, or ``line`` for the 1-D harness's collinear aperture), the scene is a
``scene.roi_mm`` x ``scene.roi_y_mm`` patch (``roi_y_mm`` defaults to ``roi_mm``; 0 is one
row), the clutter is a sheet band-limited on that patch, and the local width is the largest
two-way FWHM over four lateral directions, measured on a 5 x 5 lattice of offsets once per
operating point and cached per process.

Not carried over (refused, not ignored): the smooth spatially varying screen
(``skull.spatial_modes``), clutter drift, the remount and deformation paths of E7.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from asterism.estimator import detect2d
from asterism.estimator.whiten import extend_with_leak
from asterism.estimator.whiten2d import build_whitener
from asterism.forward.clutter2d import sample_field
from asterism.forward.noise import measured_rho_agg_db, sample, sigma_for_rho_agg
from asterism.forward.operator2d import Operator2D
from asterism.forward.primitives2d import Centroid2D, Scene2D, WProfile2D, generate_scene
from asterism.forward.psf2d import two_way_width
from asterism.forward.skull import sample_screen
from asterism.forward.steering import point_source_matrix
from asterism.geometry.array import Aperture, random_sparse
from asterism.geometry.array2d import random_sparse_disc, random_sparse_square
from asterism.geometry.na import aperture_from_na, k_max, w_paraxial
from asterism.units import Q_, Quantity, db_from_amplitude_ratio

from .forward_data import INVARIANT_6_TOL_DB, acoustics, sha256

PROFILE_LATTICE = (-1.0, -0.5, 0.0, 0.5, 1.0)     # offsets, in half-patches, on each axis
PROFILE_GRID = (6.0, 1201)                        # +- half-width in w_paraxial, points per cut
_PSF_CACHE: dict = {}


def require_dim2(cfg: dict) -> None:
    if int(cfg.get("geometry", {}).get("dim", 1)) != 2:
        raise ValueError(f"{cfg.get('name')}: the 2-D bodies need geometry.dim: 2 (configs/patch2d_2mhz_na030.yaml)")


def build_aperture(cfg: dict, lam: Quantity, z: Quantity, na: float) -> Aperture:
    """The layout named by ``array.shape``, from default_rng(array.layout_seed)."""
    ar = cfg["array"]
    n, kind, shape = int(ar["n_elements"]), str(ar.get("kind", "random_sparse")), str(ar.get("shape", "disc"))
    if kind != "random_sparse":
        raise ValueError(f"array.kind {kind!r} is not available in the 2-D harness (random_sparse only)")
    extent = aperture_from_na(na, z)
    rng = np.random.default_rng(int(ar.get("layout_seed", 0)))
    if shape == "disc":
        return random_sparse_disc(n, extent, rng)
    if shape == "square":
        return random_sparse_square(n, extent, rng)
    if shape == "line":
        return random_sparse(n, extent, rng)
    raise ValueError(f"array.shape {shape!r} is not one of disc, square, line")


def patch_half_um(cfg: dict) -> tuple:
    sc = cfg["scene"]
    return (1000.0 * float(sc["roi_mm"]) / 2, 1000.0 * float(sc.get("roi_y_mm", sc["roi_mm"])) / 2)


def operator_for(cfg: dict, ap: Aperture, lam: Quantity, z: Quantity) -> Operator2D:
    hx, hy = patch_half_um(cfg)
    return Operator2D(ap, ap, lam, z, Q_([[-hx, hx], [-hy, hy]], "um"),
                      spacing=Q_(float(cfg.get("operator", {}).get("quadrature_um", 100.0)), "um"))


def psf_profile(ap: Aperture, lam: Quantity, focal_depth: Quantity, na: float, offsets_x_um, offsets_y_um) -> dict:
    """Measured local w (largest of four directions), sidelobe floor and point-response
    sensitivity on a lattice of lateral offsets. Arrays are (len(offsets_y), len(offsets_x))."""
    z = float(focal_depth.to("um").magnitude)
    half = Q_(PROFILE_GRID[0] * float(w_paraxial(lam, na).to("um").magnitude), "um")
    ref =np.linalg.norm(point_source_matrix(ap, ap, Q_([0.0, 0.0, z], "um"), lam))
    w = np.empty((len(offsets_y_um), len(offsets_x_um)))
    floor, sens = np.empty_like(w), np.empty_like(w)
    for j, y in enumerate(offsets_y_um):
        for i, x in enumerate(offsets_x_um):
            focus = Q_([float(x), float(y), z], "um")
            rep = two_way_width(ap, ap, focus, lam, half, n_points=PROFILE_GRID[1])
            w[j, i] = float(rep["w"].to("um").magnitude)
            floor[j, i] = rep["sidelobe_floor_db"]
            sens[j, i] = float(db_from_amplitude_ratio(np.linalg.norm(point_source_matrix(ap, ap, focus, lam)) / ref))
    return {"offsets_x_um": [float(v) for v in offsets_x_um], "offsets_y_um": [float(v) for v in offsets_y_um],
            "w_um": w, "sidelobe_floor_db": floor, "sensitivity_db": sens}


def _psf_key(cfg: dict) -> tuple:
    ac, ar, sc = cfg["acoustics"], cfg["array"], cfg["scene"]
    return (ar.get("shape", "disc"), int(ar["n_elements"]), int(ar.get("layout_seed", 0)), float(ac["frequency_mhz"]),
            float(ac["sound_speed_m_s"]), float(ac["na"]), float(ac["focal_depth_mm"]), float(sc["roi_mm"]),
            float(sc.get("roi_y_mm", sc["roi_mm"])))


def w_profile_for(cfg: dict, ap: Aperture, lam: Quantity, z: Quantity, na: float) -> tuple:
    """(WProfile2D, profile dict) for the operating point, measured once per process."""
    key = _psf_key(cfg)
    if key not in _PSF_CACHE:
        hx, hy = patch_half_um(cfg)
        ox = [f * hx for f in PROFILE_LATTICE]
        oy = [f * hy for f in PROFILE_LATTICE] if hy > 0 else [0.0]
        prof = psf_profile(ap, lam, z, na, ox, oy)
        _PSF_CACHE[key] = (WProfile2D(Q_(ox, "um"), Q_(oy, "um"), Q_(prof["w_um"], "um")), prof)
    return _PSF_CACHE[key]


@dataclass
class ForwardData2D:
    Y: np.ndarray
    Y_signal: np.ndarray
    noise: np.ndarray
    sigma: float
    rho_agg_db: float
    measured_rho_agg_db: float
    scene: Scene2D
    op_true: Operator2D
    op_est: Operator2D
    whitener: object
    grid: Quantity                            # (N, 2)
    w: Quantity                               # on-axis local width
    w_profile: WProfile2D
    reference: Centroid2D                     # the level-0 primitive sigma was solved for
    null_loss_db: list = field(default_factory=list)     # per primitive
    mf_snr_db: list = field(default_factory=list)        # per primitive, nulled, own template
    clutter_leak_snr_db: float = float("-inf")
    sensitivity_db: list = field(default_factory=list)   # per primitive (off-axis roll-off)
    clutter_to_level0_db: float = float("nan")           # ||Y_clutter|| / ||Y_level0||, raw matrices

    @property
    def truth_xy_um(self) -> np.ndarray:
        return self.scene.positions().to("um").magnitude


def assemble(cfg: dict, seed: int) -> ForwardData2D:
    require_dim2(cfg)
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    w_prof, _ = w_profile_for(cfg, ap, lam, z, na)
    w = w_prof.at(Q_([0.0, 0.0], "um"))
    op0 = operator_for(cfg, ap, lam, z)
    grid = Q_(op0.grid, "um")
    rng = np.random.default_rng(int(seed))

    # 1. scene
    scene = generate_scene(cfg, w, rng, w_profile=w_prof)
    # 2. screen: one flat patch
    M, Q = op0.shape
    sk = cfg["skull"]
    if int(sk.get("spatial_modes", 0) or 0) > 0:
        raise NotImplementedError("skull.spatial_modes > 0: the smooth screen is not carried to two dimensions yet")
    screen = sample_screen(1, M, Q, float(sk["gain_lognormal_sigma"]), rng)
    op_true = op0.with_gains(screen.gain_tx[0], screen.gain_rx[0])
    # 3. eps_cal: the estimator's screen is a perturbed copy of the truth
    eps = float(cfg["calibration"].get("epsilon_cal", 0.0))
    if eps > 0:
        e_tx = (rng.normal(size=M) + 1j * rng.normal(size=M)) / np.sqrt(2.0)
        e_rx = (rng.normal(size=Q) + 1j * rng.normal(size=Q)) / np.sqrt(2.0)
        op_est = op0.with_gains(screen.gain_tx[0] * (1 + eps * e_tx), screen.gain_rx[0] * (1 + eps * e_rx))
    else:
        op_est = op_true
    cl = cfg["clutter"]
    k_c = Q_(float(cl["k_c_cycles_per_mm"]), "cycle_per_mm")
    whitener = build_whitener(op_est, k_c, k_max(lam, na))
    # 4. clutter, through the TRUE operator
    if cl.get("coherence_time_s") is not None:
        raise NotImplementedError("finite clutter.coherence_time_s is not carried to two dimensions")
    field_nm = sample_field(Q_(op0.grid_x, "um"), Q_(op0.grid_y, "um"), k_c, Q_(float(cl["amplitude_nm"]), "nm"),
                            rng).magnitude
    Y_clutter = op_true.response(field_nm)
    # 5. sigma from the level-0 primitive alone, then noise
    prims = list(scene.primitives)
    ref = min(prims, key=lambda p: p.level) if prims else Centroid2D(Q_(0.0, "um"), Q_(0.0, "um"), 12.0 + 0j, 0)
    Y0 = op_true.K(ref)
    u0 = whitener.apply_model(op_est.K(op_est.unit_amplitude(ref))).reshape(-1)
    u0 = u0 / np.linalg.norm(u0)
    rho = float(cfg["noise"]["rho_agg_db"])
    sigma = sigma_for_rho_agg(u0, Y0, rho)
    measured = measured_rho_agg_db(u0, Y0, sigma)
    if abs(measured - rho) > INVARIANT_6_TOL_DB:
        raise AssertionError(f"invariant 6: measured rho_agg {measured:.3f} dB vs configured {rho} dB")
    noise = sample(Y0.shape, sigma, rng)

    Y_signal = sum((op_true.K(p) for p in prims), np.zeros(Y0.shape, dtype=complex))
    Y = Y_signal + Y_clutter + noise

    # the data-driven leak extension of the null (step 4); sigma was solved on the base null
    leak_iters = int(cfg.get("estimator", {}).get("leak_projection", 0) or 0)
    if leak_iters > 0:
        whitener = extend_with_leak(whitener, Y, iterations=leak_iters)
        u_ext = whitener.apply_model(op_est.K(op_est.unit_amplitude(ref))).reshape(-1)
        measured = measured_rho_agg_db(u_ext / np.linalg.norm(u_ext), Y0, sigma)

    # diagnostics
    e0 = np.linalg.norm(op0.point_response(0.0, 0.0))
    null_loss, mf_snr, sens = [], [], []
    for p in prims:
        K = op_true.K(p)
        Kn = whitener.apply_model(K)
        null_loss.append(float(db_from_amplitude_ratio(np.linalg.norm(Kn) / np.linalg.norm(K))))
        u = whitener.apply_model(op_est.K(op_est.unit_amplitude(p))).reshape(-1)
        mf_snr.append(float(db_from_amplitude_ratio(abs(np.vdot(u / np.linalg.norm(u), K.reshape(-1))) / sigma)))
        sens.append(float(db_from_amplitude_ratio(
            np.linalg.norm(op0.point_response(op0._um(p.x), op0._um(p.y))) / e0)))
    leak = float("-inf")
    if eps > 0:
        leak = detect2d.residual_snr_db(whitener.apply(Y_clutter), op_est, whitener, grid, sigma)

    return ForwardData2D(Y=Y, Y_signal=Y_signal, noise=noise, sigma=sigma, rho_agg_db=rho,
                         measured_rho_agg_db=float(measured), scene=scene, op_true=op_true, op_est=op_est,
                         whitener=whitener, grid=grid, w=w, w_profile=w_prof, reference=ref,
                         null_loss_db=null_loss, mf_snr_db=mf_snr, clutter_leak_snr_db=leak, sensitivity_db=sens,
                         clutter_to_level0_db=float(db_from_amplitude_ratio(np.linalg.norm(Y_clutter) / np.linalg.norm(Y0))))


__all__ = ["ForwardData2D", "assemble", "build_aperture", "operator_for", "w_profile_for", "psf_profile",
           "patch_half_um", "require_dim2", "acoustics", "sha256"]
