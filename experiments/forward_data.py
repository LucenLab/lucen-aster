"""Forward data for one seed: the fixed draw order that makes a run reproducible.

    scene -> screen -> eps_cal gains -> clutter -> noise       (all from default_rng(seed))

sigma is solved from the SNR definition for the level-0 primitive ALONE
(invariant 6 is "of the level-0 primitive"; asserted on every assembly). The
estimator sees ``op_est`` -- the true screen, or the eps_cal-perturbed one --
and a whitener built from it; the data are generated with ``op_true``.
``clutter_leak_snr_db`` records how much clutter an imperfect null lets
through, so an eps_cal miss is attributable.

E7 adds two things, both off by default and drawing nothing unless asked for (every other
run is bitwise unchanged): a REMOUNT (``scene`` given, everything else drawn from
``mount_seed``: fresh screen, clutter and noise for the same scene) and non-rigid
DEFORMATION (E.8 floor 3) -- ``static_shift_um`` displaces each primitive once per mount,
``deformation_um`` block-averages its response over zero-mean displacements within the
acquisition (forward.motion.averaged_K).

The PSF profile (w at seven offsets across the ROI, the local-w rule's input)
is measured once per operating point and cached per process.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from asterism.estimator import detect
from asterism.estimator.whiten import build_whitener, extend_with_leak
from asterism.forward.clutter import sample_field, sample_mean_field
from asterism.forward.motion import averaged_K, nonrigid, shifted
from asterism.forward.noise import measured_rho_agg_db, sample, sigma_for_rho_agg
from asterism.forward.operator import Operator
from asterism.forward.primitives import Centroid, Scene, WProfile, generate_scene
from asterism.forward.psf import measure_psf
from asterism.forward.skull import sample_screen, sample_smooth_screen
from asterism.forward.steering import point_source_matrix
from asterism.geometry.array import Aperture, filled, optimised_sparse, random_sparse
from asterism.geometry.na import aperture_from_na, k_max, w_paraxial, wavelength
from asterism.units import Q_, Quantity, db_from_amplitude_ratio

PROFILE_FRACTIONS = (-1.0, -2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3, 1.0)
PROFILE_GRID = (6.0, 2401)          # +- half-width in w_paraxial, points (coarser than E1: ~4 s)
INVARIANT_6_TOL_DB = 0.2
_PSF_CACHE: dict = {}


def acoustics(cfg: dict) -> tuple:
    ac = cfg["acoustics"]
    lam = wavelength(Q_(ac["frequency_mhz"], "MHz"), Q_(ac["sound_speed_m_s"], "m/s"))
    return lam, Q_(ac["focal_depth_mm"], "mm"), float(ac["na"])


def build_aperture(cfg: dict, lam: Quantity, z: Quantity, na: float) -> Aperture:
    ar = cfg["array"]
    n, kind = int(ar["n_elements"]), str(ar.get("kind", "random_sparse"))
    extent = aperture_from_na(na, z)
    rng = np.random.default_rng(int(ar.get("layout_seed", 0)))
    if kind == "random_sparse":
        return random_sparse(n, extent, rng)
    if kind == "filled":
        return filled(extent / (n - 1), extent)
    if kind == "optimised_sparse":
        return optimised_sparse(n, extent, rng, lam=lam, focal_depth=z, na=na,
                                draws=int(ar.get("optimise_draws", 64)))
    raise ValueError(f"array.kind {kind!r} is not available in the 1-D harness (helmet_shell needs its own config)")


def operating_point(op: dict, seed: int):
    """(aperture, lam, focus, na, w_paraxial) -- kept for E1."""
    lam, z, na = acoustics(op)
    ap = build_aperture({**op, "array": {**op["array"], "layout_seed": seed}}, lam, z, na)
    focus = Q_([0.0, 0.0, z.to("um").magnitude], "um")
    return ap, lam, focus, na, Q_(op["acoustics"]["w_paraxial_um"], "um")


def psf_profile(ap: Aperture, lam: Quantity, focal_depth: Quantity, na: float, offsets_um, grid: Quantity) -> dict:
    """Measured w, sidelobe floor and point-response sensitivity at lateral offsets."""
    z = focal_depth.to("um").magnitude
    ref = np.linalg.norm(point_source_matrix(ap, ap, Q_([0.0, 0.0, z], "um"), lam))
    w, floor, sens, prof = [], [], [], {}
    for x in offsets_um:
        focus = Q_([float(x), 0.0, z], "um")
        rep = measure_psf(ap, ap, focus, lam, grid, na)
        w.append(float(rep.w_2way.to("um").magnitude))
        floor.append(float(rep.sidelobe_floor_db))
        sens.append(float(db_from_amplitude_ratio(np.linalg.norm(point_source_matrix(ap, ap, focus, lam)) / ref)))
        prof[float(x)] = rep.profile
    return {"offsets_um": [float(x) for x in offsets_um], "w_profile_um": w,
            "sidelobe_floor_db_profile": floor, "sensitivity_db": sens, "profiles": prof}


def _psf_key(cfg: dict) -> tuple:
    ac, ar = cfg["acoustics"], cfg["array"]
    return (ar.get("kind", "random_sparse"), int(ar["n_elements"]), int(ar.get("layout_seed", 0)),
            float(ac["frequency_mhz"]), float(ac["na"]), float(ac["focal_depth_mm"]), float(cfg["scene"]["roi_mm"]))


def w_profile_for(cfg: dict, ap: Aperture, lam: Quantity, z: Quantity, na: float) -> tuple:
    """(WProfile, profile dict) for the operating point, measured once per process."""
    key = _psf_key(cfg)
    if key not in _PSF_CACHE:
        half_roi = 1000.0 * float(cfg["scene"]["roi_mm"]) / 2
        offsets = [f * half_roi for f in PROFILE_FRACTIONS]
        half, n = PROFILE_GRID[0] * w_paraxial(lam, na).to("um").magnitude, PROFILE_GRID[1]
        prof = psf_profile(ap, lam, z, na, offsets, Q_(np.linspace(-half, half, n), "um"))
        _PSF_CACHE[key] = (WProfile(Q_(prof["offsets_um"], "um"), Q_(prof["w_profile_um"], "um")), prof)
    return _PSF_CACHE[key]


def operator_for(cfg: dict, ap: Aperture, lam: Quantity, z: Quantity) -> Operator:
    half = float(cfg["scene"]["roi_mm"]) / 2
    return Operator(ap, ap, lam, z, Q_([-half, half], "mm"),
                    spacing=Q_(float(cfg.get("operator", {}).get("quadrature_um", 50.0)), "um"))


@dataclass
class ForwardData:
    Y: np.ndarray
    Y_signal: np.ndarray
    noise: np.ndarray
    sigma: float
    rho_agg_db: float
    measured_rho_agg_db: float
    scene: Scene
    op_true: Operator
    op_est: Operator
    whitener: object
    grid: Quantity
    w: Quantity
    w_profile: WProfile
    reference: Centroid                       # the level-0 primitive sigma was solved for
    null_loss_db: list = field(default_factory=list)     # per primitive
    mf_snr_db: list = field(default_factory=list)        # per primitive, nulled, own template
    clutter_leak_snr_db: float = float("-inf")
    sensitivity_db: list = field(default_factory=list)   # per primitive (off-axis roll-off)
    static_offsets_um: list = field(default_factory=list)   # per primitive: this mount's static displacement (E7)

    @property
    def truth_x_um(self) -> np.ndarray:
        return self.scene.positions().to("um").magnitude


def sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def assemble(cfg: dict, seed: int, *, scene: Scene | None = None, mount_seed: int | None = None,
             deformation_um: float = 0.0, static_shift_um: float = 0.0,
             pose_shift_um: float = 0.0) -> ForwardData:
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    w_prof, prof = w_profile_for(cfg, ap, lam, z, na)
    w = w_prof.at(Q_(0.0, "um"))
    op0 = operator_for(cfg, ap, lam, z)
    grid = Q_(op0.grid, "um")
    rng = np.random.default_rng(int(seed))

    # 1. scene -- or a given one on a fresh mount (validate.remount)
    if scene is None:
        scene = generate_scene(cfg, w, rng, w_profile=w_prof)
    else:
        if mount_seed is None:
            raise ValueError("a fixed scene needs mount_seed: the mount's screen, clutter and noise are drawn from it")
        rng = np.random.default_rng(int(mount_seed))
    # 2. screen: one flat lateral patch (steps 2-3; bitwise unchanged), or a smooth field of
    #    skull.spatial_modes Fourier modes across the ROI (step 4). The estimator sees the field
    #    through the same eps_cal perturbation of its base gains.
    M, Q = op0.shape
    sk = cfg["skull"]
    n_modes = int(sk.get("spatial_modes", 0) or 0)
    if n_modes > 0:
        field = sample_smooth_screen(M, Q, float(sk["gain_lognormal_sigma"]), n_modes, float(sk.get("spatial_rms", 0.1)),
                                     tuple(op0.roi.to("um").magnitude), rng)
        op_true = op0.with_gains(field)
    else:
        screen = sample_screen(1, M, Q, float(sk["gain_lognormal_sigma"]), rng)
        op_true = op0.with_gains(screen.gain_tx[0], screen.gain_rx[0])
    # 3. eps_cal: the estimator's screen is a perturbed copy of the truth
    eps = float(cfg["calibration"].get("epsilon_cal", 0.0))
    if eps > 0:
        e_tx = (rng.normal(size=M) + 1j * rng.normal(size=M)) / np.sqrt(2.0)
        e_rx = (rng.normal(size=Q) + 1j * rng.normal(size=Q)) / np.sqrt(2.0)
        if n_modes > 0:
            op_est = op0.with_gains(field.perturbed(eps, e_tx, e_rx))
        else:
            op_est = op0.with_gains(screen.gain_tx[0] * (1 + eps * e_tx), screen.gain_rx[0] * (1 + eps * e_rx))
    else:
        op_est = op_true
    # The null the ESTIMATOR builds: by default from the truth's band limit and periodic over the
    # ROI, which is exactly what the clutter below is. estimator.k_c_cycles_per_mm and
    # estimator.null_period_factor let it assume something else (E3_band_limit, E3_nonperiodic).
    cl, est = cfg["clutter"], cfg.get("estimator", {})
    kc_true = float(cl["k_c_cycles_per_mm"])
    kc_est = kc_true if est.get("k_c_cycles_per_mm") is None else float(est["k_c_cycles_per_mm"])
    null_period = float(est.get("null_period_factor", 1.0) or 1.0)
    whitener = build_whitener(op_est, Q_(kc_est, "cycle_per_mm"), k_max(lam, na), null_period)
    # 4. clutter, through the TRUE operator. Stationary over the acquisition (one draw), or
    #    the block mean of a field that decorrelates in clutter.coherence_time_s; periodic over
    #    the ROI, or band-limited on a domain clutter.period_factor times longer.
    period = float(cl.get("period_factor", 1.0) or 1.0)
    if cl.get("coherence_time_s") is None:
        field_nm = sample_field(grid, Q_(kc_true, "cycle_per_mm"), Q_(float(cl["amplitude_nm"]), "nm"), rng,
                                period_factor=period).magnitude[0]
    else:
        nz = cfg["noise"]
        n_blocks = int(round(float(nz["integration_s"]) / (float(nz["block_ms"]) * 1e-3)))
        field_nm = sample_mean_field(grid, Q_(kc_true, "cycle_per_mm"), Q_(float(cl["amplitude_nm"]), "nm"), rng,
                                     n_blocks=n_blocks, coherence_time=Q_(float(cl["coherence_time_s"]), "s"),
                                     block_duration=Q_(float(nz["block_ms"]), "ms"), period_factor=period).magnitude
    Y_clutter = op_true.response(field_nm)
    null_is_exact = eps == 0 and period == null_period == 1.0 and kc_est == kc_true
    # 5. sigma from the level-0 primitive alone, then noise
    prims = list(scene.primitives)
    if prims:
        ref = min(prims, key=lambda p: p.level)
    else:
        ref = Centroid(Q_(0.0, "um"), 12.0 + 0j, 0)          # K = 0 scenes (E6): virtual reference
    Y0 = op_true.K(ref)
    u0 = whitener.apply_model(op_est.K(op_est.unit_amplitude(ref))).reshape(-1)
    u0 = u0 / np.linalg.norm(u0)
    rho = float(cfg["noise"]["rho_agg_db"])
    sigma = sigma_for_rho_agg(u0, Y0, rho)
    measured = measured_rho_agg_db(u0, Y0, sigma)
    if abs(measured - rho) > INVARIANT_6_TOL_DB:
        raise AssertionError(f"invariant 6: measured rho_agg {measured:.3f} dB vs configured {rho} dB")
    noise = sample(Y0.shape, sigma, rng)

    # E7 only: non-rigid deformation, drawn AFTER the noise so that nothing above moves.
    # The within-acquisition offsets are de-meaned per primitive: motion.n_samples (32) blocks
    # stand in for 30,000, whose mean displacement is rms / sqrt(30000), not rms / sqrt(32).
    static = [0.0] * len(prims)
    offsets = None
    if prims and (static_shift_um > 0 or deformation_um > 0):
        mo = cfg.get("motion", {})
        corr = Q_(float(mo.get("correlation_mm", 1.0)), "mm")
        x_um, g_um = scene.positions().to("um").magnitude, grid.to("um").magnitude
        if static_shift_um > 0:
            fld = nonrigid(grid, Q_(float(static_shift_um), "um"), corr, rng).to("um").magnitude[0]
            static = [float(v) for v in np.interp(x_um, g_um, fld)]
        if deformation_um > 0:
            fld = nonrigid(grid, Q_(float(deformation_um), "um"), corr, rng,
                           n_blocks=int(mo.get("n_samples", 32))).to("um").magnitude
            offsets = np.stack([np.interp(x_um, g_um, f) for f in fld], axis=1)        # (K, n_samples)
            offsets = offsets - offsets.mean(axis=1, keepdims=True)

    # Intra-acquisition drift (E.8 floor 2): every primitive moves rigidly at
    # motion.drift_um_per_s for the whole integration time. The block-averaged response is
    # taken over the same motion.n_samples offsets, centred: a constant offset is a pose, and
    # the map's reference is the mean position. Zero (default) draws and changes nothing.
    rate = float(cfg.get("motion", {}).get("drift_um_per_s", 0.0) or 0.0)
    if prims and rate != 0.0:
        n = int(cfg["motion"].get("n_samples", 32))
        ramp = rate * float(cfg["noise"]["integration_s"]) * (np.arange(n) / (n - 1) - 0.5)
        offsets = np.tile(ramp, (len(prims), 1)) if offsets is None else offsets + ramp[None, :]

    # A rigid pose offset of the whole scene against the array (validate.remount): added to
    # every primitive alike, after the draws above, so nothing else moves.
    if pose_shift_um:
        static = [s + float(pose_shift_um) for s in static]

    def signal(i: int, p) -> np.ndarray:
        q = shifted(p, static[i]) if static[i] else p
        return op_true.K(q) if offsets is None else averaged_K(op_true, q, offsets[i])

    Y_signal = sum((signal(i, p) for i, p in enumerate(prims)), np.zeros(Y0.shape, dtype=complex))
    Y = Y_signal + Y_clutter + noise

    # Step 4: null the first-order clutter leak of a mis-calibrated screen using the data's
    # own clutter estimate (no eps knowledge). sigma above was solved on the base null;
    # the level-0 cost of the extension (~0.08 dB) is recorded, not re-solved.
    leak_iters = int(cfg.get("estimator", {}).get("leak_projection", 0) or 0)
    if leak_iters > 0:
        whitener = extend_with_leak(whitener, Y, iterations=leak_iters)
        u_ext = whitener.apply_model(op_est.K(op_est.unit_amplitude(ref))).reshape(-1)
        measured = measured_rho_agg_db(u_ext / np.linalg.norm(u_ext), Y0, sigma)

    # diagnostics
    null_loss, mf_snr, sens = [], [], []
    for p in prims:
        K = op_true.K(p)
        Kn = whitener.apply_model(K)
        null_loss.append(float(db_from_amplitude_ratio(np.linalg.norm(Kn) / np.linalg.norm(K))))
        u = whitener.apply_model(op_est.K(op_est.unit_amplitude(p))).reshape(-1)
        mf_snr.append(float(db_from_amplitude_ratio(abs(np.vdot(u / np.linalg.norm(u), K.reshape(-1))) / sigma)))
        sens.append(float(np.interp(scene.positions().to("um").magnitude[len(sens)], prof["offsets_um"], prof["sensitivity_db"])))
    leak = float("-inf")
    if not null_is_exact:
        # What the null lets through of the clutter. A null that matches the clutter after all
        # (a period factor taken by both) leaves roundoff, which is no residual to measure;
        # anything else is projected once more so that it sits in the nulled space to roundoff
        # of ITSELF, as detect requires.
        through = whitener.apply(Y_clutter)
        if np.linalg.norm(through) > 1e-10 * np.linalg.norm(Y_clutter):
            leak = detect.residual_snr_db(whitener.apply(through), op_est, whitener, grid, sigma)

    return ForwardData(Y=Y, Y_signal=Y_signal, noise=noise, sigma=sigma, rho_agg_db=rho,
                       measured_rho_agg_db=float(measured), scene=scene, op_true=op_true, op_est=op_est,
                       whitener=whitener, grid=grid, w=w, w_profile=w_prof, reference=ref,
                       null_loss_db=null_loss, mf_snr_db=mf_snr, clutter_leak_snr_db=leak, sensitivity_db=sens,
                       static_offsets_um=static)
