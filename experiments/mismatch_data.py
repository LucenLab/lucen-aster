"""Forward data for one seed when the truth is not the estimator's hardware.

``forward_data.assemble`` builds the true and the estimated operator from ONE aperture,
wavelength and focal depth; only the gains differ. Here the truth is the nominal operator
through a ``forward.transfer.TransferField`` (``mismatch.family`` / ``mismatch.size``), and
the estimator keeps the nominal hardware behind the true screen -- or behind ONE screen fitted
to a noise-free pilot on axis (``mismatch.calibrate: pilot``), which is what a pilot can do
about a hardware error: absorb what is constant across the ROI.

    scene -> screen -> eps_cal gains -> clutter -> noise         (default_rng(seed), as assemble)
    the hardware error                                           (default_rng([seed, ERROR_STREAM]))

The error has its own stream, so one seed is the same scene, screen, clutter field and unit
noise at every error size and under every null, and an error of size s is the same draw scaled.

Error families (``mismatch.family``; the unit of ``mismatch.size``):

    none                T = 1
    gain                complex gain error per element, constant in x (rms, relative): what
                        calibration.epsilon_cal is, applied to the truth instead of the estimator
    smooth              complex gain error per element that varies smoothly with x, zero mean over
                        the ROI (rms, relative; ``mismatch.modes`` Fourier modes, default 2)
    sound_speed         dc / c: the true wavelength is lam (1 + size)
    frequency           df / f: the true wavelength is lam / (1 + size)
    focal_depth         um: the source plane is that much deeper than the estimator assumes
    position_lateral    um rms: every element displaced along the array
    position_axial      um rms: every element displaced along the beam
    element_width       wavelengths: finite elements (the model has cos(theta) only)
    attenuation         dB / cm, one way, unmodelled

``estimator.null`` names the clutter null the estimator uses:

    model         the modelled null on the ESTIMATOR's operator (what assemble builds; the leak
                  projection only if estimator.leak_projection asks for it)
    model+leak    the same, extended by the leak projection (estimator.leak_projection steps,
                  LEAK_ITERATIONS if that is 0)
    truth         build_whitener(op_true): the ideal of a null learned from the data. It contains
                  the clutter exactly and nothing of the estimator's model
    learned       a null learned from stimulus-off blocks: the tissue track's; not wired here

sigma is solved for the level-0 primitive through the TRUE operator and the TRUE null (the SNR
the data hold, as in e10_seed), so the noise does not depend on the estimator's error or on
its null; ``measured_rho_agg_db`` is what the estimator's own template then collects. With no
mismatch, no eps_cal and ``estimator.null: model`` both definitions coincide and the assembly
is ``forward_data.assemble`` to the byte (tests/test_mismatch_data.py), although the truth
still goes through a (unit) transfer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from asterism.calibration.solve import solve_gains
from asterism.estimator import detect, fit
from asterism.estimator.whiten import build_whitener, extend_with_leak
from asterism.forward.clutter import sample_field, sample_mean_field
from asterism.forward.noise import measured_rho_agg_db, sample, sigma_for_rho_agg
from asterism.forward.primitives import Centroid, generate_scene, kind_of, position, width_of
from asterism.forward.skull import sample_screen
from asterism.forward.transfer import TransferField, transfer_from_steering
from asterism.geometry.array import Aperture
from asterism.geometry.na import k_max
from asterism.units import Q_, db_from_amplitude_ratio

from .forward_data import INVARIANT_6_TOL_DB, ForwardData, acoustics, build_aperture, operator_for, w_profile_for

NULLS = ("model", "model+leak", "truth", "learned")
FAMILIES = ("none", "gain", "smooth", "sound_speed", "frequency", "focal_depth", "position_lateral",
            "position_axial", "element_width", "attenuation")
CALIBRATIONS = ("none", "pilot")
LEAK_ITERATIONS = 2          # model+leak when estimator.leak_projection is 0: the recipe of E3_leak
ERROR_STREAM = 21            # the hardware error draws from default_rng([seed, ERROR_STREAM])


@dataclass
class MismatchData(ForwardData):
    op_nominal: object = None        # the estimator's hardware, ungained
    transfer: object = None          # TransferField: true over nominal steering, without the screen
    null: str = "model"
    family: str = "none"
    size: float = 0.0
    calibrate: str = "none"


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.reshape(-1)
    return v / np.linalg.norm(v)


def _jittered(ap: Aperture, axis: int, rms_um: float, rng: np.random.Generator) -> Aperture:
    pos = np.array(ap.positions.to("um").magnitude, dtype=float)
    pos[:, axis] = pos[:, axis] + float(rms_um) * rng.normal(size=pos.shape[0])
    return Aperture(positions=Q_(pos, "um"), normals=ap.normals, kind=ap.kind)


def hardware_transfer(cfg: dict, op0, seed: int) -> TransferField:
    """The transfer of the true hardware over the nominal one on ``op0``'s nodes, for the
    ``mismatch`` block of ``cfg``. One aperture transmits and receives, so a geometric or
    acoustic error is the same table on both sides; a gain error is drawn per side."""
    mm = cfg.get("mismatch", {}) or {}
    family, size = str(mm.get("family", "none")), float(mm.get("size", 0.0) or 0.0)
    if family not in FAMILIES:
        raise ValueError(f"mismatch.family must be one of {FAMILIES}, got {family!r}")
    rng = np.random.default_rng([int(seed), ERROR_STREAM])
    x = op0.grid
    M, Q = op0.shape
    ap, lam, z = op0.aperture_tx, op0.lam, op0.focal_depth
    ones = np.ones((M, x.size), dtype=complex)

    def cn(*shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)

    if family == "none":
        return TransferField.from_table(x, ones)
    if family == "gain":
        e_tx, e_rx = cn(M), cn(Q)
        return TransferField.from_table(x, ones * (1 + size * e_tx)[:, None],
                                        np.ones((Q, x.size), dtype=complex) * (1 + size * e_rx)[:, None])
    if family == "smooth":
        n_modes = int(mm.get("modes", 2))
        roi = np.sort(np.asarray(op0.roi.to("um").magnitude, dtype=float).reshape(2))
        tables = []
        for n in (M, Q):
            a, b = cn(n, n_modes) / np.sqrt(n_modes), cn(n, n_modes) / np.sqrt(n_modes)
            s = np.zeros((n, x.size), dtype=complex)
            for k in range(1, n_modes + 1):
                th = 2 * np.pi * k * (x - roi[0]) / (roi[1] - roi[0])
                s = s + a[:, k - 1:k] * np.cos(th)[None, :] + b[:, k - 1:k] * np.sin(th)[None, :]
            tables.append(1 + size * s)
        return TransferField.from_table(x, *tables)
    # geometric and acoustic errors: the steering of the true hardware over the nominal one
    ap_t, lam_t, z_t, extra = ap, lam, z, {}
    if family == "sound_speed":
        lam_t = lam * (1 + size)
    elif family == "frequency":
        lam_t = lam / (1 + size)
    elif family == "focal_depth":
        z_t = z + Q_(size, "um")
    elif family == "position_lateral":
        ap_t = _jittered(ap, 0, size, rng)
    elif family == "position_axial":
        ap_t = _jittered(ap, 2, size, rng)
    elif family == "element_width":
        extra = {"element_width": size * lam} if size else {}
    elif family == "attenuation":
        extra = {"attenuation_db_per_cm": size}
    return TransferField.from_table(x, transfer_from_steering(ap_t, lam_t, z_t, ap, lam, z, x, **extra))


def assemble_mismatch(cfg: dict, seed: int) -> MismatchData:
    """As ``forward_data.assemble`` (same draw order), with the truth behind a hardware transfer
    and the estimator's null chosen by ``estimator.null``. See the module docstring."""
    est, mm = cfg.get("estimator", {}), cfg.get("mismatch", {}) or {}
    if None in est:
        raise ValueError('estimator has a key None: in YAML a bare `null:` key is the null value; quote it ("null": truth)')
    null = str(est.get("null", "model"))
    if null not in NULLS:
        raise ValueError(f"estimator.null must be one of {NULLS}, got {null!r}")
    if null == "learned":
        raise NotImplementedError("estimator.null: learned is the tissue track's null, learned from stimulus-off "
                                  "blocks (asterism.estimator.learn); it is not wired into assemble_mismatch yet")
    calibrate = str(mm.get("calibrate", "none"))
    if calibrate not in CALIBRATIONS:
        raise ValueError(f"mismatch.calibrate must be one of {CALIBRATIONS}, got {calibrate!r}")
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    w_prof, prof = w_profile_for(cfg, ap, lam, z, na)
    w = w_prof.at(Q_(0.0, "um"))
    op0 = operator_for(cfg, ap, lam, z)
    grid = Q_(op0.grid, "um")
    rng = np.random.default_rng(int(seed))

    # 1. scene, 2. screen (one flat patch), 3. eps_cal: the draws of assemble, in its order
    scene = generate_scene(cfg, w, rng, w_profile=w_prof)
    M, Q = op0.shape
    sk = cfg["skull"]
    if int(sk.get("spatial_modes", 0) or 0) > 0:
        raise NotImplementedError("assemble_mismatch: a skull screen that varies across the ROI is not wired "
                                  "(compose the transfer with the GainField and give the estimator its copy)")
    screen = sample_screen(1, M, Q, float(sk["gain_lognormal_sigma"]), rng)
    g_tx, g_rx = screen.gain_tx[0], screen.gain_rx[0]
    transfer = hardware_transfer(cfg, op0, seed)
    op_true = op0.with_gains(transfer.compose(g_tx, g_rx))
    eps = float(cfg["calibration"].get("epsilon_cal", 0.0))
    if eps > 0:
        e_tx = (rng.normal(size=M) + 1j * rng.normal(size=M)) / np.sqrt(2.0)
        e_rx = (rng.normal(size=Q) + 1j * rng.normal(size=Q)) / np.sqrt(2.0)
        op_est = op0.with_gains(g_tx * (1 + eps * e_tx), g_rx * (1 + eps * e_rx))
    else:
        op_est = op0.with_gains(g_tx, g_rx)
    if calibrate == "pilot":
        if eps > 0:
            raise ValueError("mismatch.calibrate: pilot solves the screen; calibration.epsilon_cal must be 0")
        pilot = Centroid(Q_(float(mm.get("pilot_x_um", 0.0)), "um"), 1.0 + 0j, -1)
        solved = solve_gains(op_true.K(pilot), 1.0 + 0j, op0.K(pilot))
        op_est = op0.with_gains(solved.g_tx, solved.g_rx)

    # the nulls: the estimator's model, and the truth's (which also fixes sigma)
    cl = cfg["clutter"]
    kc_true = float(cl["k_c_cycles_per_mm"])
    kc_est = kc_true if est.get("k_c_cycles_per_mm") is None else float(est["k_c_cycles_per_mm"])
    null_period = float(est.get("null_period_factor", 1.0) or 1.0)
    period = float(cl.get("period_factor", 1.0) or 1.0)
    kmax = k_max(lam, na)
    W_true = build_whitener(op_true, Q_(kc_true, "cycle_per_mm"), kmax, period)
    leak_iters = int(est.get("leak_projection", 0) or 0)
    if null == "truth":
        if leak_iters > 0:
            raise ValueError("estimator.null: truth takes no leak projection (set estimator.leak_projection to 0)")
        whitener = W_true
    else:
        whitener = build_whitener(op_est, Q_(kc_est, "cycle_per_mm"), kmax, null_period)
        if null == "model+leak" and leak_iters == 0:
            leak_iters = LEAK_ITERATIONS

    # 4. clutter through the TRUE operator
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

    # 5. sigma from the level-0 primitive alone, through the truth; then noise
    prims = list(scene.primitives)
    ref = min(prims, key=lambda p: p.level) if prims else Centroid(Q_(0.0, "um"), 12.0 + 0j, 0)
    Y0 = op_true.K(ref)
    u0 = _unit(W_true.apply_model(op_true.K(op_true.unit_amplitude(ref))))
    rho = float(cfg["noise"]["rho_agg_db"])
    sigma = sigma_for_rho_agg(u0, Y0, rho)
    if abs(measured_rho_agg_db(u0, Y0, sigma) - rho) > INVARIANT_6_TOL_DB:
        raise AssertionError(f"invariant 6: rho_agg through the true null is not the configured {rho} dB")
    noise = sample(Y0.shape, sigma, rng)
    Y_signal = sum((op_true.K(p) for p in prims), np.zeros(Y0.shape, dtype=complex))
    Y = Y_signal + Y_clutter + noise

    if leak_iters > 0:
        whitener = extend_with_leak(whitener, Y, iterations=leak_iters)
    # what the estimator's own template collects of the level-0 signal, through its null
    measured = measured_rho_agg_db(_unit(whitener.apply_model(op_est.K(op_est.unit_amplitude(ref)))), Y0, sigma)

    # diagnostics, as assemble
    null_loss, mf_snr, sens = [], [], []
    for p in prims:
        K = op_true.K(p)
        Kn = whitener.apply_model(K)
        null_loss.append(float(db_from_amplitude_ratio(np.linalg.norm(Kn) / np.linalg.norm(K))))
        u = whitener.apply_model(op_est.K(op_est.unit_amplitude(p))).reshape(-1)
        mf_snr.append(float(db_from_amplitude_ratio(abs(np.vdot(u / np.linalg.norm(u), K.reshape(-1))) / sigma)))
        sens.append(float(np.interp(scene.positions().to("um").magnitude[len(sens)], prof["offsets_um"], prof["sensitivity_db"])))
    leak = float("-inf")
    through = whitener.apply(Y_clutter)
    if np.linalg.norm(through) > 1e-10 * np.linalg.norm(Y_clutter):
        leak = detect.residual_snr_db(whitener.apply(through), op_est, whitener, grid, sigma)

    return MismatchData(Y=Y, Y_signal=Y_signal, noise=noise, sigma=sigma, rho_agg_db=rho,
                        measured_rho_agg_db=float(measured), scene=scene, op_true=op_true, op_est=op_est,
                        whitener=whitener, grid=grid, w=w, w_profile=w_prof, reference=ref,
                        null_loss_db=null_loss, mf_snr_db=mf_snr, clutter_leak_snr_db=leak, sensitivity_db=sens,
                        static_offsets_um=[0.0] * len(prims), op_nominal=op0, transfer=transfer, null=null,
                        family=str(mm.get("family", "none")), size=float(mm.get("size", 0.0) or 0.0),
                        calibrate=calibrate)


def template_residue(fd, theta, *, bracket_w: float = 0.5, extra: np.ndarray | None = None) -> dict:
    """What the estimator's template leaves of ONE true primitive, noise-free and alone.

    The true nulled signal r = Pi K_true(theta) is fitted with the estimator's template of the
    same kind through the null in use, position and complex amplitude free (the profile
    likelihood of the peel, started at the true position, searched over +- ``bracket_w`` w).
    ``extra`` is a matrix added to the true signal before the fit -- the clutter, to see what
    the part of it that the null lets through does to the fitted position; eps_r and the peak
    then describe the primitive and the leak together.

        eps_r            ||r - A t(x)|| / ||r||: the nulled template residue after the refit
        shift_um         fitted minus true position: the bias no noise average removes
        residue_peak_db  the largest evidence that residue shows on the estimator's map, in dB
                         over sigma (the gate is estimator.gate_z_db): a false feature in waiting
        crb_um           the position bound of the fitted model at this sigma
        amplitude_ratio  |A_fit| / |A_true|
    """
    op, W = fd.op_est, fd.whitener
    r = W.apply(fd.op_true.K(theta) if extra is None else fd.op_true.K(theta) + extra)
    x0 = float(position(theta).to("um").magnitude)
    cand = detect.Candidate(Q_(x0, "um"), 0.0, kind_of(theta), width_of(theta))
    f = fit.profile_likelihood(r, cand, op, W, fd.sigma, bracket_um=bracket_w * float(fd.w.to("um").magnitude))
    res = W.apply(r - fit.nulled_model(f, op, W))          # once more: in the nulled space to round-off of itself
    nr, nres = float(np.linalg.norm(r)), float(np.linalg.norm(res))
    a_true = abs(theta.A if hasattr(theta, "A") else theta.amplitude)
    a_fit = abs(f.theta.A if hasattr(f.theta, "A") else f.theta.amplitude)
    peak = detect.residual_snr_db(res, op, W, fd.grid, fd.sigma, kinds=(kind_of(theta),),
                                  widths={kind_of(theta): width_of(theta)}) if nres > 1e-12 * nr else float("-inf")
    return {"eps_r": nres / nr, "shift_um": float(position(f.theta).to("um").magnitude) - x0,
            "residue_peak_db": float(peak), "crb_um": float(f.position_std.to("um").magnitude),
            "amplitude_ratio": float(a_fit / a_true) if a_true > 0 else float("nan")}
