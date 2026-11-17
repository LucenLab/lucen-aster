"""E19, time: what survives the stimulus-locked average when the tissue moves with the heart.

The tissue ladder of E18 again, but the matrix the peel gets is not drawn as "signal + noise +
averaged clutter". It is what a lock-in returns from 30,000 blocks in which

* the whole medium moves with the heartbeat and with breathing by micrometres (rhythms whose
  rate wanders; a share of the cardiac motion may follow the stimulus);
* a smooth clutter field of nanometres rides on that, held for a number of blocks;
* optionally a small region pulses with the heart by a micrometre (a vessel);
* the patches respond to a stimulus switched on and off in epochs, with a first-order lag;
* every block carries white noise.

Frames are exact in the bulk motion and first order in the small fields (tissue/frames.py), so
they are sums of fixed matrices with time courses and the lock-in is done on the courses:

``difference``   mean(stimulus on) - mean(stimulus off), on the commanded stimulus;
``regression``   least squares on the expected response with the bulk motion's own course and
                 its square as nuisances. The course is taken from the frames: the phase of each
                 frame against the mean frame (acquisition/lockin.py).

The null is the known-scatterer null of the medium AT REST, or one learned from the
stimulus-off blocks about their mean (estimator/learn.py): whatever varies when nothing is
being stimulated, the bulk motion's own directions included. The peel and the scoring
are E18's. On top of depth and false features each seed reports what is left that is not
signal (its evidence peak against the noise) and the height the level-0 patch is read at.

A case is a named set of overrides (``time_axis.cases``); the sweep's axis is
``time_axis.case``: one factor changed at a time from the baseline.
"""

from __future__ import annotations

import copy

import numpy as np

from asterism.acquisition.lockin import coefficient_sigma, design, regress
from asterism.acquisition.schedule import held, rhythm, stimulus
from asterism.estimator import detect
from asterism.estimator.learn import learn_null
from asterism.estimator.peel import peel
from asterism.estimator.whiten import from_clutter_basis
from asterism.forward import noise as noise_model
from asterism.forward.primitives import generate_scene
from asterism.metrics import tissue_depth
from asterism.tissue.fields import modes_at
from asterism.tissue.frames import build
from asterism.tissue.operator import TissueOperator
from asterism.tissue.scene import Patch, profile
from asterism.units import Q_, db_from_amplitude_ratio

from .forward_data import acoustics, sha256, w_profile_for
from .ladder import peel_config
from .sweep import set_path
from .tissue_data import tissue_world
from .tissue_ladder import level0_rms, signal_range_for
from .tissue_ladder import summarise as ladder_summary

CASE_AXIS = "time_axis.case"
LOCKINS = ("difference", "regression", "regression_linear")
NODE_MARGIN = 12            # Chebyshev nodes beyond 1.5 * (2 k u_max): the interpolant is then at round-off


def case_config(cfg: dict) -> dict:
    ta = cfg["time_axis"]
    name = ta.get("case")
    if name not in ta["cases"]:
        raise ValueError(f"time_axis.case {name!r} is not one of {sorted(ta['cases'])}")
    cc = copy.deepcopy(cfg)
    for key, value in ta["cases"][name].items():
        set_path(cc, key, copy.deepcopy(value))
    return cc


def n_nodes_for(u_max_nm: float, lam_nm: float) -> int:
    return 1 if not u_max_nm > 0 else int(np.ceil(1.5 * 2.0 * (2.0 * np.pi / lam_nm) * u_max_nm)) + NODE_MARGIN


def acquire(cfg: dict, world, patches: list, sigma_block: float, rng: np.random.Generator) -> dict:
    """The lock-in's output for one acquisition and what a null can be learned from.
    Draw order: stimulus, cardiac, respiration, clutter, noise."""
    ts, ph, st, cl = cfg["tissue"], cfg["physiology"], cfg["stimulus"], cfg["clutter"]
    n_blocks = int(round(float(cfg["noise"]["integration_s"]) / (float(cfg["noise"]["block_ms"]) * 1e-3)))
    block_s = float(cfg["noise"]["block_ms"]) * 1e-3
    sched = stimulus(n_blocks, block_s, rng, on_s=float(st["on_s"]), off_s=float(st["off_s"]), jitter_s=float(st["jitter_s"]),
                     tau_s=float(st["tau_s"]))
    card = rhythm(sched.t_s, float(ph["cardiac_hz"]), rng, rate_wander=float(ph["rate_wander"]),
                  harmonics=tuple(float(a) for a in ph["cardiac_harmonics"]))
    resp = rhythm(sched.t_s, float(ph["respiration_hz"]), rng, rate_wander=float(ph["rate_wander"]))
    scale = float(ph["bulk_scale"])
    cardiac_nm, resp_nm = 1e3 * float(ph["cardiac_um"]) * scale, 1e3 * float(ph["respiration_um"]) * scale
    U = cardiac_nm * card + resp_nm * resp + float(ph["locked_fraction"]) * cardiac_nm * sched.response
    u_max = 1.02 * float(np.max(np.abs(U))) if scale > 0 else 0.0
    lam_nm = float(world.lam.to("nm").magnitude)
    K = n_nodes_for(u_max, lam_nm)

    x_s = world.tissue.x_um
    modes = modes_at(x_s, world.op.grid, world.k_c)
    n_modes, n_patch = modes.shape[0], len(patches)
    weights = [m for m in modes] + [p.weight(x_s) for p in patches]
    names = [f"mode{n}" for n in range(n_modes)] + [f"patch{p.level}" for p in patches]
    vessel_um = float(ph.get("vessel_um", 0.0))
    quad = []
    if vessel_um > 0:
        anchor = float(patches[min(2, n_patch - 1)].x.to("um").magnitude) if n_patch else 0.0
        weights.append(profile(x_s, anchor + 1000.0 * float(ph["vessel_offset_mm"]), float(ph["vessel_extent_um"]), "gaussian"))
        names.append("vessel")
        quad = [len(weights) - 1]
    fm = build(world.tissue, np.stack(weights), names, u_max_nm=u_max, k=K, quadratic=quad)

    cl_scale = float(cl["amplitude_nm"]) / np.sqrt(1.0 + (n_modes - 1) / 2.0)
    hold = int(ts.get("clutter_held_blocks", 1))
    cols = [cl_scale * held(n_blocks, hold, n_modes, rng).T, np.repeat(sched.response[:, None], n_patch, axis=1)]
    if vessel_um > 0:
        v = 1e3 * vessel_um * card
        cols += [v[:, None], (v**2)[:, None]]
    coeff = np.concatenate(cols, axis=1)
    Pat = fm.patterns()
    Zc = fm.courses(U, coeff)

    # the estimator: its nuisance course is the phase of each frame against the mean frame
    mean = Zc.mean(axis=0) @ Pat
    u_hat = np.angle((Zc @ (Pat @ mean.conj())) / float(np.real(np.vdot(mean, mean))))
    lockin = str(ts["lockin"])
    if lockin not in LOCKINS:
        raise ValueError(f"tissue.lockin {lockin!r} is not one of {LOCKINS}")
    if lockin == "difference":
        X = design(sched.commanded)
    else:
        X = design(sched.response, [u_hat] + ([u_hat**2] if lockin == "regression" else [])) if scale > 0 else design(sched.response)
    B = regress(Zc, X)
    sigma = coefficient_sigma(X, 1, sigma_block)
    shape = world.op.shape
    Y_clean = (B[1] @ Pat).reshape(shape)
    # the signal alone, through the same lock-in: the patches' courses on a medium at rest
    only = np.zeros_like(coeff)
    only[:, n_modes:n_modes + n_patch] = coeff[:, n_modes:n_modes + n_patch]
    Y_signal = (regress(fm.courses(np.zeros(n_blocks), only), X)[1] @ Pat).reshape(shape)
    Y = Y_clean + noise_model.sample(shape, sigma, rng)
    return {"Y": Y, "Y_signal": Y_signal, "Y_other": Y_clean - Y_signal, "sigma": float(sigma), "Pat": Pat,
            "R_off": Zc[sched.clean_off] - Zc[sched.clean_off].mean(axis=0),
            "info": {"n_blocks": n_blocks, "n_clean_off": int(sched.clean_off.sum()), "duty": float(sched.commanded.mean()),
                     "bulk_rms_um": float(np.sqrt(np.mean(U**2)) / 1e3), "bulk_max_um": float(u_max / 1e3), "n_nodes": int(K),
                     "n_patterns": int(fm.n_patterns), "lockin": lockin, "n_regressors": int(X.shape[1]),
                     "response_gain": float(regress(sched.response[:, None], X)[1, 0])}}


def run_seed(cfg: dict, seed: int) -> tuple:
    cc = case_config(cfg)
    ts = cc["tissue"]
    kind = str(ts.get("profile", "gaussian"))
    rng = np.random.default_rng(seed)
    world = tissue_world(cc, rng)                                    # draws: screen, scatterers
    lam, z, na = acoustics(cc)
    w_prof, _ = w_profile_for(cc, world.op.aperture_tx, lam, z, na)
    w = w_prof.at(Q_(0.0, "um"))
    scene = generate_scene(cc, w, rng, w_profile=w_prof)
    gamma, height = float(cc["scene"]["gamma"]), float(ts["height_nm"])
    patches = [Patch(p.x, Q_(world.w_um / 2.0 ** int(p.level), "um"), height * gamma ** int(p.level), int(p.level), kind)
               for p in sorted(scene.primitives, key=lambda p: p.level)]
    M, Qn = world.op.shape
    rho_db = float(cc["noise"]["rho_agg_db"])
    sigma_ref = level0_rms(world, height, kind, "diffuse") / 10.0 ** (rho_db / 20.0)
    n_blocks = int(round(float(cc["noise"]["integration_s"]) / (float(cc["noise"]["block_ms"]) * 1e-3)))
    sigma_block = sigma_ref * np.sqrt(n_blocks) / 2.0                # a balanced on/off difference of these blocks has sigma_ref
    acq = acquire(cc, world, patches, sigma_block, rng)
    Y, sigma = acq["Y"], acq["sigma"]

    name = str(ts["clutter_null"])
    if name == "known":
        W = from_clutter_basis(world.clutter_patterns(), world.op.shape, world.n_signal)
        null_info = {}
    elif name == "learned":
        Qr = signal_range_for(cc, world)
        d = Qr.shape[1]
        R = acq["R_off"]
        Zr = (Qr.conj().T @ acq["Pat"].T) @ R.T + sigma_block * (rng.normal(size=(d, R.shape[0])) + 1j * rng.normal(size=(d, R.shape[0]))) / np.sqrt(2.0)
        W = learn_null(Zr, Qr, world.op.shape)
        null_info = {"range_dim": int(d), "learn_blocks": int(R.shape[0])}
    else:
        raise ValueError(f"tissue.clutter_null {name!r}: E19 runs the known and the learned null")
    top = TissueOperator(world.opD)
    grid = Q_(world.op.grid, "um")
    tr = peel(Y, top, W, grid, sigma, w, peel_config(cc))

    truth = [float(p.x.to("um").magnitude) for p in patches]
    extents = [float(p.extent.to("um").magnitude) for p in patches]
    peeled = tr.positions().to("um").magnitude if tr.fits else np.zeros(0)
    sc = tissue_depth.score(peeled, truth, [p.level for p in patches], extents, world.w_um)
    other = W.apply(acq["Y_other"])
    leak = float(detect.residual_snr_db(W.apply(other), world.op, W, grid, sigma)) if np.linalg.norm(other) > 0 else float("-inf")
    signals = [world.tissue.patch_change(p) for p in patches]
    height_read = {}
    if patches:
        t0 = W.apply_model(signals[0]).reshape(-1) / patches[0].height_nm            # the level-0 template per nm, at rest
        n2 = float(np.real(np.vdot(t0, t0)))
        h_hat = float(np.real(np.vdot(t0, W.apply(Y).reshape(-1)))) / n2
        height_read = {"height_nm": float(patches[0].height_nm), "height_read_nm": h_hat,
                       "height_error_nm": h_hat - float(patches[0].height_nm) * acq["info"]["response_gain"],
                       "height_sigma_nm": float(sigma / np.sqrt(2.0 * n2))}
    record = {
        "seed": int(seed), "case": cfg["time_axis"]["case"], "null": name, "medium": "diffuse", "rho_agg_db": rho_db,
        "sigma": float(sigma), "sigma_reference": float(sigma_ref), "sigma_over_reference_db": float(db_from_amplitude_ratio(sigma / sigma_ref)),
        "n_levels": len(patches), "truth_x_um": truth, "truth_level": [p.level for p in patches], "truth_extent_um": extents,
        "raw_db": [float(db_from_amplitude_ratio(np.linalg.norm(s) / sigma)) for s in signals],
        "mf_db": [float(db_from_amplitude_ratio(max(np.linalg.norm(W.apply_model(s)), 1e-300) / sigma)) for s in signals],
        "peel_x_um": [float(x) for x in peeled],
        "peel_amplitude_abs": [float(abs(f.theta.amplitude)) for f in tr.fits],
        "position_std_um": [float(f.position_std.to("um").magnitude) for f in tr.fits],
        **sc, "n_peeled": int(tr.ell), "stop_reason": tr.stop_reason, "n_suppressed": len(tr.suppressed),
        "n_clutter_modes": int(W.n_clutter_modes), "null_cost_point_db_median": 0.0,
        "clutter_leak_snr_db": leak if np.isfinite(leak) else -400.0,
        "unnulled_other_db": float(db_from_amplitude_ratio(max(np.linalg.norm(acq["Y_other"]), 1e-300) / (sigma * np.sqrt(M * Qn)))),
        **height_read, "w_um": float(world.w_um), "acquisition": acq["info"], "null_info": null_info, "sha256_Y": sha256(Y),
    }
    return record, {"truth_x_um": np.asarray(truth), "peel_x_um": np.asarray(peeled)}


def summarise(records: list) -> dict:
    s = ladder_summary(records)
    if not records:
        return s
    err = np.array([r["height_error_nm"] for r in records if "height_error_nm" in r], dtype=float)
    sig = np.array([r["height_sigma_nm"] for r in records if "height_sigma_nm" in r], dtype=float)
    s.update({"case": records[0]["case"],
              "height_error_rms_nm": float(np.sqrt(np.mean(err**2))) if err.size else float("nan"),
              "height_error_mean_nm": float(err.mean()) if err.size else float("nan"),
              "height_sigma_nm_mean": float(sig.mean()) if sig.size else float("nan"),
              "height_error_over_sigma": float(np.sqrt(np.mean((err / sig) ** 2))) if err.size else float("nan"),
              "sigma_over_reference_db": float(np.mean([r["sigma_over_reference_db"] for r in records])),
              "unnulled_other_db_mean": float(np.mean([r["unnulled_other_db"] for r in records])),
              "bulk_rms_um": float(np.mean([r["acquisition"]["bulk_rms_um"] for r in records])),
              "n_nodes": int(np.max([r["acquisition"]["n_nodes"] for r in records])),
              "n_clean_off_mean": float(np.mean([r["acquisition"]["n_clean_off"] for r in records]))})
    return s
