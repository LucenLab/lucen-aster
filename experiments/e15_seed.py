"""E15, plumbing of the tissue model: are the cheap frames the frames?

E16-E19 never draw a block from its scatterers. They use sums of fixed matrices with time
courses (tissue/frames.py) and run the lock-in on the courses (acquisition/lockin.py). This
experiment holds that reduction to three independent computations, per seed, at the size of the
other runs. Every tolerance was fixed before it ran.

``reduced_vs_exact``   blocks of E19's baseline acquisition (the largest bulk displacements, and
                       blocks spread over the rest), each built from the scatterers themselves
                       (``Tissue.displaced``): the reduction must match to 1e-10 of the frame with
                       the bulk motion alone and to 5e-8 with the small fields on (what it drops is
                       their square, (2 k u)^2 / 2 = 8.5e-9 of the frame at 8 nm).
``channel``            a few of those blocks through the time-domain synthesiser and the gated
                       front end (synth.fmc, acquisition.frontend), which share nothing with the
                       tissue model but the geometry: 1e-6 of the frame, the tolerance E11 holds
                       the gated front end to.
``lockin``             explicit frames with explicit noise, regressed entry by entry, against the
                       regression of the courses plus the regression of the noise: 1e-9; and the
                       noise of the stimulus coefficient against its closed form, within 2 %.

Reported, not required: a level-0 patch (12 nm over one width, on axis) against the resting
matrix, in the ensemble. The design pass's probe gave 3.07e-5, from which an aggregate SNR of
48.3 dB needs 57.7 dB of echo SNR per matrix entry and block.
"""

from __future__ import annotations

import numpy as np

from asterism.acquisition.lockin import coefficient_sigma, design, regress
from asterism.acquisition.schedule import held, rhythm, stimulus
from asterism.forward import noise as noise_model
from asterism.synth.scatter import displaced
from asterism.tissue.fields import modes_at
from asterism.tissue.frames import build
from asterism.tissue.medium import axial
from asterism.tissue.scene import profile
from asterism.units import db_from_amplitude_ratio

from .channel_data import acquisition, channel_matrix
from .e19_seed import n_nodes_for
from .tissue_data import tissue_world
from .tissue_ladder import level0_rms

BULK_TOL = 1e-10
FIELD_TOL = 5e-8
CHANNEL_TOL = 1e-6
LOCKIN_TOL = 1e-9
NOISE_TOL = 0.02
PROBE_RATIO = 3.07e-5


def _rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def run_seed(cfg: dict, seed: int) -> tuple:
    ts, ph, st, cl, pl = cfg["tissue"], cfg["physiology"], cfg["stimulus"], cfg["clutter"], cfg["plumbing"]
    rng = np.random.default_rng(seed)
    world = tissue_world(cfg, rng)
    tissue = world.tissue
    n_blocks, block_s = int(pl["n_blocks"]), float(cfg["noise"]["block_ms"]) * 1e-3
    sched = stimulus(n_blocks, block_s, rng, on_s=float(st["on_s"]), off_s=float(st["off_s"]), jitter_s=float(st["jitter_s"]),
                     tau_s=float(st["tau_s"]))
    card = rhythm(sched.t_s, float(ph["cardiac_hz"]), rng, rate_wander=float(ph["rate_wander"]),
                  harmonics=tuple(float(a) for a in ph["cardiac_harmonics"]))
    resp = rhythm(sched.t_s, float(ph["respiration_hz"]), rng, rate_wander=float(ph["rate_wander"]))
    U = 1e3 * (float(ph["cardiac_um"]) * card + float(ph["respiration_um"]) * resp)
    u_max = 1.02 * float(np.max(np.abs(U)))
    K = n_nodes_for(u_max, float(world.lam.to("nm").magnitude))
    modes = modes_at(tissue.x_um, world.op.grid, world.k_c)
    n_modes = modes.shape[0]
    patch = float(ts["height_nm"]) * profile(tissue.x_um, 1000.0 * float(pl["patch_x_mm"]), world.w_um, str(ts.get("profile", "gaussian")))
    fm = build(tissue, np.concatenate([modes, patch[None, :]], axis=0), [f"mode{n}" for n in range(n_modes)] + ["patch"],
               u_max_nm=u_max, k=K)
    cl_scale = float(cl["amplitude_nm"]) / np.sqrt(1.0 + (n_modes - 1) / 2.0)
    coeff = np.concatenate([cl_scale * held(n_blocks, int(ts.get("clutter_held_blocks", 1)), n_modes, rng).T, sched.response[:, None]], axis=1)
    Pat, Zc = fm.patterns(), fm.courses(U, coeff)
    shape = world.op.shape
    rest_norm = float(np.linalg.norm(tissue.rest()))

    # 1. the reduction against the scatterers
    order = np.argsort(np.abs(U))
    pick = sorted(set(order[-int(pl["n_extreme"]):].tolist() + order[:: max(1, n_blocks // int(pl["n_spread"]))].tolist()))
    bulk_err, field_err = [], []
    for b in pick:
        bulk_err.append(float(np.linalg.norm(fm.frame(U[b], np.zeros(coeff.shape[1])) - fm.exact(U[b], np.zeros(coeff.shape[1]))) / rest_norm))
        field_err.append(float(np.linalg.norm((Zc[b] @ Pat).reshape(shape) - fm.exact(U[b], coeff[b])) / rest_norm))

    # 2. the same blocks through the synthesiser and the gated front end
    acq = acquisition(cfg)
    channel_err = []
    for b in pick[-int(pl["n_channel"]):]:
        u = U[b] + coeff[b, :n_modes] @ modes + coeff[b, n_modes] * patch
        Y_ch = channel_matrix(acq, tissue.aperture, displaced(tissue.scatterers, axial(u)), tissue.gain_tx, tissue.gain_rx)
        channel_err.append(_rel(Y_ch, fm.exact(U[b], coeff[b])))

    # 3. the lock-in: explicit frames and noise against the courses
    n_lock = int(pl["n_lockin_blocks"])
    sigma_block = float(pl["lockin_sigma_rel"]) * rest_norm / np.sqrt(shape[0] * shape[1])
    noise = np.stack([noise_model.sample(shape, sigma_block, rng).reshape(-1) for _ in range(n_lock)])
    frames = Zc[:n_lock] @ Pat + noise
    mean = Zc[:n_lock].mean(axis=0) @ Pat
    u_hat = np.angle((Zc[:n_lock] @ (Pat @ mean.conj())) / float(np.real(np.vdot(mean, mean))))
    X = design(sched.response[:n_lock], [u_hat, u_hat**2])
    explicit = regress(frames, X)[1]
    closed = regress(Zc[:n_lock], X)[1] @ Pat + regress(noise, X)[1]
    noise_sd = float(np.sqrt(np.mean(np.abs(regress(noise, X)[1]) ** 2)))

    ratio = level0_rms(world, float(ts["height_nm"]), str(ts.get("profile", "gaussian")), "diffuse") / rest_norm
    record = {"seed": int(seed), "n_elements": int(shape[0]), "n_scatterers": int(tissue.n), "n_nodes": int(K),
              "bulk_max_um": u_max / 1e3, "n_blocks_checked": len(pick),
              "reduced_vs_exact": {"bulk_only_max": float(max(bulk_err)), "with_fields_max": float(max(field_err)),
                                   "passed": bool(max(bulk_err) < BULK_TOL and max(field_err) < FIELD_TOL)},
              "channel": {"max_rel": float(max(channel_err)), "n": len(channel_err), "passed": bool(max(channel_err) < CHANNEL_TOL)},
              "lockin": {"explicit_vs_courses_rel": _rel(closed, explicit), "noise_sd": noise_sd,
                         "noise_sd_predicted": coefficient_sigma(X, 1, sigma_block),
                         "passed": bool(_rel(closed, explicit) < LOCKIN_TOL
                                        and abs(noise_sd / coefficient_sigma(X, 1, sigma_block) - 1.0) < NOISE_TOL)},
              "level0_over_rest": float(ratio),
              "echo_snr_db_for_48p3": float(db_from_amplitude_ratio(10.0 ** (48.3 / 20.0) / (ratio * np.sqrt(shape[0] * shape[1]) * np.sqrt(30000.0) / 2.0)))}
    record["passed"] = bool(record["reduced_vs_exact"]["passed"] and record["channel"]["passed"] and record["lockin"]["passed"])
    return record, {}


def summarise(records: list) -> dict:
    if not records:
        return {"n_seeds": 0, "passed": False}
    ratio = np.array([r["level0_over_rest"] for r in records])
    return {"n_seeds": len(records), "passed": bool(all(r["passed"] for r in records)),
            "failed_seeds": [r["seed"] for r in records if not r["passed"]],
            "tolerances": {"bulk": BULK_TOL, "fields": FIELD_TOL, "channel": CHANNEL_TOL, "lockin": LOCKIN_TOL, "noise": NOISE_TOL},
            "worst": {"bulk_only": float(max(r["reduced_vs_exact"]["bulk_only_max"] for r in records)),
                      "with_fields": float(max(r["reduced_vs_exact"]["with_fields_max"] for r in records)),
                      "channel": float(max(r["channel"]["max_rel"] for r in records)),
                      "lockin": float(max(r["lockin"]["explicit_vs_courses_rel"] for r in records)),
                      "noise_ratio": float(max(abs(r["lockin"]["noise_sd"] / r["lockin"]["noise_sd_predicted"] - 1.0) for r in records))},
            "n_nodes": int(max(r["n_nodes"] for r in records)), "bulk_max_um": float(max(r["bulk_max_um"] for r in records)),
            "level0_over_rest": {"mean": float(ratio.mean()), "sd": float(ratio.std(ddof=1)) if ratio.size > 1 else float("nan"),
                                 "probe": PROBE_RATIO, "within_2_percent": bool(abs(ratio.mean() / PROBE_RATIO - 1.0) < 0.02)},
            "echo_snr_db_for_48p3": float(np.mean([r["echo_snr_db_for_48p3"] for r in records]))}
