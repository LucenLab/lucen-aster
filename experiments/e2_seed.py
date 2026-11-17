"""E2's per-seed body: does the ARFI pilot loop remove the non-averaging residue?

One seed = one scene, one screen, one clutter draw, one block model
(:mod:`experiments.blocks`), then the residue measured through the estimator's
null for the configured ``calibration.arm``:

    no_pilot    op_est = true screen off by eps_cal (the appendix's 1.9e-3 requirement)
    pilot       op_est solved from the differenced pilot pairs (rank-1 SVD)
    pilot_leak  as pilot, plus the data-driven leak projection (estimator.leak_projection)
    leak_only   as no_pilot, plus the leak projection

Noise bookkeeping: sigma at block level is fixed by ``noise.rho_agg_db`` at
``noise.rho_agg_at_s`` (600 s) through the TRUE null, so shorter integrations
have proportionally less aggregate SNR and the sqrt(N) law is a prediction,
not an input. The draw order (scene, screen, eps screen, clutter, harmonic,
blocks, aggregate noise, pilot noise) is the same for every arm, so the arms
of one seed see identical data.
"""

from __future__ import annotations

import numpy as np

from asterism.calibration.arfi import schedule
from asterism.calibration.residual import model_residue
from asterism.calibration.solve import predicted_eps_k, solve_operator
from asterism.constants import ISPTA_CAP
from asterism.estimator import detect
from asterism.estimator.whiten import build_whitener, extend_with_leak
from asterism.forward.clutter import sample_field
from asterism.forward.noise import sample, sigma_for_rho_agg
from asterism.forward.primitives import Centroid, generate_scene, position
from asterism.forward.skull import sample_screen
from asterism.geometry.na import k_max
from asterism.units import Q_, db_from_amplitude_ratio

from .blocks import build_pair_model
from .forward_data import acoustics, build_aperture, operator_for, sha256, w_profile_for

ARMS = ("no_pilot", "pilot", "pilot_leak", "leak_only")


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.reshape(-1)
    return v / np.linalg.norm(v)


def run_seed(cfg: dict, seed: int) -> tuple:
    arm = str(cfg["calibration"].get("arm", "no_pilot"))
    if arm not in ARMS:
        raise ValueError(f"calibration.arm must be one of {ARMS}, got {arm!r}")
    use_pilot, use_leak = arm in ("pilot", "pilot_leak"), arm in ("pilot_leak", "leak_only")

    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    w_prof, _ = w_profile_for(cfg, ap, lam, z, na)
    w = w_prof.at(Q_(0.0, "um"))
    op0 = operator_for(cfg, ap, lam, z)
    grid = Q_(op0.grid, "um")
    kc = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm")
    rng = np.random.default_rng(int(seed))
    M, Q = op0.shape

    scene = generate_scene(cfg, w, rng, w_profile=w_prof)
    screen = sample_screen(1, M, Q, float(cfg["skull"]["gain_lognormal_sigma"]), rng)
    g_tx, g_rx = screen.gain_tx[0], screen.gain_rx[0]
    op_true = op0.with_gains(g_tx, g_rx)
    eps = float(cfg["calibration"].get("epsilon_cal", 0.0))
    e_tx = (rng.normal(size=M) + 1j * rng.normal(size=M)) / np.sqrt(2.0)
    e_rx = (rng.normal(size=Q) + 1j * rng.normal(size=Q)) / np.sqrt(2.0)
    op_eps = op0.with_gains(g_tx * (1 + eps * e_tx), g_rx * (1 + eps * e_rx))

    cl = cfg["clutter"]
    Y_c = op_true.response(sample_field(grid, kc, Q_(float(cl["amplitude_nm"]), "nm"), rng).magnitude[0])
    Y_h = None
    if cl.get("harmonic_hz") is not None:
        Y_h = op_true.response(sample_field(grid, kc, Q_(float(cl.get("harmonic_rms_nm", 0.0)), "nm"), rng).magnitude[0])
    pm = build_pair_model(cfg, M, Q, rng)

    prims = list(scene.primitives)
    ref = min(prims, key=lambda p: p.level)
    S = sum((op_true.K(p) for p in prims), np.zeros((M, Q), dtype=complex))
    W_true = build_whitener(op_true, kc, k_max(lam, na))
    Y0 = op_true.K(ref)
    sigma_ref = sigma_for_rho_agg(_unit(W_true.apply_model(op_true.K(op_true.unit_amplitude(ref)))), Y0,
                                  float(cfg["noise"]["rho_agg_db"]))
    n_ref = float(cfg["noise"].get("rho_agg_at_s", 600.0)) / pm.block_s
    sigma_block = sigma_ref * np.sqrt(n_ref)
    n_off = pm.off_blocks.size
    sigma_agg = sigma_block / np.sqrt(n_off)

    Y_static = S + Y_c
    Y_clean = pm.aggregate(Y_static, Y_h)
    noise_agg = sample((M, Q), sigma_agg, rng)
    Y_agg = Y_clean + noise_agg
    return _measure(cfg, seed, arm, use_pilot, use_leak, rng, pm, op0, op_true, op_eps, scene, ref, S, Y_static, Y_h,
                    Y_clean, Y_agg, noise_agg, sigma_block, sigma_agg, kc, k_max(lam, na), grid, w, eps)


def _measure(cfg, seed, arm, use_pilot, use_leak, rng, pm, op0, op_true, op_eps, scene, ref, S, Y_static, Y_h,
             Y_clean, Y_agg, noise_agg, sigma_block, sigma_agg, kc, kmax, grid, w, eps) -> tuple:
    M, Q = op0.shape
    arfi = cfg["calibration"]["arfi"]
    remedy = str(cfg["calibration"].get("harmonic_remedy", "none"))
    if remedy not in ("none", "regress"):
        raise ValueError(f"calibration.harmonic_remedy must be none or regress, got {remedy!r}")
    sched = schedule(Q_(float(arfi["push_us"]), "us"), Q_(float(arfi["rate_per_s"]), "1/s"),
                     Q_(float(cfg["noise"]["integration_s"]), "s"), ISPTA_CAP,
                     n_patches=int(cfg["isoplanatic"]["n_patches"]), jitter=float(arfi.get("jitter", 0.0)))
    d_pilot = complex(sched.displacement.to("nm").magnitude)
    x_pilot = 0.0                                     # the patch centre
    K_pilot = op_true.K(Centroid(Q_(x_pilot, "um"), d_pilot, -1))
    pilot_rho_db, solve_residual, solve_ratio = float("nan"), float("nan"), float("nan")
    op_pilot = None
    if pm.n_on > 0:
        sigma_pair = sigma_block * np.sqrt(2.0 / pm.n_on)
        D = pm.pilot_difference(K_pilot, Y_static, Y_h) + sample((M, Q), sigma_pair, rng)
        if remedy == "regress" and Y_h is not None:
            # The harmonic's amplitude and phase, entry by entry, from the pilot-free blocks; what
            # it leaves between a pilot block and its partner is then subtracted. Drawn after
            # everything else, so the arms without the remedy see the data they always saw.
            C_cos, C_sin, G_inv = pm.harmonic_fit(Y_static, Y_h)
            L = np.linalg.cholesky(G_inv[1:, 1:])
            z = [sample((M, Q), sigma_block, rng) for _ in range(2)]
            D = D - pm.harmonic_in_difference(C_cos + L[0, 0] * z[0], C_sin + L[1, 0] * z[0] + L[1, 1] * z[1])
        pilot_rho_db = float(db_from_amplitude_ratio(abs(np.vdot(_unit(K_pilot), D.reshape(-1))) / sigma_pair))
        gains, solves = solve_operator([D], [x_pilot], d_pilot, op0)
        op_pilot = op0.with_gains(*gains)
        solve_residual, solve_ratio = solves[0].residual_rel, solves[0].singular_ratio
    if use_pilot and op_pilot is None:
        raise ValueError(f"arm {arm}: no pilot visit in {cfg['noise']['integration_s']} s; drop this integration")
    op_est = op_pilot if use_pilot else op_eps

    W = build_whitener(op_est, kc, kmax)
    base_dims = W.n_clutter_modes
    if use_leak:
        W = extend_with_leak(W, Y_agg, iterations=int(cfg["estimator"].get("leak_projection", 2) or 2))
    u0 = _unit(W.apply_model(op_est.K(op_est.unit_amplitude(ref))))
    signal_db = float(db_from_amplitude_ratio(abs(np.vdot(u0, W.apply(S).reshape(-1))) / sigma_agg))
    leak_db = detect.residual_snr_db(W.apply(Y_clean - S), op_est, W, grid, sigma_agg)
    noise_only_db = detect.residual_snr_db(W.apply(noise_agg), op_est, W, grid, sigma_agg)
    total_db = detect.residual_snr_db(W.apply(Y_agg - S), op_est, W, grid, sigma_agg)
    x_ref = float(position(ref).to("um").magnitude)

    record = {
        "seed": int(seed),
        "arm": arm, "integration_s": float(cfg["noise"]["integration_s"]),
        "n_blocks": int(pm.n_blocks), "n_off_blocks": int(pm.off_blocks.size), "n_pilot_visits": int(pm.n_on),
        "drift_rms": float(cfg["skull"].get("drift_rms", 0.0)),
        "harmonic_hz": cfg["clutter"].get("harmonic_hz"), "jitter": float(arfi.get("jitter", 0.0)),
        "harmonic_remedy": remedy,
        "sigma_block": float(sigma_block), "sigma_agg": float(sigma_agg),
        "signal_db": signal_db, "leak_db": float(leak_db), "noise_only_db": float(noise_only_db),
        "total_residual_db": float(total_db),
        "leak_ratio_db": float(leak_db - signal_db),
        "sqrt_n_deviation_db": float(total_db - noise_only_db),
        "achieved_eps_cal": model_residue(op_est, op_true, x_ref),
        "eps_cal_config": eps,
        "pilot_rho_patch_db": pilot_rho_db,
        "pilot_rho_agg_db": float(pilot_rho_db + db_from_amplitude_ratio(np.sqrt(sched.n_patches))) if np.isfinite(pilot_rho_db) else float("nan"),
        "schedule_rho_pilot_db": float(sched.rho_pilot_db), "schedule_per_patch_db": float(sched.per_patch_db),
        "schedule_n_events": int(sched.n_events), "pilot_displacement_nm": float(abs(d_pilot)),
        "predicted_eps_k": predicted_eps_k(M, pilot_rho_db) if np.isfinite(pilot_rho_db) else float("nan"),
        "solve_residual_rel": float(solve_residual), "solve_singular_ratio": float(solve_ratio),
        "null_dims_base": int(base_dims), "null_dims": int(W.n_clutter_modes), "null_cost_db": float(W.null_cost_db),
        "truth_x_um": scene.positions().to("um").magnitude.tolist(), "w_um": float(w.to("um").magnitude),
        "sha256_Y": sha256(Y_agg),
    }
    raw = {"truth_x_um": np.asarray(record["truth_x_um"]), "on_blocks": pm.on_blocks}
    return record, raw


NUMERIC = ("signal_db", "leak_db", "noise_only_db", "total_residual_db", "leak_ratio_db", "sqrt_n_deviation_db",
           "achieved_eps_cal", "pilot_rho_patch_db", "pilot_rho_agg_db", "predicted_eps_k", "null_cost_db")


def summarise(records: list) -> dict:
    out = {"n_seeds": len(records), "n_pilot_visits": int(records[0]["n_pilot_visits"]) if records else 0,
           "null_dims": int(np.mean([r["null_dims"] for r in records])) if records else 0}
    for k in NUMERIC:
        v = np.array([r[k] for r in records], dtype=float)
        v = v[np.isfinite(v)]
        m = float(v.mean()) if v.size else float("nan")
        sd = float(v.std(ddof=1)) if v.size > 1 else float("nan")
        half = 1.96 * sd / np.sqrt(v.size) if v.size > 1 else float("nan")
        out[k] = {"mean": m, "sd": sd, "ci95": [m - half, m + half]}
    return out
