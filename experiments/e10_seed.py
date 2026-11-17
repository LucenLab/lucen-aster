"""E10's per-seed body: the chain as it would run. Pilots -> screen -> null -> peel.

Everything before this either gave the estimator the true screen off by a chosen eps_cal (E3,
E5, E9) or solved the screen and then measured residues without peeling anything (E2). Here
one seed is one scene behind one screen, an acquisition of ``noise.integration_s``, and the
whole chain on its data:

  pilots     ``calibration.n_pilot_patches`` ARFI pilots, evenly spaced across the ROI, each
             visited at rate / isoplanatic.n_patches (the push budget is split over the patches
             of the real, two-dimensional patch count; each pilot here gets one patch's share,
             as in E2). Each differenced pilot block is solved for a gain pair (rank-1 SVD);
             several are joined into a screen that varies smoothly with position
             (calibration.solve.solve_operator).
  screen     flat (``skull.spatial_modes`` 0) or varying smoothly across the ROI. A single
             on-axis pilot calibrates a varying screen only where it sits.
  null       built from the solved screen; then, as configured, clutter self-calibration
             (estimator.clutter_selfcal) and the leak projection (estimator.leak_projection).
  peel       the ladder, scored as everywhere else.

``calibration.arm``: ``pilot`` (the chain) | ``oracle`` (the true screen: what the same data
give when calibration is not the limit). ``calibration.recipe`` names what the estimator does
about the screen error that is left (RECIPES): ``none``, ``leak2`` (two leak-projection steps,
the recipe of E3_leak) or ``selfcal`` (clutter self-calibration, then one leak-projection step).

Noise is E2's bookkeeping: the block noise is fixed by ``noise.rho_agg_db`` at
``noise.rho_agg_at_s`` through the TRUE null, so a shorter acquisition has less aggregate SNR
and fewer pilot visits, both.
"""

from __future__ import annotations

import numpy as np

from asterism.calibration.arfi import schedule
from asterism.calibration.residual import model_residue
from asterism.calibration.solve import solve_operator
from asterism.constants import ISPTA_CAP
from asterism.estimator.whiten import build_whitener, extend_with_leak
from asterism.forward.clutter import sample_field
from asterism.forward.noise import sample, sigma_for_rho_agg
from asterism.forward.primitives import Centroid, generate_scene, position
from asterism.forward.skull import GainField, sample_smooth_screen
from asterism.geometry.na import k_max
from asterism.metrics.depth import ell_realised
from asterism.units import Q_, db_from_amplitude_ratio

from .blocks import build_pair_model
from .forward_data import ForwardData, acoustics, build_aperture, operator_for, sha256, w_profile_for
from .ladder import estimate, peel_config

ARMS = ("pilot", "oracle")
RECIPES = {"none": {"leak_projection": 0, "clutter_selfcal": 0},
           "leak2": {"leak_projection": 2, "clutter_selfcal": 0},
           "selfcal": {"leak_projection": 1, "clutter_selfcal": 3, "selfcal_passes": 1}}


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.reshape(-1)
    return v / np.linalg.norm(v)


def pilot_positions_um(cfg: dict, n: int) -> np.ndarray:
    """``n`` pilot positions at the centres of n equal cells of the ROI (one: the axis)."""
    roi = 1000.0 * float(cfg["scene"]["roi_mm"])
    return roi * ((np.arange(n) + 0.5) / n - 0.5)


def run_seed(cfg: dict, seed: int) -> tuple:
    cal = cfg["calibration"]
    arm = str(cal.get("arm", "pilot"))
    if arm not in ARMS:
        raise ValueError(f"calibration.arm must be one of {ARMS}, got {arm!r}")
    recipe = str(cal.get("recipe", "selfcal"))
    if recipe not in RECIPES:
        raise ValueError(f"calibration.recipe must be one of {sorted(RECIPES)}, got {recipe!r}")
    cfg = {**cfg, "estimator": {**cfg["estimator"], **RECIPES[recipe]}}
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    w_prof, _ = w_profile_for(cfg, ap, lam, z, na)
    w = w_prof.at(Q_(0.0, "um"))
    op0 = operator_for(cfg, ap, lam, z)
    grid = Q_(op0.grid, "um")
    kc, kmax = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm"), k_max(lam, na)
    rng = np.random.default_rng(int(seed))
    M, Q = op0.shape

    # draw order: scene, screen, clutter, blocks, aggregate noise, pilot noise (one per patch)
    scene = generate_scene(cfg, w, rng, w_profile=w_prof)
    sk = cfg["skull"]
    field = sample_smooth_screen(M, Q, float(sk["gain_lognormal_sigma"]), int(sk.get("spatial_modes", 0) or 0),
                                 float(sk.get("spatial_rms", 0.1)), tuple(op0.roi.to("um").magnitude), rng)
    op_true = op0.with_gains(field)
    Y_c = op_true.response(sample_field(grid, kc, Q_(float(cfg["clutter"]["amplitude_nm"]), "nm"), rng).magnitude[0])
    pm = build_pair_model(cfg, M, Q, rng)

    prims = list(scene.primitives)
    ref = min(prims, key=lambda p: p.level)
    S = sum((op_true.K(p) for p in prims), np.zeros((M, Q), dtype=complex))
    W_true = build_whitener(op_true, kc, kmax)
    sigma_ref = sigma_for_rho_agg(_unit(W_true.apply_model(op_true.K(op_true.unit_amplitude(ref)))), op_true.K(ref),
                                  float(cfg["noise"]["rho_agg_db"]))
    sigma_block = sigma_ref * np.sqrt(float(cfg["noise"].get("rho_agg_at_s", 600.0)) / pm.block_s)
    sigma_agg = sigma_block / np.sqrt(pm.off_blocks.size)
    Y_static = S + Y_c
    noise = sample((M, Q), sigma_agg, rng)
    Y = pm.aggregate(Y_static) + noise

    # pilots
    arfi = cal["arfi"]
    sched = schedule(Q_(float(arfi["push_us"]), "us"), Q_(float(arfi["rate_per_s"]), "1/s"),
                     Q_(float(cfg["noise"]["integration_s"]), "s"), ISPTA_CAP,
                     n_patches=int(cfg["isoplanatic"]["n_patches"]), jitter=float(arfi.get("jitter", 0.0)))
    d_pilot = complex(sched.displacement.to("nm").magnitude)
    x_p = pilot_positions_um(cfg, int(cal.get("n_pilot_patches", 1)))
    pilot_rho_db, solve_resid = float("nan"), float("nan")
    op_pilot = None
    if pm.n_on > 0:
        sigma_pair = sigma_block * np.sqrt(2.0 / pm.n_on)
        blocks = []
        for x in x_p:
            K_p = op_true.K(Centroid(Q_(float(x), "um"), d_pilot, -1))
            blocks.append(pm.pilot_difference(K_p, Y_static) + sample((M, Q), sigma_pair, rng))
        gains, solves = solve_operator(blocks, x_p, d_pilot, op0)
        op_pilot = op0.with_gains(gains) if isinstance(gains, GainField) else op0.with_gains(*gains)
        K0 = op_true.K(Centroid(Q_(float(x_p[0]), "um"), d_pilot, -1))
        pilot_rho_db = float(db_from_amplitude_ratio(abs(np.vdot(_unit(K0), blocks[0].reshape(-1))) / sigma_pair))
        solve_resid = float(np.mean([s.residual_rel for s in solves]))
    if arm == "pilot" and op_pilot is None:
        raise ValueError(f"arm pilot: no pilot visit in {cfg['noise']['integration_s']} s; drop this integration")
    op_est = op_true if arm == "oracle" else op_pilot

    # null, then the estimator's own switches (self-calibration, leak projection), then the peel
    whitener = build_whitener(op_est, kc, kmax)
    leak_iters = int(cfg["estimator"].get("leak_projection", 0) or 0)
    if leak_iters > 0 and not int(cfg["estimator"].get("clutter_selfcal", 0) or 0):
        whitener = extend_with_leak(whitener, Y, iterations=leak_iters)        # with self-calibration, estimate() applies it
    fd = ForwardData(scene=scene, Y=Y, Y_signal=S, noise=noise, sigma=float(sigma_agg), rho_agg_db=float(cfg["noise"]["rho_agg_db"]),
                     measured_rho_agg_db=float("nan"), op_true=op_true, op_est=op_est, whitener=whitener, grid=grid, w=w,
                     w_profile=w_prof, reference=ref)
    pc = peel_config(cfg)
    tr, op_used, W_used, info = estimate(cfg, fd, pc)

    truth_um = scene.positions().to("um").magnitude
    levels = scene.levels()
    peeled = tr.positions()
    peeled_um = peeled.to("um").magnitude
    errors = [float(x - truth_um[np.argmin(np.abs(truth_um - x))]) for x in peeled_um]
    tol = float(w.to("um").magnitude) / 10
    eps_at = [float(model_residue(op_used, op_true, float(position(p).to("um").magnitude))) for p in prims]
    record = {
        "seed": int(seed), "arm": arm, "recipe": recipe, "integration_s": float(cfg["noise"]["integration_s"]),
        "n_pilot_patches": int(x_p.size), "n_pilot_visits": int(pm.n_on), "spatial_modes": int(sk.get("spatial_modes", 0) or 0),
        "ell_realised": int(ell_realised(peeled, scene.positions(), w)), "n_levels": int(truth_um.size),
        "n_peeled": int(tr.ell), "n_false_features": int(np.sum(np.abs(np.asarray(errors, dtype=float)) > tol)) if errors else 0,
        "stop_reason": tr.stop_reason,
        "truth_x_um": truth_um.tolist(), "truth_level": levels.tolist(),
        "peel_x_um": peeled_um.tolist(), "position_error_um": errors,
        "position_std_um": [float(f.position_std.to("um").magnitude) for f in tr.fits],
        "w_um": float(w.to("um").magnitude), "sigma": float(sigma_agg),
        "pilot_rho_patch_db": pilot_rho_db, "pilot_solve_residual_rel": solve_resid,
        "eps_cal_pilot": float(model_residue(op_pilot, op_true, float(position(ref).to("um").magnitude))) if op_pilot is not None else float("nan"),
        "eps_cal_used_level0": eps_at[int(np.argmin(levels))], "eps_cal_used_worst": float(max(eps_at)),
        "n_clutter_modes": int(W_used.n_clutter_modes),
        "selfcal": info,
        "sha256_Y": sha256(Y),
    }
    return record, {"truth_x_um": truth_um, "peel_x_um": peeled_um}


def summarise(records: list) -> dict:
    if not records:
        return {"n_seeds": 0}
    ell = np.array([r["ell_realised"] for r in records], dtype=float)

    def mean(key):
        v = np.array([r[key] for r in records], dtype=float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")

    return {"n_seeds": len(records), "n_levels": int(records[0]["n_levels"]),
            "ell_realised_mean": float(ell.mean()), "ell_realised_sd": float(ell.std(ddof=1)) if ell.size > 1 else float("nan"),
            "ell_realised": ell.astype(int).tolist(),
            "false_features_per_seed": mean("n_false_features"),
            "n_pilot_visits": int(records[0]["n_pilot_visits"]),
            "pilot_rho_patch_db": mean("pilot_rho_patch_db"),
            "eps_cal_pilot": mean("eps_cal_pilot"), "eps_cal_used_level0": mean("eps_cal_used_level0"),
            "eps_cal_used_worst": mean("eps_cal_used_worst"),
            "n_clutter_modes": int(np.mean([r["n_clutter_modes"] for r in records])),
            "stop_reasons": sorted({r["stop_reason"] for r in records})}

