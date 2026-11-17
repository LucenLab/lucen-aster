"""E23's per-seed body: a calibration field fitted to pilots, and the ladder peeled with it.

E10 ran the chain as it would run (pilots -> screen -> null -> peel) and found that it holds
with ONE pilot and one screen, and fails as soon as the estimated screen varies with position:
five pilots joined by interpolation carry five noises, and no recipe recovered. Here the five
pilots are fitted, not joined (asterism.calibration.fieldfit.fit_field), on two truths:

  screen   ``flat``   E10's case: one random screen per element, the same across the ROI, at
                      E10's operating point (60 mm, six levels). A field is not needed; the
                      question is whether fitting one does harm.
           ``skull``  the rough 4 mm skull of E13 through the wave solver's transfer table
                      (experiments/skull_seed.py), at the full-wave operating point (28 mm, four
                      levels). A field is needed: one screen holds over 0.3 mm.
  route    how the estimator gets its operator from the SAME five pilot blocks:
           ``oracle``  the true field (what the data give when calibration is not the limit)
           ``pilot``   the pilot on the axis alone: one screen (E10's single-pilot chain)
           ``interp``  the five solves joined by cubic interpolation (E10's five-pilot chain)
           ``spline``  fit_field with a SplineBasis: a cubic in x per element, shrunk
           ``screen``  fit_field with a ThinScreenBasis; its depth is the one of
                       ``calibration.field.screen_depth_mm`` that leaves least of the pilots
           On the skull both fits start from the nominal flat plate (the skull without its
           randomness: ``calibration.field.on_plate``), as E20's model M2 does.
  null     ``truth``  the null built from the true operator (the ideal of a null learned from
                      data): the calibration error then acts on the source templates alone.
           ``model``  the null built from the estimator's operator, with E10's remedy for what
                      leaks (``calibration.recipe``: clutter self-calibration, then one leak
                      step). Reported, not gated.

The acquisition is E10's: noise fixed by ``noise.rho_agg_db`` at ``noise.rho_agg_at_s`` through
the true null, pilot visits at rate / isoplanatic.n_patches for each pilot, the push budget of
calibration/arfi.py. On the flat screen the draws are E10's own, in its order: the ``interp``
route is E10's five-pilot cell to the byte (tests/test_fieldcal.py).
"""

from __future__ import annotations

import numpy as np

from asterism.calibration.arfi import schedule
from asterism.calibration.fieldfit import SplineBasis, ThinScreenBasis, fit_field
from asterism.calibration.residual import model_residue
from asterism.calibration.solve import solve_gains
from asterism.constants import ISPTA_CAP
from asterism.estimator.whiten import build_whitener, extend_with_leak
from asterism.forward.clutter import sample_field
from asterism.forward.noise import sample, sigma_for_rho_agg
from asterism.forward.primitives import Centroid, generate_scene, position
from asterism.forward.skull import GainField, sample_smooth_screen
from asterism.forward.transfer import TransferField
from asterism.geometry.na import k_max
from asterism.units import Q_, db_from_amplitude_ratio

from .blocks import build_pair_model
from .e10_seed import RECIPES, pilot_positions_um
from .forward_data import ForwardData, acoustics, build_aperture, operator_for, sha256, w_profile_for
from .ladder import estimate, peel_config
from .registry import _deep_merge
from .skull_models import with_case
from .skull_seed import DATA_STREAM, score, skull_operators

SCREENS = ("flat", "skull")
ROUTES = ("oracle", "pilot", "interp", "spline", "screen")
NULLS = ("model", "truth")
FIELD_ROUTES = ("spline", "screen")


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.reshape(-1)
    return v / np.linalg.norm(v)


def case_config(cfg: dict) -> dict:
    """The config of this cell's screen: ``calibration.cases[screen]`` merged over it (the two
    truths live at two operating points, and a sweep axis cannot change what a config extends)."""
    screen = str(cfg["calibration"].get("screen", "skull"))
    if screen not in SCREENS:
        raise ValueError(f"calibration.screen must be one of {SCREENS}, got {screen!r}")
    return with_case(_deep_merge(cfg, cfg["calibration"].get("cases", {}).get(screen, {}) or {}))


def fitted_operator(cfg: dict, route: str, op0, solves: list, x_p: np.ndarray, reference) -> tuple:
    """(the estimator's operator, what the fit says about itself) for a field route."""
    fld = cfg["calibration"]["field"]
    grid = op0.grid
    ref = reference if bool(fld.get("on_plate", False)) else None
    if route == "spline":
        basis = SplineBasis(float(grid[0]), float(grid[-1]), 1000.0 * float(fld["spline_knot_mm"]))
        fit = fit_field(solves, x_p, basis, nodes_um=grid, reference=ref)
        depth = float("nan")
    else:
        el = np.asarray(op0.aperture_tx.positions.to("um").magnitude[:, 0], dtype=float)
        fits = []
        for z_mm in fld["screen_depth_mm"]:
            basis = ThinScreenBasis.over(el, op0.z, 1000.0 * float(z_mm), (grid[0], grid[-1]), float(fld["screen_knot_um"]),
                                         per_element=bool(fld.get("per_element", False)))
            fits.append((fit_field(solves, x_p, basis, nodes_um=grid, reference=ref), 1000.0 * float(z_mm)))
        fit, depth = min(fits, key=lambda f: f[0].residual_rel)
    info = {"field_eps": float(fit.eps), "field_residual_rel": float(fit.residual_rel),
            "field_unknowns": int(fit.n_unknowns), "screen_depth_um": depth}
    return op0.with_gains(fit.field), info


def run_seed(cfg: dict, seed: int) -> tuple:
    cfg = case_config(cfg)
    cal = cfg["calibration"]
    screen, route, null = str(cal["screen"]), str(cal.get("route", "spline")), str(cfg["estimator"].get("null", "truth"))
    if route not in ROUTES:
        raise ValueError(f"calibration.route must be one of {ROUTES}, got {route!r}")
    if null not in NULLS:
        raise ValueError(f"estimator.null must be one of {NULLS} here, got {null!r}")
    recipe = str(cal.get("recipe", "selfcal")) if null == "model" else "none"
    if recipe not in RECIPES:
        raise ValueError(f"calibration.recipe must be one of {sorted(RECIPES)}, got {recipe!r}")
    cfg = {**cfg, "estimator": {**cfg["estimator"], "leak_projection": 0, "clutter_selfcal": 0, **RECIPES[recipe]}}
    lam, z, na = acoustics(cfg)
    ap = build_aperture(cfg, lam, z, na)
    w_prof, _ = w_profile_for(cfg, ap, lam, z, na)
    w = w_prof.at(Q_(0.0, "um"))
    kc, kmax = Q_(float(cfg["clutter"]["k_c_cycles_per_mm"]), "cycle_per_mm"), k_max(lam, na)

    # the truth, and the draws: scene, (screen,) clutter, blocks, aggregate noise, pilot noise
    if screen == "flat":
        op0 = operator_for(cfg, ap, lam, z)
        rng = np.random.default_rng(int(seed))
        scene = generate_scene(cfg, w, rng, w_profile=w_prof)
        M, Q = op0.shape
        field = sample_smooth_screen(M, Q, float(cfg["skull"]["gain_lognormal_sigma"]), 0, 0.0,
                                     tuple(op0.roi.to("um").magnitude), rng)
        op_true = op0.with_gains(field)
        reference = None
    else:
        op0, op_true, r, _, _ = skull_operators(cfg, seed, None)
        rng = np.random.default_rng([int(seed), DATA_STREAM])
        scene = generate_scene(cfg, w, rng, w_profile=w_prof)
        M, Q = op0.shape
        reference = TransferField.from_table(r.x_um, r.T_plate)
    grid = Q_(op0.grid, "um")
    Y_c = op_true.response(sample_field(grid, kc, Q_(float(cfg["clutter"]["amplitude_nm"]), "nm"), rng).magnitude[0])
    pm = build_pair_model(cfg, M, Q, rng)
    if pm.n_on == 0:
        raise ValueError(f"no pilot visit in {cfg['noise']['integration_s']} s")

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

    # the pilots: every route reads the same blocks
    arfi = cal["arfi"]
    sched = schedule(Q_(float(arfi["push_us"]), "us"), Q_(float(arfi["rate_per_s"]), "1/s"),
                     Q_(float(cfg["noise"]["integration_s"]), "s"), ISPTA_CAP,
                     n_patches=int(cfg["isoplanatic"]["n_patches"]), jitter=float(arfi.get("jitter", 0.0)))
    d_pilot = complex(sched.displacement.to("nm").magnitude)
    x_p = pilot_positions_um(cfg, int(cal.get("n_pilots", 5)))
    sigma_pair = sigma_block * np.sqrt(2.0 / pm.n_on)
    blocks = [pm.pilot_difference(op_true.K(Centroid(Q_(float(x), "um"), d_pilot, -1)), Y_static) + sample((M, Q), sigma_pair, rng)
              for x in x_p]
    solves = [solve_gains(D, d_pilot, op0.K(Centroid(Q_(float(x), "um"), 1.0 + 0j, -1))) for D, x in zip(blocks, x_p)]
    centre = int(np.argmin(np.abs(x_p)))
    op_pilot = op0.with_gains(solves[centre].g_tx, solves[centre].g_rx)
    K0 = op_true.K(Centroid(Q_(float(x_p[centre]), "um"), d_pilot, -1))
    pilot_rho_db = float(db_from_amplitude_ratio(abs(np.vdot(_unit(K0), blocks[centre].reshape(-1))) / sigma_pair))

    info = {"field_eps": float("nan"), "field_residual_rel": float("nan"), "field_unknowns": 0, "screen_depth_um": float("nan")}
    if route == "oracle":
        op_est = op_true
    elif route == "pilot":
        op_est = op_pilot
    elif route == "interp":
        op_est = op0.with_gains(GainField.from_samples(x_p, np.stack([s.g_tx for s in solves]), np.stack([s.g_rx for s in solves])))
    else:
        op_est, info = fitted_operator(cfg, route, op0, solves, x_p, reference)

    if null == "truth":
        whitener = W_true
    else:
        whitener = build_whitener(op_est, kc, kmax)
        leak_iters = int(cfg["estimator"].get("leak_projection", 0) or 0)
        if leak_iters > 0 and not int(cfg["estimator"].get("clutter_selfcal", 0) or 0):
            whitener = extend_with_leak(whitener, Y, iterations=leak_iters)      # with self-calibration, estimate() applies it
    fd = ForwardData(scene=scene, Y=Y, Y_signal=S, noise=noise, sigma=float(sigma_agg), rho_agg_db=float(cfg["noise"]["rho_agg_db"]),
                     measured_rho_agg_db=float("nan"), op_true=op_true, op_est=op_est, whitener=whitener, grid=grid, w=w,
                     w_profile=w_prof, reference=ref)
    tr, op_used, W_used, _ = estimate(cfg, fd, peel_config(cfg))

    eps_at = [float(model_residue(op_used, op_true, float(position(p).to("um").magnitude))) for p in prims]
    eps_given = [float(model_residue(op_est, op_true, float(position(p).to("um").magnitude))) for p in prims]
    record = {"seed": int(seed), "screen": screen, "route": route, "null": null, "recipe": recipe,
              "n_pilots": int(x_p.size), "n_pilot_visits": int(pm.n_on), "pilot_rho_patch_db": pilot_rho_db,
              **score(fd, tr, op_used, float(cfg.get("score", {}).get("register_max_shift_w", 2.0))),
              "eps_cal_pilot": float(model_residue(op_pilot, op_true, float(x_p[centre]))),
              "eps_cal_given_level0": eps_given[int(np.argmin(scene.levels()))], "eps_cal_given_worst": float(max(eps_given)),
              "eps_cal_used_level0": eps_at[int(np.argmin(scene.levels()))], "eps_cal_used_worst": float(max(eps_at)),
              **info, "n_clutter_modes": int(W_used.n_clutter_modes), "sha256_Y": sha256(Y)}
    return record, {"truth_x_um": np.asarray(record["truth_x_um"]), "peel_x_um": np.asarray(record["peel_x_um"])}


def summarise(records: list) -> dict:
    if not records:
        return {"n_seeds": 0}
    r0 = records[0]
    ell = np.array([r["ell_realised"] for r in records], dtype=float)

    def mean(key: str) -> float:
        v = np.array([r[key] for r in records], dtype=float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else float("nan")

    stops = [r["stop_reason"] for r in records]
    z = np.array([r["level0_error_over_crb"] for r in records], dtype=float)
    z = z[np.isfinite(z)]
    return {"n_seeds": len(records), "screen": r0["screen"], "route": r0["route"], "null": r0["null"], "recipe": r0["recipe"],
            "n_levels": int(r0["n_levels"]), "n_pilot_visits": int(r0["n_pilot_visits"]),
            "ell_realised_mean": float(ell.mean()), "ell_realised_sd": float(ell.std(ddof=1)) if ell.size > 1 else float("nan"),
            "ell_realised": ell.astype(int).tolist(),
            "false_features_per_seed": mean("n_false_features"), "false_registered_per_seed": mean("n_false_registered"),
            "level0_rms_error_over_crb": float(np.sqrt(np.mean(z**2))) if z.size else float("nan"),
            "residue_peak_db": mean("residue_peak_db"), "pilot_rho_patch_db": mean("pilot_rho_patch_db"),
            "eps_cal_pilot": mean("eps_cal_pilot"), "eps_cal_given_level0": mean("eps_cal_given_level0"),
            "eps_cal_given_worst": mean("eps_cal_given_worst"), "eps_cal_used_level0": mean("eps_cal_used_level0"),
            "eps_cal_used_worst": mean("eps_cal_used_worst"), "field_eps": mean("field_eps"),
            "field_residual_rel": mean("field_residual_rel"), "screen_depth_um": mean("screen_depth_um"),
            "field_unknowns": int(max(r["field_unknowns"] for r in records)),
            "stop_reasons": {s: stops.count(s) for s in sorted(set(stops))}}
