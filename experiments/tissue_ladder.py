"""The ladder on tissue (E16, E18): displaced patches of one medium, a clutter null, the peel.

One seed (draw order: screen, scatterers, scene, noise, clutter, learning blocks):

* a medium (speckle, or the harness's uniform sheet) seen through one screen;
* a ladder of patches placed as the harness places its sources (six local widths apart): level
  l is ``w / 2**l`` across and displaced by ``height_nm * gamma**l``;
* what the stimulus-locked average holds: the patches' changes, white noise, and clutter. The
  clutter is a band-limited displacement of the same medium of ``clutter.amplitude_nm`` rms per
  block; held for ``tissue.clutter_held_blocks`` blocks and new after that, it averages down as
  sqrt(4 * held / blocks) in a balanced on/off difference, and a share ``tissue.locked_fraction``
  of it that is the same in every stimulus-on block does not average at all;
* sigma from ``noise.rho_agg_db``, read as the SNR of a level-0 patch on axis in the ensemble
  mean square over speckle, BEFORE any null (the appendix's 48.3 dB carries no null cost). What
  each patch realised after the null is recorded per level;
* the null (``tissue.clutter_null``): ``hybrid`` (learned, extended with the carrier null: the
  fallback of gate G1), ``known`` (the scatterers given: the ceiling), ``learned`` (from
  ``tissue.learn_blocks`` stimulus-off blocks with their own noise, inside the signal range:
  estimator/learn.py), ``carrier`` (the resting echo's reflectivity as carrier), ``modelled``
  (the harness's band-limit null), ``none``;
* the peel, unchanged, on ``tissue.operator.TissueOperator``; scored by
  ``metrics/tissue_depth.py`` (a cluster of peels is one feature).
"""

from __future__ import annotations

import numpy as np

from asterism.estimator import detect
from asterism.estimator.learn import learn_null, signal_range
from asterism.estimator.peel import peel
from asterism.estimator.whiten import Whitener, build_whitener, extend_with_directions, from_clutter_basis
from asterism.forward import noise as noise_model
from asterism.forward.clutter import band_modes
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.primitives import generate_scene
from asterism.geometry.na import k_max
from asterism.metrics import tissue_depth
from asterism.tissue.nulls import carrier_whitener
from asterism.tissue.operator import TissueOperator
from asterism.tissue.scene import Patch, profile
from asterism.units import Q_, db_from_amplitude_ratio

from .forward_data import acoustics, operator_for, sha256, w_profile_for
from .ladder import peel_config
from .tissue_data import carrier, tissue_world

NULLS = ("known", "learned", "carrier", "modelled", "none", "hybrid")
N_BOOT = 1000
_RANGE_CACHE: dict = {}


def signal_range_for(cfg: dict, world) -> np.ndarray:
    """The signal range of ``world``'s gained operator. The range of the ungained array is found
    once per process (it is the same for every seed) and carried through the screen: a
    per-element gain multiplies every template entrywise by g_tx[m] g_rx[q], so the gained range
    is that diagonal times the ungained one, re-orthonormalised."""
    lam, z, _ = acoustics(cfg)
    ap = world.op.aperture_tx
    key = (ap.positions.to("um").magnitude.tobytes(), float(lam.to("um").magnitude), float(z.to("um").magnitude),
           world.op.n_nodes, float(world.op.dx))
    if key not in _RANGE_CACHE:
        _RANGE_CACHE[key] = signal_range(DisplacementOperator(operator_for(cfg, ap, lam, z)))
    g = np.outer(world.op.gain_tx, world.op.gain_rx).reshape(-1)
    Qg, _ = np.linalg.qr(g[:, None] * _RANGE_CACHE[key])
    return Qg


def level0_rms(world, height_nm: float, kind: str, medium: str) -> float:
    """The norm of a level-0 patch (one width across, on axis) before any null: on speckle the
    root of its ensemble mean square, height**2 * integral of profile**2 * |dE/dz|**2 for a
    reflectivity of unit variance per um; on the sheet, its norm."""
    L = world.w_um
    if medium == "sheet":
        return float(np.linalg.norm(world.tissue.change(height_nm * profile(world.tissue.x_um, 0.0, L, kind))))
    grid = world.op.grid
    p = profile(grid, 0.0, L, kind)
    keep = p > 1e-6
    n2 = np.array([float(np.linalg.norm(world.opD.point_response(float(x))) ** 2) for x in grid[keep]])
    return float(height_nm * np.sqrt(np.sum(p[keep] ** 2 * n2) * world.op.dx))


def _empty_null(world) -> Whitener:
    M, Q = world.op.shape
    return Whitener(basis=np.zeros((M * Q, 0), dtype=complex), shape=(M, Q), null_cost_db=0.0,
                    n_signal_modes=float(world.n_signal), n_base_modes=0)


def build_null(cfg: dict, world, name: str, C: np.ndarray, sigma: float, scale: float, n_blocks: int, held: int,
               rng: np.random.Generator) -> tuple:
    """(Whitener, info) for ``tissue.clutter_null``. ``C`` (MQ, n_modes) are the clutter patterns of this
    medium per nm of mode coefficient; ``scale`` the rms of a coefficient per block."""
    if name not in NULLS:
        raise ValueError(f"tissue.clutter_null {name!r} is not one of {NULLS}")
    lam, _, na = acoustics(cfg)
    if name == "known":
        return from_clutter_basis(C, world.op.shape, world.n_signal), {}
    if name == "modelled":
        return build_whitener(world.op, world.k_c, k_max(lam, na)), {}
    if name == "carrier":
        modes = band_modes(Q_(world.op.grid, "um"), world.k_c)
        return carrier_whitener(carrier(world), world.opD, modes, world.n_signal), {}
    if name == "none":
        return _empty_null(world), {}
    Qr = signal_range_for(cfg, world)
    d = Qr.shape[1]
    n_learn = int(cfg["tissue"]["learn_blocks"])
    sigma_block = sigma * np.sqrt(n_blocks) / 2.0                    # the aggregate's sigma is 2 sigma_block / sqrt(blocks)
    groups = int(np.ceil(n_learn / held))
    coef = np.repeat(scale * rng.normal(size=(C.shape[1], groups)), held, axis=1)[:, :n_learn]
    Z = (Qr.conj().T @ C) @ coef + sigma_block * (rng.normal(size=(d, n_learn)) + 1j * rng.normal(size=(d, n_learn))) / np.sqrt(2.0)
    W = learn_null(Z, Qr, world.op.shape)
    info = {"range_dim": int(d), "learn_blocks": n_learn, "sigma_block": float(sigma_block), "learned_rank": int(W.n_clutter_modes)}
    if name == "hybrid":
        # the fallback of gate G1: the resting echo's carrier null AND the learned directions. What the
        # learned null misses is its estimation error, what the carrier misses is the reflectivity the
        # aperture does not resolve; the two are unrelated, so the union leaves less than either.
        modes = band_modes(Q_(world.op.grid, "um"), world.k_c)
        W = extend_with_directions(W, carrier_whitener(carrier(world), world.opD, modes, world.n_signal).basis)
    return W, info


def run_seed(cfg: dict, seed: int) -> tuple:
    ts, cl = cfg["tissue"], cfg["clutter"]
    medium = str(ts.get("medium", "diffuse"))
    kind = str(ts.get("profile", "gaussian"))
    rng = np.random.default_rng(seed)
    world = tissue_world(cfg, rng, medium=medium)                    # draws: screen, scatterers
    lam, z, na = acoustics(cfg)
    w_prof, _ = w_profile_for(cfg, world.op.aperture_tx, lam, z, na)
    w = w_prof.at(Q_(0.0, "um"))
    scene = generate_scene(cfg, w, rng, w_profile=w_prof)
    gamma, height = float(cfg["scene"]["gamma"]), float(ts["height_nm"])
    patches = [Patch(p.x, Q_(world.w_um / 2.0 ** int(p.level), "um"), height * gamma ** int(p.level), int(p.level), kind)
               for p in sorted(scene.primitives, key=lambda p: p.level)]
    M, Qn = world.op.shape
    signals = [world.tissue.patch_change(p) for p in patches]
    rho_db = float(cfg["noise"]["rho_agg_db"])
    sigma = level0_rms(world, height, kind, medium) / 10.0 ** (rho_db / 20.0)
    noise = noise_model.sample((M, Qn), sigma, rng)

    C = world.clutter_patterns()
    n_modes = C.shape[1]
    scale = float(cl["amplitude_nm"]) / np.sqrt(1.0 + (n_modes - 1) / 2.0)        # as forward.clutter.sample_field
    n_blocks = int(round(float(cfg["noise"]["integration_s"]) / (float(cfg["noise"]["block_ms"]) * 1e-3)))
    held = int(ts.get("clutter_held_blocks", 1))
    locked = float(ts.get("locked_fraction", 0.0))
    coef = scale * np.sqrt(4.0 * held / n_blocks) * rng.normal(size=n_modes) + scale * locked * rng.normal(size=n_modes)
    Y_clutter = (C @ coef).reshape(M, Qn)
    Y = (sum(signals) if signals else np.zeros((M, Qn), dtype=complex)) + Y_clutter + noise

    name = str(ts["clutter_null"])
    W, info = build_null(cfg, world, name, C, sigma, scale, n_blocks, held, rng)
    top = TissueOperator(world.opD)
    grid = Q_(world.op.grid, "um")
    tr = peel(Y, top, W, grid, sigma, w, peel_config(cfg))

    truth = [float(p.x.to("um").magnitude) for p in patches]
    extents = [float(p.extent.to("um").magnitude) for p in patches]
    peeled = tr.positions().to("um").magnitude if tr.fits else np.zeros(0)
    sc = tissue_depth.score(peeled, truth, [p.level for p in patches], extents, world.w_um)
    through = W.apply(Y_clutter)
    leak = float(detect.residual_snr_db(W.apply(through), world.op, W, grid, sigma)) if np.linalg.norm(through) > 0 else float("-inf")
    nodes = world.op.grid[::40]
    cost = [float(db_from_amplitude_ratio(np.linalg.norm(D) / max(np.linalg.norm(W.apply_model(D)), 1e-300)))
            for D in (world.opD.point_response(float(x)) for x in nodes)]
    record = {
        "seed": int(seed), "null": name, "medium": medium, "rho_agg_db": rho_db, "sigma": float(sigma),
        "n_levels": len(patches), "truth_x_um": truth, "truth_level": [p.level for p in patches], "truth_extent_um": extents,
        "raw_db": [float(db_from_amplitude_ratio(np.linalg.norm(s) / sigma)) for s in signals],
        "mf_db": [float(db_from_amplitude_ratio(max(np.linalg.norm(W.apply_model(s)), 1e-300) / sigma)) for s in signals],
        "peel_x_um": [float(x) for x in peeled],
        "peel_amplitude_abs": [float(abs(f.theta.amplitude)) for f in tr.fits],
        "position_std_um": [float(f.position_std.to("um").magnitude) for f in tr.fits],
        **sc, "n_peeled": int(tr.ell), "stop_reason": tr.stop_reason, "n_suppressed": len(tr.suppressed),
        "n_clutter_modes": int(W.n_clutter_modes), "null_cost_point_db_median": float(np.median(cost)),
        "clutter_leak_snr_db": leak if np.isfinite(leak) else -400.0,
        "clutter_held_blocks": held, "locked_fraction": locked, "n_blocks": n_blocks, "w_um": float(world.w_um),
        "null_info": info, "sha256_Y": sha256(Y),
    }
    return record, {"truth_x_um": np.asarray(truth), "peel_x_um": np.asarray(peeled)}


def _rms_db(values: list) -> list:
    a = np.asarray(values, dtype=float)
    return [float(v) for v in 10.0 * np.log10(np.mean(10.0 ** (a / 10.0), axis=0))] if a.size else []


def _slope(levels: np.ndarray, db: np.ndarray) -> float:
    return float(-np.polyfit(levels, db, 1)[0]) if levels.size >= 2 else float("nan")


def db_per_level(db_by_seed: list, first: int = 0) -> dict:
    """The fall of the rms amplitude per level (dB), by least squares over the levels from
    ``first``, with a seed-bootstrap interval."""
    a = np.asarray(db_by_seed, dtype=float)
    if a.ndim != 2 or a.shape[1] - first < 2:
        return {"value": float("nan"), "ci95": [float("nan"), float("nan")], "first_level": int(first)}
    lev = np.arange(first, a.shape[1], dtype=float)
    power = 10.0 ** (a[:, first:] / 10.0)
    value = _slope(lev, 10.0 * np.log10(power.mean(axis=0)))
    idx = np.random.default_rng(0).integers(0, a.shape[0], size=(N_BOOT, a.shape[0]))
    boot = [_slope(lev, 10.0 * np.log10(power[i].mean(axis=0))) for i in idx]
    return {"value": value, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "first_level": int(first)}


def summarise(records: list) -> dict:
    if not records:
        return {"n_seeds": 0}
    n = len(records)
    frac = tissue_depth.located_fraction([r["located"] for r in records])
    ell = np.array([r["ell_consecutive"] for r in records], dtype=float)
    n_loc = np.array([r["n_located"] for r in records], dtype=float)
    sizes = np.array([r["cluster_size"] for r in records], dtype=float)
    leak = np.array([r["clutter_leak_snr_db"] for r in records], dtype=float)
    stops = [r["stop_reason"] for r in records]
    half = lambda v: float(1.96 * v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")   # noqa: E731
    return {
        "n_seeds": n, "n_levels": int(records[0]["n_levels"]), "located_fraction": frac,
        "depth_50": tissue_depth.depth_50(frac), "summed_located_fraction": float(sum(frac)),
        "n_located_mean": float(n_loc.mean()), "n_located_ci95": [float(n_loc.mean() - half(n_loc)), float(n_loc.mean() + half(n_loc))],
        "ell_consecutive_mean": float(ell.mean()), "ell_consecutive_sd": float(ell.std(ddof=1)) if n > 1 else float("nan"),
        "false_features_per_seed": float(np.mean([r["n_false"] for r in records])),
        "cluster_size_mean": [float(v) for v in sizes.mean(axis=0)] if sizes.size else [],
        "raw_rms_db": _rms_db([r["raw_db"] for r in records]), "mf_rms_db": _rms_db([r["mf_db"] for r in records]),
        "db_per_level_raw": db_per_level([r["raw_db"] for r in records]),
        "db_per_level_raw_from_2": db_per_level([r["raw_db"] for r in records], first=2),
        "db_per_level_mf": db_per_level([r["mf_db"] for r in records]),
        "n_clutter_modes_mean": float(np.mean([r["n_clutter_modes"] for r in records])),
        "null_cost_point_db_median": float(np.median([r["null_cost_point_db_median"] for r in records])),
        "clutter_leak_snr_db_mean": float(leak.mean()), "clutter_leak_snr_db_max": float(leak.max()),
        "n_peeled_mean": float(np.mean([r["n_peeled"] for r in records])),
        "stop_reasons": {s: stops.count(s) for s in set(stops)},
        "w_um": float(records[0]["w_um"]),
    }
