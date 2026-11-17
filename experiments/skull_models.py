"""E20's per-seed body, and the models E22 hands its estimator: calibration models of rising
order fitted to a wave-simulated skull's transfer table.

One seed = one skull of E13 (asterism.fullwave.tabulate). Its table T[m, j] is the gain of
element m for a source on ROI node x_j. Every model is fitted to the TRUE table by least squares
in the one-way responses the array sees, min || A (T - T_model) ||_F with A the harness's
steering on the nodes (for one screen this is asterism.fullwave.screen.fit_screen). They are
oracle fits: the error left is what the model cannot represent.

    M0        T_model = 1                                  free space
    M1        g_m                                          one screen
    M2        g_m T_plate[m, j]                            one screen on the nominal flat plate
    M3_<s>mm  sum_k c_mk b_k(x_j)                          a cubic spline in x per element, knots every s mm
    M4_<n>    prod_i h_i(x_m (1 - z_i / D) + x_j z_i / D)  n thin screens, depths z_i fitted
    M4p_<n>   T_plate[m, j] times the same                 n thin screens on the nominal flat plate
    M5        T                                            the table itself

M4p is not in the brief's list. It was added after the first full-size seed was timed (rough
4 mm skull: three bare thin screens left 0.31): a plate's phase depends on the angle of the ray,
up to the critical angle at the ends of this ROI, and a thin screen has no angle.

The thin screens are solved by damped Gauss-Newton steps on all their coefficients together
(the product is linear in each screen, not in all). A new screen's depth is scanned on a grid
with the earlier screens where they were fitted, then every depth is refined in turn by a
bounded search. That finds a local optimum: a reported M4 error is an upper bound on what n thin
screens can do.

What is reported is the relative error of a point source's two-way matrix at each node,

    eps(x) = || a a^T - b b^T ||_F / || a a^T ||_F,   a = (T A)[:, x],  b = (T_model A)[:, x],

plain, and registered: the same after the model may take a free complex amplitude and move along
its own tangent d b / d x (asterism.fullwave.screen.registered_error), which is what a fit of
position and amplitude absorbs. Thresholds for false features under a data-given null were
derived for the registered residue (BARS).

``run_seed`` / ``summarise`` are the per-seed body for experiments.sweep; ``models_for`` is what
E22 calls. Model fits are cached beside the tables when the config carries ``_fullwave_cache``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

import asterism
from asterism.calibration.fieldfit import SplineBasis, ThinScreenBasis
from asterism.fullwave import tabulate as tb
from asterism.fullwave.screen import operator_error, registered_error
from asterism.units import db_from_amplitude_ratio

from .fullwave_seed import _interval

BARS = (3.8e-2, 2.5e-3)       # nulled template residue at which false features start: 48.3 dB, 72 dB (the brief)
RIDGE = 1e-12                 # of the mean diagonal: a knot interval that no ray crosses must not make a screen singular
GN_TOL = 1e-7                 # the thin-screen fit stops when a step lowers the cost by less than this share
RANK_MAX = 64                 # rank_needed looks no further
RANKS_SHOWN = (1, 2, 4, 8, 16, 32, 64)


@dataclass(frozen=True)
class Model:
    name: str
    table: np.ndarray           # (M, N) the model's gain field on the nodes
    n_unknowns: int             # complex coefficients, plus one per fitted depth
    info: dict


def model_names(spec: dict) -> list:
    return (["M0", "M1", "M2"] + [f"M3_{float(s):g}mm" for s in spec["spline_knot_mm"]]
            + [f"M4_{int(n)}" for n in spec["screens"]]
            + [f"M4p_{int(n)}" for n in spec.get("screens_on_plate", []) or []] + ["M5"])


# ---- the fits ------------------------------------------------------------------------------------

def _one_screen(T: np.ndarray, ref: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(M,) gains g minimising sum_x w |T - g ref|^2 per element."""
    return np.sum(w * np.conj(ref) * T, axis=1) / np.sum(w * np.abs(ref) ** 2, axis=1)


def _spline(T: np.ndarray, w: np.ndarray, x_um: np.ndarray, knot_um: float) -> tuple:
    """((M, N) table, functions per element) of the weighted least-squares cubic spline per element."""
    D = SplineBasis(float(x_um[0]), float(x_um[-1]), knot_um).design(x_um)
    out = np.empty_like(T)
    for m in range(T.shape[0]):
        s = np.sqrt(w[m])
        out[m] = D @ np.linalg.lstsq(D * s[:, None], T[m] * s, rcond=None)[0]
    return out, D.shape[1]


def _screen_step(B, w: np.ndarray, f: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Coefficients c minimising sum w |t - f (B c)|^2: one screen, the others (their product f) held."""
    wf = w * np.abs(f) ** 2
    G = (B.T @ B.multiply(wf[:, None])).toarray()
    G[np.diag_indices_from(G)] += RIDGE * np.trace(G) / G.shape[0]
    return np.linalg.solve(G, B.T @ (w * np.conj(f) * t))


def _screens(T: np.ndarray, w: np.ndarray, bases: list, x_um: np.ndarray, iterations: int, start=None) -> tuple:
    """(cost, per-screen tables, per-screen coefficients) of the product of thin screens at the
    depths of ``bases``, minimising sum w |T - prod_i h_i|^2.

    ``start``: coefficients per screen, None where there are none yet; a screen without them is
    first solved alone with the others held (one where they have none either). Then damped
    Gauss-Newton steps on all coefficients together, at most ``iterations``: alternating over the
    screens stalls, because a smooth factor can sit in either screen and is passed back and forth
    (measured: 2.4e-3 left of an exact product of two after 60 sweeps; a joint step has no such
    valley). One direction is free, a factor c on one screen and 1 / c on another: the damping
    holds it."""
    t, wv = T.reshape(-1), w.reshape(-1)
    Bs = [b.design(x_um) for b in bases]
    n = len(Bs)
    coef = [None] * n if start is None else list(start)
    h = [np.ones(t.size, dtype=complex) if c is None else Bs[i] @ c for i, c in enumerate(coef)]
    for i in range(n):
        if coef[i] is None:
            coef[i] = _screen_step(Bs[i], wv, np.prod([h[j] for j in range(n) if j != i], axis=0), t)
            h[i] = Bs[i] @ coef[i]

    def cost_of(hs: list) -> float:
        return float(np.sum(wv * np.abs(t - np.prod(hs, axis=0)) ** 2))

    cost = cost_of(h)
    if n == 1:
        return cost, [h[0].reshape(T.shape)], coef
    edges = np.concatenate([[0], np.cumsum([B.shape[1] for B in Bs])])
    scale = float(np.sum(wv * np.abs(t) ** 2))
    mu = 1e-3
    for _ in range(int(iterations)):
        if cost <= 1e-26 * scale:
            break
        f = [np.prod([h[j] for j in range(n) if j != i], axis=0) for i in range(n)]
        r = t - h[0] * f[0]
        H = np.zeros((edges[-1], edges[-1]), dtype=complex)
        g = np.empty(edges[-1], dtype=complex)
        for i in range(n):
            g[edges[i]:edges[i + 1]] = Bs[i].T @ (wv * np.conj(f[i]) * r)
            for j in range(i, n):
                block = (Bs[i].T @ Bs[j].multiply((wv * np.conj(f[i]) * f[j])[:, None])).toarray()
                H[edges[i]:edges[i + 1], edges[j]:edges[j + 1]] = block
                if j > i:
                    H[edges[j]:edges[j + 1], edges[i]:edges[i + 1]] = block.conj().T
        d = np.real(np.diag(H)).copy()
        d = np.maximum(d, RIDGE * d.max())
        gain = 0.0
        for _ in range(8):
            step = np.linalg.solve(H + mu * np.diag(d), g)
            trial = [coef[i] + step[edges[i]:edges[i + 1]] for i in range(n)]
            h_trial = [Bs[i] @ trial[i] for i in range(n)]
            c_trial = cost_of(h_trial)
            if c_trial < cost:
                gain = (cost - c_trial) / cost
                coef, h, cost, mu = trial, h_trial, c_trial, max(mu / 5.0, 1e-12)
                break
            mu *= 10.0
        if gain < GN_TOL:
            break
    return cost, [v.reshape(T.shape) for v in h], coef


def _thin_screens(T, w, element_x_um, x_um, focal_depth_um: float, n: int, spec: dict, start: tuple) -> tuple:
    """(depths, coefficients, cost, table, unknowns) of ``n`` thin screens. ``start``: the
    (depths, coefficients) of the fit with n - 1 screens. The new screen's depth is scanned on
    the grid with the others where they were, then every depth in turn is refined by a bounded
    search; a search step runs ``search_iterations`` Gauss-Newton steps from the present
    coefficients, the final fit ``fit_iterations``."""
    grid = spec["screen_depth_mm"]
    lo, hi, step = (1000.0 * float(grid[k]) for k in ("min", "max", "step"))
    knot = float(spec["screen_knot_um"])
    quick, full = int(spec.get("search_iterations", 6)), int(spec.get("fit_iterations", 40))

    def bases(depths) -> list:
        return [ThinScreenBasis.over(element_x_um, focal_depth_um, z, (x_um[0], x_um[-1]), knot) for z in depths]

    def trial(depths: list, coefs: list) -> tuple:
        c, _, new = _screens(T, w, bases(depths), x_um, quick, coefs)
        return c, new

    depths, coefs = list(start[0]), list(start[1])
    scan = np.arange(lo, hi + step / 2, step)
    tried = [trial(depths + [float(z)], coefs + [None]) for z in scan]
    k = int(np.argmin([c for c, _ in tried]))
    depths, (best, coefs) = depths + [float(scan[k])], tried[k]
    for _ in range(int(spec.get("refine_rounds", 2))):
        for i in range(n):
            a, b = max(lo, depths[i] - step), min(hi, depths[i] + step)
            held = coefs[:i] + [None] + coefs[i + 1:]
            res = minimize_scalar(lambda z: trial(depths[:i] + [float(z)] + depths[i + 1:], held)[0], bounds=(a, b),
                                  method="bounded", options={"xatol": 10.0})
            if res.fun < best:
                depths[i] = float(res.x)
                best, coefs = trial(depths, held)
    bs = bases(depths)
    c, parts, coefs = _screens(T, w, bs, x_um, full, coefs)
    return depths, coefs, c, np.prod(parts, axis=0), sum(b.n_functions for b in bs) + n


def fit_models(T: np.ndarray, T_plate: np.ndarray, A: np.ndarray, element_x_um, x_um, focal_depth_um: float,
               spec: dict, only=None) -> dict:
    """{name: Model} in the order of :func:`model_names` (``only``: those names alone; the thin
    screens build on one another, so asking for M4_3 fits M4_1 and M4_2 on the way)."""
    T = np.asarray(T, dtype=complex)
    M, N = T.shape
    x = np.asarray(x_um, dtype=float)
    el = np.asarray(element_x_um, dtype=float)
    w = np.abs(A) ** 2
    want = model_names(spec) if only is None else [n for n in model_names(spec) if n in set(only)]
    out = {}
    # the two families of thin screens: bare (M4_), and on the nominal plate (M4p_), where the
    # screens are fitted to T / T_plate with the weights that keep the cost || A (T - T_model) ||
    for prefix, key, target, weight, carrier in (("M4_", "screens", T, w, None),
                                                 ("M4p_", "screens_on_plate", None, None, T_plate)):
        counts = sorted(int(n) for n in spec.get(key, []) or [])
        wanted = [int(k[len(prefix):]) for k in want if k.startswith(prefix)]
        if not wanted:
            continue
        if carrier is not None:
            target, weight = T / carrier, w * np.abs(carrier) ** 2
        state: tuple = ([], [])
        for n_screens in counts:
            if n_screens > max(wanted):
                break
            if len(state[0]) != n_screens - 1:
                raise ValueError(f"models.{key} must count up from one (each fit starts from the one before)")
            depths, coefs, c, table, unknowns = _thin_screens(target, weight, el, x, float(focal_depth_um), n_screens, spec, state)
            state = (depths, coefs)
            name = f"{prefix}{n_screens}"
            out[name] = Model(name, table if carrier is None else table * carrier, int(unknowns),
                              {"depths_um": [float(z) for z in depths], "cost": float(c)})
    for name in want:
        if name == "M0":
            out[name] = Model(name, np.ones((M, N), dtype=complex), 0, {})
        elif name == "M1":
            out[name] = Model(name, np.tile(_one_screen(T, np.ones_like(T), w)[:, None], (1, N)), M, {})
        elif name == "M2":
            out[name] = Model(name, _one_screen(T, T_plate, w)[:, None] * T_plate, M, {})
        elif name.startswith("M3_"):
            table, n_fun = _spline(T, w, x, 1000.0 * float(name[3:-2]))
            out[name] = Model(name, table, M * n_fun, {"functions_per_element": int(n_fun)})
        elif name == "M5":
            out[name] = Model(name, T.copy(), M * N, {})
    return {name: out[name] for name in want}


def two_way_errors(T: np.ndarray, table: np.ndarray, A: np.ndarray, x_um) -> tuple:
    """((N,) plain, (N,) registered) error of a point source's two-way matrix at each node
    (module docstring). The tangent is the derivative of the cubic spline through the model's
    responses on the nodes."""
    a, b = T * A, table * A
    db = CubicSpline(np.asarray(x_um, dtype=float), b, axis=1)(x_um, 1)
    return operator_error(a, b), registered_error(a, b, db)


def rank_needed(T: np.ndarray, A: np.ndarray, x_um, reference=None, max_rank: int = RANK_MAX) -> dict:
    """How many separable terms sum_k a_k(m) b_k(x) the table needs: the smallest rank r at which
    its truncated singular-value expansion (of T, or of T / ``reference`` with the reference put
    back) is under each bar in the ROI-mean registered error; None if none up to ``max_rank``.

    Not a calibration model: nothing says how the terms would be found. It is the floor under
    every model that is bilinear in element and position (a spline per element with K functions
    has rank K at most), r (M + N - r) unknowns, and it says how many independent pilot positions
    a field read off pilots would need at the very least. Not in the brief; added to E20 as a
    diagnostic after its run showed no thin-screen model under either bar."""
    T = np.asarray(T, dtype=complex)
    ref = np.ones_like(T) if reference is None else np.asarray(reference, dtype=complex)
    U, s, Vh = np.linalg.svd(T / ref, full_matrices=False)
    need = {f"{bar:g}": None for bar in BARS}
    curve = {}
    table = np.zeros_like(T)
    for r in range(1, min(int(max_rank), s.size) + 1):
        table = table + s[r - 1] * np.outer(U[:, r - 1], Vh[r - 1])
        err = float(two_way_errors(T, table * ref, A, x_um)[1].mean())
        if r in RANKS_SHOWN:
            curve[str(r)] = err
        for bar in BARS:
            if need[f"{bar:g}"] is None and err < bar:
                need[f"{bar:g}"] = r
        if all(v is not None for v in need.values()):
            break
    M, N = T.shape
    return {"rank": need, "unknowns": {k: (None if v is None else int(v * (M + N - v))) for k, v in need.items()},
            "registered_by_rank": curve}


# ---- one skull -----------------------------------------------------------------------------------

def _models_key(r, A: np.ndarray, spec: dict) -> str:
    h = hashlib.sha256()
    for arr in (r.G_true, r.G_ref, r.G_plate, A, r.element_x_um, r.x_um, r.depths_um):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(json.dumps({"spec": spec, "asterism": asterism.__version__}, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:24]


def with_case(cfg: dict) -> dict:
    """``fullwave.case`` = [kind, thickness in mm] names a skull in ONE sweep axis (E22 and E23
    run chosen skulls, not a grid of kinds by thicknesses): the config with that skull."""
    case = cfg["fullwave"].get("case")
    if case is None:
        return cfg
    fw = {**cfg["fullwave"], "skull": {**cfg["fullwave"]["skull"], "kind": str(case[0]), "thickness_mm": float(case[1])}}
    return {**cfg, "fullwave": fw}


def models_for(cfg: dict, seed: int, only=None) -> tuple:
    """(responses, steering on the nodes, {name: Model}) for the skull of ``cfg`` drawn from
    ``seed``. With ``cfg["_fullwave_cache"]`` the tables and the complete set of fits are stored
    there and read back (a skull that does not depend on the seed is fitted once)."""
    cfg = with_case(cfg)
    cache = cfg.get("_fullwave_cache")
    spec = cfg["models"]
    r = tb.responses(cfg, seed, cache=cache)
    A = tb.steering(cfg, r.element_x_um, r.x_um, float(r.depths_um[0]))
    names = model_names(spec)
    path = None if cache is None else Path(cache) / f"models-{_models_key(r, A, spec)}.npz"
    if path is not None and path.exists():
        with np.load(path, allow_pickle=False) as f:
            info = json.loads(str(f["info"]))
            models = {n: Model(n, np.array(f[f"table_{i}"]), int(info[n]["n_unknowns"]), info[n]["info"])
                      for i, n in enumerate(names)}
    else:
        models = fit_models(r.T, r.T_plate, A, r.element_x_um, r.x_um, float(r.depths_um[0]), spec,
                            only=None if path is not None else only)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
            info = {n: {"n_unknowns": m.n_unknowns, "info": m.info} for n, m in models.items()}
            np.savez(tmp, info=json.dumps(info), **{f"table_{i}": models[n].table for i, n in enumerate(names)})
            os.replace(tmp, path)
    if only is not None:
        models = {n: models[n] for n in names if n in set(only)}
    return r, A, models


def run_seed(cfg: dict, seed: int) -> tuple:
    """(record, raw arrays) for one skull: every model's two errors over the ROI and its unknowns."""
    t0 = time.perf_counter()
    cfg = with_case(cfg)
    sk = cfg["fullwave"]["skull"]
    r, A, models = models_for(cfg, seed)
    T = r.T
    rows, plain_all, reg_all = [], [], []
    for name, m in models.items():
        plain, reg = two_way_errors(T, m.table, A, r.x_um)
        plain_all.append(plain)
        reg_all.append(reg)
        rows.append({"name": name, "n_unknowns": int(m.n_unknowns), "info": m.info,
                     "eps_plain_mean": float(plain.mean()), "eps_plain_max": float(plain.max()),
                     "eps_registered_mean": float(reg.mean()), "eps_registered_max": float(reg.max())})
    centre = slice((r.x_um.size - 1) // 2, r.x_um.size // 2 + 1)
    rec = {"seed": int(seed), "kind": str(sk["kind"]), "thickness_mm": float(sk["thickness_mm"]),
           "n_elements": int(T.shape[0]), "n_roi_points": int(T.shape[1]), "n_unknowns_solver": int(r.n_unknowns),
           "insertion_loss_db": -float(db_from_amplitude_ratio(np.linalg.norm(r.G_true[:, centre]) / np.linalg.norm(r.G_ref[:, centre]))),
           "models": rows,
           "rank": {"bare": rank_needed(T, A, r.x_um), "on_plate": rank_needed(T, A, r.x_um, reference=r.T_plate)}}
    rec["seconds"] = float(time.perf_counter() - t0)                 # wall time: not reproducible
    raw = {"eps_plain": np.stack(plain_all), "eps_registered": np.stack(reg_all), "roi_x_um": r.x_um}
    return rec, raw


def select(rows: list, key: str, bar: float):
    """The model with the fewest unknowns whose ``key`` is under ``bar`` (None if none is)."""
    under = [r for r in rows if r[key] < bar]
    if not under:
        return None
    best = min(under, key=lambda r: r["n_unknowns"])
    return {"name": best["name"], "n_unknowns": int(best["n_unknowns"])}


def summarise(records: list) -> dict:
    """One skull kind and thickness: per model, the ROI-mean errors as mean and interval over the
    seeds; and for each bar the smallest model whose seed-mean error is under it."""
    if not records:
        return {"n_seeds": 0}
    r0 = records[0]
    rows = []
    for i, m in enumerate(r0["models"]):
        per_seed = [r["models"][i] for r in records]
        depths = [p["info"]["depths_um"] for p in per_seed if "depths_um" in p["info"]]
        rows.append({"name": m["name"], "n_unknowns": int(np.max([p["n_unknowns"] for p in per_seed])),
                     "eps_plain": _interval([p["eps_plain_mean"] for p in per_seed]),
                     "eps_registered": _interval([p["eps_registered_mean"] for p in per_seed]),
                     "eps_plain_worst_point": float(np.max([p["eps_plain_max"] for p in per_seed])),
                     "eps_registered_worst_point": float(np.max([p["eps_registered_max"] for p in per_seed])),
                     "depths_um_mean": np.mean(np.sort(np.asarray(depths), axis=1), axis=0).tolist() if depths else []})
    flat = [{"name": r["name"], "n_unknowns": r["n_unknowns"], "plain": r["eps_plain"]["mean"],
             "registered": r["eps_registered"]["mean"]} for r in rows]
    selected = {reading: {f"{bar:g}": select(flat, reading, bar) for bar in BARS} for reading in ("plain", "registered")}
    rank = {}
    for form in ("bare", "on_plate"):
        rank[form] = {}
        for bar in BARS:
            found = [r["rank"][form]["rank"][f"{bar:g}"] for r in records]
            got = sorted(v for v in found if v is not None)
            rank[form][f"{bar:g}"] = {"per_seed": found, "median": float(np.median(got)) if got else None,
                                      "range": [got[0], got[-1]] if got else None, "seeds_beyond": len(found) - len(got)}
    return {"kind": r0["kind"], "thickness_mm": r0["thickness_mm"], "n_seeds": len(records),
            "n_elements": r0["n_elements"], "n_roi_points": r0["n_roi_points"],
            "insertion_loss_db": _interval([r["insertion_loss_db"] for r in records]),
            "seconds_per_seed": float(np.mean([r["seconds"] for r in records])),
            "models": rows, "selected": selected, "rank": rank}
