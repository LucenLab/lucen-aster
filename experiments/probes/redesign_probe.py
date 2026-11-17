"""Reproduction of the "redesign probe" (soft null, staged peel, joint clutter model) with the
harness's own operator, null and templates. Prints markdown; docs/probes/redesign_probe.md
records the output and what it means.

    python experiments/probes/redesign_probe.py

Setting, as in the probe: 64-element random-sparse patch, NA 0.30, 2 MHz, ROI +-30 mm,
k_c = 0.18 cycles/mm (21 clutter modes), clutter 8 nm rms, edge sigma 50 um, blob 300 um.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from asterism.estimator.whiten import build_whitener, clutter_basis, orthonormal_span   # noqa: E402
from asterism.forward.clutter import sample_field                                      # noqa: E402
from asterism.forward.noise import sample, sigma_for_rho_agg                           # noqa: E402
from asterism.forward.operator import Operator                                         # noqa: E402
from asterism.forward.primitives import Blob, Boundary, Centroid                       # noqa: E402
from asterism.forward.skull import sample_screen                                       # noqa: E402
from asterism.geometry.array import random_sparse                                      # noqa: E402
from asterism.geometry.na import aperture_from_na, k_max, wavelength                   # noqa: E402
from asterism.units import Q_                                                          # noqa: E402

LAM, Z, NA, KC = wavelength(Q_(2.0, "MHz")), Q_(40.0, "mm"), 0.30, Q_(0.18, "cycle_per_mm")
RAIL_UM = 2100.0


def setup(n: int = 64, seed: int = 0):
    ap = random_sparse(n, aperture_from_na(NA, Z), np.random.default_rng(seed))
    sc = sample_screen(1, n, n, 0.3, np.random.default_rng(seed + 1))
    op = Operator(ap, ap, LAM, Z, Q_([-30.0, 30.0], "mm")).with_gains(sc.gain_tx[0], sc.gain_rx[0])
    return op, build_whitener(op, KC, k_max(LAM, NA)), clutter_basis(Q_(op.grid, "um"), KC, op)


def cen(x, A=1.0 + 0j):
    return Centroid(Q_(x, "um"), A, 0)


def edge(x, A=1.0 + 0j, sigma=50.0):
    return Boundary(Q_(x, "um"), Q_(sigma, "um"), A, 0j, 0)


def blob(x, A=1.0 + 0j, width=300.0):
    return Blob(Q_(x, "um"), Q_(width, "um"), A, 0)


def db(ratio) -> float:
    return float(20 * np.log10(ratio))


def projector(raw_basis: np.ndarray, n_modes: int, alpha: float = 0.0):
    """v -> v - B (B^H v) / (1 + alpha), B an orthonormal basis of the first n_modes clutter modes."""
    if n_modes == 0:
        return lambda v: v
    B = orthonormal_span(raw_basis[:, :n_modes])
    return lambda v: v - B @ (B.conj().T @ v) / (1.0 + alpha)


def scan_edge(op, P, y, x_true):
    """ML over x for ONE edge template against y (already projected by P): (error um, amplitude)."""
    def fit(x):
        t = P(op.K(edge(x)).reshape(-1))
        a = np.vdot(t, y) / np.vdot(t, t).real
        return float(np.linalg.norm(y - a * t) ** 2), a

    xs = np.arange(x_true - RAIL_UM, x_true + RAIL_UM + 1, 50.0)
    cost = [fit(x)[0] for x in xs]
    x0 = xs[int(np.argmin(cost))]
    lo, hi = max(x0 - 50.0, xs[0]), min(x0 + 50.0, xs[-1])
    res = minimize_scalar(lambda x: fit(x)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    return float(res.x - x_true), fit(res.x)[1]


def main():
    op, W, raw = setup()
    y_of = lambda Y: np.asarray(Y).reshape(-1)                                      # noqa: E731
    n_full = raw.shape[1]
    print(f"clutter modes {n_full}, formula null cost {W.null_cost_db:.2f} dB, 64 x 64 elements\n")

    # ---- A. what the null removes, by depth -------------------------------------------------
    print("### A. Energy and position-Fisher loss by null depth (unit primitive at x = 0)\n")
    print("| modes nulled | centroid E | centroid F | edge E | edge F | blob E | blob F |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    prims = (cen(0.0), edge(0.0), blob(0.0))
    for n in (0, 1, 3, 5, 9, 13, 17, 21):
        P = projector(raw, n)
        row = []
        for p in prims:
            K, dK = y_of(op.K(p)), y_of(op.dK_dx(p))
            row += [f"{db(np.linalg.norm(P(K)) / np.linalg.norm(K)):.2f}", f"{db(np.linalg.norm(P(dK)) / np.linalg.norm(dK)):.2f}"]
        print(f"| {n} | " + " | ".join(row) + " |")

    # ---- the centroid + edge scene of sections B, C, E, F -------------------------------------
    xc, xe, Ac, Ae = -8000.0, 8000.0, 12.0 + 0j, 3.0 + 0j
    rng = np.random.default_rng(7)
    Kc, Ke = op.K(cen(xc, Ac)), op.K(edge(xe, Ae))
    u0 = W.apply_model(op.K(cen(xc))).reshape(-1)
    sigma = sigma_for_rho_agg(u0 / np.linalg.norm(u0), Kc, 60.0)
    clutter = op.response(sample_field(Q_(op.grid, "um"), KC, Q_(8.0, "nm"), rng).magnitude[0])
    noise = sample(Kc.shape, sigma, rng)
    y = y_of(Kc + Ke + clutter + noise)
    full = projector(raw, n_full)

    print("\n### B / E. Edge ML with the centroid still in the data: partial and ridge nulls\n")
    print("| null | clutter left (dB) | edge error (um) | fitted / true amplitude |")
    print("| --- | --- | --- | --- |")
    for label, P in [(f"hard, {n} modes", projector(raw, n)) for n in (0, 9, 17, 21)] + \
                    [(f"ridge alpha {a:g}", projector(raw, n_full, a)) for a in (0.01, 0.1, 1.0, 10.0)]:
        err, a = scan_edge(op, P, P(y), xe)
        left = db(np.linalg.norm(P(y_of(clutter))) / np.linalg.norm(clutter))
        rail = " (rail)" if abs(abs(err) - RAIL_UM) < 60 else ""
        print(f"| {label} | {left:.1f} | {err:+.0f}{rail} | {abs(a) / abs(Ae):.2f} |")

    print("\n### C / F. The same edge, with every source in the model\n")
    print("| method | edge error (um) | fitted / true edge amplitude | fitted centroid amplitude |")
    print("| --- | --- | --- | --- |")
    err, a = scan_edge(op, full, full(y), xe)
    print(f"| hard null, edge template alone (centroid not modelled) | {err:+.1f} | {abs(a) / 3:.3f} | - |")
    tc = full(y_of(op.K(cen(xc))))
    a_c = np.vdot(tc, full(y)) / np.vdot(tc, tc).real
    err, a = scan_edge(op, full, full(y) - a_c * tc, xe)
    print(f"| hard null, centroid fitted and subtracted first (the peel) | {err:+.1f} | {abs(a) / 3:.3f} | {a_c:.3f} |")

    B = orthonormal_span(raw)

    def joint(x, data):
        D = np.concatenate([B, y_of(op.K(cen(xc)))[:, None], y_of(op.K(edge(x)))[:, None]], axis=1)
        coef, *_ = np.linalg.lstsq(D, data, rcond=None)
        return float(np.linalg.norm(data - D @ coef) ** 2), coef

    def nulled(x, data):
        D = np.stack([tc, full(y_of(op.K(edge(x))))], axis=1)
        coef, *_ = np.linalg.lstsq(D, full(data), rcond=None)
        return float(np.linalg.norm(full(data) - D @ coef) ** 2), coef

    def best(f, data):
        xs = np.arange(xe - 400.0, xe + 401.0, 50.0)
        x0 = xs[int(np.argmin([f(x, data)[0] for x in xs]))]
        res = minimize_scalar(lambda x: f(x, data)[0], bounds=(x0 - 50.0, x0 + 50.0), method="bounded", options={"xatol": 1e-4})
        return (float(res.x), *f(res.x, data))

    out = {}
    for name, f in (("joint: min over (c, a_c, a_e, x_e) of ||Y - B c - a_c K_c - a_e K_e||", joint),
                    ("hard null with both templates: ||P (Y - a_c K_c - a_e K_e)||", nulled)):
        x, cost, coef = best(f, y)
        out[name] = (x, coef[-2:], cost)
        print(f"| {name} | {x - xe:+.3f} | {abs(coef[-1]) / 3:.4f} | {coef[-2]:.4f} |")
    (xa, ca, ja), (xb, cb, jb) = out.values()
    print(f"\nJoint and pre-nulled fits: positions differ by {abs(xa - xb):.1e} um, amplitudes by "
          f"{np.max(np.abs(ca - cb)):.1e}, residual energies by {abs(ja - jb) / jb:.1e} (relative).")

    # one noise draw says little about bias: the same scene over 16 draws, against the bound
    from asterism.metrics.crb import crb_position_std

    te = full(y_of(op.K(edge(xe))))
    crb = float(crb_position_std(Ae * full(y_of(op.dK_dx(edge(xe)))), sigma, nuisance_basis=np.stack([te, tc], axis=1)).to("um").magnitude)
    peel_err, joint_err = [], []
    for s in range(16):
        data = y_of(Kc + Ke + clutter + sample(Kc.shape, sigma, np.random.default_rng(100 + s)))
        a_s = np.vdot(tc, full(data)) / np.vdot(tc, tc).real
        peel_err.append(scan_edge(op, full, full(data) - a_s * tc, xe)[0])
        joint_err.append(best(nulled, data)[0] - xe)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))                           # noqa: E731
    print(f"\nOver 16 noise draws the edge error is {rms(joint_err):.1f} um RMS (mean {np.mean(joint_err):+.1f}) with both "
          f"sources fitted jointly and {rms(peel_err):.1f} um RMS (mean {np.mean(peel_err):+.1f}) with the centroid subtracted "
          f"first; the CRB of this edge (amplitude 3, 60 dB on the centroid, 17.6 dB lost to the null) is {crb:.1f} um.")

    # ---- D. amplitudes at the true positions --------------------------------------------------
    print("\n### D. Joint least squares at the TRUE positions, hard null, 72 dB (centroid 12, edge 6, blob 3)\n")
    truth = [cen(-15000.0, 12.0 + 0j), edge(0.0, 6.0 + 0j), blob(15000.0, 3.0 + 0j)]
    rng = np.random.default_rng(11)
    Ks = [op.K(p) for p in truth]
    u0 = W.apply_model(op.K(op.unit_amplitude(truth[0]))).reshape(-1)
    sigma = sigma_for_rho_agg(u0 / np.linalg.norm(u0), Ks[0], 72.0)
    clutter = op.response(sample_field(Q_(op.grid, "um"), KC, Q_(8.0, "nm"), rng).magnitude[0])
    Y = sum(Ks) + clutter + sample(Ks[0].shape, sigma, rng)
    r = full(y_of(Y))
    T = np.stack([full(y_of(op.K(op.unit_amplitude(p)))) for p in truth], axis=1)
    a, *_ = np.linalg.lstsq(T, r, rcond=None)
    dof = r.size - n_full - len(truth)
    print("| template used | centroid | edge | blob | residual / noise |")
    print("| --- | --- | --- | --- | --- |")
    amps = np.array([12.0, 6.0, 3.0])
    print(f"| P K(unit amplitude), the harness template | " + " | ".join(f"{abs(v):.3f}" for v in a / amps)
          + f" | {np.linalg.norm(r - T @ a) / (sigma * np.sqrt(dof)):.2f} |")
    # the same fit against profiles WITHOUT the equal-energy factor c_kind: an amplitude then reads c_kind too large/small
    c = [1.0, op.scale(truth[1]), op.scale(truth[2])]
    print(f"| the same with the raw erf / Gaussian profile (no equal-energy factor) | "
          + " | ".join(f"{abs(v) * ck:.3g}" for v, ck in zip(a / amps, c)) + " | (same fit) |")
    kept = [float(np.linalg.norm(T[:, i]) / np.linalg.norm(op.K(op.unit_amplitude(p)))) for i, p in enumerate(truth)]
    print(f"| amplitude of the nulled template, ||P K|| / ||K|| | " + " | ".join(f"{k:.3f}" for k in kept) + " | - |")
    print(f"\nEqual-energy factors c_kind: edge {c[1]:.4g}, blob {c[2]:.4g} (a centroid is 1).")


if __name__ == "__main__":
    main()
