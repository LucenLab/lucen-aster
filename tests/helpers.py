"""Shared builders for the step-2 tests: a gained operator, its whitener, forward data.

Not a conftest fixture module on purpose: plain functions with explicit seeds keep
every test's draw order visible (determinism, invariant 9).
"""

import numpy as np

from asterism.estimator import detect, fit
from asterism.estimator.whiten import build_whitener
from asterism.forward.clutter import sample_field
from asterism.forward.noise import sample, sigma_for_rho_agg
from asterism.forward.operator import Operator
from asterism.forward.primitives import WProfile
from asterism.forward.skull import sample_screen
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, k_max, wavelength
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
NA = 0.30
ROI = Q_([-30.0, 30.0], "mm")
KC = Q_(0.18, "cycle_per_mm")
KMAX = k_max(LAM, NA)
W_UM = Q_(1084.0, "um")                       # E1, on-axis, layout_seed 0
PROFILE = WProfile(Q_([-30, -20, -10, 0, 10, 20, 30], "mm"),
                   Q_([2020, 1477, 1180, 1084, 1180, 1477, 2020], "um"))


def make_operator(n=128, seed=0, gain_sigma=0.3, gains=True) -> Operator:
    ap = random_sparse(n, aperture_from_na(NA, Z), np.random.default_rng(seed))
    op = Operator(ap, ap, LAM, Z, ROI)
    if gains:
        sc = sample_screen(1, n, n, gain_sigma, np.random.default_rng(seed + 1))
        op = op.with_gains(sc.gain_tx[0], sc.gain_rx[0])
    return op


def make_whitener(op):
    return build_whitener(op, KC, KMAX)


def assemble(op, W, prims, rho_db, rng, clutter_nm=8.0):
    """Y = sum K_i + clutter + noise with sigma from the level-0 primitive alone
    (invariant 6). Returns (Y, sigma, noise, u0). Draw order: clutter, then noise."""
    th0 = min(prims, key=lambda p: p.level)
    Y0 = op.K(th0)
    u0 = W.apply_model(op.K(op.unit_amplitude(th0))).reshape(-1)
    u0 = u0 / np.linalg.norm(u0)
    sigma = sigma_for_rho_agg(u0, Y0, rho_db)
    grid = Q_(op.grid, "um")
    clutter = op.response(sample_field(grid, KC, Q_(clutter_nm, "nm"), rng).magnitude[0])
    noise = sample(Y0.shape, sigma, rng)
    Y = sum(op.K(p) for p in prims) + clutter + noise
    return Y, sigma, noise, u0


def one_fit(op, W, Y, sigma, kind="centroid", width=None):
    """Whiten, detect the strongest isolated feature of ``kind``, fit it."""
    grid = Q_(op.grid, "um")
    r = W.apply(Y)
    em = detect.evidence_map(r, op, W, grid, sigma, kind, width)
    cand = detect.strongest_isolated({kind: em}, grid, W_UM, (kind,))
    return r, cand, fit.profile_likelihood(r, cand, op, W, sigma)
