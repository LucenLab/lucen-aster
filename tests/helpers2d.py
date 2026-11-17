"""Shared builders for the 2-D tests: a small patch operator, forward data, brute-force evidence.

Plain functions with explicit seeds, like helpers.py. The default operating point of these
tests is the D.1 patch at a size a test can afford: 32 elements on the 25.2 mm disc, a
20 x 20 mm patch at 400 um (50 x 50 nodes, 37 clutter modes), through a screen.
"""

import numpy as np

from asterism.estimator import detect2d
from asterism.forward import clutter2d
from asterism.forward.noise import sample, sigma_for_rho_agg
from asterism.forward.operator2d import Operator2D
from asterism.forward.skull import sample_screen
from asterism.geometry.array2d import random_sparse_disc
from asterism.geometry.na import aperture_from_na
from asterism.units import Q_
from helpers import KC, LAM, NA, Z

D = aperture_from_na(NA, Z)                   # 25.16 mm
W2D = Q_(1309.0, "um")                        # widest two-way FWHM on axis, 32 elements, layout seed 0
                                              # (forward/psf2d.two_way_width; asserted in test_operator2d)


def patch_operator(n=32, seed=0, half_mm=10.0, spacing_um=400.0, gains=True) -> Operator2D:
    ap = random_sparse_disc(n, D, np.random.default_rng(seed))
    op = Operator2D(ap, ap, LAM, Z, Q_([[-half_mm, half_mm], [-half_mm, half_mm]], "mm"), spacing=Q_(spacing_um, "um"))
    if gains:
        sc = sample_screen(1, n, n, 0.3, np.random.default_rng(seed + 1))
        op = op.with_gains(sc.gain_tx[0], sc.gain_rx[0])
    return op


def assemble2d(op, W, prims, rho_db, rng, clutter_nm=8.0, op_true=None):
    """helpers.assemble on a patch: Y = sum K_i + clutter + noise, sigma from the level-0
    primitive alone (invariant 6). Returns (Y, sigma, noise). Draw order: clutter, then noise.
    ``op_true`` generates the data when the estimator's ``op`` is a mis-calibrated copy."""
    true = op if op_true is None else op_true
    th0 = min(prims, key=lambda p: p.level)
    Y0 = true.K(th0)
    u0 = W.apply_model(op.K(op.unit_amplitude(th0))).reshape(-1)
    u0 = u0 / np.linalg.norm(u0)
    sigma = sigma_for_rho_agg(u0, Y0, rho_db)
    f = clutter2d.sample_field(Q_(op.grid_x, "um"), Q_(op.grid_y, "um"), KC, Q_(clutter_nm, "nm"), rng).magnitude
    noise = sample(Y0.shape, sigma, rng)
    return sum(true.K(p) for p in prims) + true.response(f) + noise, sigma, noise


def brute_force(r, op, W, sigma) -> np.ndarray:
    """Evidence at every node the slow way: each node's response through ``W.apply_model``."""
    rv = r.reshape(-1)
    out = np.zeros(op.n_nodes)
    for j in range(op.n_nodes):
        E = np.outer(op.A_tx[:, j], op.A_rx[:, j])
        t = W.apply_model(E).reshape(-1)
        n2 = np.vdot(t, t).real
        if n2 > detect2d.DEGENERATE_REL * np.vdot(E, E).real:
            out[j] = abs(np.vdot(t, rv)) / (np.sqrt(n2) * sigma)
    return out


def brute_detection(values, op, w):
    """detect2d.strongest_isolated on EVERY local maximum of a brute-force map."""
    lm = detect2d.local_maxima(values, op.grid_shape)
    lm = lm[values[lm] > 0]
    peaks = tuple((float(values[j]), int(j)) for j in lm[np.argsort(-values[lm], kind="stable")])
    em = detect2d.EvidenceMap2D(values, "centroid", None, op.grid, op.grid_shape, peaks, True)
    return detect2d.strongest_isolated({"centroid": em}, Q_(op.grid, "um"), w, ("centroid",))
