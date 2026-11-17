"""The per-element screen of a patch, and the operator error it leaves.

The harness models a skull as one complex gain per element and isoplanatic patch:
the one-way response of element m to a point at x is g_m * a_m(x), a_m the free-space term.
Given the true one-way responses ``G_true[m, x]`` (the wave solver, through the skull) and
the reference ``G_ref[m, x]`` (the same solver in the homogeneous fluid, so that grid
dispersion and source discretisation cancel), :func:`fit_screen` finds for each patch the
gains that fit best in least squares over the patch's points,

    g_m = sum_x conj(G_ref[m, x]) G_true[m, x] / sum_x |G_ref[m, x]|^2 ,

and reports what the harness cares about: the relative error of the TWO-WAY model matrix of
a point source at each point,

    eps_K(x) = || a a^T - b b^T ||_F / || a a^T ||_F ,    a = G_true[:, x],  b = g * G_ref[:, x],

because K = a a^T is what a point source puts into the Tx-Rx matrix when transmit and
receive share the aperture (reciprocity gives one screen for both). To first order in the
one-way error v = b - a, eps_K^2 = 2 |v|^2 / |a|^2 + 2 |a^H v|^2 / |a|^4: between sqrt(2) and
2 times the one-way relative error.

More numbers per point say what the error is made of:

* ``eps_amplitude``: the error with the model's phases replaced by the true ones;
* ``eps_phase``: the error with the model's magnitudes replaced by the true ones
  (to first order eps_K^2 = eps_amplitude^2 + eps_phase^2);
* ``eps_scaled``: the error left when the model may be rescaled by one free complex number
  per point -- what a fit that estimates each source's complex amplitude would see;
* ``eps_registered`` (when the lateral derivative of the reference is given): the error left
  when the model may also move along its own tangent d/dx, that is, when the point's
  position is fitted as well as its amplitude. A plate in front of the array rescales the
  lateral coordinate (the source looks deeper); a fit absorbs that as a position bias, and
  this is the part of the error it cannot absorb.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScreenFit:
    gains: np.ndarray            # (P, M) complex: one screen per patch
    patch_index: np.ndarray      # (N,) the patch of each point
    eps_point: np.ndarray        # (N,) eps_K of a point source at each point
    eps_patch: np.ndarray        # (P,) mean of eps_point over the patch's points
    eps_amplitude: np.ndarray    # (N,)
    eps_phase: np.ndarray        # (N,)
    eps_scaled: np.ndarray       # (N,)
    eps_registered: np.ndarray | None = None      # (N,), when dG_ref was given

    @property
    def n_patches(self) -> int:
        return int(self.gains.shape[0])


def operator_error(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|| b b^T - a a^T ||_F / || a a^T ||_F for every column of the (M, N) arrays ``a``
    (truth) and ``b`` (model), without forming an (M, M) matrix.

    With v = b - a the difference is v a^T + b v^T, whose squared norm is
    |v|^2 |a|^2 + |b|^2 |v|^2 + 2 Re[(v^H b)(a^H v)]: every term is second order in v, so
    nothing cancels when the error is small.
    """
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    v = b - a
    aa = np.sum(np.abs(a) ** 2, axis=0)
    bb = np.sum(np.abs(b) ** 2, axis=0)
    vv = np.sum(np.abs(v) ** 2, axis=0)
    cross = np.sum(np.conj(v) * b, axis=0) * np.sum(np.conj(a) * v, axis=0)
    return np.sqrt(np.maximum(vv * aa + bb * vv + 2.0 * cross.real, 0.0)) / aa


def scaled_error(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """min over complex s of || s b b^T - a a^T ||_F / || a a^T ||_F per column: sqrt(1 - r^4)
    with r the cosine between a and b, computed from the residual of a on b (1 - r^2 is that
    residual's share of |a|^2, so again nothing cancels)."""
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    aa = np.sum(np.abs(a) ** 2, axis=0)
    bb = np.sum(np.abs(b) ** 2, axis=0)
    resid = a - b * (np.sum(np.conj(b) * a, axis=0) / bb)[None, :]
    one_minus_r2 = np.sum(np.abs(resid) ** 2, axis=0) / aa
    return np.sqrt(np.clip(one_minus_r2 * (2.0 - one_minus_r2), 0.0, None))


def registered_error(a: np.ndarray, b: np.ndarray, db: np.ndarray) -> np.ndarray:
    """min over complex (s, t) of || a a^T - s b b^T - t (db b^T + b db^T) ||_F / || a a^T ||_F
    per column: the two-way error left once the model b b^T may be rescaled and moved along
    its tangent, ``db`` being the derivative of b along the direction of the move.

    Solved from the 2 x 2 normal equations in closed form; the inner products of the rank-one
    matrices are products of inner products of their columns, so no (M, M) matrix is formed.
    The squared residual is |a|^4 minus the projection: good to about 1e-7 in the error.
    """
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    db = np.asarray(db, dtype=complex)
    aa = np.sum(np.abs(a) ** 2, axis=0)
    bb = np.sum(np.abs(b) ** 2, axis=0)
    dd = np.sum(np.abs(db) ** 2, axis=0)
    bd = np.sum(np.conj(b) * db, axis=0)
    ba = np.sum(np.conj(b) * a, axis=0)
    da = np.sum(np.conj(db) * a, axis=0)
    g11, g12, g22 = bb**2, 2.0 * bd * bb, 2.0 * dd * bb + 2.0 * np.abs(bd) ** 2      # Gram matrix of the two templates
    p1, p2 = ba**2, 2.0 * da * ba                                                # their inner products with a a^T
    det = g11 * g22 - np.abs(g12) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (g22 * p1 - g12 * p2) / det
        t = (g11 * p2 - np.conj(g12) * p1) / det
        projected = (np.conj(p1) * s + np.conj(p2) * t).real
    independent = det > 1e-10 * g11 * g22                                        # a tangent parallel to b adds nothing
    projected = np.where(independent, projected, np.abs(p1) ** 2 / g11)
    return np.sqrt(np.clip(aa**2 - projected, 0.0, None)) / aa


def fit_screen(G_true: np.ndarray, G_ref: np.ndarray, patch_index, dG_ref: np.ndarray | None = None) -> ScreenFit:
    """Least-squares per-element complex gains for each patch, and the errors they leave.

    ``G_true``, ``G_ref``: (M, N) one-way responses of M elements to N points;
    ``patch_index``: (N,) integers 0..P-1 naming the patch of each point (every patch needs
    at least one point); ``dG_ref``: optionally the lateral derivative of ``G_ref`` at the
    same points (any scale), which adds ``eps_registered``. Returns a :class:`ScreenFit`.
    """
    G_true = np.asarray(G_true, dtype=complex)
    G_ref = np.asarray(G_ref, dtype=complex)
    idx = np.asarray(patch_index)
    if G_true.ndim != 2 or G_true.shape != G_ref.shape:
        raise ValueError("G_true and G_ref must be (M, N) arrays of one shape")
    if idx.shape != (G_true.shape[1],) or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("patch_index must be (N,) integers")
    n_patches = int(idx.max()) + 1
    if idx.min() < 0 or np.unique(idx).size != n_patches:
        raise ValueError("patch_index must use every patch 0..P-1")
    member = np.zeros((idx.size, n_patches))
    member[np.arange(idx.size), idx] = 1.0
    den = (np.abs(G_ref) ** 2) @ member                                   # (M, P)
    if np.any(den == 0):
        raise ValueError("G_ref vanishes on a whole patch for some element")
    gains = ((np.conj(G_ref) * G_true) @ member / den).T                  # (P, M)
    model = gains[idx].T * G_ref                                          # (M, N)
    eps = operator_error(G_true, model)
    mag_t, mag_m = np.abs(G_true), np.abs(model)
    with np.errstate(divide="ignore", invalid="ignore"):
        amplitude_only = np.where(mag_t > 0, G_true * (mag_m / mag_t), model)     # true phases, model magnitudes
        phase_only = np.where(mag_m > 0, model * (mag_t / mag_m), G_true)         # model phases, true magnitudes
    registered = None
    if dG_ref is not None:
        dG_ref = np.asarray(dG_ref, dtype=complex)
        if dG_ref.shape != G_ref.shape:
            raise ValueError("dG_ref must have the shape of G_ref")
        registered = registered_error(G_true, model, gains[idx].T * dG_ref)
    return ScreenFit(gains=gains, patch_index=idx, eps_point=eps,
                     eps_patch=(eps @ member) / member.sum(axis=0),
                     eps_amplitude=operator_error(G_true, amplitude_only),
                     eps_phase=operator_error(G_true, phase_only),
                     eps_scaled=scaled_error(G_true, model), eps_registered=registered)
