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

Three more numbers per point say what the error is made of:

* ``eps_amplitude``: the error with the model's phases replaced by the true ones;
* ``eps_phase``: the error with the model's magnitudes replaced by the true ones
  (to first order eps_K^2 = eps_amplitude^2 + eps_phase^2);
* ``eps_scaled``: the error left when the model may be rescaled by one free complex number
  per point -- what a fit that estimates each source's complex amplitude would see.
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


def fit_screen(G_true: np.ndarray, G_ref: np.ndarray, patch_index) -> ScreenFit:
    """Least-squares per-element complex gains for each patch, and the errors they leave.

    ``G_true``, ``G_ref``: (M, N) one-way responses of M elements to N points;
    ``patch_index``: (N,) integers 0..P-1 naming the patch of each point (every patch needs
    at least one point). Returns a :class:`ScreenFit`.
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
    return ScreenFit(gains=gains, patch_index=idx, eps_point=eps,
                     eps_patch=(eps @ member) / member.sum(axis=0),
                     eps_amplitude=operator_error(G_true, amplitude_only),
                     eps_phase=operator_error(G_true, phase_only),
                     eps_scaled=scaled_error(G_true, model))
