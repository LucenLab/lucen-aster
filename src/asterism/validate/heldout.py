"""Predict held-out physical channels from the accepted feature set.

A held-out channel is a receive element: every (transmit, receive) entry in its column is
withheld. The clutter null is a projector on the whole matrix and mixes columns, so it is
re-derived per subset: the clutter span restricted to the kept entries is orthonormalised and
projected out of data and model alike (invariant 3 on the subset). Amplitudes are fitted on
the training columns only; the held-out columns are then predicted, never fitted.

A feature is supported by the held-out channels if dropping it makes the prediction worse.
Under noise alone the chance of that is Q(|p| / (sqrt(2) sigma)) for a predicted held-out
template p, so the test is weak for a feature near the gate (a tenth of the channels carries
a tenth of its energy) -- it is one of three, not a gate of its own.

The calibrated form (0.4.0) is :func:`z_scores`. Two things make it a test:

* THE MAP MUST NOT HAVE SEEN THE HELD-OUT CHANNELS. A feature born of a noise fluctuation was
  selected for a large projection on its template, and a tenth of that projection sits in the
  held-out columns: there it looks exactly like a real feature of the same evidence (z = 2.2
  at the gate either way). "Dropping it makes the prediction worse" (:func:`feature_support`
  on a map made from every channel) therefore passed everything -- E7 measured a pass rate of
  1.00. :func:`restrict_rx` gives the operator of the training channels, on which the map is
  peeled; the held-out columns are then touched by the test alone.
* THE STATISTIC HAS A KNOWN NULL. With p_k the map's prediction of feature k on the held-out
  columns (amplitude as mapped, nothing refitted) and r_k the held-out data less every other
  feature's prediction, z_k = sqrt(2) Re<p_k, r_k> / (||p_k|| sigma) is N(0, 1) if feature k
  is not in the scene and N(sqrt(2) ||p_k|| / sigma, 1) if it is as mapped. The second mean
  is returned beside z: it says how much a pass can mean. A tenth of the channels carries
  a tenth of the energy, so a feature at the 14 dB gate expects z = 2.2 and passes a 1 % test
  (z > 2.33) less than half the time; at 20 dB it expects 4.5.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.stats import norm

from ..estimator.whiten import orthonormal_span
from ..geometry.array import Aperture


def split_channels(n_elements: int, fraction: float, rng: np.random.Generator) -> tuple:
    """(train_idx, heldout_idx) over receive elements."""
    n = int(n_elements)
    n_held = min(max(1, int(round(float(fraction) * n))), n - 1)
    perm = rng.permutation(n)
    return np.sort(perm[n_held:]), np.sort(perm[:n_held])


def _restricted(whitener, cols) -> tuple:
    """(flat entry indices of the receive columns ``cols``, orthonormal clutter basis on them)."""
    M, Q = whitener.shape
    idx = (np.arange(M)[:, None] * Q + np.asarray(cols, dtype=int)[None, :]).reshape(-1)
    return idx, orthonormal_span(whitener.basis[idx, :])


def _null(v: np.ndarray, B: np.ndarray) -> np.ndarray:
    return v - B @ (B.conj().T @ v)


def _fit_and_predict(Y: np.ndarray, thetas: list, operator, whitener, heldout_idx) -> tuple:
    """(amplitudes fitted on the training columns, nulled held-out data, nulled held-out templates)."""
    _, Q = whitener.shape
    held = np.asarray(heldout_idx, dtype=int)
    train = np.setdiff1d(np.arange(Q), held)
    i_t, B_t = _restricted(whitener, train)
    i_h, B_h = _restricted(whitener, held)
    y = np.asarray(Y).reshape(-1)
    y_h = _null(y[i_h], B_h)
    if not thetas:
        return np.zeros(0, dtype=complex), y_h, np.zeros((i_h.size, 0), dtype=complex)
    T = np.stack([operator.K(operator.unit_amplitude(t)).reshape(-1) for t in thetas], axis=1)
    a, *_ = np.linalg.lstsq(_null(T[i_t], B_t), _null(y[i_t], B_t), rcond=None)
    return a, y_h, _null(T[i_h], B_h)


def prediction_error(Y: np.ndarray, thetas: list, operator, whitener, heldout_idx) -> float:
    """Normalised residual on the held-out columns after fitting on the rest."""
    a, y_h, T_h = _fit_and_predict(Y, thetas, operator, whitener, heldout_idx)
    return float(np.linalg.norm(y_h - T_h @ a) ** 2 / np.linalg.norm(y_h) ** 2)


def feature_support(Y: np.ndarray, thetas: list, operator, whitener, heldout_idx) -> np.ndarray:
    """(K,) held-out residual energy added by dropping feature k, as a fraction of the
    held-out data energy. Positive: the feature predicts channels it was not fitted on."""
    a, y_h, T_h = _fit_and_predict(Y, thetas, operator, whitener, heldout_idx)
    r = y_h - T_h @ a
    base = float(np.linalg.norm(r) ** 2)
    norm = float(np.linalg.norm(y_h) ** 2)
    return np.array([(float(np.linalg.norm(r + T_h[:, k] * a[k]) ** 2) - base) / norm for k in range(len(thetas))])


def restrict_rx(operator, cols, widths: dict | None = None):
    """``operator`` with only the receive elements ``cols``: the instrument a map sees when the
    other receive channels are held out. Amplitudes keep the meaning they have on the full
    operator: the equal-energy factors c_kind of the kinds in ``widths`` ({"blob": width,
    "boundary": sigma}) are taken from it, not recomputed on the smaller aperture.

    An operator that knows how to restrict itself (``tissue.operator.TissueOperator``: a point
    operator for the evidence maps under a displacement kernel) is asked to; the point operator
    itself takes the path below, unchanged."""
    from ..forward.primitives import Blob, Boundary
    from ..units import Q_

    if hasattr(operator, "restrict_rx"):
        return operator.restrict_rx(cols, widths)
    cols = np.asarray(cols, dtype=int)
    ap = operator.aperture_rx
    sub = Aperture(positions=ap.positions[cols], normals=ap.normals[cols], kind=ap.kind)
    g = operator.gains
    if g is not None:
        samples = None if g.samples is None else (g.samples[0], g.samples[1], g.samples[2][:, cols])
        g = dataclasses.replace(g, base_rx=g.base_rx[cols], coef_rx=g.coef_rx[cols], samples=samples)
    out = dataclasses.replace(operator, aperture_rx=sub, gain_tx=None, gain_rx=None, gains=g)
    for kind, width in (widths or {}).items():
        theta = (Blob(Q_(0.0, "um"), width, 1.0 + 0j, 0) if kind == "blob"
                 else Boundary(Q_(0.0, "um"), width, 1.0 + 0j, 0j, 0))
        operator._scale_pair(theta)
    out._scale_cache.update(operator._scale_cache)
    return out


def z_scores(Y: np.ndarray, thetas: list, operator, whitener, heldout_idx, sigma: float) -> tuple:
    """(z, z_expected), each (K,): the held-out statistic of every mapped feature and its mean
    if the feature is in the scene as mapped. ``operator`` and ``whitener`` are the full ones;
    ``thetas`` carry the amplitudes of a map made WITHOUT the held-out columns (see the module
    docstring: on a map made from every channel z is not a test)."""
    K = len(thetas)
    if not K:
        return np.zeros(0), np.zeros(0)
    i_h, B_h = _restricted(whitener, heldout_idx)
    y_h = _null(np.asarray(Y).reshape(-1)[i_h], B_h)
    P = np.stack([_null(operator.K(t).reshape(-1)[i_h], B_h) for t in thetas], axis=1)     # predictions
    r = y_h - P.sum(axis=1)
    norms = np.linalg.norm(P, axis=0)
    z = np.array([np.sqrt(2.0) * float(np.real(np.vdot(P[:, k], r + P[:, k]))) / (norms[k] * sigma) if norms[k] > 0 else 0.0
                  for k in range(K)])
    return z, np.sqrt(2.0) * norms / sigma


def z_threshold(alpha: float) -> float:
    """One-sided critical value: a feature that is not in the scene passes with probability alpha."""
    return float(norm.isf(float(alpha)))


def power(z_expected: np.ndarray, alpha: float) -> np.ndarray:
    """Probability that a feature which IS in the scene as mapped passes the test at ``alpha``."""
    return norm.sf(z_threshold(alpha) - np.asarray(z_expected, dtype=float))
