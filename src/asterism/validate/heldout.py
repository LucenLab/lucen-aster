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
"""

from __future__ import annotations

import numpy as np

from ..estimator.whiten import orthonormal_span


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
