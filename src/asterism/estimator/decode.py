"""Fixed-basis live decoder: s_hat = (Phi^H R^-1 Phi)^-1 Phi^H R^-1 y.

Map once, slowly; decode forever, fast (E.1). Once the basis M has been
validated there is no model-selection step, so the blind cliff
T**(-1/[4(K-1)]) becomes T**(-1/2) (E.5). ~35 ms per decision at 6 dB for a
10-D latent. The map is the expensive, static, integrable quantity; this is
the cheap, live, linear one.
"""

from __future__ import annotations

import numpy as np


def decode(Phi: np.ndarray, y: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
    """GLS estimate of the K latent amplitudes. ``R=None`` means white noise."""
    Phi = np.asarray(Phi)
    y = np.asarray(y).reshape(-1)
    if R is None:
        s, *_ = np.linalg.lstsq(Phi, y, rcond=None)
        return s
    Ri_Phi = np.linalg.solve(R, Phi)
    Ri_y = np.linalg.solve(R, y)
    A = Phi.conj().T @ Ri_Phi
    b = Phi.conj().T @ Ri_y
    return np.linalg.solve(A, b)


def template(operator, whitener, theta) -> np.ndarray:
    """(M*Q,) nulled unit-amplitude model of one feature: the column the refit and the
    decoder both fit against (same projector as the data, invariant 3)."""
    return whitener.apply_model(operator.K(operator.unit_amplitude(theta))).reshape(-1)


def basis_from_features(thetas: list, operator, whitener) -> np.ndarray:
    """Phi: (M*Q, K) vectorised nulled model matrices of the validated features."""
    M, Q = whitener.shape
    if not thetas:
        return np.zeros((M * Q, 0), dtype=complex)
    return np.stack([template(operator, whitener, t) for t in thetas], axis=1)
