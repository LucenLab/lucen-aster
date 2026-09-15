"""Fixed-basis live decoder: s_hat = (Phi^H R^-1 Phi)^-1 Phi^H R^-1 y.

Map once, slowly; decode forever, fast (E.1). Once the basis M has been
validated there is no model-selection step, so the blind cliff
T**(-1/[4(K-1)]) becomes T**(-1/2) (E.5). ~35 ms per decision at 6 dB for a
10-D latent. The map is the expensive, static, integrable quantity; this is
the cheap, live, linear one.
"""

from __future__ import annotations

import numpy as np

from .. import NotBuiltYet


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


def basis_from_features(thetas: list, operator, whitener) -> np.ndarray:
    """Phi: (M*Q, K) vectorised nulled model matrices of the validated features."""
    raise NotBuiltYet("estimator.decode.basis_from_features", step=5)
