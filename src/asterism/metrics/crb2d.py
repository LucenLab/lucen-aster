"""Cramer-Rao bound for a position in the plane.

Same noise model as :mod:`asterism.metrics.crb` (circular complex Gaussian, variance
sigma**2 per entry). For real parameters p_c entering the mean K(p) the Fisher matrix is

    I_cd = (2 / sigma**2) Re <Pi_perp dK/dp_c, Pi_perp dK/dp_d>

with Pi_perp removing the COMPLEX nuisance directions (the amplitude: its real and imaginary
parts span the complex line through K). The bound on one coordinate is sqrt((I^-1)_cc), which
includes the cost of not knowing the other coordinate.

The other coordinate must not be handed to ``crb_position_std`` as a nuisance direction:
that projects out the complex line through dK/dy, i.e. treats y as two real parameters, and
over-states the bound whenever Im <dK/dx, dK/dy> is not zero.
"""

from __future__ import annotations

import numpy as np

from ..units import Q_, Quantity


def fisher_position(dK: np.ndarray, sigma: float, nuisance_basis: np.ndarray | None = None) -> np.ndarray:
    """(n, n) Fisher matrix of n real position parameters. ``dK`` is (n, ...) -- one derivative
    of the mean per parameter -- and ``nuisance_basis`` (M*Q, k) spans the complex nuisances."""
    D = np.asarray(dK, dtype=complex)
    D = D.reshape(D.shape[0], -1).T                                   # (M*Q, n)
    if nuisance_basis is not None:
        B = np.asarray(nuisance_basis, dtype=complex).reshape(D.shape[0], -1)
        q, _ = np.linalg.qr(B)
        D = D - q @ (q.conj().T @ D)
    return 2.0 * np.real(D.conj().T @ D) / sigma**2


def crb_position_cov(dK: np.ndarray, sigma: float, nuisance_basis: np.ndarray | None = None) -> np.ndarray:
    """(n, n) covariance bound I^-1, in the squared unit ``dK`` is per."""
    return np.linalg.inv(fisher_position(dK, sigma, nuisance_basis))


def crb_position_std_2d(dK_dx: np.ndarray, dK_dy: np.ndarray, sigma: float,
                        nuisance_basis: np.ndarray | None = None, x_unit: str = "um") -> Quantity:
    """(2,) [sqrt((I^-1)_xx), sqrt((I^-1)_yy)] with the nuisance projected out."""
    cov = crb_position_cov(np.stack([np.asarray(dK_dx).reshape(-1), np.asarray(dK_dy).reshape(-1)]), sigma,
                           nuisance_basis)
    return Q_(np.sqrt(np.diag(cov)), x_unit)
