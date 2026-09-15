"""Cramer-Rao bounds for p=1 centroid and edge position.

For circular complex Gaussian noise with per-entry variance sigma**2 and a
real parameter x entering the mean K(x):

    I(x) = (2 / sigma**2) ||Pi_perp dK/dx||**2,      var(x_hat) >= 1 / I(x)

where Pi_perp removes the nuisance directions (amplitude, width, operator).
For the erf edge the nuisance derivatives are odd and dK/dx0 is even, so
Pi_perp changes nothing: the C.3.1 "0.00 dB" claim IS this equality, and
test_crb asserts it. Invariant 5: the estimator reaches the bound within
10% in the noise-limited single-source regime.

The two ``*_appendix`` functions are the closed forms the appendix quotes
(C.3, C.4), kept for cross-checking measured precision against them. Their
constants are whatever reproduces the C.4 table; they are not derived here.
"""

from __future__ import annotations

import numpy as np

from ..units import Q_, Quantity, amplitude_ratio_from_db, quantities


def crb_position_std(
    dK_dx: np.ndarray, sigma: float, nuisance_basis: np.ndarray | None = None, x_unit: str = "um"
) -> Quantity:
    """sqrt(1 / I(x)) with nuisance projected out. ``dK_dx`` is per ``x_unit``."""
    d = np.asarray(dK_dx, dtype=complex).reshape(-1)
    if nuisance_basis is not None:
        B = np.asarray(nuisance_basis, dtype=complex).reshape(d.size, -1)
        q, _ = np.linalg.qr(B)
        d = d - q @ (q.conj().T @ d)
    fisher = 2.0 * np.vdot(d, d).real / sigma**2
    return Q_(float(1.0 / np.sqrt(fisher)), x_unit)


@quantities(w="[length]")
def centroid_precision_appendix(w: Quantity, rho_agg_db: float, C_c: float = 0.62) -> Quantity:
    """sigma_c = C_c w / rho. C_c = 0.62 reproduces C.4 (1.57 um at 654 um, 48.3 dB)."""
    return (C_c * w / float(amplitude_ratio_from_db(rho_agg_db))).to("um")


@quantities(w="[length]", L="[length]")
def boundary_precision_appendix(
    w: Quantity, rho_agg_db: float, L: Quantity, C_e: float = 0.5
) -> Quantity:
    """sigma_e = C_e w / (rho sqrt(L/w)) (C.3). C_e = 0.5 reproduces C.4 (0.32 um, 10 mm)."""
    rho = float(amplitude_ratio_from_db(rho_agg_db))
    return (C_e * w / (rho * np.sqrt((L / w).to("dimensionless").magnitude))).to("um")
