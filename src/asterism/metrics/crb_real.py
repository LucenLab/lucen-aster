"""Cramer-Rao bound when every unknown is a REAL parameter.

:mod:`asterism.metrics.crb` projects nuisance directions out as complex lines: right for a
complex amplitude (an unknown carrier phase), whose real and imaginary parts span the line
through the template. Under the tissue reading (docs/ASSUMPTIONS.md, answer 4) the phase of a
displacement is the phase of the resting echo, so the amplitude is one real, signed number and
only ONE real direction is unknown. Projecting the complex line out then over-states the bound
by whatever Im <template, dK/dx> carries: 0.2 dB for a 1-D edge on the axis, 7-15 dB off it
(E9_parity, run 6a6170ade804).

Same noise as everywhere (circular complex Gaussian, variance sigma**2 per entry). For real
parameters p_i entering the mean, with derivative columns d_i,

    I_ij = (2 / sigma**2) Re <d_i, d_j>

and the bound on the first parameter with the others unknown is the inverse of the Schur
complement of their block. ``experiments/e9_isolated.crb_costs`` is the same arithmetic as a
ratio; this is the bound itself, with the two amplitude cases named.
"""

from __future__ import annotations

import numpy as np

from ..units import Q_, Quantity

PHASES = ("unknown", "known")
SINGULAR_REL = 1e-12          # a Schur complement below this share of I_xx: the position is not identifiable


def fisher_real(columns: np.ndarray, sigma: float) -> np.ndarray:
    """(n, n) Fisher matrix of n real parameters; ``columns`` is (N, n), one derivative of the
    mean per parameter."""
    D = np.asarray(columns, dtype=complex)
    D = D.reshape(D.shape[0], -1)
    return 2.0 * np.real(D.conj().T @ D) / float(sigma) ** 2


def amplitude_directions(template: np.ndarray, phase: str, carrier: float = 0.0) -> np.ndarray:
    """(N, k) derivatives of the mean A t with respect to what is unknown about A.

    ``unknown`` phase: Re A and Im A, the columns t and i t (k = 2). ``known`` phase: A is
    |A| exp(i carrier) with only the real, signed |A| unknown, the one column exp(i carrier) t.
    """
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}; got {phase!r}")
    t = np.asarray(template, dtype=complex).reshape(-1)
    if phase == "unknown":
        return np.stack([t, 1j * t], axis=1)
    return (np.exp(1j * float(carrier)) * t)[:, None]


def crb_real_std(d_x: np.ndarray, sigma: float, nuisances: np.ndarray | None = None, x_unit: str = "um") -> Quantity:
    """sqrt((I^-1)_xx) for the real parameter whose derivative is ``d_x`` (per ``x_unit``), the
    real parameters behind the columns of ``nuisances`` (N, k) being unknown too. Infinite when
    the nuisances span the position direction."""
    d = np.asarray(d_x, dtype=complex).reshape(-1)
    f_xx = float(np.vdot(d, d).real)
    schur = f_xx
    if nuisances is not None:
        N = np.asarray(nuisances, dtype=complex).reshape(d.size, -1)
        if N.shape[1]:
            f_xn = np.real(N.conj().T @ d)
            schur = f_xx - float(f_xn @ np.linalg.pinv(np.real(N.conj().T @ N)) @ f_xn)
    if not schur > SINGULAR_REL * f_xx:
        return Q_(float("inf"), x_unit)
    return Q_(float(sigma) / np.sqrt(2.0 * schur), x_unit)
