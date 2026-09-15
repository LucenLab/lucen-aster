"""Profile likelihood, p=1, with nuisance projection Pi_perp.

Amplitude, width and operator nuisance are projected out (Pi_perp on the
amplitude, Schur complement on eta -- Algorithm 1 line 6), leaving a 1-D
search over position. For the erf boundary the position derivative is even
and the width / amplitude derivatives are odd, so the projection costs
0.00 dB on position (C.3.1); test_crb checks that the boundary CRB with
nuisance equals the CRB without.

Residue orthogonality (invariant 4): after a correct fit the residual is
orthogonal to both K and dK/dx. A failure means the position search found a
local maximum rather than the ML point -- :func:`residue_orthogonality`
measures it and the peel driver asserts it on every accepted feature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import NotBuiltYet
from ..forward.primitives import Primitive
from ..units import Quantity


@dataclass(frozen=True)
class Fit:
    theta: Primitive
    position_std: Quantity
    loglik: float
    converged: bool
    n_evaluations: int


def profile_likelihood(r: np.ndarray, candidate, operator, whitener, sigma: float) -> Fit:
    raise NotBuiltYet("estimator.fit.profile_likelihood", step=2)


def residue_orthogonality(r_after: np.ndarray, K: np.ndarray, dK_dx: np.ndarray) -> tuple:
    """(|<K, r>| / (||K|| ||r||), |<dK/dx, r>| / (||dK/dx|| ||r||)) -- both should be ~0."""
    r = r_after.reshape(-1)
    k = K.reshape(-1)
    d = dK_dx.reshape(-1)
    nr = np.linalg.norm(r)
    if nr == 0:
        return (0.0, 0.0)
    return (
        float(abs(np.vdot(k, r)) / (np.linalg.norm(k) * nr)),
        float(abs(np.vdot(d, r)) / (np.linalg.norm(d) * nr)),
    )
