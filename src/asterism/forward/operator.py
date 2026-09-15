"""K(theta): rank-1 Tx-Rx model matrices for p=1 primitives.

For a centroid, K(theta) is :func:`point_source_matrix` at theta.x. For a
boundary (erf edge) and an extended blob it is the integral of point
responses over the primitive's spatial profile -- still built from steering
vectors, still in raw matrix coordinates, so the E.7 annihilation applies to
every primitive, not just points.

dK/dx is needed by fit (profile likelihood), by invariant 4 (post-fit
residual orthogonal to K and dK/dx) and by metrics/crb. ``nuisance_basis``
spans the amplitude / width / operator directions that Pi_perp projects out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import NotBuiltYet
from ..geometry.array import Aperture
from ..units import Quantity
from .primitives import Primitive


@dataclass(frozen=True)
class Operator:
    aperture_tx: Aperture
    aperture_rx: Aperture
    lam: Quantity
    quadrature_points: int = 33   # for boundary / blob integrals

    def K(self, theta: Primitive) -> np.ndarray:
        """(M, Q) model matrix for primitive ``theta``."""
        raise NotBuiltYet("forward.operator.Operator.K", step=2)

    def dK_dx(self, theta: Primitive) -> np.ndarray:
        """(M, Q) position derivative of K at ``theta``."""
        raise NotBuiltYet("forward.operator.Operator.dK_dx", step=2)

    def nuisance_basis(self, theta: Primitive) -> np.ndarray:
        """(M*Q, n) columns spanning amplitude, width and operator nuisance."""
        raise NotBuiltYet("forward.operator.Operator.nuisance_basis", step=2)
