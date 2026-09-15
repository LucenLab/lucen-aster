"""Element -> point steering vectors with exact path length and obliquity.

A single point source at r produces

    Y(r) = A * a_tx(r) a_rx(r)^T        rank 1, exactly

and stays rank 1 to ~1e-16 through arbitrary per-element gain and phase,
because those are diagonal factors on either side of an outer product:
diag(g_tx) a_tx a_rx^T diag(g_rx) is still an outer product. That is the
whole reason the pipeline stays in raw Tx-Rx matrix coordinates (spec 2.1,
appendix E.7) and it is asserted every run by tests/test_rank1_annihilation.py.
Beamforming first would discard it.

Steering uses r_m = |x_m - r| exactly, with 1/r spreading and cos(theta)
obliquity -- NOT a paraxial phase ramp (spec 2.2). The paraxial form is what
makes NA 0.85 look like 231 um when it measures ~380 um.
"""

from __future__ import annotations

import numpy as np

from ..geometry.array import Aperture
from ..units import Q_, Quantity, quantities


@quantities(point="[length]", lam="[length]")
def steering_vector(
    aperture: Aperture, point: Quantity, lam: Quantity, *, obliquity: bool = True
) -> np.ndarray:
    """Complex (M,) response of every element to a point source at ``point`` (3,)."""
    x = aperture.positions.to("um").magnitude
    r = np.asarray(point.to("um").magnitude, dtype=float).reshape(3)
    d = r[None, :] - x
    dist = np.linalg.norm(d, axis=1)
    if np.any(dist == 0):
        raise ValueError("point coincides with an element")
    k = 2 * np.pi / lam.to("um").magnitude
    a = np.exp(-1j * k * dist) / dist
    if obliquity:
        cos_t = np.einsum("ij,ij->i", d, aperture.normals) / dist
        a = a * np.clip(cos_t, 0.0, None)
    return a


@quantities(points="[length]", lam="[length]")
def steering_matrix(
    aperture: Aperture, points: Quantity, lam: Quantity, *, obliquity: bool = True
) -> np.ndarray:
    """(M, N) matrix whose columns are the steering vectors to N points (N, 3)."""
    pts = np.asarray(points.to("um").magnitude, dtype=float).reshape(-1, 3)
    cols = [steering_vector(aperture, Q_(p, "um"), lam, obliquity=obliquity) for p in pts]
    return np.stack(cols, axis=1)


@quantities(point="[length]", lam="[length]")
def point_source_matrix(
    aperture_tx: Aperture,
    aperture_rx: Aperture,
    point: Quantity,
    lam: Quantity,
    amplitude: complex = 1.0 + 0j,
) -> np.ndarray:
    """Y(r) = A a_tx(r) a_rx(r)^T -- the (M, Q) raw Tx-Rx matrix of one point source."""
    a_tx = steering_vector(aperture_tx, point, lam)
    a_rx = steering_vector(aperture_rx, point, lam)
    return amplitude * np.outer(a_tx, a_rx)


def apply_element_errors(Y: np.ndarray, g_tx: np.ndarray, g_rx: np.ndarray) -> np.ndarray:
    """diag(g_tx) Y diag(g_rx): arbitrary per-element complex gain and phase.

    Rank is preserved exactly -- this is the E.7 annihilation. Used by the
    rank-1 test and by :mod:`asterism.forward.skull` to apply the phase screen.
    """
    return (g_tx[:, None] * Y) * g_rx[None, :]
