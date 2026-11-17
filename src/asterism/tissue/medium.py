"""The single-frequency Tx-Rx matrix of a set of scatterers, and its change when they move.

No pulse, no samples, no front end: ``forward.steering`` at one frequency. The time-domain
synthesiser (``asterism.synth.fmc``) and the front end reproduce these matrices to round-off
(E11); this is the path cheap enough to draw many media and many displacement fields.
"""

from __future__ import annotations

import numpy as np

from asterism.forward.steering import steering_matrix
from asterism.geometry.array import Aperture
from asterism.synth.scatter import Scatterers, displaced
from asterism.units import Q_, Quantity


def direct_matrix(ap: Aperture, lam: Quantity, medium: Scatterers, gain_tx=None, gain_rx=None) -> np.ndarray:
    """(M, Q) single-frequency matrix sum_s chi_s a(r_s) a(r_s)^T of ``medium`` from
    ``forward.steering`` -- no pulse, no samples, no front end."""
    A = steering_matrix(ap, medium.positions, lam)
    left = A if gain_tx is None else np.asarray(gain_tx)[:, None] * A
    right = A if gain_rx is None else np.asarray(gain_rx)[:, None] * A
    return (left * np.asarray(medium.chi)[None, :]) @ right.T


def axial(u_nm) -> Quantity:
    """An axial displacement in nm as the (3,) or (S, 3) vector ``synth.scatter.displaced`` takes."""
    u = np.atleast_1d(np.asarray(u_nm, dtype=float))
    d = np.zeros((u.size, 3))
    d[:, 2] = u
    return Q_(d[0] if u.size == 1 else d, "nm")


def linear_change(ap, lam, medium: Scatterers, weight, h_nm: float, g_tx, g_rx) -> np.ndarray:
    """sum_s chi_s weight_s dE(r_s)/dz per nm: the part of a displacement's matrix change that is
    linear in it, as a central difference of ``forward.steering`` at +-h (no synthesiser)."""
    w = Scatterers(medium.positions, np.asarray(medium.chi) * np.asarray(weight))
    return (direct_matrix(ap, lam, displaced(w, axial(h_nm)), g_tx, g_rx)
            - direct_matrix(ap, lam, displaced(w, axial(-h_nm)), g_tx, g_rx)) / (2.0 * h_nm)
