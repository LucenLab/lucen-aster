"""A tissue scene: scatterers with their matrices cached, and patches that are displaced.

Under the tissue reading (docs/ASSUMPTIONS.md) a feature is not a source of strength A. It is a
PATCH: a region of the medium, ``extent`` across, displaced by ``height_nm`` along the line of
sight. What reaches the Tx-Rx matrix is the change in the echo its scatterers already return,

    dY = height * sum_s chi_s p(x_s) dE(r_s)/dz,

with p the patch's profile (1 at its centre). Its size therefore depends on the reflectivity
inside it: on a uniform sheet it grows as the extent, on speckle as the square root of the
extent, with a random factor on top that is the speckle's own.

:class:`Tissue` is one medium seen by one array. It holds the steering of every scatterer at
rest and at +-h along the axis, so that the many changes a scene needs (every clutter mode,
every patch, every block) cost one small matrix product each instead of a pass through
``forward.steering``. It is the same arithmetic as ``medium.direct_matrix`` and
``medium.linear_change``, which the tests hold it to.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from asterism.forward.steering import steering_matrix
from asterism.geometry.array import Aperture
from asterism.synth.scatter import Scatterers, displaced
from asterism.units import Quantity

from .medium import axial

PROFILES = ("gaussian", "boxcar")
BOXCAR_EDGE = 0.2            # a boxcar's raised-cosine edge, as a share of its half extent, each side of it


def profile(x_um, centre_um: float, extent_um: float, kind: str = "gaussian") -> np.ndarray:
    """A patch's displacement profile at positions ``x_um``, 1 at its centre.

    ``gaussian``: full width at half maximum = the extent. ``boxcar``: flat over the extent with
    raised-cosine edges of BOXCAR_EDGE of the half extent on each side of the nominal border
    (half maximum AT the border, so its area is the extent)."""
    if kind not in PROFILES:
        raise ValueError(f"profile {kind!r} is not one of {PROFILES}")
    L = float(extent_um)
    if not L > 0:
        raise ValueError(f"a patch needs a positive extent; got {L:g} um")
    d = np.abs(np.asarray(x_um, dtype=float) - float(centre_um))
    if kind == "gaussian":
        return np.exp(-4.0 * np.log(2.0) * (d / L) ** 2)
    half, edge = 0.5 * L, BOXCAR_EDGE * 0.5 * L
    out = np.where(d <= half - edge, 1.0, 0.0)
    ramp = (d > half - edge) & (d < half + edge)
    return np.where(ramp, 0.5 * (1.0 - np.sin(0.5 * np.pi * (d - half) / edge)), out)


@dataclass(frozen=True)
class Patch:
    """A region ``extent`` across at lateral position ``x``, displaced axially by ``height_nm``
    (signed) at its centre. ``level`` is its rung of the ladder; ``profile`` one of PROFILES."""

    x: Quantity
    extent: Quantity
    height_nm: float
    level: int = 0
    profile: str = "gaussian"

    def weight(self, x_um) -> np.ndarray:
        """The displacement in nm at positions ``x_um``."""
        return float(self.height_nm) * profile(x_um, float(self.x.to("um").magnitude),
                                               float(self.extent.to("um").magnitude), self.profile)


@dataclass(frozen=True, eq=False)
class Tissue:
    """One medium (``scatterers``) seen by one array at one frequency, through per-element gains.

    ``h_nm`` is the half step of the central difference that stands for d/dz: the displacement
    kernel of ``forward.displacement`` uses the same 6 nm."""

    aperture: Aperture
    lam: Quantity
    scatterers: Scatterers
    gain_tx: np.ndarray | None = None
    gain_rx: np.ndarray | None = None
    h_nm: float = 6.0

    @property
    def n(self) -> int:
        return self.scatterers.n

    @property
    def shape(self) -> tuple:
        m = self.aperture.positions.shape[0]
        return (m, m)

    @cached_property
    def x_um(self) -> np.ndarray:
        return np.asarray(self.scatterers.positions.to("um").magnitude[:, 0], dtype=float)

    @cached_property
    def chi(self) -> np.ndarray:
        return np.asarray(self.scatterers.chi)

    def _steering(self, medium: Scatterers) -> tuple:
        A = steering_matrix(self.aperture, medium.positions, self.lam)
        left = A if self.gain_tx is None else np.asarray(self.gain_tx)[:, None] * A
        right = A if self.gain_rx is None else np.asarray(self.gain_rx)[:, None] * A
        return left, right

    @cached_property
    def _rest(self) -> tuple:
        return self._steering(self.scatterers)

    @cached_property
    def _plus(self) -> tuple:
        return self._steering(displaced(self.scatterers, axial(self.h_nm)))

    @cached_property
    def _minus(self) -> tuple:
        return self._steering(displaced(self.scatterers, axial(-self.h_nm)))

    def rest(self) -> np.ndarray:
        """(M, Q) the resting matrix sum_s chi_s a(r_s) a(r_s)^T."""
        left, right = self._rest
        return (left * self.chi[None, :]) @ right.T

    def change(self, weight) -> np.ndarray:
        """(M, Q) sum_s chi_s weight_s dE(r_s)/dz: the change, linear in the displacement, that
        an axial displacement field ``weight`` (nm at each scatterer) makes. Per unit of weight."""
        c = self.chi * np.asarray(weight)
        lp, rp = self._plus
        lm, rm = self._minus
        return ((lp * c[None, :]) @ rp.T - (lm * c[None, :]) @ rm.T) / (2.0 * self.h_nm)

    def curvature(self, weight) -> np.ndarray:
        """(M, Q) sum_s chi_s weight_s (1/2) d2E(r_s)/dz2: the term QUADRATIC in a displacement,
        per unit of weight (nm^2). A field of nanometres never needs it (it is k u of the linear
        term); one of a micrometre does."""
        c = self.chi * np.asarray(weight)
        (lp, rp), (l0, r0), (lm, rm) = self._plus, self._rest, self._minus
        return ((lp * c[None, :]) @ rp.T - 2.0 * (l0 * c[None, :]) @ r0.T + (lm * c[None, :]) @ rm.T) / (2.0 * self.h_nm**2)

    def changes(self, weights) -> np.ndarray:
        """(n, M, Q): :meth:`change` for each row of ``weights`` (n, S)."""
        return np.stack([self.change(w) for w in np.atleast_2d(np.asarray(weights))], axis=0)

    def displaced(self, u_nm) -> np.ndarray:
        """(M, Q) the exact matrix of the medium with scatterer s moved axially by ``u_nm[s]``."""
        left, right = self._steering(displaced(self.scatterers, axial(np.asarray(u_nm, dtype=float))))
        return (left * self.chi[None, :]) @ right.T

    def patch_change(self, patch: Patch) -> np.ndarray:
        """(M, Q) the linear change a displaced patch makes."""
        return self.change(patch.weight(self.x_um))
