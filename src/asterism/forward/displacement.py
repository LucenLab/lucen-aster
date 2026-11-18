"""The displacement kernel: what moving a scatterer does to the raw Tx-Rx matrix.

``Operator`` models a source as ``A * a_tx a_rx^T``. A scatterer of reflectivity chi that
moves by u changes its echo by ``chi (u . grad)[a_tx a_rx^T]`` (docs/design/measurement_chain.md,
section 2.3): to leading order ``-i k u chi (cos theta_m + cos theta_q) a_m a_q`` for an axial
displacement -- a transmit term plus a receive term, rank 2, where the point template is
rank 1.

:class:`DisplacementOperator` is that kernel as a central difference of two ``Operator``s,

    K_D = (K(z + h) - K(z - h)) / 2h           axial: the focal depth is moved
    K_D = (K(x + h) - K(x - h)) / 2h           lateral: the primitive (or the sheet) is moved

per nm of displacement. An amplitude given to it is reflectivity times displacement in nm; a
field given to ``response`` is a displacement in nm on a sheet of unit reflectivity per um.
With the default h = 6 nm the difference IS the on-minus-off matrix of a 12 nm displacement
about the base plane, to round-off, and it is the derivative to (2 k h)**2 / 6 = 4e-9.

It offers what the fit and the null need (``K``, ``dK_dx``, ``dK_dwidth``, ``response``,
``grid``): ``fit.profile_likelihood`` and ``whiten.build_whitener`` take it in place of an
``Operator``. It does not offer ``A_tx`` / ``A_rx`` / ``gram``: ``detect``'s evidence maps
factor a rank-1 kernel, and this one is rank 2.

Blobs and edges keep the base operator's amplitude convention: the scale c_kind is the base
plane's and is not differentiated (it is a normalisation, not physics).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..units import Q_, Quantity, require_quantity
from .motion import shifted
from .operator import Operator
from .primitives import Blob, Boundary, Centroid, Primitive

AXES = ("axial", "lateral")


@dataclass(frozen=True, eq=False)
class DisplacementOperator:
    base: Operator                        # the rest (mid) plane; its gains, grid and apertures are kept
    h: Quantity = Q_(6.0, "nm")           # half-step of the central difference
    axis: str = "axial"

    def __post_init__(self):
        require_quantity(self.h, "[length]", "h")
        if not float(self.h.to("nm").magnitude) > 0:
            raise ValueError("h must be positive")
        if self.axis not in AXES:
            raise ValueError(f"axis {self.axis!r} is not one of {AXES}")
        g = self.base.gains
        if self.axis == "lateral" and g is not None and (g.n_modes > 0 or g.samples is not None):
            # a moved sheet would read the screen at the moved nodes: the screen belongs to the
            # elements, not to the scatterers
            raise NotImplementedError("a lateral displacement kernel needs a screen that is flat across the ROI")

    # -- the two operators ---------------------------------------------------------
    @property
    def _h_um(self) -> float:
        return float(self.h.to("um").magnitude)

    @property
    def _two_h_nm(self) -> float:
        return 2.0 * float(self.h.to("nm").magnitude)

    def _moved(self, sign: float) -> Operator:
        step = Q_(sign * self._h_um, "um")
        if self.axis == "axial":
            return dataclasses.replace(self.base, focal_depth=self.base.focal_depth + step)
        return dataclasses.replace(self.base, roi=self.base.roi + step)

    @cached_property
    def plus(self) -> Operator:
        return self._moved(+1.0)

    @cached_property
    def minus(self) -> Operator:
        return self._moved(-1.0)

    # -- what the estimator reads from an operator --------------------------------
    @property
    def dx(self) -> float:
        return self.base.dx

    @property
    def grid(self) -> np.ndarray:
        return self.base.grid

    @property
    def n_nodes(self) -> int:
        return self.base.n_nodes

    @property
    def shape(self) -> tuple:
        return self.base.shape

    @staticmethod
    def unit_amplitude(theta: Primitive) -> Primitive:
        return Operator.unit_amplitude(theta)

    def with_gains(self, gain_tx, gain_rx=None) -> "DisplacementOperator":
        return dataclasses.replace(self, base=self.base.with_gains(gain_tx, gain_rx))

    # -- the kernel ----------------------------------------------------------------
    def response(self, field: np.ndarray, *, raw: bool = False) -> np.ndarray:
        """sum_j field_j dx dE_j: the matrix change per nm when node j of a unit sheet moves by
        ``field_j`` (nm). The same quadrature as ``Operator.response``."""
        return (self.plus.response(field, raw=raw) - self.minus.response(field, raw=raw)) / self._two_h_nm

    def _centroid(self, fn_name: str, theta: Centroid) -> np.ndarray:
        if self.axis == "axial":
            return (getattr(self.plus, fn_name)(theta) - getattr(self.minus, fn_name)(theta)) / self._two_h_nm
        fn = getattr(self.base, fn_name)
        return (fn(shifted(theta, self._h_um)) - fn(shifted(theta, -self._h_um))) / self._two_h_nm

    def point_response(self, x_um: float) -> np.ndarray:
        """(M, Q) kernel of a unit scatterer at lateral position ``x_um``, per nm."""
        return self._centroid("K", Centroid(Q_(float(x_um), "um"), 1.0 + 0j, 0))

    def K(self, theta: Primitive) -> np.ndarray:
        """(M, Q) matrix change for primitive ``theta``; its amplitude is reflectivity x nm."""
        if isinstance(theta, Centroid):
            return self._centroid("K", theta)
        c = self.base.scale(theta)
        if isinstance(theta, Blob):
            return theta.amplitude * c * self.response(self.base._blob_profiles(theta)[0])
        if isinstance(theta, Boundary):
            K = theta.A * c * self.response(self.base._edge_profiles(theta)[0])
            if theta.B != 0:
                K = K + theta.B * c * self.response(np.ones(self.n_nodes))
            return K
        raise TypeError(f"unknown primitive {type(theta).__name__}")

    def dK_dx(self, theta: Primitive) -> np.ndarray:
        """(M, Q) lateral-position derivative of :meth:`K`, per um."""
        if isinstance(theta, Centroid):
            return self._centroid("dK_dx", theta)
        c = self.base.scale(theta)
        if isinstance(theta, Blob):
            return theta.amplitude * c * self.response(self.base._blob_profiles(theta)[1])
        if isinstance(theta, Boundary):
            return theta.A * c * self.response(self.base._edge_profiles(theta)[1])
        raise TypeError(f"unknown primitive {type(theta).__name__}")

    def dK_dwidth(self, theta: Primitive) -> np.ndarray:
        """(M, Q) derivative w.r.t. blob width / edge sigma, with the base plane's scale."""
        if isinstance(theta, Centroid):
            raise ValueError("a centroid has no width")
        c, dc = self.base._scale_pair(theta)
        if isinstance(theta, Blob):
            g, _, dg = self.base._blob_profiles(theta)
            return theta.amplitude * (dc * self.response(g) + c * self.response(dg))
        if isinstance(theta, Boundary):
            p, _, dp = self.base._edge_profiles(theta)
            return theta.A * (dc * self.response(p) + c * self.response(dp))
        raise TypeError(f"unknown primitive {type(theta).__name__}")

    def nuisance_basis(self, theta: Primitive) -> np.ndarray:
        """(M*Q, n) amplitude direction, plus width for blob / edge."""
        unit = self.unit_amplitude(theta)
        cols = [self.K(unit).reshape(-1)]
        if not isinstance(theta, Centroid):
            cols.append(self.dK_dwidth(unit).reshape(-1))
        return np.stack(cols, axis=1)
