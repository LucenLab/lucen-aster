"""K(theta) on a patch: point responses in two lateral dimensions, at the focal depth.

The sibling of :mod:`asterism.forward.operator` for a 2-D aperture in the z = 0 plane and
sources on a rectangle in the plane z = focal depth. Stage 1 is the centroid: K is the
point response E(x, y) = a_tx(x, y) a_rx(x, y)^T at a continuous position, still an outer
product in raw matrix coordinates, so the E.7 annihilation holds unchanged. The steering is
:mod:`asterism.forward.steering`'s, called the same way.

The quadrature grid is fixed for the operator's life, cell-centred, flattened row-major
(node j = iy * n_x + ix: y is the slow index). It carries the clutter response,
K = sum_j f_j dA E_j, and the detection map. A ZERO-WIDTH axis is one row of nodes and is not
integrated over (dA is then the spacing along the other axis): an ``Operator2D`` with a
collinear aperture and a one-row grid is the 1-D ``Operator``, to round-off
(tests/test_operator2d.py), which is how the 2-D arithmetic is tied to the tested 1-D one.

At 20 x 20 mm and 100 um the grid has 4e4 nodes: each (M, N) steering table is 82 MB at 128
elements and a node Gram would be 25.6 GB, so there is no ``gram`` here. Everything that
needed it in 1-D (template norms after the null) is done from the clutter coefficients in
estimator/detect2d.py. Steering tables are built in node chunks and shared between a
gained copy and its parent (they depend on the geometry alone).

dK/dx and dK/dy are analytic: ln a_m = -ik d_m - 2 ln d_m + ln(d . n), so along lateral
axis c, d ln a_m / dx_c = (-ik - 2/d_m) d_c/d_m + n_c/(d . n) (the 1-D expression, with the
axis as an index).

Gains are a constant per-element screen. The smooth screen that varies with the source
position (skull.GainField, step 4) is not carried to two dimensions yet.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..geometry.array import Aperture
from ..units import Q_, Quantity, require_quantity
from .primitives2d import Centroid2D
from .steering import steering_matrix, steering_vector

NODE_CHUNK = 16384                   # nodes per steering_matrix call: bounds the (M, n, 3) intermediate


@dataclass(frozen=True, eq=False)
class Operator2D:
    aperture_tx: Aperture
    aperture_rx: Aperture
    lam: Quantity
    focal_depth: Quantity
    roi: Quantity                            # (2, 2) [[x0, x1], [y0, y1]] [length]; y0 == y1 is one row
    spacing: Quantity = Q_(100.0, "um")      # quadrature step on both axes
    gain_tx: np.ndarray | None = None        # constant screen (M,)
    gain_rx: np.ndarray | None = None        # (Q,)

    def __post_init__(self):
        for name, dim in (("lam", "[length]"), ("focal_depth", "[length]"),
                          ("roi", "[length]"), ("spacing", "[length]")):
            require_quantity(getattr(self, name), dim, name)
        if np.asarray(self.roi.magnitude).shape != (2, 2):
            raise ValueError("roi must be a (2, 2) [length] Quantity: [[x0, x1], [y0, y1]]")
        for name, ap in (("gain_tx", self.aperture_tx), ("gain_rx", self.aperture_rx)):
            g = getattr(self, name)
            if g is not None:
                g = np.asarray(g, dtype=complex)
                if g.shape != (ap.n_elements,):
                    raise ValueError(f"{name} must have shape ({ap.n_elements},); got {g.shape}")
                object.__setattr__(self, name, g)

    # -- geometry ---------------------------------------------------------------
    @property
    def dx(self) -> float:
        return float(self.spacing.to("um").magnitude)

    @property
    def z(self) -> float:
        return float(self.focal_depth.to("um").magnitude)

    @property
    def k(self) -> float:
        return 2.0 * np.pi / float(self.lam.to("um").magnitude)

    @property
    def shape(self) -> tuple:
        return (self.aperture_tx.n_elements, self.aperture_rx.n_elements)

    def _axis(self, row: int) -> np.ndarray:
        lo, hi = np.sort(np.asarray(self.roi.to("um").magnitude, dtype=float)[row])
        n = int(round((hi - lo) / self.dx))
        return np.array([lo]) if n == 0 else lo + (np.arange(n) + 0.5) * self.dx

    @cached_property
    def grid_x(self) -> np.ndarray:
        """Cell-centred x nodes, in um."""
        return self._axis(0)

    @cached_property
    def grid_y(self) -> np.ndarray:
        """Cell-centred y nodes, in um; one node when the y extent is zero."""
        return self._axis(1)

    @property
    def grid_shape(self) -> tuple:
        """(n_y, n_x): the evidence map reshapes to this."""
        return (int(self.grid_y.size), int(self.grid_x.size))

    @cached_property
    def grid(self) -> np.ndarray:
        """(N, 2) lateral nodes (x, y) in um, row-major. Fixed for the operator's life."""
        return np.stack([np.tile(self.grid_x, self.grid_y.size), np.repeat(self.grid_y, self.grid_x.size)], axis=1)

    @property
    def n_nodes(self) -> int:
        return int(self.grid_x.size * self.grid_y.size)

    @property
    def free_axes(self) -> tuple:
        """Lateral axes (0 = x, 1 = y) with more than one node: the ones a position is fitted on."""
        return tuple(c for c, n in enumerate((self.grid_x.size, self.grid_y.size)) if n > 1)

    @property
    def cell(self) -> float:
        """Quadrature weight of a node: dx per free axis (um for a row, um**2 for a patch)."""
        return float(self.dx ** max(len(self.free_axes), 1))

    def _steering_table(self, aperture: Aperture) -> np.ndarray:
        pts = np.empty((self.n_nodes, 3))
        pts[:, :2] = self.grid
        pts[:, 2] = self.z
        if self.n_nodes <= NODE_CHUNK:
            return steering_matrix(aperture, Q_(pts, "um"), self.lam)
        return np.concatenate([steering_matrix(aperture, Q_(pts[s:s + NODE_CHUNK], "um"), self.lam)
                               for s in range(0, self.n_nodes, NODE_CHUNK)], axis=1)

    @cached_property
    def _A_tx_raw(self) -> np.ndarray:
        return self._steering_table(self.aperture_tx)

    @cached_property
    def _A_rx_raw(self) -> np.ndarray:
        if self.aperture_rx is self.aperture_tx:
            return self._A_tx_raw
        return self._steering_table(self.aperture_rx)

    @cached_property
    def A_tx(self) -> np.ndarray:
        """(M, N) gained transmit steering over the grid."""
        return self._A_tx_raw if self.gain_tx is None else self.gain_tx[:, None] * self._A_tx_raw

    @cached_property
    def A_rx(self) -> np.ndarray:
        """(Q, N) gained receive steering over the grid."""
        return self._A_rx_raw if self.gain_rx is None else self.gain_rx[:, None] * self._A_rx_raw

    @cached_property
    def node_norm2(self) -> np.ndarray:
        """(N,) ||E_j||_F**2 = |a_j|**2 |b_j|**2: the raw energy of every node's point response."""
        return (np.einsum("mj,mj->j", self.A_tx.conj(), self.A_tx).real
                * np.einsum("qj,qj->j", self.A_rx.conj(), self.A_rx).real)

    def with_gains(self, gain_tx, gain_rx=None) -> "Operator2D":
        """A copy with a (different) constant screen, or none. The ungained steering tables are
        handed to the copy: they depend on the aperture and the grid alone."""
        if gain_tx is None and gain_rx is None:
            new = dataclasses.replace(self, gain_tx=None, gain_rx=None)
        else:
            g_tx = np.ones(self.aperture_tx.n_elements, dtype=complex) if gain_tx is None else np.asarray(gain_tx, dtype=complex)
            g_rx = np.ones(self.aperture_rx.n_elements, dtype=complex) if gain_rx is None else np.asarray(gain_rx, dtype=complex)
            new = dataclasses.replace(self, gain_tx=g_tx, gain_rx=g_rx)
        for name in ("grid_x", "grid_y", "grid", "_A_tx_raw", "_A_rx_raw"):
            if name in self.__dict__:
                new.__dict__[name] = self.__dict__[name]
        return new

    # -- the quadrature primitive ------------------------------------------------
    def response(self, field: np.ndarray, *, raw: bool = False) -> np.ndarray:
        """K = sum_j field_j dA E_j as one (M, N) @ (N, Q) product. ``raw`` ignores gains."""
        f = np.asarray(field) * self.cell
        if f.shape != (self.n_nodes,):
            raise ValueError(f"field must have shape ({self.n_nodes},); got {f.shape}")
        A, B = (self._A_tx_raw, self._A_rx_raw) if raw else (self.A_tx, self.A_rx)
        return (A * f[None, :]) @ B.T

    def node_response(self, node: int) -> np.ndarray:
        """(M, Q) point response of grid node ``node``."""
        return np.outer(self.A_tx[:, node], self.A_rx[:, node])

    # -- point responses at a continuous position --------------------------------
    def point_vectors(self, x_um: float, y_um: float, *, raw: bool = False) -> tuple:
        p = Q_([float(x_um), float(y_um), self.z], "um")
        a = steering_vector(self.aperture_tx, p, self.lam)
        b = steering_vector(self.aperture_rx, p, self.lam)
        if not raw:
            if self.gain_tx is not None:
                a = self.gain_tx * a
            if self.gain_rx is not None:
                b = self.gain_rx * b
        return a, b

    def _dlog(self, aperture: Aperture, x_um: float, y_um: float, axis: int) -> np.ndarray:
        """d ln a_m / d(lateral axis) for exact-path steering with cos(theta) obliquity."""
        X = aperture.positions.to("um").magnitude
        n = aperture.normals
        d = np.array([float(x_um), float(y_um), self.z])[None, :] - X
        dist = np.linalg.norm(d, axis=1)
        proj = np.einsum("ij,ij->i", d, n)
        core = (-1j * self.k - 1.0 / dist) * (d[:, axis] / dist)
        with np.errstate(divide="ignore", invalid="ignore"):
            obl = np.where(proj > 0, n[:, axis] / proj - d[:, axis] / dist**2, 0.0)
        return core + obl

    def point_response(self, x_um: float, y_um: float) -> np.ndarray:
        a, b = self.point_vectors(x_um, y_um)
        return np.outer(a, b)

    def point_response_d(self, x_um: float, y_um: float, axis: int) -> np.ndarray:
        """dE/dx (axis 0) or dE/dy (axis 1) at a continuous position."""
        a, b = self.point_vectors(x_um, y_um)
        dla = self._dlog(self.aperture_tx, x_um, y_um, axis)
        dlb = self._dlog(self.aperture_rx, x_um, y_um, axis)
        return np.outer(a * dla, b) + np.outer(a, b * dlb)

    # -- the public model --------------------------------------------------------
    @staticmethod
    def _um(q: Quantity) -> float:
        return float(q.to("um").magnitude)

    @staticmethod
    def _centroid(theta) -> Centroid2D:
        if not isinstance(theta, Centroid2D):
            raise TypeError(f"Operator2D models Centroid2D only (stage 1); got {type(theta).__name__}")
        return theta

    @staticmethod
    def scale(theta) -> float:
        """The amplitude convention's c_kind: 1 for a centroid."""
        Operator2D._centroid(theta)
        return 1.0

    @staticmethod
    def unit_amplitude(theta: Centroid2D) -> Centroid2D:
        return dataclasses.replace(Operator2D._centroid(theta), amplitude=1.0 + 0j)

    def K(self, theta: Centroid2D) -> np.ndarray:
        """(M, Q) model matrix for ``theta``."""
        t = self._centroid(theta)
        return t.amplitude * self.point_response(self._um(t.x), self._um(t.y))

    def dK_dx(self, theta: Centroid2D) -> np.ndarray:
        """(M, Q) analytic derivative of K with respect to x."""
        t = self._centroid(theta)
        return t.amplitude * self.point_response_d(self._um(t.x), self._um(t.y), 0)

    def dK_dy(self, theta: Centroid2D) -> np.ndarray:
        """(M, Q) analytic derivative of K with respect to y."""
        t = self._centroid(theta)
        return t.amplitude * self.point_response_d(self._um(t.x), self._um(t.y), 1)

    def dK(self, theta: Centroid2D, axis: int) -> np.ndarray:
        return self.dK_dx(theta) if axis == 0 else self.dK_dy(theta)

    def nuisance_basis(self, theta: Centroid2D) -> np.ndarray:
        """(M*Q, 1): the amplitude direction (see operator.py on why not the gain directions)."""
        return self.K(self.unit_amplitude(theta)).reshape(-1)[:, None]
