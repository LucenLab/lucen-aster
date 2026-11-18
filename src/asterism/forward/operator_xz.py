"""K(theta) in the x-z plane: point responses with DEPTH as the second coordinate.

Every source of the harness sits at the focal depth; real tissue is a volume. Steering is
three-dimensional already (forward/steering.py), so a point off the focal plane is still an
outer product a_tx a_rx^T and the E.7 annihilation holds at any depth. What was missing is an
operator whose grid, model and derivatives carry depth.

``OperatorXZ`` is ``Operator2D`` with its second axis along z instead of along the second
lateral dimension. A position is (x, y) with

    z = focal_depth + stretch * y,

so ``roi`` is [[x0, x1], [y0, y1]] in um of x and of the STRETCHED depth coordinate y, and a
``Centroid2D(x, y, ...)`` is a point at lateral x in the plane of the 1-D harness (the x-z
plane, which the 2-D wave solver shares) at depth z. Only three things change: the steering
table, the steering vectors at a continuous position, and the log-derivative along the second
axis, d ln a_m / dy = stretch * d ln a_m / dz -- the same analytic expression as the lateral
ones (operator2d.py), with z as the index.

Why stretch. The two-way lobe is an order of magnitude longer along z than across (first-order
12.5 mm against 1.084 mm at the patch operating point, a ratio of 11.5; :func:`axial_width`
measures it). With ``stretch`` equal to that ratio the lobe is about round in (x, y), so the
isolation annulus, the separation rule and the fit's bracket of estimator/detect2d.py,
fit2d.py, peel2d.py and metrics/crb2d.py -- all isotropic, all written in grid units -- apply
UNCHANGED: those modules run on this operator as they are. Errors and bounds along the second
axis come out in um of y; multiply by ``stretch`` for um of depth (``dK_dz`` is per um of
depth).

One depth row at the focal depth (y0 == y1 == 0) with a collinear aperture is the 1-D
``Operator`` (tests/test_operator_xz.py), which ties this arithmetic to the tested 1-D one.

``cell``, and so ``response(field)``, is in um**2 of (x, y): a field is a density per stretched
area. Nothing here uses it for clutter: clutter in depth is not modelled (docs/design/two_d_design.md,
section 9).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.array import Aperture
from ..units import Q_, Quantity, quantities
from .operator2d import NODE_CHUNK, Operator2D
from .primitives2d import Centroid2D
from .psf import _fwhm
from .steering import steering_matrix, steering_vector


@dataclass(frozen=True, eq=False)
class OperatorXZ(Operator2D):
    stretch: float = 11.5                    # um of depth per um of the second grid coordinate

    def __post_init__(self):
        super().__post_init__()
        if not float(self.stretch) > 0:
            raise ValueError(f"stretch must be positive; got {self.stretch}")
        object.__setattr__(self, "stretch", float(self.stretch))

    def depth_um(self, y_um):
        """Depth z in um of the stretched coordinate ``y_um`` (scalar or array)."""
        return self.z + self.stretch * np.asarray(y_um, dtype=float)

    def _steering_table(self, aperture: Aperture) -> np.ndarray:
        pts = np.zeros((self.n_nodes, 3))
        pts[:, 0] = self.grid[:, 0]
        pts[:, 2] = self.depth_um(self.grid[:, 1])
        if self.n_nodes <= NODE_CHUNK:
            return steering_matrix(aperture, Q_(pts, "um"), self.lam)
        return np.concatenate([steering_matrix(aperture, Q_(pts[s:s + NODE_CHUNK], "um"), self.lam)
                               for s in range(0, self.n_nodes, NODE_CHUNK)], axis=1)

    def point_vectors(self, x_um: float, y_um: float, *, raw: bool = False) -> tuple:
        p = Q_([float(x_um), 0.0, float(self.depth_um(y_um))], "um")
        a = steering_vector(self.aperture_tx, p, self.lam)
        b = steering_vector(self.aperture_rx, p, self.lam)
        if not raw:
            if self.gain_tx is not None:
                a = self.gain_tx * a
            if self.gain_rx is not None:
                b = self.gain_rx * b
        return a, b

    def _dlog(self, aperture: Aperture, x_um: float, y_um: float, axis: int) -> np.ndarray:
        """d ln a_m / dx (axis 0) or d ln a_m / dy = stretch * d ln a_m / dz (axis 1) at the
        point (x, 0, z): (-ik - 2/d_m) d_c/d_m + n_c/(d . n) with c the spatial index."""
        c, scale = (0, 1.0) if axis == 0 else (2, self.stretch)
        X = aperture.positions.to("um").magnitude
        n = aperture.normals
        d = np.array([float(x_um), 0.0, float(self.depth_um(y_um))])[None, :] - X
        dist = np.linalg.norm(d, axis=1)
        proj = np.einsum("ij,ij->i", d, n)
        core = (-1j * self.k - 1.0 / dist) * (d[:, c] / dist)
        with np.errstate(divide="ignore", invalid="ignore"):
            obl = np.where(proj > 0, n[:, c] / proj - d[:, c] / dist**2, 0.0)
        return scale * (core + obl)

    def dK_dz(self, theta: Centroid2D) -> np.ndarray:
        """(M, Q) analytic derivative of K with respect to DEPTH, per um of z."""
        return self.dK_dy(theta) / self.stretch


@quantities(focus="[length]", lam="[length]", half_range="[length]")
def axial_width(aperture_tx: Aperture, aperture_rx: Aperture, focus: Quantity, lam: Quantity,
                half_range: Quantity, *, n_points: int = 4001) -> Quantity:
    """Two-way FWHM along z through ``focus`` (3,): the width of
    profile(s) = |<Y(r0), Y(r0 + s e_z)>| / ||Y(r0)||**2 on ``n_points`` offsets in
    [-half_range, half_range] -- forward/psf.py's definition with the cut along depth."""
    r0 = np.asarray(focus.to("um").magnitude, dtype=float).reshape(3)
    s = np.linspace(-1.0, 1.0, int(n_points)) * float(half_range.to("um").magnitude)
    pts = np.tile(r0, (s.size, 1))
    pts[:, 2] += s
    a_tx0 = steering_vector(aperture_tx, focus, lam)
    a_rx0 = steering_vector(aperture_rx, focus, lam)
    A_tx = steering_matrix(aperture_tx, Q_(pts, "um"), lam)
    A_rx = steering_matrix(aperture_rx, Q_(pts, "um"), lam)
    prof = np.abs(a_tx0.conj() @ A_tx) * np.abs(a_rx0.conj() @ A_rx)
    prof = prof / (np.vdot(a_tx0, a_tx0).real * np.vdot(a_rx0, a_rx0).real)
    return Q_(float(_fwhm(s, prof)), "um")
