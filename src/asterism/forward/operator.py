"""K(theta): rank-1 Tx-Rx model matrices for p=1 primitives.

For a centroid, K(theta) is the point response E(x) = a_tx(x) a_rx(x)^T at a
continuous position. For a boundary (erf edge) and a blob it is the quadrature
of point responses over the primitive's lateral profile on a FIXED grid over
the ROI: K = sum_j p(x_j) dx E_j. The grid never moves with the primitive; a
window centred on x0 would move its edges with x0 and inject false Fisher
information. Every K is built from steering vectors in raw matrix coordinates,
so the E.7 annihilation applies to every kind.

Amplitude convention (a harness decision, kept visible in metrics): K = A *
c_kind * S, with c_kind chosen so that ||K_kind(x=0, A=1)||_F = ||E(0)||_F for
the ungained geometry. A level ladder is then equal RAW energy at the on-axis
reference for every kind; null loss (an edge loses 17-25 dB to the k <= k_c
null, a centroid 3.4 dB on-axis) and off-axis roll-off (-6.3 dB at 30 mm) stay
physics and are recorded per primitive.

dK/dx is analytic for every kind: the CRB-attainment test and the Newton
polish in fit need the exact derivative of the DISCRETE model.

nuisance_basis(theta) spans amplitude and (for blob / edge) width. It carries
NO DC column -- the k = 0 clutter mode nulls B exactly, and a zero column after
Pi_perp hands QR an arbitrary direction -- and NOT the M+Q per-element gain
directions: for a rank-1 K, dK/dx = diag(s) K + K diag(t) lies entirely in
their span, so projecting them out annihilates the position information.
Operator nuisance (the appendix's "Schur complement on eta") is handled on the
clutter side instead: whiten.extend_with_leak extends the null with the gain
directions of the data's own clutter estimate, and the peel can add those of
each accepted source (estimator.project_accepted_gains, measured by E5_schur).
The eps_cal-weighted term on the signal side was dropped at the step-4 design
review, with a measured reason (docs/PLAN.md).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.special import erf

from ..geometry.array import Aperture
from ..units import Q_, Quantity, require_quantity
from .primitives import Blob, Boundary, Centroid, Primitive
from .steering import steering_matrix, steering_vector

SUPPORT_SIGMAS = 5.0                 # blob / edge-derivative support half-width, in widths
_SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)


@dataclass(frozen=True, eq=False)
class Operator:
    aperture_tx: Aperture
    aperture_rx: Aperture
    lam: Quantity
    focal_depth: Quantity
    roi: Quantity                            # (2,) lateral extent [length]
    spacing: Quantity = Q_(50.0, "um")       # quadrature step; must be <= edge sigma
    gain_tx: np.ndarray | None = None        # constant screen (M,), or None when ``gains`` is a field
    gain_rx: np.ndarray | None = None        # (Q,)
    gains: object = None                     # skull.GainField: per-element gains varying with x (step 4)

    def __post_init__(self):
        for name, dim in (("lam", "[length]"), ("focal_depth", "[length]"),
                          ("roi", "[length]"), ("spacing", "[length]")):
            require_quantity(getattr(self, name), dim, name)
        if np.asarray(self.roi.magnitude).size != 2:
            raise ValueError("roi must be a (2,) [length] Quantity")
        if self.gains is None and (self.gain_tx is not None or self.gain_rx is not None):
            from .skull import GainField
            g_tx = np.ones(self.aperture_tx.n_elements) if self.gain_tx is None else self.gain_tx
            g_rx = np.ones(self.aperture_rx.n_elements) if self.gain_rx is None else self.gain_rx
            object.__setattr__(self, "gains", GainField.constant(g_tx, g_rx))
        object.__setattr__(self, "_scale_cache", {})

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

    @cached_property
    def grid(self) -> np.ndarray:
        """Cell-centred lateral nodes over the ROI, in um. Fixed for the operator's life."""
        x0, x1 = np.sort(np.asarray(self.roi.to("um").magnitude, dtype=float).reshape(2))
        n = int(round((x1 - x0) / self.dx))
        return x0 + (np.arange(n) + 0.5) * self.dx

    @property
    def n_nodes(self) -> int:
        return int(self.grid.size)

    def _points(self, x_um) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x_um, dtype=float))
        pts = np.zeros((x.size, 3))
        pts[:, 0] = x
        pts[:, 2] = self.z
        return pts

    @cached_property
    def _A_tx_raw(self) -> np.ndarray:
        return steering_matrix(self.aperture_tx, Q_(self._points(self.grid), "um"), self.lam)

    @cached_property
    def _A_rx_raw(self) -> np.ndarray:
        return steering_matrix(self.aperture_rx, Q_(self._points(self.grid), "um"), self.lam)

    @cached_property
    def _gains_on_grid(self) -> tuple:
        return self.gains.on_grid(self.grid) if self.gains is not None else (None, None)

    @cached_property
    def A_tx(self) -> np.ndarray:
        """(M, N) gained transmit steering over the grid (gains may vary with the node)."""
        g = self._gains_on_grid[0]
        return self._A_tx_raw if g is None else g * self._A_tx_raw

    @cached_property
    def A_rx(self) -> np.ndarray:
        """(Q, N) gained receive steering over the grid."""
        g = self._gains_on_grid[1]
        return self._A_rx_raw if g is None else g * self._A_rx_raw

    @cached_property
    def gram(self) -> np.ndarray:
        """(N, N) G_jk = <E_j, E_k>: inner products of any two grid-profile templates."""
        return (self.A_tx.conj().T @ self.A_tx) * (self.A_rx.conj().T @ self.A_rx)

    def with_gains(self, gain_tx, gain_rx=None) -> "Operator":
        """A copy with a (different) screen: constant vectors, or a single skull.GainField.
        Caches are rebuilt lazily."""
        from .skull import GainField
        if isinstance(gain_tx, GainField):
            f = gain_tx
            const = f.n_modes == 0 and f.samples is None
            return dataclasses.replace(self, gains=f, gain_tx=f.base_tx if const else None,
                                       gain_rx=f.base_rx if const else None)
        if gain_tx is None and gain_rx is None:
            return dataclasses.replace(self, gains=None, gain_tx=None, gain_rx=None)
        g_tx = np.ones(self.aperture_tx.n_elements, dtype=complex) if gain_tx is None else np.asarray(gain_tx, dtype=complex)
        g_rx = np.ones(self.aperture_rx.n_elements, dtype=complex) if gain_rx is None else np.asarray(gain_rx, dtype=complex)
        return dataclasses.replace(self, gains=GainField.constant(g_tx, g_rx), gain_tx=g_tx, gain_rx=g_rx)

    # -- the quadrature primitive ------------------------------------------------
    def response(self, field: np.ndarray, *, raw: bool = False) -> np.ndarray:
        """K = sum_j field_j dx E_j as one (M,N)@(N,Q) product. ``raw`` ignores gains."""
        f = np.asarray(field) * self.dx
        if f.shape != (self.n_nodes,):
            raise ValueError(f"field must have shape ({self.n_nodes},); got {f.shape}")
        A, B = (self._A_tx_raw, self._A_rx_raw) if raw else (self.A_tx, self.A_rx)
        return (A * f[None, :]) @ B.T

    def template_norm2(self, field: np.ndarray) -> float:
        """||response(field)||_F**2 = dx**2 f^H G f, without forming the matrix."""
        f = np.asarray(field)
        return float(np.real(np.vdot(f, self.gram @ f))) * self.dx**2

    # -- point responses at a continuous position --------------------------------
    def point_vectors(self, x_um: float, *, raw: bool = False) -> tuple:
        p = Q_([float(x_um), 0.0, self.z], "um")
        a = steering_vector(self.aperture_tx, p, self.lam)
        b = steering_vector(self.aperture_rx, p, self.lam)
        if not raw and self.gains is not None:
            g_tx, g_rx = self.gains.at(x_um)
            a, b = g_tx * a, g_rx * b
        return a, b

    def _dlog_dx(self, aperture: Aperture, x_um: float) -> np.ndarray:
        """d ln a_m / dx for exact-path steering with cos(theta) obliquity.

        ln a_m = -ik d_m - ln d_m + ln cos(theta_m). For planar normals this is
        (x - x_m)/d_m * (-ik - 2/d_m); the general form keeps n_x for curved arrays.
        """
        X = aperture.positions.to("um").magnitude
        n = aperture.normals
        d = np.array([float(x_um), 0.0, self.z])[None, :] - X
        dist = np.linalg.norm(d, axis=1)
        proj = np.einsum("ij,ij->i", d, n)
        core = (-1j * self.k - 1.0 / dist) * (d[:, 0] / dist)
        with np.errstate(divide="ignore", invalid="ignore"):
            obl = np.where(proj > 0, n[:, 0] / proj - d[:, 0] / dist**2, 0.0)
        return core + obl

    def point_response(self, x_um: float) -> np.ndarray:
        a, b = self.point_vectors(x_um)
        return np.outer(a, b)

    def point_response_dx(self, x_um: float) -> np.ndarray:
        a, b = self.point_vectors(x_um)
        dla = self._dlog_dx(self.aperture_tx, x_um)
        dlb = self._dlog_dx(self.aperture_rx, x_um)
        if self.gains is not None and (self.gains.n_modes > 0 or self.gains.samples is not None):
            g_tx, g_rx = self.gains.at(x_um)
            dg_tx, dg_rx = self.gains.d_dx(x_um)
            with np.errstate(divide="ignore", invalid="ignore"):
                dla = dla + np.where(g_tx != 0, dg_tx / g_tx, 0.0)      # d ln g / dx
                dlb = dlb + np.where(g_rx != 0, dg_rx / g_rx, 0.0)
        return np.outer(a * dla, b) + np.outer(a, b * dlb)

    # -- profiles on the fixed grid ----------------------------------------------
    @staticmethod
    def _um(q: Quantity) -> float:
        return float(q.to("um").magnitude)

    def _blob_profiles(self, theta: Blob) -> tuple:
        """(g, dg/dx, dg/dwidth) for a Gaussian of ``width`` centred on ``x``."""
        x, wdt = self._um(theta.x), self._um(theta.width)
        u = (self.grid - x) / wdt
        g = np.where(np.abs(u) <= SUPPORT_SIGMAS, np.exp(-0.5 * u**2), 0.0)
        return g, g * u / wdt, g * u**2 / wdt

    def _edge_profiles(self, theta: Boundary) -> tuple:
        """(p, dp/dx0, dp/dsigma) for erf((x - x0)/(sqrt2 sigma)); p spans the whole ROI."""
        x0, sig = self._um(theta.x0), self._um(theta.sigma)
        if self.dx > sig * (1 + 1e-9):
            raise ValueError(
                f"quadrature spacing {self.dx:g} um exceeds edge sigma {sig:g} um; "
                "erf lattice ripple would be ~1e-2 (5e-9 at spacing = sigma)"
            )
        u = (self.grid - x0) / sig
        p = erf(u / np.sqrt(2.0))
        # No truncation here: p spans the whole ROI, so its derivatives must too
        # (a +-5 sigma mask would disagree with the finite difference at ~1e-5).
        gauss = np.exp(-0.5 * u**2)
        return p, -_SQRT_2_OVER_PI / sig * gauss, -_SQRT_2_OVER_PI * u / sig * gauss

    # -- amplitude convention ----------------------------------------------------
    def _scale_pair(self, theta: Primitive) -> tuple:
        """(c_kind, dc_kind/dwidth) with c_kind: ||K_kind(x=0, A=1)||_F = ||E(0)||_F, ungained.

        c depends on the width (a Gaussian's energy grows with its width), so the
        exact derivative of the parameterised model carries dc/dw * S as well as
        c * dS/dw. Both are evaluated once per (kind, width) on the raw geometry.
        """
        if isinstance(theta, Centroid):
            return 1.0, 0.0
        if isinstance(theta, Blob):
            key = ("blob", round(self._um(theta.width), 6))
            ref = dataclasses.replace(theta, x=Q_(0.0, "um"))
        elif isinstance(theta, Boundary):
            key = ("edge", round(self._um(theta.sigma), 6))
            ref = dataclasses.replace(theta, x0=Q_(0.0, "um"))
        else:
            raise TypeError(f"unknown primitive {type(theta).__name__}")
        cache = self._scale_cache
        if key not in cache:
            a, b = self.point_vectors(0.0, raw=True)
            e0 = np.linalg.norm(a) * np.linalg.norm(b)
            prof, _, dprof = self._blob_profiles(ref) if isinstance(ref, Blob) else self._edge_profiles(ref)
            S0 = self.response(prof, raw=True)
            dS0 = self.response(dprof, raw=True)
            n2 = float(np.real(np.vdot(S0, S0)))
            c = e0 / np.sqrt(n2)
            cache[key] = (float(c), float(-c * np.real(np.vdot(S0, dS0)) / n2))
        return cache[key]

    def scale(self, theta: Primitive) -> float:
        """c_kind: ||K_kind(x=0, A=1)||_F = ||E(0)||_F for the ungained geometry."""
        return self._scale_pair(theta)[0]

    @staticmethod
    def unit_amplitude(theta: Primitive) -> Primitive:
        """The same primitive with A = 1 (and B = 0 for an edge)."""
        if isinstance(theta, Boundary):
            return dataclasses.replace(theta, A=1.0 + 0j, B=0j)
        return dataclasses.replace(theta, amplitude=1.0 + 0j)

    # -- the public model --------------------------------------------------------
    def K(self, theta: Primitive) -> np.ndarray:
        """(M, Q) model matrix for primitive ``theta``."""
        if isinstance(theta, Centroid):
            return theta.amplitude * self.point_response(self._um(theta.x))
        c = self.scale(theta)
        if isinstance(theta, Blob):
            return theta.amplitude * c * self.response(self._blob_profiles(theta)[0])
        if isinstance(theta, Boundary):
            K = theta.A * c * self.response(self._edge_profiles(theta)[0])
            if theta.B != 0:
                K = K + theta.B * c * self.response(np.ones(self.n_nodes))
            return K
        raise TypeError(f"unknown primitive {type(theta).__name__}")

    def dK_dx(self, theta: Primitive) -> np.ndarray:
        """(M, Q) analytic position derivative of K at ``theta``."""
        if isinstance(theta, Centroid):
            return theta.amplitude * self.point_response_dx(self._um(theta.x))
        c = self.scale(theta)
        if isinstance(theta, Blob):
            return theta.amplitude * c * self.response(self._blob_profiles(theta)[1])
        if isinstance(theta, Boundary):
            return theta.A * c * self.response(self._edge_profiles(theta)[1])
        raise TypeError(f"unknown primitive {type(theta).__name__}")

    def dK_dwidth(self, theta: Primitive) -> np.ndarray:
        """(M, Q) analytic derivative w.r.t. blob width / edge sigma."""
        if isinstance(theta, Centroid):
            raise ValueError("a centroid has no width")
        c, dc = self._scale_pair(theta)
        if isinstance(theta, Blob):
            g, _, dg = self._blob_profiles(theta)
            return theta.amplitude * (dc * self.response(g) + c * self.response(dg))
        if isinstance(theta, Boundary):
            p, _, dp = self._edge_profiles(theta)
            return theta.A * (dc * self.response(p) + c * self.response(dp))
        raise TypeError(f"unknown primitive {type(theta).__name__}")

    def nuisance_basis(self, theta: Primitive) -> np.ndarray:
        """(M*Q, n) columns: amplitude direction, plus width for blob / edge. n <= 2."""
        unit = self.unit_amplitude(theta)
        cols = [self.K(unit).reshape(-1)]
        if not isinstance(theta, Centroid):
            cols.append(self.dK_dwidth(unit).reshape(-1))
        return np.stack(cols, axis=1)
