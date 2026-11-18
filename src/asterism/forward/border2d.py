"""K(e) for a border on a patch: one side of a known rectangular active region.

The appendix quotes a precision for a BORDER, sigma_e = C_e w / (rho sqrt(L / w)) (C.3, C.4),
and that needs an edge of finite length in two lateral dimensions. What the object is was
decided before this module was written (docs/ASSUMPTIONS.md, answer 8; docs/design/two_d_design.md,
section 8 lists what the appendix leaves open):

    the active region is a rectangle at the focal depth, displaced by one height; the border is
    ONE of its long sides, at ``border_x + e`` across (x), running over ``span`` along (y); the
    other three sides -- ``far_side`` and the two ends of ``span`` -- are known and hard. Across
    the border the height rises as Phi((x - border_x - e) / transition), the 0-to-1 half of the
    1-D harness's erf edge.

Scope: the PRECISION of that offset e. Nothing here detects an edge.

Quadrature. The rectangle's body sits on ``body_spacing`` nodes (100 um, the patch operator's
step) and a FIXED strip around the nominal border on ``strip_spacing`` nodes across (25 um: the
1-D operator refuses a step above the transition width, 1.4 % lattice ripple at 100 um for a
50 um edge), both on ``along_spacing`` nodes along. All nodes are cell-centred and none moves
with e: a window that followed the border would inject false Fisher information
(forward/operator.py). The strip must hold the border and SUPPORT_SIGMAS transition widths on
either side of it, which bounds e (``e_range``); an offset outside is refused, not truncated.

Row space. With R_i the response of strip column i (its nodes summed along the border) and
R_0 that of the body,

    K(e) = A [ R_0 + sum_i Phi((x_i - border_x - e) / transition) R_i ]

is LINEAR in the column weights. The (M*Q, 1 + n_strip) table of those responses is built
once; K, dK/de and d2K/de2 at any offset are one product with a weight vector; and after a null
the whole family lies in a subspace of at most 1 + n_strip dimensions, which ``row_space``
hands out in orthonormal coordinates: noise is white there, so a bound or a Monte-Carlo fit
never touches an (M, Q) matrix again. A 50 um grid over the patch needs a 330 MB steering
table; the 20 mm border needs 68 MB while its rows are built and 38 MB after. (At full size the
two agree: tests/test_border2d.py halves every step, and a uniform 50 um grid through
Operator2D gave the reference bound of E26 to 9e-5, experiments/probes/border_crosscheck_probe.py.)

A span of zero length is one row that is not integrated over (as in operator2d.py): with a
collinear aperture and the strip on the 1-D nodes the border IS the 1-D erf edge
(tests/test_border2d.py), which ties this arithmetic to the tested 1-D one.

Gains are a constant per-element screen: diag(g_tx) R diag(g_rx) on every row response.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.special import erf

from ..geometry.array import Aperture
from ..units import Q_, Quantity, require_quantity
from .steering import steering_matrix

SUPPORT_SIGMAS = 5.0                 # the border stays this many transition widths inside its strip
NODE_CHUNK = 16384                   # nodes per steering_matrix call
_WHOLE = 1e-6                        # a side must fall on a cell boundary to this fraction of a step
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _um(q: Quantity) -> float:
    return float(q.to("um").magnitude)


def _cells(lo: float, hi: float, step: float, what: str) -> np.ndarray:
    """Cell-centred nodes of [lo, hi] at ``step``; the interval must be a whole number of cells."""
    n = (hi - lo) / step
    if abs(n - round(n)) > _WHOLE:
        raise ValueError(f"{what} [{lo:g}, {hi:g}] um is not a whole number of {step:g} um cells")
    return lo + (np.arange(int(round(n))) + 0.5) * step


def _steering(aperture: Aperture, pts_um: np.ndarray, lam: Quantity) -> np.ndarray:
    if pts_um.shape[0] <= NODE_CHUNK:
        return steering_matrix(aperture, Q_(pts_um, "um"), lam)
    return np.concatenate([steering_matrix(aperture, Q_(pts_um[s:s + NODE_CHUNK], "um"), lam)
                           for s in range(0, pts_um.shape[0], NODE_CHUNK)], axis=1)


@dataclass(frozen=True, eq=False)
class BorderOperator:
    aperture_tx: Aperture
    aperture_rx: Aperture
    lam: Quantity
    focal_depth: Quantity
    border_x: Quantity                           # nominal position of the border across; e is measured from it
    span: Quantity                               # (2,) the border's two ends along y; equal ends are one row
    far_side: Quantity                           # x of the opposite side: the region is border_x + e < x < far_side
    strip: Quantity                              # (2,) [x0, x1]: the finely sampled part, around the border
    transition: Quantity = Q_(50.0, "um")        # sigma of the rise across the border
    strip_spacing: Quantity = Q_(25.0, "um")     # across, inside the strip; must be <= transition
    body_spacing: Quantity = Q_(100.0, "um")     # across, between the strip and the far side
    along_spacing: Quantity = Q_(100.0, "um")    # along the border
    gain_tx: np.ndarray | None = None            # constant screen (M,)
    gain_rx: np.ndarray | None = None            # (Q,)

    def __post_init__(self):
        for name in ("lam", "focal_depth", "border_x", "span", "far_side", "strip", "transition", "strip_spacing",
                     "body_spacing", "along_spacing"):
            require_quantity(getattr(self, name), "[length]", name)
        for name in ("span", "strip"):
            if np.asarray(getattr(self, name).magnitude).shape != (2,):
                raise ValueError(f"{name} must be a (2,) [length] Quantity")
        if _um(self.strip_spacing) > _um(self.transition) * (1 + 1e-9):
            raise ValueError(f"strip spacing {_um(self.strip_spacing):g} um exceeds the transition width "
                             f"{_um(self.transition):g} um; the lattice ripple of the rise would be ~1e-2")
        x0, x1 = self._strip_um
        if _um(self.far_side) < x1 - 1e-9:
            raise ValueError("far_side must lie at or beyond the strip's upper end")
        lo, hi = self.e_range
        if lo > hi:
            raise ValueError(f"the strip [{x0:g}, {x1:g}] um cannot hold a border at {_um(self.border_x):g} um with "
                             f"{SUPPORT_SIGMAS:g} transition widths on either side")
        for name, ap in (("gain_tx", self.aperture_tx), ("gain_rx", self.aperture_rx)):
            g = getattr(self, name)
            if g is not None:
                g = np.asarray(g, dtype=complex)
                if g.shape != (ap.n_elements,):
                    raise ValueError(f"{name} must have shape ({ap.n_elements},); got {g.shape}")
                object.__setattr__(self, name, g)
        self.strip_x, self.body_x, self.along_y                     # refuse sides off the cell boundaries now

    # -- geometry ---------------------------------------------------------------
    @property
    def _strip_um(self) -> tuple:
        x0, x1 = np.sort(np.asarray(self.strip.to("um").magnitude, dtype=float))
        return float(x0), float(x1)

    @property
    def shape(self) -> tuple:
        return (self.aperture_tx.n_elements, self.aperture_rx.n_elements)

    @cached_property
    def strip_x(self) -> np.ndarray:
        """Cell-centred x nodes of the strip, in um."""
        return _cells(*self._strip_um, _um(self.strip_spacing), "the strip")

    @cached_property
    def body_x(self) -> np.ndarray:
        """Cell-centred x nodes of the body (between the strip and the far side), in um."""
        return _cells(self._strip_um[1], _um(self.far_side), _um(self.body_spacing), "the body")

    @cached_property
    def along_y(self) -> np.ndarray:
        """Cell-centred y nodes along the border, in um; one node when the span has no length."""
        y0, y1 = np.sort(np.asarray(self.span.to("um").magnitude, dtype=float))
        return np.array([y0]) if y1 == y0 else _cells(float(y0), float(y1), _um(self.along_spacing), "the span")

    @property
    def n_strip(self) -> int:
        return int(self.strip_x.size)

    @property
    def n_nodes(self) -> int:
        return int((self.strip_x.size + self.body_x.size) * self.along_y.size)

    @property
    def length(self) -> Quantity:
        y0, y1 = np.sort(np.asarray(self.span.to("um").magnitude, dtype=float))
        return Q_(float(y1 - y0), "um")

    @property
    def e_range(self) -> tuple:
        """(lowest, highest) offset in um that keeps the rise inside the strip."""
        x0, x1 = self._strip_um
        margin, xb = SUPPORT_SIGMAS * _um(self.transition), _um(self.border_x)
        return (x0 + margin - xb, x1 - margin - xb)

    # -- the row responses --------------------------------------------------------
    def _points(self, xs: np.ndarray) -> np.ndarray:
        """(len(xs) * n_y, 3) nodes, x slow and y fast: column i of the strip is one contiguous block."""
        pts = np.empty((xs.size * self.along_y.size, 3))
        pts[:, 0] = np.repeat(xs, self.along_y.size)
        pts[:, 1] = np.tile(self.along_y, xs.size)
        pts[:, 2] = _um(self.focal_depth)
        return pts

    @cached_property
    def _rows_raw(self) -> np.ndarray:
        """(M*Q, 1 + n_strip) ungained responses: column 0 the body at unit height, column 1 + i
        strip column i at unit height (a line of nodes along the border)."""
        M, Q = self.shape
        n_y = self.along_y.size
        along = _um(self.along_spacing) if n_y > 1 or _um(self.length) > 0 else 1.0     # one row is not integrated over
        same = self.aperture_rx is self.aperture_tx
        out = np.zeros((M * Q, 1 + self.n_strip), dtype=complex)
        if self.body_x.size:
            pts = self._points(self.body_x)
            A = _steering(self.aperture_tx, pts, self.lam)
            B = A if same else _steering(self.aperture_rx, pts, self.lam)
            out[:, 0] = (_um(self.body_spacing) * along * (A @ B.T)).reshape(-1)
        pts = self._points(self.strip_x)
        A = _steering(self.aperture_tx, pts, self.lam).reshape(M, self.n_strip, n_y)
        B = A if same else _steering(self.aperture_rx, pts, self.lam).reshape(Q, self.n_strip, n_y)
        R = np.matmul(A.transpose(1, 0, 2), B.transpose(1, 2, 0))                      # (n_strip, M, Q)
        out[:, 1:] = (_um(self.strip_spacing) * along) * R.reshape(self.n_strip, M * Q).T
        return out

    @cached_property
    def rows(self) -> np.ndarray:
        """(M*Q, 1 + n_strip) gained row responses: K(e) = A * rows @ weights(e)."""
        if self.gain_tx is None and self.gain_rx is None:
            return self._rows_raw
        M, Q = self.shape
        g_tx = np.ones(M, dtype=complex) if self.gain_tx is None else self.gain_tx
        g_rx = np.ones(Q, dtype=complex) if self.gain_rx is None else self.gain_rx
        return np.outer(g_tx, g_rx).reshape(-1)[:, None] * self._rows_raw

    def with_gains(self, gain_tx, gain_rx=None) -> "BorderOperator":
        """A copy with a (different) constant screen, or none. The ungained row responses are
        handed to the copy: they depend on the geometry alone."""
        if gain_tx is None and gain_rx is None:
            new = dataclasses.replace(self, gain_tx=None, gain_rx=None)
        else:
            M, Q = self.shape
            g_tx = np.ones(M, dtype=complex) if gain_tx is None else np.asarray(gain_tx, dtype=complex)
            g_rx = np.ones(Q, dtype=complex) if gain_rx is None else np.asarray(gain_rx, dtype=complex)
            new = dataclasses.replace(self, gain_tx=g_tx, gain_rx=g_rx)
        for name in ("strip_x", "body_x", "along_y", "_rows_raw"):
            if name in self.__dict__:
                new.__dict__[name] = self.__dict__[name]
        return new

    # -- the weights: everything that depends on the offset -------------------------
    def _u(self, e_um: float) -> np.ndarray:
        lo, hi = self.e_range
        e = float(e_um)
        if not lo - 1e-9 <= e <= hi + 1e-9:
            raise ValueError(f"offset {e:g} um takes the border out of its strip: the rise needs "
                             f"{SUPPORT_SIGMAS:g} transition widths on either side, so e must lie in [{lo:g}, {hi:g}] um")
        return (self.strip_x - _um(self.border_x) - e) / _um(self.transition)

    def weights(self, e_um: float) -> np.ndarray:
        """(1 + n_strip,) the height of every row for a border at offset ``e_um``: 1 for the
        body, Phi((x_i - border_x - e) / transition) for strip column i."""
        q = np.ones(1 + self.n_strip)
        q[1:] = 0.5 * (1.0 + erf(self._u(e_um) / np.sqrt(2.0)))
        return q

    def dweights(self, e_um: float) -> np.ndarray:
        """d weights / de: minus a Gaussian of the transition width, centred on the border."""
        u = self._u(e_um)
        q = np.zeros(1 + self.n_strip)
        q[1:] = -_INV_SQRT_2PI * np.exp(-0.5 * u**2) / _um(self.transition)
        return q

    def d2weights(self, e_um: float) -> np.ndarray:
        """d2 weights / de2."""
        u = self._u(e_um)
        q = np.zeros(1 + self.n_strip)
        q[1:] = -_INV_SQRT_2PI * u * np.exp(-0.5 * u**2) / _um(self.transition) ** 2
        return q

    # -- the public model -----------------------------------------------------------
    def K(self, e: Quantity, amplitude: complex = 1.0 + 0j) -> np.ndarray:
        """(M, Q) model matrix of the region at height ``amplitude`` with its border at offset ``e``."""
        return amplitude * (self.rows @ self.weights(_um(e))).reshape(self.shape)

    def dK_de(self, e: Quantity, amplitude: complex = 1.0 + 0j) -> np.ndarray:
        """(M, Q) analytic derivative of K with respect to the offset, per um."""
        return amplitude * (self.rows @ self.dweights(_um(e))).reshape(self.shape)

    def row_space(self, whitener=None) -> "RowSpace":
        """The family {Pi K(e)} in orthonormal coordinates; ``whitener`` None is no null."""
        T = self.rows
        if whitener is None:
            basis, R = np.linalg.qr(T)
            return RowSpace(self, basis, R)
        if tuple(whitener.shape) != self.shape:
            raise ValueError(f"whitener acts on {tuple(whitener.shape)} matrices; the border's are {self.shape}")
        B, BH = whitener.basis, whitener.basis_H
        T = T - B @ (BH @ T)
        # The nulled rows are numerically rank-deficient, and the directions a QR completes them
        # with are arbitrary: they would let clutter into the coordinates. Null the basis itself
        # and orthonormalise again; R is then read off the nulled rows, not carried through.
        basis, _ = np.linalg.qr(T)
        basis, _ = np.linalg.qr(basis - B @ (BH @ basis))
        return RowSpace(self, basis, basis.conj().T @ T)


@dataclass(frozen=True, eq=False)
class RowSpace:
    """Pi K(e; A = 1) = basis @ template(e), with orthonormal ``basis`` columns.

    QR without rank truncation: neighbouring strip columns are nearly parallel (25 um apart
    under a lobe a millimetre wide), so R is close to singular, but basis @ R reproduces the
    nulled rows to round-off and that is all that is used. Every basis column lies in the
    nulled space, the ones that carry no signal included, so clutter in the data never reaches
    a coordinate. White (M, Q) noise of variance sigma**2 per entry has coordinates that are
    white with the same variance.
    """

    operator: BorderOperator
    basis: np.ndarray            # (M*Q, r) orthonormal, r = min(M*Q, 1 + n_strip)
    R: np.ndarray                # (r, 1 + n_strip)

    @property
    def shape(self) -> tuple:
        return self.operator.shape

    @property
    def dim(self) -> int:
        return int(self.basis.shape[1])

    @cached_property
    def _basis_H(self) -> np.ndarray:
        return self.basis.conj().T

    def coordinates(self, Y: np.ndarray) -> np.ndarray:
        """(r,) coordinates of an (M, Q) matrix: data need no separate nulling, the basis is nulled."""
        Y = np.asarray(Y)
        if Y.shape != self.shape:
            raise ValueError(f"expected an {self.shape} matrix; got {Y.shape}")
        return self._basis_H @ Y.reshape(-1)

    def lift(self, c: np.ndarray) -> np.ndarray:
        """(M, Q) matrix of the coordinates ``c``."""
        return (self.basis @ np.asarray(c)).reshape(self.shape)

    def template(self, e_um: float) -> np.ndarray:
        """(r,) coordinates of Pi K(e; A = 1)."""
        return self.R @ self.operator.weights(e_um)

    def dtemplate(self, e_um: float) -> np.ndarray:
        """(r,) coordinates of Pi dK/de, per um."""
        return self.R @ self.operator.dweights(e_um)

    def d2template(self, e_um: float) -> np.ndarray:
        """(r,) coordinates of Pi d2K/de2."""
        return self.R @ self.operator.d2weights(e_um)


def cell_response(aperture_tx: Aperture, aperture_rx: Aperture, lam: Quantity, focal_depth: Quantity,
                  centre: Quantity, side: Quantity, *, spacing: Quantity = Q_(25.0, "um"),
                  gain_tx: np.ndarray | None = None, gain_rx: np.ndarray | None = None) -> np.ndarray:
    """(M, Q) response of ONE RESOLUTION CELL filled at unit height: a square of ``side`` (the
    measured two-way width w) centred on ``centre`` (x, y) at the focal depth, on the smallest
    cell-centred lattice with a step of at most ``spacing``.

    This is the reference of the per-cell SNR (docs/ASSUMPTIONS.md, answer 8): rho is the
    matched-filter SNR of this cell at the border's step height.
    """
    for name, q in (("lam", lam), ("focal_depth", focal_depth), ("centre", centre), ("side", side), ("spacing", spacing)):
        require_quantity(q, "[length]", name)
    c = np.asarray(centre.to("um").magnitude, dtype=float).reshape(2)
    s = _um(side)
    n = int(np.ceil(s / _um(spacing) - 1e-9))
    off = (np.arange(n) + 0.5) * s / n - s / 2
    pts = np.empty((n * n, 3))
    pts[:, 0] = np.repeat(c[0] + off, n)
    pts[:, 1] = np.tile(c[1] + off, n)
    pts[:, 2] = _um(focal_depth)
    A = _steering(aperture_tx, pts, lam)
    B = A if aperture_rx is aperture_tx else _steering(aperture_rx, pts, lam)
    C = (s / n) ** 2 * (A @ B.T)
    if gain_tx is not None:
        C = np.asarray(gain_tx, dtype=complex)[:, None] * C
    if gain_rx is not None:
        C = C * np.asarray(gain_rx, dtype=complex)[None, :]
    return C
