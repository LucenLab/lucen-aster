"""A gain field that varies across the region of interest: the bases it is written in.

One complex gain per element holds over 0.2 to 0.3 mm behind a rough skull (E13). A screen that
varies with the source position, g_m(x), is the next model, and it can be written two ways:

``SplineBasis``      every element has its own smooth function of x: g_m(x) = sum_k c_mk b_k(x),
                     cubic B-splines on equal knot intervals. M times (intervals + 3) unknowns.
                     It assumes nothing about the skull beyond smoothness in x.
``ThinScreenBasis``  the skull is a thin screen at depth z_s: a ray from element m at (x_m, 0) to
                     the source at (x, D) crosses it at u = x_m (1 - z_s / D) + x z_s / D, and the
                     gain is what the screen does there, g_m(x) = h(u), h a cubic B-spline in u.
                     One function for all elements: about a hundred unknowns at 250 um knots, not
                     M times anything. It assumes the aberration is local to the screen (no
                     dependence on the angle of the ray), which a thick plate does not obey.

Both are used twice: E20 fits them to the full transfer table of a wave-simulated skull (what a
model CAN represent), and :func:`fit_field` fits them to a handful of pilot solves (what a
calibration can deliver).

The fit to pilots. Each pilot gives one gain per element where it sits, with its own noise.
Joining the pilots by interpolation makes that noise a position-dependent error of the field:
on a flat screen five interpolated pilots were WORSE than one (E10: the estimated screen varied
by 2 to 3e-2 from patch to patch and nothing peeled). :func:`fit_field` does not interpolate.
It writes the field as the one screen the pilots average to, times a variation,

    g_m(x) = ref_m(x) b_m (1 + d_m(x)),

and solves the variation d in the basis by the shrunk least squares of the self-calibration
(``selfcal.shrunk_solve``): along each singular direction of the design the coefficient is kept
in proportion to how far it stands above what the basis cannot explain. Pilots that agree to
within their noise give d = 0, the average screen and its sqrt(P) gain; a field that really
varies is fitted where the pilots determine it and left at the average where they do not. The
basis must have fewer functions than there are pilots to compare (a spline basis with as many
functions as pilots is refused): what the basis cannot explain is the only measure of the noise.

``ref`` is an optional known field (the nominal plate of a skull) that is divided out of the
pilots and multiplied back.

The thin screen is one function for both sides and all elements: g_m(x) = ref_m(x) h(u), with
h = h_mean (1 + d(u)) and d shrunk. A screen per element cannot be written that way (a flat
random screen is a thin screen at depth zero only), so ``ThinScreenBasis.per_element`` puts a
screen b_m per element and side beside it, g = ref b_m (1 + d(u)), b and d solved in turn.
That form has a blind direction the pilots cannot settle: with pilots equally spaced, a
component of the screen whose period is the pilot spacing projected onto the screen can sit in
b or in d alike, and the two disagree between the pilots (measured in the first version of the
test below: a thin-screen truth was missed by 9e-2 between pilots when b took it). Use it where
the elements really have screens of their own.

Each pilot's solve has its own gauge (c g_tx, g_rx / c). The pilots are brought to one gauge by
scaling each one's transmit gains onto the central pilot's in least squares; for the bare thin
screen, whose two sides are one function, each pilot is then put in the gauge in which its two
sides agree. A gauge left between two pilots is opposite on the two sides and cancels in every
model matrix to first order; it is not a field.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline

from ..forward.transfer import TransferField
from .selfcal import shrunk_solve

DEGREE = 3
THIN_SCREEN_ROUNDS = 3        # screen per element and variation along the thin screen, solved in turn


def _knots(lo: float, hi: float, spacing: float) -> np.ndarray:
    """Clamped cubic knot vector on [lo, hi] with equal intervals of about ``spacing`` (one at least)."""
    if not hi > lo or not spacing > 0:
        raise ValueError("a spline basis needs hi > lo and a positive knot spacing")
    n = max(1, int(round((hi - lo) / spacing)))
    return np.concatenate([[lo] * DEGREE, np.linspace(lo, hi, n + 1), [hi] * DEGREE])


def _design(u: np.ndarray, knots: np.ndarray) -> sp.csr_matrix:
    """(len(u), n) values of the B-splines at ``u``; beyond the ends the basis is held at its end
    value (a field is not extrapolated as a cubic)."""
    u = np.clip(np.asarray(u, dtype=float).reshape(-1), knots[0], knots[-1])
    return sp.csr_matrix(BSpline.design_matrix(u, knots, DEGREE))


@dataclass(frozen=True)
class SplineBasis:
    """Cubic B-splines in the lateral source position, the same set for every element."""

    lo_um: float
    hi_um: float
    knot_um: float

    @property
    def knots(self) -> np.ndarray:
        return _knots(self.lo_um, self.hi_um, self.knot_um)

    @property
    def n_intervals(self) -> int:
        return int(self.knots.size - 2 * DEGREE - 1)

    @property
    def n_functions(self) -> int:
        return self.n_intervals + DEGREE

    def design(self, x_um) -> np.ndarray:
        """(N, n_functions) dense: b_k(x_j)."""
        return _design(x_um, self.knots).toarray()


@dataclass(frozen=True)
class ThinScreenBasis:
    """One thin screen at ``screen_depth_um`` between elements on z = 0 and sources at
    ``focal_depth_um``: the gain of element m for a source at x is h(u_m(x)) (module docstring)."""

    element_x_um: np.ndarray
    focal_depth_um: float
    screen_depth_um: float
    lo_um: float                 # the stretch of the screen the basis covers
    hi_um: float
    knot_um: float
    per_element: bool = False    # fit_field only: a screen per element and side beside the thin one (module docstring)

    @classmethod
    def over(cls, element_x_um, focal_depth_um: float, screen_depth_um: float, x_range_um, knot_um: float,
             per_element: bool = False) -> "ThinScreenBasis":
        """The basis that covers every ray from these elements to sources within ``x_range_um``."""
        el = np.asarray(element_x_um, dtype=float).reshape(-1)
        f = float(screen_depth_um) / float(focal_depth_um)
        ends = np.add.outer(el * (1.0 - f), np.asarray(x_range_um, dtype=float).reshape(-1) * f)
        return cls(el, float(focal_depth_um), float(screen_depth_um), float(ends.min()), float(ends.max()), float(knot_um),
                   bool(per_element))

    @property
    def knots(self) -> np.ndarray:
        return _knots(self.lo_um, self.hi_um, self.knot_um)

    @property
    def n_functions(self) -> int:
        return int(self.knots.size - DEGREE - 1)

    def crossing(self, x_um) -> np.ndarray:
        """(M, N) where the ray from each element to each source position crosses the screen."""
        f = self.screen_depth_um / self.focal_depth_um
        return np.add.outer(self.element_x_um * (1.0 - f), np.asarray(x_um, dtype=float).reshape(-1) * f)

    def design(self, x_um) -> sp.csr_matrix:
        """(M N, n_functions) sparse: row m * N + j holds the B-splines at u_m(x_j)."""
        return _design(self.crossing(x_um).reshape(-1), self.knots)

    def evaluate(self, coefficients: np.ndarray, x_um) -> np.ndarray:
        """(M, N) the screen with these B-spline coefficients, as each element sees each source."""
        n = np.asarray(x_um).size
        return np.asarray(self.design(x_um) @ np.asarray(coefficients)).reshape(self.element_x_um.size, n)


@dataclass(frozen=True)
class FieldFit:
    field: TransferField        # the fitted field on the nodes it was asked for
    base_tx: np.ndarray         # (M,) the one screen the pilots average to (reference divided out)
    base_rx: np.ndarray         # (Q,)
    coefficients: np.ndarray    # the shrunk coefficients of the variation
    eps: float                  # the scale of the variation the pilots show beyond their noise; 0: one screen
    residual_rel: float         # rms of the pilots' relative deviations from the fitted field
    n_unknowns: int             # screens and basis coefficients
    gauge: np.ndarray           # (P,) the factor each pilot's transmit gains were scaled by


def _gains(solves) -> tuple:
    """((P, M), (P, Q)) from GainSolve objects or (g_tx, g_rx) pairs."""
    pairs = [(s.g_tx, s.g_rx) if hasattr(s, "g_tx") else s for s in solves]
    return (np.stack([np.asarray(a, dtype=complex) for a, _ in pairs]),
            np.stack([np.asarray(b, dtype=complex) for _, b in pairs]))


def fit_field(solves, positions_um, basis, *, nodes_um, reference=None) -> FieldFit:
    """A gain field from per-pilot gain solves: the screen the pilots average to, times a
    variation in ``basis`` solved by shrunk least squares (module docstring).

    ``solves``: one ``calibration.solve.GainSolve`` (or (g_tx, g_rx)) per pilot;
    ``positions_um``: where each pilot sits; ``nodes_um``: where the field is tabulated (the
    operator's nodes); ``reference``: a GainField known beforehand, divided out and put back.
    Returns a :class:`FieldFit` whose ``field`` goes into ``Operator.with_gains``."""
    x_p = np.asarray(positions_um, dtype=float).reshape(-1)
    nodes = np.asarray(nodes_um, dtype=float).reshape(-1)
    g_tx, g_rx = _gains(solves)
    P, M = g_tx.shape
    Q = g_rx.shape[1]
    if P != x_p.size or P < 2:
        raise ValueError("fit_field: one position per pilot solve, and two pilots at least")
    ref_tx = ref_rx = None
    if reference is not None:
        r_tx, r_rx = reference.on_grid(x_p)                     # (M, P), (Q, P)
        g_tx, g_rx = g_tx / r_tx.T, g_rx / r_rx.T
        ref_tx, ref_rx = reference.on_grid(nodes)

    # one gauge for all pilots: each pilot's transmit gains onto the central pilot's
    p0 = int(np.argmin(np.abs(x_p - x_p.mean())))
    gauge = np.array([np.vdot(g_tx[p], g_tx[p0]) / np.vdot(g_tx[p], g_tx[p]) for p in range(P)])
    g_tx, g_rx = g_tx * gauge[:, None], g_rx / gauge[:, None]
    b_tx, b_rx = g_tx.mean(axis=0), g_rx.mean(axis=0)

    if isinstance(basis, SplineBasis):
        # per element and side: the pilots' deviations from their mean, in the directions orthogonal
        # to "no variation", against the basis centred on the pilots
        phi = basis.design(x_p)                                  # (P, K)
        if phi.shape[1] >= P:
            raise ValueError(f"fit_field: {phi.shape[1]} spline functions for {P} pilots would interpolate them; "
                             "the basis must leave something it cannot explain")
        centre = phi.mean(axis=0)
        comp = np.linalg.svd(np.eye(P) - 1.0 / P)[0][:, :P - 1]  # (P, P - 1): orthonormal, orthogonal to the constant
        D1 = comp.T @ (phi - centre)
        y = np.concatenate([g_tx / b_tx - 1.0, g_rx / b_rx - 1.0], axis=1)        # (P, M + Q)
        e, eps = shrunk_solve(np.kron(np.eye(M + Q), D1), (comp.T @ y).T.reshape(-1))
        E = e.reshape(M + Q, phi.shape[1])
        fitted = (phi - centre) @ E.T                             # (P, M + Q)
        resid = float(np.sqrt(np.mean(np.abs(y - fitted) ** 2)))
        dev = E @ (basis.design(nodes) - centre).T                # (M + Q, N)
        d_tx, d_rx = dev[:M], dev[M:]
        n_unknowns = (M + Q) * phi.shape[1]
    elif isinstance(basis, ThinScreenBasis):
        if M != Q or basis.element_x_um.size != M:
            raise ValueError("fit_field: a thin screen is one function for both sides of one aperture")
        B = np.asarray(basis.design(x_p).todense())                # (M P, n), row m * P + p
        D = np.vstack([B, B])
        if basis.per_element:
            e, eps, d = np.zeros(B.shape[1], dtype=complex), 0.0, np.zeros((M, P), dtype=complex)
            for _ in range(THIN_SCREEN_ROUNDS):
                b_tx, b_rx = (g_tx.T / (1.0 + d)).mean(axis=1), (g_rx.T / (1.0 + d)).mean(axis=1)
                y = np.concatenate([(g_tx.T / b_tx[:, None] - 1.0).reshape(-1), (g_rx.T / b_rx[:, None] - 1.0).reshape(-1)])
                e, eps = shrunk_solve(D, y)
                d = (B @ e).reshape(M, P)
            n_unknowns = M + Q + B.shape[1]
        else:
            # one function and nothing else: each pilot in the gauge in which its two sides agree
            # (c g_tx = g_rx / c), the sign of c by continuity with the pilot next to it
            done: list = []
            for p in sorted(range(P), key=lambda q: abs(x_p[q] - x_p[p0])):
                c = np.sqrt(np.vdot(g_tx[p], g_rx[p]) / np.vdot(g_tx[p], g_tx[p]))
                if done:
                    near = min(done, key=lambda q: abs(x_p[q] - x_p[p]))
                    if np.real(np.vdot(g_tx[near], c * g_tx[p])) < 0:
                        c = -c
                g_tx[p], g_rx[p], gauge[p] = g_tx[p] * c, g_rx[p] / c, gauge[p] * c
                done.append(p)
            mean = complex(np.mean(np.concatenate([g_tx, g_rx])))
            y = np.concatenate([(g_tx.T / mean - 1.0).reshape(-1), (g_rx.T / mean - 1.0).reshape(-1)])
            e, eps = shrunk_solve(D, y)
            b_tx = b_rx = np.full(M, mean)
            n_unknowns = 1 + B.shape[1]
        resid = float(np.sqrt(np.mean(np.abs(y - D @ e) ** 2)))
        d_tx = d_rx = basis.evaluate(e, nodes)
    else:
        raise TypeError(f"fit_field: basis must be a SplineBasis or a ThinScreenBasis, got {type(basis).__name__}")

    t_tx, t_rx = b_tx[:, None] * (1.0 + d_tx), b_rx[:, None] * (1.0 + d_rx)
    if reference is not None:
        t_tx, t_rx = t_tx * ref_tx, t_rx * ref_rx
    return FieldFit(field=TransferField.from_table(nodes, t_tx, t_rx), base_tx=b_tx, base_rx=b_rx, coefficients=e,
                    eps=float(eps), residual_rel=resid, n_unknowns=int(n_unknowns), gauge=gauge)
