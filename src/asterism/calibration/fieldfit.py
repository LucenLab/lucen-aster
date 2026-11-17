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
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline

DEGREE = 3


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

    @classmethod
    def over(cls, element_x_um, focal_depth_um: float, screen_depth_um: float, x_range_um, knot_um: float) -> "ThinScreenBasis":
        """The basis that covers every ray from these elements to sources within ``x_range_um``."""
        el = np.asarray(element_x_um, dtype=float).reshape(-1)
        f = float(screen_depth_um) / float(focal_depth_um)
        ends = np.add.outer(el * (1.0 - f), np.asarray(x_range_um, dtype=float).reshape(-1) * f)
        return cls(el, float(focal_depth_um), float(screen_depth_um), float(ends.min()), float(ends.max()), float(knot_um))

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
