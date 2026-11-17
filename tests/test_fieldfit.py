"""calibration/fieldfit.py: the two bases a gain field is written in, and the shrunk fit of a
field to per-pilot gain solves.

The bases are exact statements (a cubic is a cubic spline; a thin screen is a function of where
the ray crosses it). The fit's three contracts are the brief's: five equal noise-free pilots
return one screen; noisy pilots on a flat screen return a field whose error is below the
single-pilot error by about sqrt(P); a thin-screen truth is recovered.
"""

import numpy as np
import pytest

from asterism.calibration.fieldfit import SplineBasis, ThinScreenBasis

EL = np.sort(np.random.default_rng(0).uniform(-12600.0, 12600.0, 24))
X = -13950.0 + 100.0 * np.arange(280)
DEPTH = 40000.0


# ---- the bases ------------------------------------------------------------------------------------

def test_a_spline_basis_holds_every_cubic_and_counts_its_functions():
    b = SplineBasis(-14000.0, 14000.0, 5000.0)
    assert b.n_intervals == 6 and b.n_functions == 9                # 28 mm / 5 mm rounds to six intervals
    D = b.design(X)
    assert D.shape == (280, 9)
    assert np.allclose(D.sum(axis=1), 1.0, atol=1e-12)             # a partition of unity
    u = X / 14000.0
    cubic = 0.3 - 1.2 * u + 0.7 * u**2 + 2.0 * u**3
    coef = np.linalg.lstsq(D, cubic, rcond=None)[0]
    assert np.max(np.abs(D @ coef - cubic)) < 1e-10
    assert SplineBasis(-14000.0, 14000.0, 10000.0).n_functions == 6 and SplineBasis(-14000.0, 14000.0, 500.0).n_functions == 59
    assert SplineBasis(-14000.0, 14000.0, 1e6).n_functions == 4     # one interval at least: a single cubic


def test_a_spline_basis_is_held_constant_beyond_its_ends():
    b = SplineBasis(-10000.0, 10000.0, 4000.0)
    D = b.design(np.array([-10000.0, -12000.0, 10000.0, 15000.0]))
    assert np.array_equal(D[0], D[1]) and np.array_equal(D[2], D[3])
    assert D[0, 0] == pytest.approx(1.0) and D[2, -1] == pytest.approx(1.0)


def test_a_thin_screen_is_read_where_the_ray_crosses_it():
    """The ray from element m at (x_m, 0) to the point (x, D) crosses depth z_s at
    x_m (1 - z_s / D) + x z_s / D: at z_s = 0 that is the element, at z_s = D the point."""
    b = ThinScreenBasis.over(EL, DEPTH, 8000.0, (X[0], X[-1]), 250.0)
    u = b.crossing(X)
    assert u.shape == (24, 280)
    assert np.allclose(u, EL[:, None] * 0.8 + X[None, :] * 0.2)
    assert np.allclose(ThinScreenBasis.over(EL, DEPTH, 0.0, (X[0], X[-1]), 250.0).crossing(X), EL[:, None] * np.ones((1, 280)))
    assert np.allclose(ThinScreenBasis.over(EL, DEPTH, DEPTH, (X[0], X[-1]), 250.0).crossing(X), np.ones((24, 1)) * X[None, :])
    assert b.lo_um == pytest.approx(u.min()) and b.hi_um == pytest.approx(u.max())
    D = b.design(X)
    assert D.shape == (24 * 280, b.n_functions) and 70 <= b.n_functions <= 130      # the brief: 70 to 130 unknowns
    assert np.allclose(np.asarray(D.sum(axis=1)).ravel(), 1.0, atol=1e-12)
    h = lambda v: np.exp(1j * 2e-4 * v) * (1.0 + 0.3 * np.sin(v / 3000.0))            # noqa: E731
    coef = np.linalg.lstsq(D.toarray(), h(u).ravel(), rcond=None)[0]
    assert np.max(np.abs(b.evaluate(coef, X) - h(u))) < 1e-3       # a smooth screen at 250 um knots
    assert b.evaluate(coef, X).shape == (24, 280)


def test_a_thin_screen_basis_says_which_element_and_point_a_row_is():
    b = ThinScreenBasis.over(EL, DEPTH, 8000.0, (X[0], X[-1]), 250.0)
    D = b.design(X[:3]).toarray()
    coef = np.arange(b.n_functions, dtype=float)
    assert np.allclose((D @ coef).reshape(24, 3), b.evaluate(coef, X[:3]))           # row = element * n_points + point
