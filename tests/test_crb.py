"""Invariant 5 (CRB attainment) and the C.3.1 parity claim, tested at the bound."""

import numpy as np
import pytest
from scipy.special import erf

from asterism import NotBuiltYet
from asterism.metrics.crb import boundary_precision_appendix, centroid_precision_appendix, crb_position_std
from asterism.units import Q_

X = np.linspace(-5.0, 5.0, 801)
GAUSS = np.exp(-X**2 / 2)           # dp/dx0 for an erf edge: EVEN


def test_odd_nuisance_leaves_the_bound_untouched():
    """dp/dsigma ~ x*gauss and dp/dA ~ erf are odd: projecting them out costs 0.00 dB (C.3.1)."""
    nuisance = np.stack([X * GAUSS, erf(X / np.sqrt(2))], axis=1)
    free = crb_position_std(GAUSS, sigma=0.1)
    with_nuis = crb_position_std(GAUSS, sigma=0.1, nuisance_basis=nuisance)
    assert with_nuis.magnitude == pytest.approx(free.magnitude, rel=1e-10)


def test_dc_term_does_couple():
    """dp/dB = 1 is even; the appendix says it couples and is removed by the high-pass. It does."""
    free = crb_position_std(GAUSS, sigma=0.1)
    with_dc = crb_position_std(GAUSS, sigma=0.1, nuisance_basis=np.ones((X.size, 1)))
    assert with_dc.magnitude > free.magnitude * 1.05


def test_bound_scales_as_sigma():
    a, b = crb_position_std(GAUSS, sigma=0.1), crb_position_std(GAUSS, sigma=0.2)
    assert b.magnitude == pytest.approx(2 * a.magnitude)


def test_appendix_closed_forms_reproduce_c4_with_their_constants():
    """Cross-check only: these constants were chosen to hit C.4, not derived."""
    w = Q_(654.0, "um")
    assert centroid_precision_appendix(w, 48.3).magnitude == pytest.approx(1.57, rel=0.02)
    assert boundary_precision_appendix(w, 48.3, Q_(10.0, "mm")).magnitude == pytest.approx(0.32, rel=0.03)


def test_estimator_reaches_crb_within_10_percent():
    """Invariant 5: a single on-axis centroid at 60 dB through a screen, 200 seeds. The rms
    position error is within 10 % of the concentrated CRB and the bias is within 3 SE."""
    from asterism.forward.primitives import Centroid
    from helpers import assemble, make_operator, make_whitener, one_fit
    op = make_operator()
    W = make_whitener(op)
    theta = Centroid(Q_(1234.5, "um"), 12.0 * np.exp(0.7j), 0)
    errs, crbs = [], []
    for s in range(200):
        Y, sigma, _, _ = assemble(op, W, [theta], 60.0, np.random.default_rng(1000 + s))
        _, _, f = one_fit(op, W, Y, sigma)
        errs.append(f.theta.x.magnitude - 1234.5)
        crbs.append(f.position_std.magnitude)
    errs = np.asarray(errs)
    ratio = np.sqrt(np.mean(errs**2)) / np.mean(crbs)
    assert ratio <= 1.10, f"rms/CRB = {ratio:.3f}"
    assert abs(errs.mean()) < 3 * errs.std() / np.sqrt(errs.size)
