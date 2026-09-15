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


@pytest.mark.xfail(raises=NotBuiltYet, strict=True, reason="build step 2: operator + fit")
def test_estimator_reaches_crb_within_10_percent():
    from asterism.forward.operator import Operator
    Operator(None, None, None).dK_dx(None)
