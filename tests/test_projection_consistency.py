"""Invariant 3: data and subtracted model are nulled by the same operator (spec 4.2)."""

import numpy as np
import pytest

from asterism.estimator.whiten import from_clutter_basis, null_cost_db
from asterism.units import Q_


def _whitener(seed, shape=(16, 16), n_clutter=5):
    rng = np.random.default_rng(seed)
    n = shape[0] * shape[1]
    basis = rng.normal(size=(n, n_clutter)) + 1j * rng.normal(size=(n, n_clutter))
    return from_clutter_basis(basis, shape, n_signal_modes=n), rng


def test_apply_and_apply_model_are_the_same_projector():
    W, rng = _whitener(0)
    A = rng.normal(size=W.shape) + 1j * rng.normal(size=W.shape)
    assert np.array_equal(W.apply(A), W.apply_model(A))            # bitwise, by construction


def test_projector_is_idempotent_and_nulls_the_basis():
    W, rng = _whitener(1)
    A = rng.normal(size=W.shape) + 1j * rng.normal(size=W.shape)
    once, twice = W.apply(A), W.apply(W.apply(A))
    assert np.allclose(once, twice, atol=1e-12)
    for j in range(W.n_clutter_modes):
        assert np.linalg.norm(W.apply(W.basis[:, j].reshape(W.shape))) < 1e-12


@pytest.mark.parametrize("nc,ns,cost", [(41, 765, 0.238), (407, 60821, 0.029), (2036, 304106, 0.029)])
def test_null_cost_reproduces_appendix_d1_table(nc, ns, cost):
    assert null_cost_db(nc, ns) == pytest.approx(cost, abs=0.002)


def test_single_source_peel_leaves_a_noise_limited_residual():
    """spec 4.2: at 66 dB through a screen, one peel leaves ||r|| within 10 % of the nulled
    noise norm -- and subtracting the UN-nulled model from the nulled data leaves the
    source's clutter-span component behind, orders of magnitude above the noise."""
    from asterism.forward.primitives import Centroid
    from helpers import assemble, make_operator, make_whitener, one_fit
    op = make_operator()
    W = make_whitener(op)
    Y, sigma, noise, _ = assemble(op, W, [Centroid(Q_(1234.5, "um"), 12.0 * np.exp(0.7j), 0)], 66.0,
                                  np.random.default_rng(1))
    r, _, f = one_fit(op, W, Y, sigma)
    n_null = np.linalg.norm(W.apply(noise))
    good = np.linalg.norm(r - W.apply_model(op.K(f.theta))) / n_null
    bad = np.linalg.norm(r - op.K(f.theta)) / n_null
    assert 0.9 < good < 1.1
    assert bad > 10.0
