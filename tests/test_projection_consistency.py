"""Invariant 3: data and subtracted model are nulled by the same operator (spec 4.2)."""

import numpy as np
import pytest

from asterism import NotBuiltYet
from asterism.estimator.whiten import from_clutter_basis, null_cost_db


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


@pytest.mark.xfail(raises=NotBuiltYet, strict=True, reason="build step 2: one correct peel")
def test_single_source_peel_leaves_a_noise_limited_residual():
    """At high SNR, one peel through the whitener leaves ||r|| within a small factor of ||noise||."""
    from asterism.estimator.whiten import clutter_basis
    clutter_basis(None, None, None)
