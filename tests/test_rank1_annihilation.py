"""Invariant 1 / E.7: a point source is rank-1 to <= 1e-15 through an arbitrary
phase screen with arbitrary element gains. If this fails, the geometry or the
screen model is wrong, not the theory (spec 2.1)."""

import numpy as np
import pytest

from asterism.forward import skull
from asterism.forward.steering import point_source_matrix
from asterism.geometry.array import random_sparse
from asterism.geometry.na import wavelength
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
RANK1_TOL = 1e-15   # spec 6.1


def _aperture(seed, n=128):
    return random_sparse(n, Q_(25.2, "mm"), np.random.default_rng(seed))


def _rank_ratio(Y):
    s = np.linalg.svd(Y, compute_uv=False)
    return s[1] / s[0]


@pytest.mark.parametrize("seed", range(5))
def test_rank1_through_severe_screen(seed):
    rng = np.random.default_rng(100 + seed)
    ap = _aperture(seed)
    Y = point_source_matrix(ap, ap, Q_([137.0, 0.0, 40000.0], "um"), LAM)
    screen = skull.sample_screen(n_patches=3, n_tx=128, n_rx=128, gain_sigma=1.0, rng=rng)
    for patch in range(3):
        assert _rank_ratio(skull.apply(screen, Y, patch)) < RANK1_TOL


@pytest.mark.parametrize("point_um", [[0.0, 0.0, 40000.0], [8000.0, 0.0, 40000.0], [-3000.0, 0.0, 15000.0]])
def test_rank1_is_exact_off_axis_and_at_depth(point_um):
    Y = point_source_matrix(_aperture(0), _aperture(1), Q_(point_um, "um"), LAM)
    assert _rank_ratio(Y) < RANK1_TOL


def test_two_sources_are_not_rank1():
    """The invariant is not vacuous: a second source is visible in the spectrum."""
    ap = _aperture(2)
    Y = point_source_matrix(ap, ap, Q_([0.0, 0.0, 40000.0], "um"), LAM)
    Y = Y + 0.3 * point_source_matrix(ap, ap, Q_([5000.0, 0.0, 40000.0], "um"), LAM)
    assert _rank_ratio(Y) > 1e-3
