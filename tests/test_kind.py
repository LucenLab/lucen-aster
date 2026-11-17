"""Which kind a feature is: decided by the joint likelihood, not by the first evidence map.

Off axis the nulled data are close to single-sideband (the two-way spatial frequencies a
source at -6 mm reaches run from -0.4 to +1.1 cycles/mm, and the null removes |k| <= 0.18), so
an edge template and a blob template differ only by a smooth spectral weighting and a constant
phase that the complex amplitude absorbs: an edge shifted by 40 um matches a 300 um blob to
99 % of its energy. The peel picks a kind by the largest evidence while other sources are
still in the residual, and a source ten times the 1 % margin away flips that choice. One such
seed (scorecard seed 1004) produced every false feature the mixed refit cases still had at
60 and 72 dB: a blob taken for an edge leaves a residue 21 dB under the blob, which the peel
then fits with features that are not there.

With every source in the model the two kinds are 5e4 sigma^2 apart, so the joint refit can
tell them apart. These tests hold that: a wrong kind is corrected, a right kind is kept.
"""

import numpy as np
import pytest

from asterism.estimator import fit
from asterism.estimator.refit import KIND_MARGIN, joint_refit
from asterism.forward.primitives import Blob, Boundary, Centroid, kind_of, position
from asterism.units import Q_
from helpers import W_UM, assemble, make_operator, make_whitener

KINDS = ("centroid", "boundary", "blob")
WIDTHS = {"boundary": Q_(50.0, "um"), "blob": Q_(300.0, "um")}


@pytest.fixture(scope="module")
def op():
    return make_operator(n=64)


@pytest.fixture(scope="module")
def W(op):
    return make_whitener(op)


def scene():
    """The four strongest primitives of scorecard seed 1004: two edges, a centroid, a blob."""
    return [Boundary(Q_(13520.0, "um"), WIDTHS["boundary"], 12.0 + 0j, 0j, 0),
            Boundary(Q_(-14142.0, "um"), WIDTHS["boundary"], 6.0 + 0j, 0j, 1),
            Centroid(Q_(-26138.0, "um"), 3.0 + 0j, 2),
            Blob(Q_(-6184.0, "um"), WIDTHS["blob"], 1.5 + 0j, 3)]


def start(p):
    return fit.Fit(theta=p, position_std=Q_(float("nan"), "um"), loglik=0.0, converged=True, n_evaluations=0)


def noise_ratio(res, Y, W, sigma, n_params):
    return float(np.linalg.norm(res.residual) / (sigma * np.sqrt(Y.size - W.n_clutter_modes - n_params)))


def test_a_blob_started_as_an_edge_is_turned_back_into_a_blob(op, W):
    truth = scene()
    Y, sigma, _, _ = assemble(op, W, truth, 72.0, np.random.default_rng(3))
    wrong = Boundary(Q_(-6224.0, "um"), WIDTHS["boundary"], 6.0 + 0j, 0j, 3)       # what the peel accepted
    fits0 = [start(p) for p in truth[:3]] + [start(wrong)]

    held = joint_refit(Y, fits0, op, W, sigma, W_UM)                               # kinds held: the defect
    assert kind_of(held.fits[3].theta) == "boundary"
    assert noise_ratio(held, Y, W, sigma, 4) > 2.0                                 # a residue well above the noise

    res = joint_refit(Y, fits0, op, W, sigma, W_UM, kinds=KINDS, widths=WIDTHS)
    assert [kind_of(f.theta) for f in res.fits] == ["boundary", "boundary", "centroid", "blob"]
    assert res.kind_swaps and res.kind_swaps[0][:3] == (3, "boundary", "blob")
    assert res.kind_swaps[0][3] > KIND_MARGIN
    assert noise_ratio(res, Y, W, sigma, 4) < 1.05
    for f, p in zip(res.fits, truth):
        err = float((position(f.theta) - position(p)).to("um").magnitude)
        assert abs(err) < 4 * float(f.position_std.to("um").magnitude)


@pytest.mark.parametrize("rho_db", [72.0, 36.0])
def test_right_kinds_are_kept(op, W, rho_db):
    """Starting from the truth, no noise draw talks the refit into another kind: at 72 dB the
    kinds are thousands of sigma^2 apart, at 36 dB the faint ones are closer than the margin
    and the margin keeps what is there."""
    truth = scene()
    for seed in range(6):
        Y, sigma, _, _ = assemble(op, W, truth, rho_db, np.random.default_rng(100 + seed))
        res = joint_refit(Y, [start(p) for p in truth], op, W, sigma, W_UM, kinds=KINDS, widths=WIDTHS)
        assert [kind_of(f.theta) for f in res.fits] == ["boundary", "boundary", "centroid", "blob"], seed
        assert res.kind_swaps == []


def test_without_kinds_the_refit_is_what_it_was(op, W):
    """kinds=None (the default, and the oracle branch) re-selects nothing and reports no swap."""
    truth = scene()
    Y, sigma, _, _ = assemble(op, W, truth, 72.0, np.random.default_rng(3))
    res = joint_refit(Y, [start(p) for p in truth], op, W, sigma, W_UM)
    assert res.kind_swaps == []
    assert noise_ratio(res, Y, W, sigma, 4) < 1.05


def test_the_fit_does_not_leave_the_roi(op, W):
    """A candidate on the last node is fitted inside the ROI: beyond it a blob or an edge is a
    truncated profile, not the model. (Before, the bracket reached 200 um past the edge and the
    peel accepted a blob at -30,047 um.)"""
    lo, hi = float(op.grid[0]), float(op.grid[-1])
    Y, sigma, _, _ = assemble(op, W, [Centroid(Q_(hi + 120.0, "um"), 12.0 + 0j, 0)], 72.0, np.random.default_rng(5))
    r = W.apply(Y)
    from asterism.estimator import detect
    for kind in KINDS:
        cand = detect.Candidate(Q_(hi, "um"), 1.0, kind, WIDTHS.get(kind), True, op.n_nodes - 1)
        f = fit.profile_likelihood(r, cand, op, W, sigma)
        if not f.degenerate:
            assert lo <= float(position(f.theta).to("um").magnitude) <= hi, kind


def test_centroids_first_names_a_blob_a_centroid_until_the_refit_corrects_it(op, W):
    """The redesign probe's staged order (centroids before anything else) is an experimental
    switch. On its own it takes a lone blob for a centroid; with the refit's kind re-selection
    the blob is a blob again. Measured on the scorecard's mixed cases (12 seeds,
    experiments/probes/peel_order_probe.py): without the refit 3.83 levels against 5.58 for
    evidence order at 72 dB; with it the same depth and false features, after 2.7-3.8 kind
    swaps per seed. Evidence order stays the default."""
    from asterism.estimator.peel import PeelConfig, peel

    blob = Blob(Q_(3010.0, "um"), WIDTHS["blob"], 12.0 + 0j, 0)
    Y, sigma, _, _ = assemble(op, W, [blob], 60.0, np.random.default_rng(9))
    grid = Q_(op.grid, "um")
    base = dict(gate_z_db=14.0, ell_max=1, split_guard=False, kinds=KINDS, widths=WIDTHS)
    by_evidence = peel(Y, op, W, grid, sigma, W_UM, PeelConfig(**base))
    staged = peel(Y, op, W, grid, sigma, W_UM, PeelConfig(**base, kind_order="centroid_first"))
    fixed = peel(Y, op, W, grid, sigma, W_UM, PeelConfig(**base, kind_order="centroid_first", refit=True, kind_reselect=True))
    assert kind_of(by_evidence.fits[0].theta) == "blob"
    assert kind_of(staged.fits[0].theta) == "centroid"
    assert kind_of(fixed.fits[0].theta) == "blob" and [s[2:4] for s in fixed.kind_swaps] == [("centroid", "blob")]
    with pytest.raises(ValueError, match="kind_order"):
        peel(Y, op, W, grid, sigma, W_UM, PeelConfig(**base, kind_order="nonsense"))
