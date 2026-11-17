"""Estimator contracts: what the fit, the joint refit and the peel must return when the data
ARE the model. One noise draw at 72 dB (errors within a few CRB) or none at all (exact).

These are the tests that were missing before 0.3.0. Every one of them that involves an edge or
a blob fails on the 0.2.0 fit, whose bounded search maximised |<t, r>|^2 / ||t||^2 with the
width direction projected out of t: an objective that peaks 200-300 um from a lone blob or
edge. See the fit.py module docstring.
"""

import numpy as np
import pytest

from asterism.estimator import detect, fit
from asterism.estimator.peel import PeelConfig, peel
from asterism.estimator.refit import joint_refit
from asterism.forward.primitives import Blob, Boundary, Centroid, amplitude, position
from asterism.metrics.depth import ell_realised
from asterism.units import Q_
from helpers import W_UM, assemble, make_operator, make_whitener

WIDTH_UM = {"centroid": None, "blob": 300.0, "boundary": 50.0}
CASES = [("centroid", "none"), ("blob", "none"), ("blob", "subspace"), ("boundary", "none"), ("boundary", "subspace")]
X_ON, X_OFF = 3010.0, -21337.0          # off-node; near the axis and two thirds of the way to the ROI edge


@pytest.fixture(scope="module")
def op():
    return make_operator(n=64)


@pytest.fixture(scope="module")
def W(op):
    return make_whitener(op)


@pytest.fixture(scope="module")
def small():
    """A 32-element operator for the Monte-Carlo tests (a fit costs a few tens of ms)."""
    o = make_operator(n=32)
    return o, make_whitener(o)


def prim(kind: str, x_um: float, A: complex = 12.0 + 0j, level: int = 0, width_um: float | None = None):
    if kind == "centroid":
        return Centroid(Q_(x_um, "um"), A, level)
    width = Q_(width_um if width_um is not None else WIDTH_UM[kind], "um")
    return Blob(Q_(x_um, "um"), width, A, level) if kind == "blob" else Boundary(Q_(x_um, "um"), width, A, 0j, level)


def candidate(op, kind: str, x_um: float) -> detect.Candidate:
    """A candidate at the grid node nearest ``x_um``, as the detector would hand it to the fit."""
    j = int(np.argmin(np.abs(op.grid - x_um)))
    width = None if kind == "centroid" else Q_(WIDTH_UM[kind], "um")
    return detect.Candidate(Q_(op.grid[j], "um"), 1.0, kind, width, True, j)


def x_of(f) -> float:
    return float(position(f.theta).to("um").magnitude)


def crb_of(f) -> float:
    return float(f.position_std.to("um").magnitude)


# ---- the search objective -----------------------------------------------------------------

@pytest.mark.parametrize("kind,mode", CASES)
def test_the_search_objective_peaks_at_the_truth(op, W, kind, mode):
    """The contract the 0.2.0 fit broke: scanned over +-400 um around a lone primitive, the
    objective the bounded search maximises is largest at the truth, not a bracket away."""
    Y, _, _, _ = assemble(op, W, [prim(kind, X_ON)], 72.0, np.random.default_rng(1))
    r = W.apply(Y).reshape(-1)
    model = fit._Model(kind, None if kind == "centroid" else Q_(WIDTH_UM[kind], "um"), op, W, mode)
    offsets = np.arange(-400.0, 401.0, 50.0)
    J = np.array([fit.objective(model, r, X_ON + d) for d in offsets])
    assert offsets[int(np.argmax(J))] == 0.0
    assert np.all(np.diff(J[: offsets.size // 2 + 1]) > 0) and np.all(np.diff(J[offsets.size // 2:]) < 0)     # one peak


def test_an_unknown_width_mode_is_refused(op, W):
    with pytest.raises(ValueError, match="width_nuisance"):
        fit._Model("blob", Q_(300.0, "um"), op, W, "projected")


# ---- one primitive ------------------------------------------------------------------------

@pytest.mark.parametrize("kind,mode", CASES)
@pytest.mark.parametrize("x0", [X_ON, X_OFF])
def test_a_lone_primitive_is_fitted_from_every_start_in_the_bracket(op, W, kind, mode, x0):
    """Whichever node within +-2 dx the detector hands over, the fit lands on the same position,
    within a few CRB of the truth, and reports convergence."""
    Y, sigma, _, _ = assemble(op, W, [prim(kind, x0)], 72.0, np.random.default_rng(1))
    r = W.apply(Y)
    fits = [fit.profile_likelihood(r, candidate(op, kind, x0 + off), op, W, sigma, width_nuisance=mode)
            for off in (-100.0, -50.0, 0.0, 50.0, 100.0)]
    xs = np.array([x_of(f) for f in fits])
    assert np.ptp(xs) < 1e-3
    assert all(f.converged and f.score < 1e-6 for f in fits)
    assert abs(xs[0] - x0) < 4 * crb_of(fits[0])
    assert abs(amplitude(fits[0].theta)) == pytest.approx(12.0, rel=2e-3)


@pytest.mark.parametrize("kind,mode", CASES)
def test_noise_free_data_are_fitted_exactly(op, W, kind, mode):
    p = prim(kind, X_ON, A=7.0 * np.exp(0.4j))
    r = W.apply(op.K(p))
    f = fit.profile_likelihood(r, candidate(op, kind, X_ON + 50.0), op, W, 1.0, width_nuisance=mode)
    assert abs(x_of(f) - X_ON) < 1e-3
    assert amplitude(f.theta) == pytest.approx(7.0 * np.exp(0.4j), rel=1e-6)
    residual = r - fit.nulled_model(f, op, W)
    assert np.linalg.norm(residual) < 1e-6 * np.linalg.norm(r)            # the subtraction leaves nothing
    if mode == "subspace":
        width_part = f.width_coeff * W.apply_model(op.dK_dwidth(op.unit_amplitude(f.theta)))
        assert np.linalg.norm(width_part) < 1e-6 * np.linalg.norm(r)      # the true width needs no correction
    else:
        assert f.width_coeff == 0


# ---- several primitives -------------------------------------------------------------------

def mixed_scene():
    """Centroid, edge and blob, 12 / 6 / 3 nm, well separated: a three-level mixed ladder."""
    return [prim("centroid", -12000.0, 12.0 * np.exp(0.3j), 0),
            prim("boundary", X_ON, 6.0 * np.exp(0.7j), 1),
            prim("blob", 15020.0, 3.0 * np.exp(-1.1j), 2)]


@pytest.mark.parametrize("mode", ["none", "subspace"])
def test_a_mixed_ladder_is_located_from_an_oracle_start(op, W, mode):
    """The E5 oracle branch in small: joint refit from the true primitives stays on them."""
    prims = mixed_scene()
    Y, sigma, _, _ = assemble(op, W, prims, 72.0, np.random.default_rng(3))
    fits0 = [fit.Fit(theta=p, position_std=Q_(float("nan"), "um"), loglik=0.0, converged=True, n_evaluations=0) for p in prims]
    res = joint_refit(Y, fits0, op, W, sigma, W_UM, grid=Q_(op.grid, "um"), width_nuisance=mode)
    for f, p in zip(res.fits, prims):
        assert abs(x_of(f) - float(position(p).to("um").magnitude)) < 5 * crb_of(f)
        assert abs(amplitude(f.theta)) == pytest.approx(abs(amplitude(p)), rel=0.02)
    assert np.linalg.norm(res.residual) == pytest.approx(sigma * np.sqrt(W.shape[0] * W.shape[1] - W.n_clutter_modes), rel=0.05)


@pytest.mark.parametrize("mode", ["none", "subspace"])
def test_the_peel_recovers_a_mixed_three_level_ladder(op, W, mode):
    prims = mixed_scene()
    Y, sigma, _, _ = assemble(op, W, prims, 72.0, np.random.default_rng(3))
    cfg = PeelConfig(gate_z_db=14.0, ell_max=8, refit=True, split_guard=True, on_reject="suppress", width_nuisance=mode)
    tr = peel(Y, op, W, Q_(op.grid, "um"), sigma, W_UM, cfg)
    truth = Q_([float(position(p).to("um").magnitude) for p in prims], "um")
    assert ell_realised(tr.positions(), truth, W_UM) == 3
    assert tr.ell == 3 and tr.stop_reason == "gate"                      # and nothing else is peeled
    assert sorted(type(f.theta).__name__ for f in tr.fits) == ["Blob", "Boundary", "Centroid"]


def test_profiling_the_clutter_jointly_is_the_pre_null(op, W):
    """min over (c, a) of ||Y - B c - sum a_i K_i|| and min over a of ||P(Y - sum a_i K_i)||,
    P = I - B B^H, are the same problem (Frisch-Waugh-Lovell): same amplitudes, same residual.
    A "joint model with clutter as a nuisance" is therefore not a different estimator."""
    prims = mixed_scene()[:2]
    Y, _, _, _ = assemble(op, W, prims, 60.0, np.random.default_rng(5))
    y = Y.reshape(-1)
    K = np.stack([op.K(op.unit_amplitude(p)).reshape(-1) for p in prims], axis=1)
    B = W.basis
    joint, *_ = np.linalg.lstsq(np.concatenate([B, K], axis=1), y, rcond=None)
    PK = np.stack([W.apply_model(K[:, i].reshape(W.shape)).reshape(-1) for i in range(K.shape[1])], axis=1)
    Py = W.apply(Y).reshape(-1)
    nulled, *_ = np.linalg.lstsq(PK, Py, rcond=None)
    assert np.allclose(joint[B.shape[1]:], nulled, rtol=1e-8, atol=0)
    r_joint = y - np.concatenate([B, K], axis=1) @ joint
    assert np.linalg.norm(r_joint) == pytest.approx(np.linalg.norm(Py - PK @ nulled), rel=1e-8)
    assert np.allclose(nulled, [amplitude(p) for p in prims], rtol=0.05)           # and both are right


# ---- CRB attainment and the cost of not knowing the width ------------------------------------

@pytest.mark.parametrize("kind,mode", [c for c in CASES if c[0] != "centroid"])
def test_edges_and_blobs_attain_their_crb(small, kind, mode):
    """Invariant 5 for the kinds test_crb.py does not cover: 24 noise draws of a lone primitive
    at 60 dB, RMS error over the fit's own CRB. (24 draws: the ratio is known to about 15 %.)"""
    o, Wo = small
    err, crb = [], []
    for seed in range(24):
        Y, sigma, _, _ = assemble(o, Wo, [prim(kind, X_ON)], 60.0, np.random.default_rng(200 + seed))
        f = fit.profile_likelihood(Wo.apply(Y), candidate(o, kind, X_ON), o, Wo, sigma, width_nuisance=mode)
        err.append(x_of(f) - X_ON)
        crb.append(crb_of(f))
    ratio = float(np.sqrt(np.mean(np.square(err))) / np.sqrt(np.mean(np.square(crb))))
    assert 0.6 < ratio < 1.45


def _mismatch_rms(op, W, kind, true_width, mode, n=6):
    err, crb = [], []
    for seed in range(n):
        Y, sigma, _, _ = assemble(op, W, [prim(kind, X_ON, width_um=true_width)], 72.0, np.random.default_rng(100 + seed))
        f = fit.profile_likelihood(W.apply(Y), candidate(op, kind, X_ON), op, W, sigma, width_nuisance=mode)
        err.append(x_of(f) - X_ON)
        crb.append(crb_of(f))
    return float(np.sqrt(np.mean(np.square(err)))), float(np.mean(crb))


def test_an_edge_of_unknown_width_is_located_at_its_crb_in_subspace_mode(op, W):
    """C.3.1 for an edge, measured: fitted with a 50 um template, an edge twice as broad is
    located within 3 CRB when the width direction is a free nuisance, and is biased by more
    than 10 CRB when the width is held at the wrong value."""
    rms_sub, crb_sub = _mismatch_rms(op, W, "boundary", 100.0, "subspace")
    rms_none, crb_none = _mismatch_rms(op, W, "boundary", 100.0, "none")
    assert rms_sub < 3 * crb_sub
    assert rms_none > 10 * crb_none


def test_a_blob_of_unknown_width_is_only_partly_protected(op, W):
    """A blob is not an edge and parity does not cover it: at 1.5 times the template width the
    subspace mode cuts the position bias several-fold but leaves it far above the CRB. Recorded
    so that nobody reads the edge result as a statement about blobs."""
    rms_sub, crb_sub = _mismatch_rms(op, W, "blob", 450.0, "subspace")
    rms_none, _ = _mismatch_rms(op, W, "blob", 450.0, "none")
    assert rms_sub < rms_none / 2
    assert rms_sub > 10 * crb_sub
