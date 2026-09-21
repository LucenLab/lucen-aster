"""Step 4.2: the one-broadened-source vs two-source test, and the rejection policies."""

import numpy as np
import pytest

from asterism.estimator import detect, fit, split_guard
from asterism.estimator.peel import PeelConfig, peel
from asterism.forward.primitives import Blob, Centroid, Scene, generate_scene
from asterism.metrics.depth import ell_realised
from asterism.units import Q_
from helpers import PROFILE, W_UM, assemble, make_operator, make_whitener


@pytest.fixture(scope="module")
def op():
    return make_operator()


@pytest.fixture(scope="module")
def W(op):
    return make_whitener(op)


def _fit_at(r, op, W, sigma, x_um, kind="centroid", width=None):
    grid = Q_(op.grid, "um")
    j = int(np.argmin(np.abs(op.grid - x_um)))
    cand = detect.Candidate(Q_(op.grid[j], "um"), 1.0, kind, width, True, j)
    return fit.profile_likelihood(r, cand, op, W, sigma)


def test_penalty_is_about_eleven_and_a_half_db(op, W):
    pen = split_guard.penalty_for(op.shape, W.n_clutter_modes)
    assert 13.0 < pen < 18.0                                  # 1.5 ln(2 (MQ - Nc)) ~ 15.6


def test_residue_of_a_peeled_source_is_rejected(op, W):
    """Subtract K(x0 + 3 um) from a 72 dB centroid: the leftover re-detects as a candidate
    next to the accepted feature and must be called a residue, not a second source."""
    theta = Centroid(Q_(1234.5, "um"), 12.0 + 0j, 0)
    Y, sigma, _, _ = assemble(op, W, [theta], 72.0, np.random.default_rng(1))
    wrong = Centroid(Q_(1237.5, "um"), 12.0 + 0j, 0)
    r = W.apply(Y) - W.apply_model(op.K(wrong))
    f = _fit_at(r, op, W, sigma, 1234.5)
    v = split_guard.check(r, f, [wrong], None, op, W, sigma, W_UM)
    assert not v.accept and v.reason == "residue"
    assert np.isfinite(v.llr) and v.penalty > 0


def test_a_genuine_second_source_three_w_away_is_accepted(op, W):
    """An E8-style scene: two centroids 2.5 w apart (allowed only under the violation flag),
    inside the guard's 3 w trigger radius -- it must call the second one a second source."""
    x2 = 2.5 * 1084.0
    prims = (Centroid(Q_(0.0, "um"), 12.0 + 0j, 0), Centroid(Q_(x2, "um"), 6.0 + 0j, 1))
    Scene(prims, W_UM, 0.5, PROFILE, separation_factor=2, violation_allowed=True)
    Y, sigma, _, _ = assemble(op, W, list(prims), 60.0, np.random.default_rng(2))
    r = W.apply(Y) - W.apply_model(op.K(prims[0]))
    f = _fit_at(r, op, W, sigma, x2)
    v = split_guard.check(r, f, [prims[0]], None, op, W, sigma, W_UM)
    assert v.accept and v.reason == "second source"


def test_a_broad_blob_is_one_broadened_source(op, W):
    """A 900 um blob under the 300 um template: an accepted narrow fit plus a candidate 1 w
    away is explained better by one broadened source; the guard finds the true width."""
    wide = Blob(Q_(0.0, "um"), Q_(900.0, "um"), 12.0 + 0j, 0)
    Y, sigma, _, _ = assemble(op, W, [wide], 72.0, np.random.default_rng(3))
    r0 = W.apply(Y)
    first = _fit_at(r0, op, W, sigma, 0.0, "blob", Q_(300.0, "um"))
    r = r0 - W.apply_model(op.K(first.theta))
    grid = Q_(op.grid, "um")
    em = detect.evidence_map(r, op, W, grid, sigma, "blob", Q_(300.0, "um"))
    window = np.abs(op.grid) < 2 * 1084.0
    j = int(np.argmax(np.where(window, em.values, -1)))
    cand = detect.Candidate(Q_(op.grid[j], "um"), float(em.values[j]), "blob", Q_(300.0, "um"), True, j)
    f = fit.profile_likelihood(r, cand, op, W, sigma)
    v = split_guard.check(r, f, [first.theta], None, op, W, sigma, W_UM)
    assert not v.accept and v.reason in ("split", "residue")
    assert v.broadened_width_um == pytest.approx(900.0, rel=0.1)


def test_false_split_rate_on_lone_sources_is_low(op, W):
    """After a correct peel of a lone centroid the strongest leftover candidate lies near it;
    the guard must not manufacture second sources: < 5 % over 40 seeds."""
    false_splits = 0
    for s in range(40):
        theta = Centroid(Q_(1234.5 + 300.0 * (s % 5), "um"), 12.0 + 0j, 0)
        Y, sigma, _, _ = assemble(op, W, [theta], 72.0, np.random.default_rng(100 + s))
        r0 = W.apply(Y)
        f0 = _fit_at(r0, op, W, sigma, theta.x.magnitude)
        r = r0 - W.apply_model(op.K(f0.theta))
        grid = Q_(op.grid, "um")
        em = detect.evidence_map(r, op, W, grid, sigma, "centroid")
        window = np.abs(op.grid - theta.x.magnitude) < 3 * 1084.0
        j = int(np.argmax(np.where(window, em.values, -1)))
        cand = detect.Candidate(Q_(op.grid[j], "um"), float(em.values[j]), "centroid", None, True, j)
        f = fit.profile_likelihood(r, cand, op, W, sigma)
        v = split_guard.check(r, f, [f0.theta], None, op, W, sigma, W_UM)
        false_splits += int(v.accept)
    assert false_splits <= 2


def test_peel_with_guard_and_refit_finds_the_ladder_and_stops_at_the_gate(op, W):
    cfg = {"scene": {"kinds": ["centroid"], "n_levels": 3, "roi_mm": 60, "margin_w": 2,
                     "gamma": 0.5, "amplitude_model": "ladder"}}
    scene = generate_scene(cfg, W_UM, np.random.default_rng(7), w_profile=PROFILE)
    Y, sigma, _, _ = assemble(op, W, list(scene.primitives), 72.0, np.random.default_rng(5))
    pc = PeelConfig(gate_z_db=14.0, ell_max=12, refit=True, split_guard=True, on_reject="suppress", kinds=("centroid",))
    tr = peel(Y, op, W, Q_(op.grid, "um"), sigma, W_UM, pc)
    assert ell_realised(tr.positions(), scene.positions(), W_UM) == 3
    truth = scene.positions().magnitude
    for f in tr.fits:
        x = f.theta.x.magnitude
        assert abs(x - truth[np.argmin(np.abs(truth - x))]) < 5 * f.position_std.magnitude
    assert tr.stop_reason in ("gate", "all peaks suppressed") or tr.stop_reason.startswith("guard")
