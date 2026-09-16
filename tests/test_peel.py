"""One correct peel, a three-level ladder, an empty scene, and the ladder bias as a finding."""

import numpy as np
import pytest

from asterism.estimator import detect
from asterism.estimator.peel import PeelConfig, peel
from asterism.forward.primitives import Centroid, generate_scene
from asterism.metrics.depth import ell_realised
from asterism.units import Q_
from helpers import PROFILE, W_UM, assemble, make_operator, make_whitener, one_fit

CFG = PeelConfig(gate_z_db=14.0, ell_max=12, split_guard=False, kinds=("centroid",))


@pytest.fixture(scope="module")
def op():
    return make_operator()


@pytest.fixture(scope="module")
def W(op):
    return make_whitener(op)


def test_one_centroid_at_48_db_is_one_correct_peel(op, W):
    theta = Centroid(Q_(1234.5, "um"), 12.0 * np.exp(0.7j), 0)
    Y, sigma, noise, _ = assemble(op, W, [theta], 48.3, np.random.default_rng(1))
    tr = peel(Y, op, W, Q_(op.grid, "um"), sigma, W_UM, CFG)
    assert tr.ell == 1 and tr.stop_reason == "gate"
    f = tr.fits[0]
    assert abs(f.theta.x.magnitude - 1234.5) < 4 * f.position_std.magnitude
    assert abs(f.theta.amplitude) == pytest.approx(12.0, rel=0.02)
    assert f.converged and f.score < 1e-6
    assert tr.residual_snr_db[0] == pytest.approx(48.3, abs=0.5) and tr.residual_snr_db[-1] < 14.0


def test_three_level_ladder_at_72_db(op, W):
    cfg = {"scene": {"kinds": ["centroid"], "n_levels": 3, "roi_mm": 60, "margin_w": 2,
                     "gamma": 0.5, "amplitude_model": "ladder"}}
    scene = generate_scene(cfg, W_UM, np.random.default_rng(7), w_profile=PROFILE)
    Y, sigma, _, _ = assemble(op, W, list(scene.primitives), 72.0, np.random.default_rng(5))
    tr = peel(Y, op, W, Q_(op.grid, "um"), sigma, W_UM, CFG)
    assert ell_realised(tr.positions(), scene.positions(), W_UM) == 3
    assert tr.stop_reason == "gate" or tr.stop_reason.startswith("residue")
    assert all(g.score < 1e-6 for g in tr.fits)


def test_empty_scene_finds_nothing_at_the_operating_gate(op, W):
    """K = 0: clutter + noise only. The E6 question in one seed."""
    ref = Centroid(Q_(0.0, "um"), 12.0, 0)          # only to define sigma at 48.3 dB
    Y, sigma, noise, _ = assemble(op, W, [ref], 48.3, np.random.default_rng(3))
    Y = Y - op.K(ref)
    tr = peel(Y, op, W, Q_(op.grid, "um"), sigma, W_UM, CFG)
    assert tr.ell == 0 and tr.stop_reason == "gate"
    assert tr.residual_snr_db[0] < 14.0


def test_ladder_bias_is_the_spec_4_3_ceiling(op, W):
    """A lone source at 72 dB sits at its CRB; in a 3-level ladder the level-0 fit is biased
    by microns by the other sources' nulled ghosts and sidelobes. Recorded, not hidden."""
    Y, sigma, _, _ = assemble(op, W, [Centroid(Q_(-5258.0, "um"), 12.0, 0)], 72.0, np.random.default_rng(5))
    _, _, lone = one_fit(op, W, Y, sigma)
    assert abs(lone.theta.x.magnitude + 5258.0) < 5 * lone.position_std.magnitude
    cfg = {"scene": {"kinds": ["centroid"], "n_levels": 3, "roi_mm": 60, "margin_w": 2,
                     "gamma": 0.5, "amplitude_model": "ladder"}}
    scene = generate_scene(cfg, W_UM, np.random.default_rng(7), w_profile=PROFILE)
    Y, sigma, _, _ = assemble(op, W, list(scene.primitives), 72.0, np.random.default_rng(5))
    _, _, first = one_fit(op, W, Y, sigma)
    truth = scene.positions().magnitude
    err = abs(first.theta.x.magnitude - truth[np.argmin(np.abs(truth - first.theta.x.magnitude))])
    assert err > 10 * first.position_std.magnitude
