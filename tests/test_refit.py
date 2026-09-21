"""Step 4.1: the joint refit removes the ghost bias the greedy peel leaves behind."""

import numpy as np
import pytest

from asterism.estimator import fit
from asterism.estimator.peel import PeelConfig, peel
from asterism.estimator.refit import joint_refit
from asterism.forward.primitives import Blob, Boundary, Centroid, Scene, generate_scene, position
from asterism.units import Q_
from helpers import PROFILE, W_UM, assemble, make_operator, make_whitener

GREEDY = PeelConfig(gate_z_db=14.0, ell_max=12, split_guard=False, kinds=("centroid",))


@pytest.fixture(scope="module")
def op():
    return make_operator()


@pytest.fixture(scope="module")
def W(op):
    return make_whitener(op)


def _errors(fits, truth_um):
    return np.array([position(f.theta).to("um").magnitude - truth_um[np.argmin(np.abs(truth_um - position(f.theta).to("um").magnitude))]
                     for f in fits])


def _oracle_fits(prims):
    return [fit.Fit(theta=p, position_std=Q_(float("nan"), "um"), loglik=0.0, converged=True, n_evaluations=0)
            for p in sorted(prims, key=lambda p: p.level)]


def test_refit_removes_the_ladder_bias(op, W):
    cfg = {"scene": {"kinds": ["centroid"], "n_levels": 3, "roi_mm": 60, "margin_w": 2,
                     "gamma": 0.5, "amplitude_model": "ladder"}}
    scene = generate_scene(cfg, W_UM, np.random.default_rng(7), w_profile=PROFILE)
    truth = scene.positions().magnitude
    Y, sigma, noise, _ = assemble(op, W, list(scene.primitives), 72.0, np.random.default_rng(5))
    tr = peel(Y, op, W, Q_(op.grid, "um"), sigma, W_UM, GREEDY)
    assert tr.ell == 3
    greedy_err = np.abs(_errors(tr.fits, truth))
    greedy_crb = np.array([f.position_std.magnitude for f in tr.fits])
    assert (greedy_err / greedy_crb).max() > 10.0                     # the measured ghost bias

    res = joint_refit(Y, tr.fits, op, W, sigma, W_UM)
    err = np.abs(_errors(res.fits, truth))
    crb = np.array([f.position_std.magnitude for f in res.fits])
    assert (err / crb).max() < 3.0
    assert 0.9 < np.linalg.norm(res.residual) / np.linalg.norm(W.apply(noise)) < 1.1
    assert all(f.converged for f in res.fits)
    assert res.passes <= 5 and all(b <= a + 1e-9 for a, b in zip(res.shifts_um, res.shifts_um[1:]))


def test_refit_recovers_displaced_mixed_kinds(op, W):
    """Start from fits displaced the way the greedy peel displaces them (edge by 300 um)."""
    prims = (Centroid(Q_(-20000.0, "um"), 12.0 + 0j, 0),
             Boundary(Q_(0.0, "um"), Q_(50.0, "um"), 6.0 + 0j, 0j, 1),
             Blob(Q_(18000.0, "um"), Q_(300.0, "um"), 3.0 + 0j, 2))
    scene = Scene(prims, W_UM, 0.5, PROFILE)
    Y, sigma, noise, _ = assemble(op, W, prims, 72.0, np.random.default_rng(11))
    displaced = [Centroid(Q_(-19960.0, "um"), 12.0 + 0j, 0),
                 Boundary(Q_(300.0, "um"), Q_(50.0, "um"), 6.0 + 0j, 0j, 1),
                 Blob(Q_(18100.0, "um"), Q_(300.0, "um"), 3.0 + 0j, 2)]
    res = joint_refit(Y, _oracle_fits(displaced), op, W, sigma, W_UM)
    truth = scene.positions().magnitude
    err = np.abs(_errors(res.fits, truth))
    assert err.max() < W_UM.magnitude / 10
    edge = [f for f in res.fits if isinstance(f.theta, Boundary)][0]
    assert abs(edge.theta.x0.magnitude) < 3 * edge.position_std.magnitude
    assert 0.9 < np.linalg.norm(res.residual) / np.linalg.norm(W.apply(noise)) < 1.1


def test_oracle_branch_is_noise_limited(op, W):
    cfg = {"scene": {"kinds": ["centroid"], "n_levels": 6, "roi_mm": 60, "margin_w": 2,
                     "gamma": 0.5, "amplitude_model": "ladder"}}
    scene = generate_scene(cfg, W_UM, np.random.default_rng(3), w_profile=PROFILE)
    Y, sigma, noise, _ = assemble(op, W, list(scene.primitives), 60.0, np.random.default_rng(4))
    res = joint_refit(Y, _oracle_fits(scene.primitives), op, W, sigma, W_UM)
    assert np.linalg.norm(res.residual) / np.linalg.norm(W.apply(noise)) == pytest.approx(1.0, abs=0.02)
    assert res.shifts_um[0] < W_UM.magnitude / 10


def test_lone_source_refit_is_a_no_op(op, W):
    theta = Centroid(Q_(1234.5, "um"), 12.0 * np.exp(0.7j), 0)
    Y, sigma, _, _ = assemble(op, W, [theta], 48.3, np.random.default_rng(1))
    tr = peel(Y, op, W, Q_(op.grid, "um"), sigma, W_UM, GREEDY)
    res = joint_refit(Y, tr.fits, op, W, sigma, W_UM)
    assert res.passes == 1
    assert abs(position(res.fits[0].theta).magnitude - position(tr.fits[0].theta).magnitude) < 0.1 * res.fits[0].position_std.magnitude
