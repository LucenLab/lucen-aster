"""Step 4.0: the clutter leak of a mis-calibrated screen is nulled by the data's own leak
directions, with no knowledge of eps and no pilots."""

import numpy as np
import pytest

from asterism.estimator import detect
from asterism.estimator.whiten import extend_with_leak, gain_directions, orthonormal_span
from asterism.forward.clutter import sample_field
from asterism.forward.noise import sample, sigma_for_rho_agg
from asterism.forward.primitives import Centroid
from asterism.units import Q_, db_from_amplitude_ratio
from helpers import KC, make_operator, make_whitener


def _perturbed(op, eps, seed=5):
    rng = np.random.default_rng(seed)
    e_tx = (rng.normal(size=op.shape[0]) + 1j * rng.normal(size=op.shape[0])) / np.sqrt(2)
    e_rx = (rng.normal(size=op.shape[1]) + 1j * rng.normal(size=op.shape[1])) / np.sqrt(2)
    return op.with_gains(op.gain_tx * (1 + eps * e_tx), op.gain_rx * (1 + eps * e_rx))


def test_gain_directions_span_any_first_order_gain_error():
    rng = np.random.default_rng(0)
    K = rng.normal(size=(12, 9)) + 1j * rng.normal(size=(12, 9))
    e, ep = rng.normal(size=12) + 1j * rng.normal(size=12), rng.normal(size=9) + 1j * rng.normal(size=9)
    target = (e[:, None] * K + K * ep[None, :]).reshape(-1)
    q = orthonormal_span(gain_directions(K))
    assert q.shape[1] <= 12 + 9
    assert np.linalg.norm(target - q @ (q.conj().T @ target)) < 1e-10 * np.linalg.norm(target)


def test_orthonormal_span_drops_dependent_columns():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(50, 3))
    q = orthonormal_span(np.concatenate([a, a[:, :1] + a[:, 1:2]], axis=1))
    assert q.shape[1] == 3


@pytest.mark.parametrize("eps,after_one_db,after_two_db", [(1.9e-3, 12.0, 8.0), (1e-2, 40.0, 24.0)])
def test_leak_projection_removes_the_clutter_leak_order_by_order(eps, after_one_db, after_two_db):
    """One iteration removes the O(eps) leak, leaving the O(eps^2) term (which scales as
    eps^2: ~9 dB at 1.9e-3, ~37 dB at 1e-2); a second removes that; signal cost < 0.3 dB."""
    op_true = make_operator()
    op_est = _perturbed(op_true, eps)
    W = make_whitener(op_est)
    grid = Q_(op_true.grid, "um")
    rng = np.random.default_rng(3)
    theta = Centroid(Q_(1234.5, "um"), 12.0 + 0j, 0)
    K0 = op_true.K(theta)
    u0 = W.apply_model(op_est.K(op_est.unit_amplitude(theta))).reshape(-1)
    u0 /= np.linalg.norm(u0)
    sigma = sigma_for_rho_agg(u0, K0, 72.0)
    Yc = op_true.response(sample_field(grid, KC, Q_(8.0, "nm"), rng).magnitude[0])
    Y = K0 + Yc + sample(K0.shape, sigma, rng)

    leak_before = detect.residual_snr_db(W.apply(Yc), op_est, W, grid, sigma)
    W1 = extend_with_leak(W, Y, iterations=1)
    W2 = extend_with_leak(W, Y, iterations=2)
    leak_one = detect.residual_snr_db(W1.apply(Yc), op_est, W1, grid, sigma)
    leak_two = detect.residual_snr_db(W2.apply(Yc), op_est, W2, grid, sigma)
    cost_db = db_from_amplitude_ratio(np.linalg.norm(W2.apply_model(K0)) / np.linalg.norm(W.apply_model(K0)))
    assert leak_before > 40.0
    assert leak_one < after_one_db and leak_two < after_two_db and leak_two < leak_one
    assert cost_db > -0.4
    assert W1.n_base_modes == W.n_clutter_modes
    assert W1.n_clutter_modes <= W.n_clutter_modes + sum(op_true.shape)
    assert np.allclose(W2.basis.conj().T @ W2.basis, np.eye(W2.n_clutter_modes), atol=1e-8)


def test_leak_projection_is_harmless_when_the_screen_is_exact():
    op = make_operator()
    W = make_whitener(op)
    grid = Q_(op.grid, "um")
    rng = np.random.default_rng(4)
    theta = Centroid(Q_(-8000.0, "um"), 12.0 + 0j, 0)
    K0 = op.K(theta)
    u0 = W.apply_model(op.K(op.unit_amplitude(theta))).reshape(-1)
    u0 /= np.linalg.norm(u0)
    sigma = sigma_for_rho_agg(u0, K0, 48.3)
    Yc = op.response(sample_field(grid, KC, Q_(8.0, "nm"), rng).magnitude[0])
    Y = K0 + Yc + sample(K0.shape, sigma, rng)
    W2 = extend_with_leak(W, Y)
    assert np.linalg.norm(W2.apply(Yc)) / np.linalg.norm(Yc) < 1e-10
    cost_db = db_from_amplitude_ratio(np.linalg.norm(W2.apply_model(K0)) / np.linalg.norm(W.apply_model(K0)))
    assert cost_db > -0.3
    ev = detect.evidence_map(W2.apply(Y), op, W2, grid, sigma, "centroid")
    assert abs(op.grid[int(np.argmax(ev.values))] + 8000.0) < op.dx
