"""E0: the spec section 6 invariants. Where each lives:

 1 rank-1 annihilation        test_rank1_annihilation.py
 2 scene separation           test_scene_separation.py
 3 projection consistency     test_projection_consistency.py
 4 residue orthogonality      here (the measure itself, and the residual after a real fit)
 5 CRB attainment             test_crb.py
 6 SNR definition             here
 7 clutter band limit         here (the scatterer counter-example is in test_clutter.py)
 8 units                      test_units.py
 9 determinism                test_reproducibility.py
10 no tuning path             here
"""

import numpy as np
import pytest

from asterism.estimator.fit import residue_orthogonality
from asterism.forward.noise import measured_rho_agg_db, sample, sigma_for_rho_agg
from asterism.forward.steering import point_source_matrix
from asterism.geometry.array import random_sparse
from asterism.geometry.na import wavelength
from asterism.units import Q_, db_from_amplitude_ratio
from experiments.registry import ResultExists, allocate

LAM = wavelength(Q_(2.0, "MHz"))


def _signal(seed=0):
    ap = random_sparse(128, Q_(25.2, "mm"), np.random.default_rng(seed))
    Y = point_source_matrix(ap, ap, Q_([0.0, 0.0, 40000.0], "um"), LAM)
    return Y, Y.reshape(-1) / np.linalg.norm(Y)          # u0: unit-norm model (identity whitener)


def test_inv6_snr_definition_round_trips_within_0p2_db():
    Y, u0 = _signal()
    sigma = sigma_for_rho_agg(u0, Y, 48.3)
    assert abs(measured_rho_agg_db(u0, Y, sigma) - 48.3) < 0.2


def test_inv6_matched_filter_noise_has_std_sigma():
    Y, u0 = _signal()
    sigma = sigma_for_rho_agg(u0, Y, 48.3)
    rng = np.random.default_rng(1)
    outs = [np.vdot(u0, sample(Y.shape, sigma, rng).reshape(-1)) for _ in range(4000)]
    assert np.std(outs) == pytest.approx(sigma, rel=0.05)


def test_inv6_frobenius_ratio_differs_by_42_db_at_128x128():
    """spec 2.5: the raw-matrix Frobenius ratio is ~sqrt(M*Q) = 42 dB away from rho_agg."""
    Y, u0 = _signal()
    sigma = sigma_for_rho_agg(u0, Y, 48.3)
    frob_db = db_from_amplitude_ratio(np.linalg.norm(Y) / (sigma * np.sqrt(Y.size)))
    assert 48.3 - frob_db == pytest.approx(42.1, abs=0.1)


def test_inv4_orthogonality_measure_is_zero_for_orthogonal_and_one_for_parallel():
    rng = np.random.default_rng(0)
    K = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    dK = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    r = K.copy()
    a, _ = residue_orthogonality(r, K, dK)
    assert a == pytest.approx(1.0)
    r_perp = r - K * (np.vdot(K, r) / np.vdot(K, K))
    a, _ = residue_orthogonality(r_perp, K, dK)
    assert a < 1e-12


def test_inv4_post_fit_residual_is_orthogonal_to_model_and_derivative():
    """After a correct fit: residual orthogonal to the model to roundoff, the score to 1e-6,
    and the plain derivative measure at its noise floor 1/sqrt(2(MQ - Nc)) (fit.py)."""
    from asterism.estimator.fit import orthogonality_floor, score_orthogonality
    from asterism.forward.primitives import Centroid
    from helpers import assemble, make_operator, make_whitener, one_fit
    op = make_operator()
    W = make_whitener(op)
    Y, sigma, _, _ = assemble(op, W, [Centroid(Q_(1234.5, "um"), 12.0 * np.exp(0.7j), 0)], 48.3,
                              np.random.default_rng(1))
    r, _, f = one_fit(op, W, Y, sigma)
    K = W.apply_model(op.K(f.theta))
    dK = W.apply_model(op.dK_dx(f.theta))
    r_after = r - K
    plain_k, plain_d = residue_orthogonality(r_after, K, dK)
    assert plain_k < 1e-10
    assert score_orthogonality(r_after, dK) < 1e-6
    assert plain_d < 3 * orthogonality_floor(op.shape, W.n_clutter_modes)


def test_inv7_clutter_power_above_kc_is_below_minus_40_db():
    """The generated clutter field is band-limited to k_c. Synthesised from DFT-exact
    modes it reads -300 dB; the negative case (scatterers) lives in test_clutter.py."""
    from asterism.forward.clutter import above_band_power_db, sample_field
    grid = Q_(-30000.0 + (np.arange(1200) + 0.5) * 50.0, "um")
    kc = Q_(0.18, "cycle_per_mm")
    field = sample_field(grid, kc, Q_(8.0, "nm"), np.random.default_rng(0), n_blocks=3)
    assert above_band_power_db(field, grid, kc) < -40.0


def test_inv10_results_are_write_once(tmp_path):
    cfg = {"name": "t", "run": {"seeds": 1, "seed_base": 0}}
    d = allocate(cfg, root=tmp_path)
    assert (d / "config.yaml").exists() and (d / "seeds.json").exists() and (d / "env.txt").exists()
    with pytest.raises(ResultExists):
        allocate(cfg, root=tmp_path)
