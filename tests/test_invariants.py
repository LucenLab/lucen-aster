"""E0: the spec section 6 invariants. Where each lives:

 1 rank-1 annihilation        test_rank1_annihilation.py
 2 scene separation           test_scene_separation.py
 3 projection consistency     test_projection_consistency.py
 4 residue orthogonality      here (measurement) + xfail (post-fit)
 5 CRB attainment             test_crb.py
 6 SNR definition             here
 7 clutter band limit         here (xfail until step 2)
 8 units                      test_units.py
 9 determinism                test_reproducibility.py
10 no tuning path             here
"""

import numpy as np
import pytest

from asterism import NotBuiltYet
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


@pytest.mark.xfail(raises=NotBuiltYet, strict=True, reason="build step 2: fit")
def test_inv4_post_fit_residual_is_orthogonal_to_model_and_derivative():
    from asterism.estimator.fit import profile_likelihood
    profile_likelihood(None, None, None, None, 1.0)


@pytest.mark.xfail(raises=NotBuiltYet, strict=True, reason="build step 2: clutter")
def test_inv7_clutter_power_above_kc_is_below_minus_40_db():
    from asterism.forward.clutter import sample_field
    sample_field(Q_([0.0, 1.0], "mm"), Q_(0.18, "cycle_per_mm"), Q_(8.0, "nm"), np.random.default_rng(0))


def test_inv10_results_are_write_once(tmp_path):
    cfg = {"name": "t", "run": {"seeds": 1, "seed_base": 0}}
    d = allocate(cfg, root=tmp_path)
    assert (d / "config.yaml").exists() and (d / "seeds.json").exists() and (d / "env.txt").exists()
    with pytest.raises(ResultExists):
        allocate(cfg, root=tmp_path)
