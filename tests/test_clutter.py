"""Clutter synthesis, invariant 7 both ways, and the whitener built from the same modes.

The per-kind null-loss numbers here are recorded findings (docs/FINDINGS.md, section 5), asserted
with loose bounds so a layout-seed change cannot flip them by accident.
"""

import numpy as np
import pytest

from asterism.estimator.whiten import build_whitener
from asterism.forward.clutter import above_band_power_db, band_modes, mode_count, mode_count_1d, sample_field
from asterism.forward.operator import Operator
from asterism.forward.primitives import Boundary, Centroid
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, k_max, wavelength
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
KC = Q_(0.18, "cycle_per_mm")


@pytest.fixture(scope="module")
def op():
    ap = random_sparse(64, aperture_from_na(0.30, Z), np.random.default_rng(0))
    return Operator(ap, ap, LAM, Z, Q_([-30.0, 30.0], "mm"))


@pytest.fixture(scope="module")
def whitener(op):
    return build_whitener(op, KC, k_max(LAM, 0.30))


def test_mode_counts():
    assert band_modes(Q_(-30000.0 + (np.arange(1200) + 0.5) * 50.0, "um"), KC).shape == (21, 1200)
    assert mode_count_1d(KC, Q_(60.0, "mm")) == pytest.approx(21.6)
    assert mode_count(Q_(0.18, "cycle_per_mm"), Q_(400.0, "mm**2")) == pytest.approx(40.7, abs=0.1)   # D.1 patch row


def test_field_is_band_limited_and_scatterers_are_not(op):
    grid = Q_(op.grid, "um")
    f = sample_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(0))
    assert above_band_power_db(f, grid, KC) < -40.0
    assert above_band_power_db(np.random.default_rng(1).normal(size=op.n_nodes), grid, KC) > -3.0


def test_field_rms_is_the_requested_amplitude_in_expectation(op):
    grid = Q_(op.grid, "um")
    ms = [np.mean(sample_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(s)).magnitude ** 2)
          for s in range(200)]
    assert np.sqrt(np.mean(ms)) == pytest.approx(8.0, rel=0.1)


def test_drift_is_ar1_across_blocks(op):
    grid = Q_(op.grid, "um")
    f = sample_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(0), n_blocks=3,
                     coherence_time=Q_(1.0, "s"), block_duration=Q_(20.0, "ms")).magnitude
    assert not np.array_equal(f[0], f[1])
    still = sample_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(0), n_blocks=3).magnitude
    assert np.array_equal(still[0], still[2])


def test_whitener_nulls_clutter_data_and_the_dc_term_exactly(op, whitener):
    grid = Q_(op.grid, "um")
    Yc = op.response(sample_field(grid, KC, Q_(8.0, "nm"), np.random.default_rng(0)).magnitude[0])
    assert np.linalg.norm(whitener.apply(Yc)) / np.linalg.norm(Yc) < 1e-12
    dc = op.K(Boundary(Q_(0.0, "um"), Q_(50.0, "um"), 0j, 1.0 + 0j, 0))
    assert np.linalg.norm(whitener.apply_model(dc)) / np.linalg.norm(dc) < 1e-12
    assert whitener.n_clutter_modes == 21
    assert whitener.null_cost_db == pytest.approx(1.1, abs=0.15)        # 1-D formula, 60 mm ROI


def test_null_loss_per_kind_matches_the_recorded_findings(op, whitener):
    def loss_db(K):
        return 20 * np.log10(np.linalg.norm(whitener.apply_model(K)) / np.linalg.norm(K))
    assert -5.0 < loss_db(op.K(Centroid(Q_(0.0, "um"), 1.0, 0))) < -2.0          # ~-3.4 on-axis
    assert -0.5 < loss_db(op.K(Centroid(Q_(20000.0, "um"), 1.0, 0))) < 0.0       # ~-0.1 off-axis
    assert loss_db(op.K(Boundary(Q_(0.0, "um"), Q_(50.0, "um"), 1.0, 0j, 0))) < -12.0   # ~-17 to -25
