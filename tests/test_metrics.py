"""The octave law, ell_realised, the decoder, and the measured PSF at the patch point."""

import numpy as np
import pytest

from asterism.estimator.decode import decode
from asterism.forward.psf import measure_psf
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.metrics.depth import ell_realised
from asterism.metrics.discovery import db_needed, db_per_octave, ell_max, proxy_resolution
from asterism.units import Q_


def test_db_per_octave_at_gamma_half_is_12p04():
    assert db_per_octave(0.5) == pytest.approx(12.04, abs=0.01)
    assert db_per_octave(0.5, conditioning_term=False) == pytest.approx(6.02, abs=0.01)   # SRF-independent branch


@pytest.mark.parametrize("gamma,rate", [(0.354, 15.0), (0.125, 24.1), (0.35, 15.1), (0.7, 9.1)])
def test_db_per_octave_over_the_gamma_range(gamma, rate):
    assert db_per_octave(gamma) == pytest.approx(rate, abs=0.1)


@pytest.mark.parametrize("w_um,rho_db,floor_um", [(654, 48.3, 40.6), (231, 62.8, 6.2), (154, 62.8, 4.1), (436, 62.8, 11.7)])
def test_instrument_floor_reproduces_appendix_d2_at_gamma_half(w_um, rho_db, floor_um):
    inst, _ = proxy_resolution(Q_(w_um, "um"), rho_db, 0.5, Q_(450.0, "um"))
    assert inst.magnitude == pytest.approx(floor_um, rel=0.02)


def test_rp_is_biology_capped():
    inst, rp = proxy_resolution(Q_(654.0, "um"), 48.3, 0.5, Q_(450.0, "um"))
    assert inst.magnitude < 450 and rp.magnitude == 450.0


def test_margin_to_biology_survives_worst_gamma():
    need = db_needed(Q_(654.0, "um"), Q_(450.0, "um"), gamma=0.125)
    assert need == pytest.approx(13.0, abs=0.2)
    assert 48.3 - need > 35.0


def test_ell_realised_counts_consecutive_correct_unclaimed_peels():
    w = Q_(654.0, "um")
    truth = Q_([0.0, 5000.0, 10000.0], "um")
    assert ell_realised(Q_([2.0, 5030.0, 10010.0], "um"), truth, w) == 3
    assert ell_realised(Q_([2.0, 5100.0, 10010.0], "um"), truth, w) == 1      # 100 um > w/10
    assert ell_realised(Q_([2.0, 3.0, 5000.0], "um"), truth, w) == 1          # re-claiming = miss
    assert ell_realised(Q_([700.0], "um"), truth, w) == 0


def test_decode_recovers_known_amplitudes_white_and_coloured():
    rng = np.random.default_rng(0)
    Phi = rng.normal(size=(200, 10)) + 1j * rng.normal(size=(200, 10))
    s = rng.normal(size=10) + 1j * rng.normal(size=10)
    y = Phi @ s + 1e-3 * (rng.normal(size=200) + 1j * rng.normal(size=200))
    assert np.allclose(decode(Phi, y), s, atol=1e-2)
    R = np.diag(rng.uniform(0.5, 2.0, size=200))
    assert np.allclose(decode(Phi, y, R), s, atol=1e-2)


def test_psf_is_measured_and_the_discrepancy_is_recorded():
    """E1 in miniature: the measured w is a number, the formula is a cross-check, both are kept."""
    lam = wavelength(Q_(2.0, "MHz"))
    ap = random_sparse(128, aperture_from_na(0.30, Q_(40.0, "mm")), np.random.default_rng(0))
    grid = Q_(np.linspace(-8000.0, 8000.0, 8001), "um")
    rep = measure_psf(ap, ap, Q_([0.0, 0.0, 40000.0], "um"), lam, grid, na=0.30)
    assert 0.5 < rep.paraxial_discrepancy < 3.0
    assert rep.w_paraxial.to("um").magnitude == pytest.approx(654, rel=0.01)
    assert rep.sidelobe_floor_db < 0.0
    assert rep.k_support.magnitude == pytest.approx(0.78, abs=0.01)
    assert rep.k_support_measured is None
