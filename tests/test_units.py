"""Invariant 8 (units) and the dB convention; the C.1 table as a regression."""

import numpy as np
import pint
import pytest

from asterism.geometry.na import aperture_from_na, k_max, na_from_aperture, w_paraxial, wavelength
from asterism.units import (DB_CONVENTION, Q_, BareFloatError, amplitude_ratio_from_db,
                            db_from_amplitude_ratio)


def test_bare_float_is_rejected_at_the_interface():
    with pytest.raises(BareFloatError):
        wavelength(2e6)


def test_wrong_dimensionality_is_rejected():
    with pytest.raises(pint.DimensionalityError):
        wavelength(Q_(2.0, "mm"))


def test_wavelength_at_2mhz_is_770um():
    assert wavelength(Q_(2.0, "MHz")).to("um").magnitude == pytest.approx(770.0)


@pytest.mark.parametrize("f_mhz,na,kmax", [(0.75, 0.30, 0.29), (2.0, 0.30, 0.78), (2.0, 0.50, 1.30), (3.0, 0.50, 1.95)])
def test_kmax_reproduces_appendix_c1_table(f_mhz, na, kmax):
    assert k_max(wavelength(Q_(f_mhz, "MHz")), na).to("cycle_per_mm").magnitude == pytest.approx(kmax, abs=0.01)


@pytest.mark.parametrize("f_mhz,na,w_um", [(2.0, 0.30, 654), (2.0, 0.85, 231), (3.0, 0.85, 154), (1.0, 0.90, 436)])
def test_w_paraxial_reproduces_appendix_tables(f_mhz, na, w_um):
    """The formula, as a cross-check only. E1 measures the real w_2way."""
    assert w_paraxial(wavelength(Q_(f_mhz, "MHz")), na).to("um").magnitude == pytest.approx(w_um, rel=0.01)


def test_aperture_is_non_paraxial():
    d = aperture_from_na(0.30, Q_(40.0, "mm"))
    assert d.to("mm").magnitude == pytest.approx(25.2, abs=0.1)          # appendix: 25 mm, not 24
    assert na_from_aperture(d, Q_(40.0, "mm")) == pytest.approx(0.30)


def test_cycle_per_mm_is_a_count_not_pint_cycle():
    assert Q_(1.0, "cycle_per_mm").to("1/mm").magnitude == 1.0
    assert Q_(1.0, "cycle/mm").to("1/mm").magnitude != 1.0               # the trap: 2*pi


def test_db_convention_is_amplitude_and_reproduces_the_appendix():
    assert DB_CONVENTION == "amplitude"
    assert db_from_amplitude_ratio(12 / 8) == pytest.approx(3.52, abs=0.01)             # C.1
    assert db_from_amplitude_ratio(np.sqrt(30000)) == pytest.approx(44.77, abs=0.01)     # 600 s / 20 ms
    assert 3.52 + 44.77 == pytest.approx(48.3, abs=0.02)                                 # E.1
    assert amplitude_ratio_from_db(12.04) == pytest.approx(4.0, abs=0.01)                # one octave
    assert amplitude_ratio_from_db(db_from_amplitude_ratio(260.0)) == pytest.approx(260.0)
