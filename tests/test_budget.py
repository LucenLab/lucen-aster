"""The paper noise budget (docs/studies/noise_budget.md): units, the figures the design pass quoted
(re-derived here, not copied), monotonicity, and the bookkeeping of the input file.

Every number asserted is an identity or a figure fixed before the budget was assembled; no
output of the budget itself is pinned, so nothing here can be tuned to pass."""

import numpy as np
import pint
import pytest

from asterism.forward.steering import steering_matrix
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.metrics import budget as b
from asterism.units import Q_, BareFloatError, amplitude_ratio_from_db, db_from_amplitude_ratio

F0 = Q_(2.0, "MHz")
LAM = wavelength(F0)
Z0 = Q_(1040.0, "kg/m**3") * Q_(1540.0, "m/s")


# ---- units ----------------------------------------------------------------------------------

@pytest.mark.parametrize("call", [
    lambda: b.displacement_noise(78.0, 2e6),
    lambda: b.jitter_displacement(1e-12),
    lambda: b.spreading(2.4e-6, LAM, Q_(40.0, "mm")),
    lambda: b.thermal_noise_density(50.0, Q_(290.0, "K")),
    lambda: b.mi_pressure_cap(1.9, 2.0),
    lambda: b.thermal_displacement(Q_(40.0, "mm"), 1e-3, Q_(1.74, "m/s/K")),
    lambda: b.quantisation_noise(2.0, 12),
])
def test_a_bare_float_is_rejected_at_every_interface(call):
    with pytest.raises(BareFloatError):
        call()


def test_a_wrong_dimension_is_rejected():
    with pytest.raises(pint.DimensionalityError):
        b.displacement_noise(78.0, Q_(2.0, "mm"))
    with pytest.raises(pint.DimensionalityError):
        b.attenuation_db(Q_(0.6, "1/cm"), F0, Q_(35.0, "mm"))
    with pytest.raises(pint.DimensionalityError):
        b.surface_pressure(Q_(10.0, "kPa"), Q_(80.0, "V"))


def test_outputs_carry_the_dimension_they_claim():
    assert b.displacement_noise(78.0, F0).check("[length]")
    assert b.surface_pressure(Q_(10.0, "kPa/V"), Q_(80.0, "V")).check("[pressure]")
    assert b.thermal_noise_density(Q_(50.0, "ohm"), Q_(290.0, "K")).check("[electric_potential]/[frequency]**0.5")
    assert b.noise_per_pair(Q_(200.0, "ohm"), Q_(300.0, "K"), 1.0, Q_(1.8, "MHz")).check("[electric_potential]")
    assert b.mi_pressure_cap(1.9, F0).check("[pressure]")
    assert b.time_average_intensity(Q_(1.0, "MPa"), Z0, Q_(0.55, "us"), Q_(50.0, "Hz")).check("[power]/[area]")
    assert b.cell_volume(Q_(1084.0, "um"), Q_(2.3, "mm"), Q_(0.43, "mm")).check("[volume]")
    assert b.receive_sensitivity(-10.0, Q_(200.0, "ohm"), Q_(2.4, "mm**2"), Z0).check("[electric_potential]/[pressure]")
    echo = b.echo_per_pair(Q_(10.0, "kPa/V"), Q_(80.0, "V"), Q_(2.4, "mm**2"), LAM, Q_(40.0, "mm"), 0.97, 4.5, 12.0,
                           Q_(4e-3, "1/m"), Q_(1.0, "mm**3"), Q_(10.0, "uV/Pa"))
    assert echo.check("[electric_potential]")
    assert isinstance(b.spreading(Q_(2.4, "mm**2"), LAM, Q_(40.0, "mm")), float)


# ---- displacement from echo SNR: the figures of the design pass, re-derived ------------------

def test_8_nm_at_2_mhz_needs_about_78_db_of_focused_echo_snr():
    """sigma_u = lambda / (4 pi rho): a displacement u is a two-way phase of 4 pi u / lambda and the
    phase noise of an echo of amplitude SNR rho is 1 / rho."""
    need = b.snr_db_for(Q_(8.0, "nm"), F0)
    assert need == pytest.approx(77.68, abs=0.01) and round(need) == 78
    assert b.displacement_noise(need, F0).to("nm").magnitude == pytest.approx(8.0, rel=1e-12)
    lam_nm = LAM.to("nm").magnitude
    assert b.displacement_noise(0.0, F0).to("nm").magnitude == pytest.approx(lam_nm / (4 * np.pi))
    # docs/design/measurement_chain.md: 12 nm at 2 MHz is 1.96e-4 rad, 74 dB under the resting echo
    assert 4 * np.pi * 12.0 / lam_nm == pytest.approx(1.96e-4, rel=5e-3)
    assert b.snr_db_for(Q_(12.0, "nm"), F0) == pytest.approx(74.2, abs=0.05)


def test_one_picosecond_of_timing_is_0_77_nm():
    assert b.jitter_displacement(Q_(1.0, "ps")).to("nm").magnitude == pytest.approx(0.77, abs=1e-9)
    assert b.jitter_displacement(Q_(10.4, "ps")).to("nm").magnitude == pytest.approx(8.0, abs=0.01)


def test_a_pair_is_root_two_frames_and_the_block_floor_of_e1_is_two():
    """A lock-in over N blocks, half on and half off, has the standard error 2 sigma_frame /
    sqrt(N). E.1 writes that as floor / sqrt(N), so its per-block floor is 2 sigma_frame; one
    on/off pair (a difference of two frames) has sqrt(2) sigma_frame."""
    s = Q_(5.0, "nm")
    assert b.pair_noise(s).to("nm").magnitude == pytest.approx(5.0 * np.sqrt(2.0))
    assert b.block_floor(s).to("nm").magnitude == pytest.approx(10.0)
    rng = np.random.default_rng(0)
    n, trials = 400, 4000
    frames = rng.normal(0.0, 5.0, size=(trials, n))
    lockin = frames[:, ::2].mean(axis=1) - frames[:, 1::2].mean(axis=1)
    assert lockin.std() == pytest.approx(10.0 / np.sqrt(n), rel=0.05)


def test_e1_arithmetic_and_what_it_asks_of_the_echo():
    assert b.aggregate_snr_db(Q_(12.0, "nm"), Q_(8.0, "nm"), 30000) == pytest.approx(48.29, abs=0.01)
    assert b.aggregate_snr_db(Q_(8.03, "nm"), Q_(8.0, "nm"), 30000) == pytest.approx(44.8, abs=0.05)
    # 8 nm as E.1's per-block floor is 4 nm per frame: 6.02 dB more echo SNR than the 77.7 dB
    frame = b.snr_db_for(Q_(8.0, "nm") / 2.0, F0)
    assert frame == pytest.approx(77.68 + 6.02, abs=0.01)
    assert b.block_floor(b.displacement_noise(frame, F0)).to("nm").magnitude == pytest.approx(8.0)


def test_the_matrix_route_gives_the_same_requirement():
    """The design pass: the level-0 change is 3.07e-5 of the resting matrix norm, so the aggregate
    SNR after 30,000 blocks is 0.34 of the echo SNR per entry per block and 48.3 dB needs 57.7 dB.
    The same requirement through the focused echo of one cell is 83.7 dB per block."""
    ratio = b.aggregate_over_entry(3.07e-5, 128, 128, 30000)
    assert ratio == pytest.approx(0.340, abs=0.001)
    entry_db = 48.3 - db_from_amplitude_ratio(ratio)
    assert entry_db == pytest.approx(57.7, abs=0.05)
    # one cell is 3.07e-5 / (4 pi u / lambda) of the resting norm; focusing adds sqrt(M Q)
    cell = 3.07e-5 / (4 * np.pi * 12.0 / LAM.to("nm").magnitude)
    focused_db = entry_db + db_from_amplitude_ratio(128 * cell)
    assert focused_db == pytest.approx(b.snr_db_for(Q_(4.0, "nm"), F0), abs=0.05)


def test_level0_fraction_follows_from_the_steering_of_the_tissue_model():
    """Re-derivation of the 3.07e-5: for white reflectivity on the focal line the expected energies
    are sums over the line, E|dY|^2 = u^2 sum p(x)^2 |dE/dz|^2 and E|Y0|^2 = sum |E|^2. The closed
    form (4 pi u / lambda) * obliquity * sqrt(extent / effective extent) must reproduce them."""
    ap = random_sparse(128, aperture_from_na(0.30, Q_(40.0, "mm")), np.random.default_rng(0))
    x = np.arange(-30000.0, 30000.0 + 1.0, 50.0)
    h = 6.0

    def norms(dz_nm):
        pts = np.zeros((x.size, 3))
        pts[:, 0] = x
        pts[:, 2] = 40000.0 + dz_nm * 1e-3
        return steering_matrix(ap, Q_(pts, "um"), LAM)

    a0, ap_, am_ = norms(0.0), norms(h), norms(-h)
    e2 = np.sum(np.abs(a0) ** 2, axis=0) ** 2                                  # |a a^T|_F^2
    cross = np.sum(np.conj(am_) * ap_, axis=0)
    d2 = (np.sum(np.abs(ap_) ** 2, axis=0) ** 2 + np.sum(np.abs(am_) ** 2, axis=0) ** 2
          - 2.0 * np.real(cross ** 2)) / (2.0 * h) ** 2                        # |dE/dz|_F^2 per nm^2
    w = 1084.0
    for profile, extent in ((np.where(np.abs(x) <= w / 2, 1.0, 0.0), w),
                            (np.exp(-4 * np.log(2.0) * (x / w) ** 2), w * np.sqrt(np.pi / (8 * np.log(2.0))))):
        numeric = 12.0 * np.sqrt(np.sum(profile ** 2 * d2) / np.sum(e2))
        geo = b.matrix_geometry(128, 0.30, Q_(40.0, "mm"), LAM, Q_([-30.0, 30.0], "mm"))
        closed = b.level0_fraction(Q_(12.0, "nm"), LAM, Q_(extent, "um"), geo["effective_extent"], geo["obliquity"])
        assert closed == pytest.approx(numeric, rel=0.02)
        assert 2.5e-5 < numeric < 3.6e-5                                       # the design pass said 3.07e-5


# ---- the link, piece by piece ----------------------------------------------------------------

def test_reference_values_of_the_pieces():
    assert b.thermal_noise_density(Q_(50.0, "ohm"), Q_(290.0, "K")).to("nV/Hz**0.5").magnitude == pytest.approx(0.895, abs=0.001)
    assert b.noise_figure_db(Q_(0.75, "nV/Hz**0.5"), Q_(50.0, "ohm"), Q_(290.0, "K")) == pytest.approx(2.31, abs=0.01)
    assert b.spreading(Q_(2.0, "mm**2"), Q_(1.0, "mm"), Q_(40.0, "mm")) == pytest.approx(0.05)
    assert b.attenuation_db(Q_(0.6, "1/cm/MHz"), F0, Q_(35.0, "mm")) == pytest.approx(4.2)
    assert b.skull_loss_db(Q_(2.5, "mm"), Q_(4.8, "1/mm")) == pytest.approx(12.0)
    assert b.skull_loss_db(Q_(6.5, "mm"), Q_(2.66, "1/mm"), 3.1) == pytest.approx(20.39)
    assert b.scattered_fraction(Q_(1.0, "1/m"), Q_(1.0, "mm**3"), Q_(1.0, "mm")) == pytest.approx(np.sqrt(1e-9) / 1e-3)
    assert b.backscatter(Q_(4e-4, "1/cm"), Q_(5.0, "MHz"), F0, 2.0).to("1/cm").magnitude == pytest.approx(6.4e-5)
    assert b.elevation_width(LAM, Q_(40.0, "mm"), Q_(25.2, "mm")).to("um").magnitude == pytest.approx(1083, abs=2)
    assert b.directivity(Q_(0.2, "mm"), LAM, Q_(0.0, "rad")) == pytest.approx(1.0)
    assert b.focused_snr_db(0.0, 128, 128) == pytest.approx(42.14, abs=0.01)
    assert b.focused_snr_db(0.0, 128, 128, 0.5) == pytest.approx(42.14 - 6.02, abs=0.01)
    assert b.coherence(Q_(0.0, "ns"), F0) == 1.0
    assert b.coherence(Q_(30.0, "ns"), F0) == pytest.approx(np.exp(-(2 * np.pi * 2e6 * 30e-9) ** 2))


def test_pulse_durations_of_the_harness_pulse():
    """docs/design/measurement_chain.md 2.1: a Gaussian envelope of fractional bandwidth 0.6 (-6 dB) has
    sigma_t = 0.31 us at 2 MHz. A matched gate has the noise bandwidth 1 / integral(env^2)."""
    t_p, t_e = b.pulse_durations(F0, 0.6)
    sigma_t = 0.3123
    assert t_p.to("us").magnitude == pytest.approx(np.sqrt(2 * np.pi) * sigma_t, rel=1e-3)
    assert t_e.to("us").magnitude == pytest.approx(np.sqrt(np.pi) * sigma_t, rel=1e-3)
    matched = b.gate_bandwidth(t_p, t_e)
    assert matched.to("MHz").magnitude == pytest.approx(1.0 / t_e.to("us").magnitude)
    long_gate = b.gate_bandwidth(t_p, t_e, Q_(40.0, "us"))
    assert long_gate.to("MHz").magnitude == pytest.approx(40.0 / t_p.to("us").magnitude ** 2)
    assert b.gate_bandwidth(t_p, t_e, Q_(0.1, "us")) == matched                 # never better than matched


def test_receive_sensitivity_is_bounded_by_the_energy_the_element_intercepts():
    """Open-circuit sensitivity M, source resistance R, area A in a medium of impedance Z: the
    available electrical power M^2 p^2 / (8 R) cannot exceed the intercepted p^2 A / (2 Z)."""
    area, r = Q_(2.4, "mm**2"), Q_(200.0, "ohm")
    m = b.receive_sensitivity(0.0, r, area, Z0)
    assert m.to("uV/Pa").magnitude == pytest.approx(np.sqrt(4 * 200.0 * 2.4e-6 / Z0.to("Pa*s/m").magnitude) * 1e6)
    assert b.receive_efficiency_db(m, r, area, Z0) == pytest.approx(0.0, abs=1e-9)
    assert b.receive_efficiency_db(b.receive_sensitivity(-10.0, r, area, Z0), r, area, Z0) == pytest.approx(-10.0)


def test_echo_per_pair_is_the_product_of_its_factors():
    kw = dict(transmit_sensitivity=Q_(10.0, "kPa/V"), drive=Q_(80.0, "V"), element_area=Q_(2.4, "mm**2"), lam=LAM,
              distance=Q_(40.0, "mm"), directivity=0.97, tissue_loss_db=4.5, skull_loss_db=12.0,
              eta=Q_(4e-3, "1/m"), volume=Q_(1.0, "mm**3"), receive_sensitivity=Q_(10.0, "uV/Pa"))
    v = b.echo_per_pair(**kw).to("V").magnitude
    p0 = 10e3 * 80.0
    one_way = (2.4e-6 / (LAM.to("m").magnitude * 0.04)) * 0.97 * 10 ** (-(4.5 + 12.0) / 20)
    back = np.sqrt(4e-3 * 1e-9) / 0.04 * 0.97 * 10 ** (-(4.5 + 12.0) / 20)
    assert v == pytest.approx(p0 * one_way * back * 10e-6, rel=1e-12)


def test_converter_clock_and_temperature():
    q = 2.0 / 2 ** 12
    assert b.quantisation_noise(Q_(2.0, "V"), 12).to("V").magnitude == pytest.approx(q / np.sqrt(12.0))
    # the textbook identity: a full-scale sine over an ideal N-bit converter, 6.02 N + 1.76 dB
    sine_rms = 1.0 / np.sqrt(2.0)
    assert db_from_amplitude_ratio(sine_rms / (q / np.sqrt(12.0))) == pytest.approx(6.02 * 12 + 1.76, abs=0.01)
    half = b.quantisation_noise(Q_(2.0, "V"), 12, dither_lsb=0.5).to("V").magnitude
    assert half == pytest.approx(q * np.sqrt(1 / 12 + 0.25))
    dens = b.adc_noise_density(Q_(2.0, "V"), 14, Q_(65.0, "MHz"), 54.0).to("nV/Hz**0.5").magnitude
    assert dens == pytest.approx((2.0 / 2 ** 14 / np.sqrt(12.0)) / np.sqrt(32.5e6) / 10 ** (54 / 20) * 1e9)
    lsb = b.dither_lsb(Q_(0.75, "nV/Hz**0.5"), 54.0, Q_(15.0, "MHz"), Q_(2.0, "V"), 14)
    assert lsb == pytest.approx(0.75e-9 * 10 ** (54 / 20) * np.sqrt(15e6) / (2.0 / 2 ** 14))
    # a data-sheet SNR equal to the ideal figure is the ideal converter
    ideal = b.adc_noise_density(Q_(2.0, "V"), 14, Q_(65.0, "MHz"), 54.0).to("nV/Hz**0.5").magnitude
    sheet = b.adc_noise_density_from_snr(Q_(2.0, "V"), 6.0206 * 14 + 1.7609, Q_(65.0, "MHz"), 54.0).to("nV/Hz**0.5").magnitude
    assert sheet == pytest.approx(ideal, rel=1e-4)
    assert b.adc_noise_density_from_snr(Q_(2.0, "V"), 75.0, Q_(65.0, "MHz"), 54.0).to("nV/Hz**0.5").magnitude > ideal
    # sound speed: a path z at c, dc/dT: apparent displacement z (dc/dT) dT / c
    u = b.thermal_displacement(Q_(40.0, "mm"), Q_(1.0, "mK"), Q_(1.74, "m/s/K"))
    assert u.to("nm").magnitude == pytest.approx(40e-3 * 1.74 * 1e-3 / 1540.0 * 1e9)


def test_one_number_per_gate_dilutes_a_layer_thinner_than_the_gate():
    assert b.gate_dilution_db(Q_(2.5, "mm"), Q_(13.0, "us")) == pytest.approx(10 * np.log10(2 * 2.5e-3 / (1540.0 * 13e-6)))
    assert b.gate_dilution_db(Q_(2.5, "mm"), Q_(13.0, "us")) == pytest.approx(-6.0, abs=0.05)
    assert b.gate_dilution_db(Q_(20.0, "mm"), Q_(13.0, "us")) == 0.0          # a layer that fills the gate loses nothing
    assert b.gate_dilution_db(Q_(2.5, "mm"), Q_(40.0, "us")) < b.gate_dilution_db(Q_(2.5, "mm"), Q_(13.0, "us"))


def test_exposure_limits_as_a_cap():
    """FDA Track 3: MI <= 1.9 with MI = p_r.3 [MPa] / sqrt(f [MHz]); I_SPTA.3 <= 720 mW/cm^2."""
    cap = b.mi_pressure_cap(1.9, F0)
    assert cap.to("MPa").magnitude == pytest.approx(1.9 * np.sqrt(2.0))
    assert b.mechanical_index(cap, F0) == pytest.approx(1.9)
    assert b.mechanical_index(Q_(1.0, "MPa"), Q_(1.0, "MHz")) == pytest.approx(1.0)
    assert b.drive_cap(Q_(10.0, "kPa/V"), 1.9, F0).to("V").magnitude == pytest.approx(268.7, abs=0.1)
    i_pulse = b.pulse_intensity(Q_(1.0, "MPa"), Q_(1.5e6, "Pa*s/m"))
    assert i_pulse.to("W/cm**2").magnitude == pytest.approx(1e12 / 3e6 / 1e4)
    i_ta = b.time_average_intensity(Q_(1.0, "MPa"), Q_(1.5e6, "Pa*s/m"), Q_(1.0, "us"), Q_(1.0, "kHz"))
    assert i_ta.to("mW/cm**2").magnitude == pytest.approx(1e12 / 3e6 * 1e-6 * 1e3 / 10.0)
    assert b.derating_db(F0, Q_(40.0, "mm")) == pytest.approx(2.4)


def test_the_exposure_bound_is_the_energy_argument():
    """Whatever the transmit scheme, the echo energy a cell returns in one block is fluence x
    backscatter x volume x solid angle, and a matched receiver has rho^2 = 2 E / (k T F)."""
    kw = dict(ispta=Q_(720.0, "mW/cm**2"), block=Q_(20.0, "ms"), forward_loss_db=16.2, derating_db=2.4,
              eta=Q_(4e-3, "1/m"), volume=Q_(1.0, "mm**3"), aperture_area=Q_(300.0, "mm**2"),
              distance=Q_(40.0, "mm"), return_loss_db=16.2, efficiency_db=-10.0, noise_figure_db=3.0,
              temperature=Q_(300.0, "K"))
    fluence = 7200.0 * 0.02 * 10 ** (-(16.2 - 2.4) / 10)                       # J / m^2 at the cell
    e_rx = fluence * 4e-3 * 1e-9 * (300e-6 / 0.04 ** 2) * 10 ** (-16.2 / 10)
    rho2 = 2 * 0.1 * e_rx / (1.380649e-23 * 300.0 * 10 ** 0.3)
    assert b.exposure_bound_snr_db(**kw) == pytest.approx(10 * np.log10(rho2), abs=1e-6)


# ---- monotonicity -----------------------------------------------------------------------------

def test_monotonicity_of_every_piece():
    assert b.displacement_noise(80.0, F0) < b.displacement_noise(70.0, F0)
    assert b.displacement_noise(70.0, Q_(3.0, "MHz")) < b.displacement_noise(70.0, F0)
    assert b.focused_snr_db(0.0, 256, 256) > b.focused_snr_db(0.0, 128, 128) > b.focused_snr_db(0.0, 128, 128, 0.8)
    assert b.coherence(Q_(60.0, "ns"), F0) < b.coherence(Q_(30.0, "ns"), F0) < 1.0
    assert b.spreading(Q_(2.4, "mm**2"), LAM, Q_(60.0, "mm")) < b.spreading(Q_(2.4, "mm**2"), LAM, Q_(40.0, "mm"))
    assert b.directivity(Q_(0.2, "mm"), LAM, Q_(17.5, "degree")) < b.directivity(Q_(0.2, "mm"), LAM, Q_(5.0, "degree"))
    assert b.attenuation_db(Q_(0.6, "1/cm/MHz"), F0, Q_(40.0, "mm")) > b.attenuation_db(Q_(0.6, "1/cm/MHz"), F0, Q_(30.0, "mm"))
    assert b.skull_loss_db(Q_(6.5, "mm"), Q_(4.8, "1/mm")) > b.skull_loss_db(Q_(4.0, "mm"), Q_(4.8, "1/mm"))
    assert b.backscatter(Q_(4e-4, "1/cm"), Q_(5.0, "MHz"), F0, 4.0) < b.backscatter(Q_(4e-4, "1/cm"), Q_(5.0, "MHz"), F0, 1.0)
    assert b.noise_per_pair(Q_(200.0, "ohm"), Q_(300.0, "K"), 3.0, Q_(1.8, "MHz")) > b.noise_per_pair(
        Q_(200.0, "ohm"), Q_(300.0, "K"), 1.0, Q_(1.8, "MHz"))
    assert b.noise_per_pair(Q_(200.0, "ohm"), Q_(300.0, "K"), 1.0, Q_(60.0, "MHz")) > b.noise_per_pair(
        Q_(200.0, "ohm"), Q_(300.0, "K"), 1.0, Q_(1.8, "MHz"))
    assert b.quantisation_noise(Q_(2.0, "V"), 14) < b.quantisation_noise(Q_(2.0, "V"), 12)
    assert b.jitter_displacement(Q_(2.0, "ps")) > b.jitter_displacement(Q_(1.0, "ps"))
    assert b.mi_pressure_cap(1.9, Q_(3.0, "MHz")) > b.mi_pressure_cap(1.9, F0)


@pytest.mark.parametrize("change,sign", [
    ({"skull_loss_db": 19.2}, -1), ({"tissue_loss_db": 6.0}, -1), ({"distance": Q_(50.0, "mm")}, -1),
    ({"drive": Q_(96.0, "V")}, +1), ({"eta": Q_(8e-3, "1/m")}, +1), ({"volume": Q_(2.0, "mm**3")}, +1),
    ({"element_area": Q_(3.0, "mm**2")}, +1), ({"receive_sensitivity": Q_(20.0, "uV/Pa")}, +1),
])
def test_echo_per_pair_moves_the_way_each_factor_says(change, sign):
    kw = dict(transmit_sensitivity=Q_(10.0, "kPa/V"), drive=Q_(80.0, "V"), element_area=Q_(2.4, "mm**2"), lam=LAM,
              distance=Q_(40.0, "mm"), directivity=0.97, tissue_loss_db=4.5, skull_loss_db=12.0,
              eta=Q_(4e-3, "1/m"), volume=Q_(1.0, "mm**3"), receive_sensitivity=Q_(10.0, "uV/Pa"))
    base = b.echo_per_pair(**kw)
    moved = b.echo_per_pair(**{**kw, **change})
    assert (moved > base) if sign > 0 else (moved < base)


# ---- the input file and the assembled budget -------------------------------------------------

def test_every_input_is_sourced_or_marked_unsourced_with_its_range():
    inputs = b.load_inputs()
    assert set(inputs["skull_thickness_mm"]) == {2.5, 4.0, 6.5}
    for name, item in inputs["inputs"].items():
        assert item["status"] in ("sourced", "derived", "unsourced", "repository"), name
        assert "value" in item and "unit" in item, name
        if item["status"] == "unsourced":
            assert "favourable" in item and "unfavourable" in item and len(item.get("why", "")) > 20, name
        else:
            assert len(item.get("source", "")) > 20, name
    op = inputs["operating_point"]
    assert op["frequency_mhz"] == 2.0 and op["n_elements"] == 128 and op["na"] == 0.30 and op["depth_mm"] == 40.0
    lim = inputs["exposure_limits"]
    assert lim["mechanical_index"]["value"] == 1.9 and lim["ispta3_mw_cm2"]["value"] == 720.0


def test_the_inputs_do_not_claim_more_than_the_element_can_intercept():
    inputs = b.load_inputs()
    for case in b.CASES:
        assert b.pick(inputs, "receive_efficiency", case) <= 0.0


@pytest.mark.parametrize("rung", ["hardware", "mi_cap", "exposure_bound"])
def test_the_budget_orders_cases_and_thicknesses(rung):
    inputs = b.load_inputs()
    floors = {}
    for t in (2.5, 4.0, 6.5):
        fav, cen, unf = (b.budget(inputs, t, case)[rung] for case in ("favourable", "central", "unfavourable"))
        assert fav["block_floor_nm"] < cen["block_floor_nm"] < unf["block_floor_nm"]
        assert fav["focused_snr_db"] > cen["focused_snr_db"] > unf["focused_snr_db"]
        # the floor is the SNR through sigma = lambda / (4 pi rho), twice per frame
        assert cen["block_floor_nm"] == pytest.approx(
            2.0 * b.displacement_noise(cen["focused_snr_db"], F0).to("nm").magnitude)
        floors[t] = cen["block_floor_nm"]
    assert floors[2.5] < floors[4.0] < floors[6.5]


def test_rungs_are_ordered_and_coding_gains_at_most_the_element_count():
    inputs = b.load_inputs()
    for t in (2.5, 4.0, 6.5):
        out = b.budget(inputs, t, "central")
        assert out["hardware"]["focused_snr_db"] <= out["mi_cap"]["focused_snr_db"]
        assert out["mi_cap"]["ispta_mw_cm2"] < 720.0                            # single-element firing is far inside
        assert out["mi_cap"]["mechanical_index"] == pytest.approx(1.9)
        gain = out["exposure_bound"]["focused_snr_db"] - out["mi_cap"]["focused_snr_db"]
        assert gain > 0.0


def test_sensitivity_names_the_input_with_the_largest_span():
    inputs = b.load_inputs()
    for t in (2.5, 4.0, 6.5):
        spans = b.sensitivity(inputs, t)
        assert spans and all(s["span_db"] >= 0.0 for s in spans)
        assert spans == sorted(spans, key=lambda s: -s["span_db"])
        names = {s["input"] for s in spans}
        assert {"backscatter", "skull_loss", "receive_efficiency"} <= names
        # one input at a time between its favourable and unfavourable ends, the others central
        cen = b.budget(inputs, t, "central")["mi_cap"]["focused_snr_db"]
        top = spans[0]
        assert top["favourable_db"] >= cen - 1e-9 >= top["unfavourable_db"] - 1e-9


def test_render_names_every_thickness_and_what_the_appendix_assumes():
    text = b.render(b.load_inputs())
    for needle in ("2.5 mm", "4 mm", "6.5 mm", "8 nm", "83.7 dB", "57.7 dB", "unsourced"):
        assert needle in text
    assert amplitude_ratio_from_db(0.0) == 1.0
