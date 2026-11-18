"""Must-pass plumbing of the channel path (docs/design/measurement_chain.md, section 5): traces from
the synthesiser, through the front end, against the harness's operator. The tolerances were
fixed before the code was written and are not to be loosened: a failure means the front end,
the synthesiser or ``forward.operator`` is wrong, and the test says which matrix it compared."""

import dataclasses

import numpy as np
import pytest

from asterism.acquisition import frontend
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.operator import Operator
from asterism.forward.primitives import Centroid
from asterism.forward.skull import sample_screen
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, wavelength
from asterism.synth.fmc import Pulse, echo_window, synthesise
from asterism.synth.scatter import displaced, isolated, sheet
from asterism.units import Q_

STATIC_TOL = 1e-9             # static scatterer, no gate, against Operator.K
GATED_TOL = 1e-6              # the same through a gate that holds the echo by 6 sigma_t
SHIFT_TOL = 1e-6              # 12 nm shift, on minus off, against the displacement kernel
SIGMA_TOL = 0.02              # entry sigma against its prediction

F0, C, FS = Q_(2.0, "MHz"), Q_(1540.0, "m/s"), Q_(8.0, "MHz")
LAM = wavelength(F0, C)
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")
RECORD = Q_([44.0, 84.0], "us")
T0 = Q_(44.0, "us")
PULSE = Pulse(F0)
CHI = 0.7 - 0.2j


def _op(n=24, seed=0):
    ap = random_sparse(n, aperture_from_na(0.30, Z), np.random.default_rng(seed))
    sc = sample_screen(1, n, n, 0.3, np.random.default_rng(seed + 1))
    return Operator(ap, ap, LAM, Z, ROI).with_gains(sc.gain_tx[0], sc.gain_rx[0])


def _matrix(op, medium, gate=None):
    ap = op.aperture_tx
    y = synthesise(ap, ap, medium, FS, F0, RECORD, C, gain_tx=op.gain_tx, gain_rx=op.gain_rx)
    return frontend.demodulate(y, FS, F0, t0=T0, gate=gate, pulse_gain=PULSE.gain)


def _gate(op, medium, sigmas):
    return frontend.gate_around(echo_window(op.aperture_tx, op.aperture_rx, medium, C), sigmas * PULSE.sigma_t)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# -- the gate ------------------------------------------------------------------------------

def test_gate_is_one_on_its_flat_part_and_follows_time_not_sample_index():
    gate = Q_([50.0, 70.0], "us")
    w = frontend.gate_window(320, FS, T0, gate, taper=0.25)
    t = 44.0 + np.arange(320) / 8.0
    f0, f1 = frontend.flat_part(gate, 0.25).to("us").magnitude
    assert (f0, f1) == (52.5, 67.5)
    assert np.all(w[(t >= f0) & (t <= f1)] == 1.0) and np.all(w[(t < 50.0) | (t > 70.0)] == 0.0)
    assert np.all((w >= 0) & (w <= 1)) and np.allclose(w[:257], w[256::-1], rtol=0, atol=1e-12)   # symmetric about 60 us
    later = frontend.gate_window(320, FS, Q_(46.0, "us"), gate, taper=0.25)
    assert np.allclose(later[:-16], w[16:], rtol=0, atol=1e-15)
    assert np.all(frontend.gate_window(7, FS, T0) == 1.0)


def test_gate_around_puts_the_window_plus_margin_on_the_flat_part():
    g = frontend.gate_around(Q_([52.0, 76.0], "us"), Q_(2.0, "us"), taper=0.25)
    assert np.allclose(frontend.flat_part(g, 0.25).to("us").magnitude, [50.0, 78.0])


# -- must pass: static reflectivity against Operator.K --------------------------------------

@pytest.mark.parametrize("x_um", [0.0, 12345.6, -20000.0])
def test_static_scatterer_equals_operator_K(x_um):
    op = _op()
    medium = isolated(Q_(x_um, "um"), Z, chi=CHI)
    K = op.K(Centroid(Q_(x_um, "um"), CHI, 0))
    assert _rel(_matrix(op, medium), K) < STATIC_TOL
    assert _rel(_matrix(op, medium, gate=_gate(op, medium, 6.0)), K) < GATED_TOL


def test_a_gate_that_clips_the_echo_is_seen():
    """The gated tolerance is not vacuous: with the flat part one sigma_t around the echo the
    matrix is off by far more than 1e-6."""
    op = _op()
    medium = isolated(Q_(0.0, "um"), Z, chi=CHI)
    K = op.K(Centroid(Q_(0.0, "um"), CHI, 0))
    assert _rel(_matrix(op, medium, gate=_gate(op, medium, 1.0)), K) > 1e-3


def test_static_sheet_equals_operator_response():
    op = _op()
    rng = np.random.default_rng(5)
    field = rng.normal(size=op.n_nodes) + np.cos(2 * np.pi * op.grid / 7000.0)
    medium = sheet(Q_(op.grid, "um"), Z, density=field)
    R = op.response(field)
    assert _rel(_matrix(op, medium), R) < STATIC_TOL
    assert _rel(_matrix(op, medium, gate=Q_([44.0, 84.0], "us")), R) < GATED_TOL


# -- must pass: a 12 nm shift against the displacement kernel -------------------------------

@pytest.mark.parametrize("x_um", [0.0, 10000.0, 20000.0])
def test_12nm_axial_shift_is_the_displacement_kernel(x_um):
    """On minus off for a scatterer moved from z to z + 12 nm, against the central difference
    of two Operators 6 nm either side of the mid-plane."""
    op = _op()
    rest = isolated(Q_(x_um, "um"), Z, chi=CHI)
    moved = displaced(rest, Q_([0.0, 0.0, 12.0], "nm"))
    gate = Q_([44.0, 84.0], "us")
    dY = frontend.lock_in(np.stack([_matrix(op, rest, gate), _matrix(op, moved, gate)]), [0.0, 1.0])
    mid = DisplacementOperator(dataclasses.replace(op, focal_depth=Z + Q_(6.0, "nm")), h=Q_(6.0, "nm"))
    assert _rel(dY, mid.K(Centroid(Q_(x_um, "um"), 12.0 * CHI, 0))) < SHIFT_TOL
    # the size of the modulation: 2 k u cos(theta) of the rest echo
    assert np.linalg.norm(dY) / np.linalg.norm(op.K(Centroid(Q_(x_um, "um"), CHI, 0))) == pytest.approx(
        4 * np.pi * 0.012 / 770.0, rel=0.12)


def test_one_sided_shift_differs_from_the_rest_plane_kernel_by_k_u():
    """Second order (measurement_chain 2.3): rest against displaced is the kernel half a step
    further on, a phase k u = 9.8e-5 at 12 nm; a symmetric pair about rest has no such term."""
    op = _op()
    rest = isolated(Q_(0.0, "um"), Z, chi=CHI)
    kernel = DisplacementOperator(op).K(Centroid(Q_(0.0, "um"), 12.0 * CHI, 0))
    one_sided = _matrix(op, displaced(rest, Q_([0.0, 0.0, 12.0], "nm"))) - _matrix(op, rest)
    symmetric = (_matrix(op, displaced(rest, Q_([0.0, 0.0, 6.0], "nm")))
                 - _matrix(op, displaced(rest, Q_([0.0, 0.0, -6.0], "nm"))))
    assert _rel(one_sided, kernel) == pytest.approx(2 * np.pi * 0.012 / 770.0, rel=0.1)
    assert _rel(symmetric, kernel) < SHIFT_TOL


def test_12nm_lateral_shift_is_the_lateral_kernel():
    op = _op()
    rest = isolated(Q_(5000.0, "um"), Z, chi=CHI)
    dY = (_matrix(op, displaced(rest, Q_([6.0, 0.0, 0.0], "nm")))
          - _matrix(op, displaced(rest, Q_([-6.0, 0.0, 0.0], "nm"))))
    lateral = DisplacementOperator(op, axis="lateral")
    assert _rel(dY, lateral.K(Centroid(Q_(5000.0, "um"), 12.0 * CHI, 0))) < SHIFT_TOL


# -- must pass: noise ---------------------------------------------------------------------

def test_entry_sigma_matches_sample_noise_within_2_percent():
    rng = np.random.default_rng(11)
    s = 3.0
    gate = Q_([50.0, 78.0], "us")
    y = rng.normal(0.0, s, size=(128, 128, 320))
    Y = frontend.demodulate(y, FS, F0, t0=T0, gate=gate, pulse_gain=PULSE.gain)
    predicted = frontend.entry_sigma(s, 320, FS, t0=T0, gate=gate, pulse_gain=PULSE.gain)
    measured = float(np.sqrt(np.mean(np.abs(Y) ** 2)))
    assert abs(measured / predicted - 1.0) < SIGMA_TOL
    assert abs(np.mean(Y**2)) / np.mean(np.abs(Y) ** 2) < 0.05              # circular
    ungated = frontend.entry_sigma(s, 320, FS, t0=T0, pulse_gain=PULSE.gain)
    assert ungated == pytest.approx(s * np.sqrt(320) / (8.0 * PULSE.gain.to("us").magnitude))
    assert predicted < ungated


def test_lock_in_is_the_on_off_difference_and_its_noise_is_predicted():
    rng = np.random.default_rng(2)
    rest, change = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5)), rng.normal(size=(4, 5)) * 1e-4
    ref = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=float)
    frames = rest[None] + ref[:, None, None] * change[None]
    assert np.allclose(frontend.lock_in(frames, ref), change, rtol=0, atol=1e-15)
    assert np.allclose(frontend.lock_in(frames, ref), frames[ref == 1].mean(axis=0) - frames[ref == 0].mean(axis=0),
                       rtol=0, atol=1e-15)
    uneven = np.array([0, 0, 0, 1, 0.5], dtype=float)                        # unbalanced, one partial frame
    assert np.allclose(frontend.lock_in(rest[None] + uneven[:, None, None] * change[None], uneven), change,
                       rtol=0, atol=1e-15)
    assert frontend.lock_in_sigma(1.0, ref) == pytest.approx(2.0 / np.sqrt(8))
    noise = rng.normal(size=(64, 4000))
    half = np.tile([0.0, 1.0], 32)
    assert np.std(frontend.lock_in(noise, half)) == pytest.approx(frontend.lock_in_sigma(1.0, half), rel=0.05)
    with pytest.raises(ValueError, match="constant"):
        frontend.lock_in(frames, np.ones(8))


def test_quantise_is_a_mid_tread_adc():
    q = frontend.quantise(np.array([0.0, 0.24, 0.26, -0.26, 0.74, 5.0, -5.0, 0.999]), bits=3, full_scale=2.0)
    assert frontend.lsb(3, 2.0) == 0.5
    assert np.array_equal(q, [0.0, 0.0, 0.5, -0.5, 0.5, 1.5, -2.0, 1.0])
    x = np.random.default_rng(0).uniform(-1.0, 1.0, size=200000)
    err = frontend.quantise(x, 12, 1.0) - x
    step = frontend.lsb(12, 1.0)
    assert np.max(np.abs(err[x < 1.0 - step])) <= step / 2 * (1 + 1e-9)
    assert np.std(err) == pytest.approx(step / np.sqrt(12.0), rel=0.02)


def test_quantise_mean_is_the_average_of_dithered_frames():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1.2, 1.2, size=400)                                   # runs into the clipping at both ends
    bits, full, dither = 4, 1.0, 0.07                                      # step 0.125, dither 0.56 steps
    frames = np.mean([frontend.quantise(x + rng.normal(0.0, dither, size=x.shape), bits, full) for _ in range(4000)], axis=0)
    assert np.max(np.abs(frames - frontend.quantise_mean(x, bits, full, dither))) < 6e-3      # 5 sd of the average
    assert np.array_equal(frontend.quantise_mean(x, bits, full, 0.0), frontend.quantise(x, bits, full))
    # with half a step of dither the staircase is a line plus a ripple of exp(-2 pi^2 / 4) / pi = 2.3e-3 steps
    step = frontend.lsb(12, 1.0)
    y = np.linspace(-0.5, 0.5, 20001)
    ripple = np.max(np.abs(frontend.quantise_mean(y, 12, 1.0, 0.5 * step) - y)) / step
    assert ripple == pytest.approx(np.exp(-np.pi**2 / 2) / np.pi, rel=0.02)
    assert np.max(np.abs(frontend.quantise(y, 12, 1.0) - y)) / step == pytest.approx(0.5, abs=0.01)
