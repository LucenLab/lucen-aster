"""The displacement kernel (forward/displacement.py): it is the derivative the derivation says
it is, it is rank 2, and the fit and the null take it in place of an Operator."""

import dataclasses

import numpy as np
import pytest

from asterism.estimator import detect, fit
from asterism.estimator.whiten import build_whitener
from asterism.forward.clutter import band_modes
from asterism.forward.displacement import DisplacementOperator
from asterism.forward.operator import Operator
from asterism.forward.primitives import Blob, Boundary, Centroid
from asterism.forward.skull import sample_screen, sample_smooth_screen
from asterism.forward.steering import steering_vector
from asterism.geometry.array import random_sparse
from asterism.geometry.na import aperture_from_na, k_max, wavelength
from asterism.units import Q_

LAM = wavelength(Q_(2.0, "MHz"))
Z = Q_(40.0, "mm")
ROI = Q_([-30.0, 30.0], "mm")
KC = Q_(0.18, "cycle_per_mm")
K_NM = 2 * np.pi / 770.0e3                    # wavenumber per nm


def _op(n=32, seed=0, gains=True):
    ap = random_sparse(n, aperture_from_na(0.30, Z), np.random.default_rng(seed))
    op = Operator(ap, ap, LAM, Z, ROI)
    if gains:
        sc = sample_screen(1, n, n, 0.3, np.random.default_rng(seed + 1))
        op = op.with_gains(sc.gain_tx[0], sc.gain_rx[0])
    return op


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _cosines(op, x_um):
    pos = op.aperture_tx.positions.to("um").magnitude
    d = np.array([x_um, 0.0, op.z])[None, :] - pos
    dist = np.linalg.norm(d, axis=1)
    return d[:, 2] / dist, d[:, 0] / dist


@pytest.mark.parametrize("x_um", [0.0, 10000.0, 20000.0])
def test_axial_kernel_is_minus_ik_times_the_sum_of_cosines(x_um):
    """dY_mq = -i k (cos theta_m + cos theta_q) a_m a_q to leading order in 1 / (k d) = 3e-3."""
    op = _op()
    D = DisplacementOperator(op).K(Centroid(Q_(x_um, "um"), 1.0 + 0j, 0))
    cos_t, _ = _cosines(op, x_um)
    lead = -1j * K_NM * (cos_t[:, None] + cos_t[None, :]) * op.point_response(x_um)
    assert np.linalg.norm(D - lead) / np.linalg.norm(lead) < 1e-2
    assert np.linalg.norm(D) / np.linalg.norm(op.point_response(x_um)) == pytest.approx(2 * K_NM, rel=0.12)


def test_lateral_kernel_is_the_position_derivative_and_is_weaker():
    op = _op()
    theta = Centroid(Q_(4000.0, "um"), 1.0 + 0j, 0)
    lat = DisplacementOperator(op, axis="lateral")
    assert _rel(lat.K(theta), op.dK_dx(theta) / 1000.0) < 1e-6                           # per nm against per um
    ax = DisplacementOperator(op).K(dataclasses.replace(theta, x=Q_(0.0, "um")))
    ratio = np.linalg.norm(ax) / np.linalg.norm(lat.K(dataclasses.replace(theta, x=Q_(0.0, "um"))))
    assert 6.0 < ratio < 9.5                                                              # derivation: 7.7


def test_kernel_is_rank_two_and_survives_element_gains():
    """A difference of two rank-1 matrices: s3 = 0. The second singular value is second order in
    the spread of cos(theta) (the first order is an apodisation of the rank-1 part)."""
    op = _op(gains=True)
    for x_um in (0.0, 20000.0):
        s = np.linalg.svd(DisplacementOperator(op).point_response(x_um), compute_uv=False)
        assert s[2] / s[0] < 1e-9
        assert 1e-6 < s[1] / s[0] < 1e-2


def test_h_is_small_enough_to_be_the_derivative():
    op = _op()
    theta = Centroid(Q_(7000.0, "um"), 1.0 + 0j, 0)
    a = DisplacementOperator(op, h=Q_(6.0, "nm")).K(theta)
    b = DisplacementOperator(op, h=Q_(60.0, "nm")).K(theta)
    assert np.linalg.norm(a - b) / np.linalg.norm(a) == pytest.approx((2 * K_NM * 60.0) ** 2 / 6, rel=0.2)   # 1.6e-7
    with pytest.raises(ValueError):
        DisplacementOperator(op, h=Q_(0.0, "nm"))
    with pytest.raises(ValueError):
        DisplacementOperator(op, axis="oblique")


@pytest.mark.parametrize("theta,attr", [(Centroid(Q_(1234.5, "um"), 0.7 - 0.2j, 0), "x"),
                                        (Blob(Q_(-800.0, "um"), Q_(300.0, "um"), 0.4 + 0.9j, 1), "x"),
                                        (Boundary(Q_(2100.0, "um"), Q_(50.0, "um"), 1.1 + 0.3j, 0j, 2), "x0")])
def test_position_derivative_matches_finite_difference(theta, attr):
    D = DisplacementOperator(_op())

    def at(s):
        return D.K(dataclasses.replace(theta, **{attr: getattr(theta, attr) + Q_(s, "um")}))

    # The kernel is itself a difference (2e-4 of the point response), so its round-off is 1e-12
    # relative and a 0.01 um step, the one test_operator uses, leaves 1e-5 of it in the finite
    # difference. 0.1 um: round-off 1e-6, truncation 1e-8 (centroid) to 7e-7 (50 um edge).
    step = 0.1
    fd = (at(step) - at(-step)) / (2 * step)
    an = D.dK_dx(theta)
    assert np.linalg.norm(an - fd) / np.linalg.norm(an) < 1e-5


def test_response_is_the_sheet_and_keeps_the_base_scale():
    op = _op()
    D = DisplacementOperator(op)
    field = np.cos(2 * np.pi * op.grid / 9000.0)
    direct = sum(f * op.dx * D.point_response(x) for f, x in zip(field[::150], op.grid[::150]))
    sparse = np.zeros(op.n_nodes)
    sparse[::150] = field[::150]
    assert _rel(D.response(sparse), direct) < 1e-9
    blob = Blob(Q_(-800.0, "um"), Q_(300.0, "um"), 1.0 + 0j, 0)
    assert _rel(D.K(blob), op.scale(blob) * D.response(op._blob_profiles(blob)[0])) < 1e-12
    assert D.shape == op.shape and D.n_nodes == op.n_nodes and D.dx == op.dx


def test_a_null_built_on_the_kernel_removes_sheet_clutter_and_the_point_null_does_not():
    """The harness's exactness, reproduced on the derivative kernel: clutter modes pushed through
    the same quadrature are nulled to round-off. The existing null, built on the point kernel,
    leaves the part of the clutter that the cos(theta) weighting moves out of its span."""
    op = _op(n=48)
    D = DisplacementOperator(op)
    kmax = k_max(LAM, 0.30)
    W_point, W_disp = build_whitener(op, KC, kmax), build_whitener(D, KC, kmax)
    assert W_disp.n_clutter_modes == W_point.n_clutter_modes == 21
    field = np.random.default_rng(3).normal(size=21) @ band_modes(Q_(op.grid, "um"), KC)
    dY = D.response(field)
    assert np.linalg.norm(W_disp.apply(dY)) < 1e-10 * np.linalg.norm(dY)
    left = np.linalg.norm(W_point.apply(dY)) / np.linalg.norm(dY)
    assert 1e-4 < left < 0.3


def test_fit_takes_the_kernel_and_recovers_position_and_displacement():
    op = _op(n=48)
    D = DisplacementOperator(op)
    W = build_whitener(op, KC, k_max(LAM, 0.30))
    truth = Centroid(Q_(3210.0, "um"), 12.0 * np.exp(0.4j), 0)
    r = W.apply(D.K(truth))
    sigma = np.linalg.norm(r) / 260.0
    cand = detect.Candidate(Q_(3225.0, "um"), 260.0, "centroid")
    f = fit.profile_likelihood(r, cand, D, W, sigma)
    assert abs(f.theta.x.to("um").magnitude - 3210.0) < 1e-3
    assert f.theta.amplitude == pytest.approx(truth.amplitude, rel=1e-6)
    assert np.linalg.norm(r - fit.nulled_model(f, D, W)) < 1e-6 * np.linalg.norm(r)
    g = fit.profile_likelihood(r, cand, op, W, sigma)                       # the point template on the same data
    assert np.linalg.norm(r - fit.nulled_model(g, op, W)) > 1e-3 * np.linalg.norm(r)


def test_with_gains_and_the_smooth_screen():
    op = _op(gains=False)
    sc = sample_screen(1, 32, 32, 0.3, np.random.default_rng(9))
    D = DisplacementOperator(op).with_gains(sc.gain_tx[0], sc.gain_rx[0])
    plain = DisplacementOperator(op).point_response(1000.0)
    assert _rel(D.point_response(1000.0), sc.gain_tx[0][:, None] * plain * sc.gain_rx[0][None, :]) < 1e-9
    field = sample_smooth_screen(32, 32, 0.3, 2, 0.1, (-30000.0, 30000.0), np.random.default_rng(4))
    DisplacementOperator(op.with_gains(field)).point_response(0.0)           # axial: the screen stays with the elements
    with pytest.raises(NotImplementedError):
        DisplacementOperator(op.with_gains(field), axis="lateral")


def test_steering_phase_sign_is_the_one_the_kernel_differentiates():
    """exp(-i k d): moving the scatterer away retards the phase."""
    op = _op(gains=False)
    a0 = steering_vector(op.aperture_tx, Q_([0.0, 0.0, 40000.0], "um"), LAM)
    a1 = steering_vector(op.aperture_tx, Q_([0.0, 0.0, 40000.012], "um"), LAM)
    assert np.all(np.angle(a1 / a0) < 0)
