"""Depth as a coordinate (forward/operator_xz.py): the patch operator with its second axis along
z instead of along the second lateral dimension.

Fixed before the code (the track's brief): one depth row of OperatorXZ at the focal depth equals
the 1-D Operator (K, dK/dx) to 1e-12; dK/dz agrees with a finite difference; a lone source off
the focal plane, fitted in x and z by the unchanged 2-D detection, fit and bound, attains its
bound within 1.10 on each axis with no bias beyond three standard errors.
"""

import dataclasses

import numpy as np
import pytest

from asterism.estimator import detect2d, fit2d
from asterism.estimator.no_null import no_null
from asterism.estimator.whiten import Whitener
from asterism.forward.noise import sample, sigma_for_rho_agg
from asterism.forward.operator_xz import OperatorXZ, axial_width
from asterism.forward.primitives import Centroid
from asterism.forward.primitives2d import Centroid2D
from asterism.forward.steering import point_source_matrix
from asterism.units import Q_
from helpers import LAM, W_UM, Z, make_operator, make_whitener

TOL = 1e-12                    # one depth row against the 1-D operator
STRETCH = 11.5
ATTAIN = 1.10                  # rms / CRB on each axis


def rel(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


@pytest.fixture(scope="module")
def op1():
    return make_operator(n=64)                         # the 1-D harness: 64 elements on a line, 60 mm, gained


@pytest.fixture(scope="module")
def row(op1):
    """One depth row, at the focal depth, on the 1-D nodes."""
    return OperatorXZ(op1.aperture_tx, op1.aperture_rx, LAM, Z, Q_([[-30.0, 30.0], [0.0, 0.0]], "mm"),
                      spacing=Q_(50.0, "um")).with_gains(op1.gain_tx, op1.gain_rx)


@pytest.fixture(scope="module")
def xz(op1):
    """x within 5 mm of the axis, depth within 5.75 mm of the focal plane (y = +-0.5 mm at a
    stretch of 11.5), 100 um nodes: 10 depth rows of 100."""
    return OperatorXZ(op1.aperture_tx, op1.aperture_rx, LAM, Z, Q_([[-5.0, 5.0], [-0.5, 0.5]], "mm"),
                      spacing=Q_(100.0, "um"), stretch=STRETCH).with_gains(op1.gain_tx, op1.gain_rx)


THETA = Centroid2D(Q_(1234.5, "um"), Q_(210.0, "um"), 0.7 - 0.2j, 0)       # 2.415 mm behind the focal plane


def test_one_depth_row_at_the_focal_depth_is_the_1d_operator(op1, row):
    assert isinstance(row, OperatorXZ) and row.grid_shape == (1, 1200) and row.free_axes == (0,)
    assert np.array_equal(row.grid[:, 0], op1.grid) and not row.grid[:, 1].any()
    assert rel(row.A_tx, op1.A_tx) <= TOL and rel(row.A_rx, op1.A_rx) <= TOL
    for x_um in (0.0, 1234.5, -5258.0, 21000.0, -29990.0):
        th1 = Centroid(Q_(x_um, "um"), 0.7 - 0.2j, 0)
        th2 = Centroid2D(Q_(x_um, "um"), Q_(0.0, "um"), 0.7 - 0.2j, 0)
        assert rel(row.K(th2), op1.K(th1)) <= TOL
        assert rel(row.dK_dx(th2), op1.dK_dx(th1)) <= TOL


def test_an_off_plane_point_is_the_three_dimensional_steering_and_stays_rank_one(op1, xz):
    z_um = 40000.0 + STRETCH * 210.0
    assert xz.depth_um(210.0) == pytest.approx(z_um, rel=1e-15)
    ap = op1.aperture_tx
    Y = point_source_matrix(ap, ap, Q_([1234.5, 0.0, z_um], "um"), LAM, amplitude=0.7 - 0.2j)
    assert rel(xz.K(THETA), op1.gain_tx[:, None] * Y * op1.gain_rx[None, :]) <= TOL
    s = np.linalg.svd(xz.K(THETA), compute_uv=False)
    assert s[1] / s[0] < 1e-14                                             # E.7 holds at any depth


def test_dK_dz_matches_a_finite_difference(xz):
    def shifted(attr, h):
        return dataclasses.replace(THETA, **{attr: getattr(THETA, attr) + Q_(h, "um")})
    for attr, an in (("x", xz.dK_dx(THETA)), ("y", xz.dK_dy(THETA))):
        fd = (xz.K(shifted(attr, 0.01)) - xz.K(shifted(attr, -0.01))) / 0.02
        assert rel(an, fd) < 1e-6
    # in true depth, by moving the focal plane itself: a check that does not know the stretch
    h = 0.05
    up, down = (dataclasses.replace(xz, focal_depth=Z + Q_(s * h, "um")) for s in (1.0, -1.0))
    assert rel(xz.dK_dz(THETA), (up.K(THETA) - down.K(THETA)) / (2 * h)) < 1e-6
    assert rel(xz.dK_dy(THETA), STRETCH * xz.dK_dz(THETA)) < 1e-14
    assert rel(xz.dK(THETA, 1), xz.dK_dy(THETA)) == 0.0 and rel(xz.dK(THETA, 0), xz.dK_dx(THETA)) == 0.0


def test_grid_nodes_are_points_of_the_x_z_plane(xz):
    assert xz.grid_shape == (10, 100) and xz.free_axes == (0, 1)
    j = 777
    assert np.allclose(xz.node_response(j), xz.point_response(*xz.grid[j]), rtol=1e-12, atol=0)
    f = np.zeros(xz.n_nodes)
    f[j] = 1.0
    assert np.allclose(xz.response(f), xz.cell * xz.node_response(j))
    bare = xz.with_gains(None)
    assert isinstance(bare, OperatorXZ) and bare.stretch == STRETCH and bare.gain_tx is None
    with pytest.raises(ValueError, match="stretch"):
        dataclasses.replace(xz, stretch=0.0)


def test_axial_width_is_measured_in_true_depth(op1, xz):
    """The two-way FWHM along z through a point; the stretch only rescales the coordinate."""
    ap = op1.aperture_tx
    wz = axial_width(ap, ap, Q_([0.0, 0.0, 40000.0], "um"), LAM, Q_(20.0, "mm"))
    assert 8000.0 < wz.to("um").magnitude < 18000.0          # first-order estimate of the design pass: 12.5 mm
    half = wz.to("um").magnitude / 2 / STRETCH               # half a width along y: the response is near one half
    E0, E1 = xz.with_gains(None).point_response(0.0, 0.0), xz.with_gains(None).point_response(0.0, half)
    c = abs(np.vdot(E0, E1)) / np.vdot(E0, E0).real
    assert 0.35 < c < 0.65


def test_no_null_is_a_whitener_that_changes_nothing(xz):
    W = no_null(xz.shape)
    assert isinstance(W, Whitener) and W.n_clutter_modes == 0 and W.null_cost_db == 0.0
    K = xz.K(THETA)
    assert np.array_equal(W.apply(K), K) and np.array_equal(W.apply_model(K), K)


@pytest.mark.parametrize("null", ["none", "focal_sheet"])
def test_a_lone_off_plane_source_attains_its_bound_in_x_and_z(op1, xz, null):
    """60 dB (the source's own matched-filter SNR), the unchanged detect2d / fit2d / crb2d on the
    stretched grid. ``focal_sheet`` is the 1-D harness's clutter null (a sheet at the focal
    depth): the off-plane source goes through it like any other matrix.

    800 noise draws: a ratio of rms to bound has a standard error of 1 / sqrt(2 n), so the 1.10
    mark is four standard errors from an efficient fit. As first written this test drew 200
    (two standard errors) and read 1.102 on z without a null; 2,000 draws of the same stream
    read 0.960 / 1.012 (x / z) without a null and 0.976 / 0.981 with the focal sheet. The mark
    did not move."""
    W = no_null(xz.shape) if null == "none" else make_whitener(op1)
    theta = dataclasses.replace(THETA, amplitude=12.0 * np.exp(0.7j))
    Y0 = xz.K(theta)
    u0 = W.apply_model(xz.K(xz.unit_amplitude(theta))).reshape(-1)
    sigma = sigma_for_rho_agg(u0 / np.linalg.norm(u0), Y0, 60.0)
    grid = Q_(xz.grid, "um")
    rng = np.random.default_rng(25)
    err, crb = [], []
    for _ in range(800):
        r = W.apply(Y0 + sample(Y0.shape, sigma, rng))
        em = detect2d.evidence_map(r, xz, W, grid, sigma, "centroid")
        cand = detect2d.strongest_isolated({"centroid": em}, grid, W_UM, ("centroid",))
        f = fit2d.profile_likelihood(r, cand, xz, W, sigma)
        assert cand.isolated and f.converged
        err.append([f.theta.x.to("um").magnitude - 1234.5, f.theta.y.to("um").magnitude - 210.0])
        crb.append(f.position_std.to("um").magnitude)
    err, crb = np.asarray(err), np.asarray(crb)
    ratio = np.sqrt(np.mean(err**2, axis=0)) / np.sqrt(np.mean(crb**2, axis=0))
    assert np.all(ratio <= ATTAIN), f"rms / CRB = {ratio} (x, stretched z), {null}"
    assert np.all(np.abs(err.mean(axis=0)) < 3 * err.std(axis=0) / np.sqrt(err.shape[0]))
    # the bound in true depth is the stretched one times the stretch: about ten lateral bounds
    assert 5.0 < STRETCH * np.mean(crb[:, 1]) / np.mean(crb[:, 0]) < 40.0
