"""The 2-D operator and its null: (a) a collinear aperture with a one-row grid IS the 1-D
harness, to 1e-10, from K to the fit; (b) the invariants that do not need a peel hold on a
patch -- rank 1 through a screen, analytic derivatives, band-limited clutter nulled to 1e-12.

The peel half of (a), CRB attainment and the detection scheme are in test_peel2d.py.
"""

import dataclasses

import numpy as np
import pytest

from asterism.estimator import detect, detect2d, fit, fit2d, whiten2d
from asterism.forward import clutter, clutter2d
from asterism.forward.operator2d import Operator2D
from asterism.forward.primitives import Centroid, SeparationViolation
from asterism.forward.primitives2d import Centroid2D, Scene2D, WProfile2D, assert_separation, generate_scene
from asterism.forward.psf2d import two_way_width
from asterism.geometry.array2d import random_sparse_disc, random_sparse_square
from asterism.metrics.crb import crb_position_std
from asterism.metrics.crb2d import crb_position_std_2d, fisher_position
from asterism.metrics.depth2d import ell_realised
from asterism.units import Q_
from helpers import KC, KMAX, LAM, W_UM, Z, assemble, make_operator, make_whitener
from helpers2d import W2D, D, patch_operator

TOL = 1e-10                      # acceptance (a): relative, fixed before the first run


def rel(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


# -- (a) the one-row case is the 1-D harness ------------------------------------------------

@pytest.fixture(scope="module")
def op1():
    return make_operator(n=64)                         # 64 elements on a line, 60 mm ROI, gained


@pytest.fixture(scope="module")
def op2(op1):
    """The same aperture and screen behind the 2-D operator, with a one-row grid."""
    roi = Q_([[-30.0, 30.0], [0.0, 0.0]], "mm")
    return Operator2D(op1.aperture_tx, op1.aperture_rx, LAM, Z, roi, spacing=Q_(50.0, "um")).with_gains(
        op1.gain_tx, op1.gain_rx)


@pytest.fixture(scope="module")
def W1(op1):
    return make_whitener(op1)


@pytest.fixture(scope="module")
def W2(op2):
    return whiten2d.build_whitener(op2, KC, KMAX)


def test_one_row_grid_and_steering_are_the_1d_ones(op1, op2):
    assert op2.grid_shape == (1, 1200) and op2.free_axes == (0,) and op2.cell == op1.dx
    assert np.array_equal(op2.grid[:, 0], op1.grid) and not op2.grid[:, 1].any()
    assert rel(op2.A_tx, op1.A_tx) <= TOL and rel(op2.A_rx, op1.A_rx) <= TOL


@pytest.mark.parametrize("x_um", [0.0, 1234.5, -5258.0, 21000.0, -29990.0])
def test_collinear_one_row_K_and_dK_dx_reproduce_the_1d_operator(op1, op2, x_um):
    th1 = Centroid(Q_(x_um, "um"), 0.7 - 0.2j, 0)
    th2 = Centroid2D(Q_(x_um, "um"), Q_(0.0, "um"), 0.7 - 0.2j, 0)
    assert rel(op2.K(th2), op1.K(th1)) <= TOL
    assert rel(op2.dK_dx(th2), op1.dK_dx(th1)) <= TOL
    # on the aperture's own line y enters only through y**2: no first-order information
    assert np.linalg.norm(op2.dK_dy(th2)) <= TOL * np.linalg.norm(op2.dK_dx(th2))


def test_one_row_clutter_modes_field_and_response_are_the_1d_ones(op1, op2):
    g1, gx, gy = Q_(op1.grid, "um"), Q_(op2.grid_x, "um"), Q_(op2.grid_y, "um")
    m1, m2 = clutter.band_modes(g1, KC), clutter2d.band_modes(gx, gy, KC)
    assert m2.shape == m1.shape == (21, 1200) and rel(m2, m1) <= TOL
    f1 = clutter.sample_field(g1, KC, Q_(8.0, "nm"), np.random.default_rng(3)).magnitude[0]
    f2 = clutter2d.sample_field(gx, gy, KC, Q_(8.0, "nm"), np.random.default_rng(3)).magnitude
    assert rel(f2, f1) <= TOL
    assert rel(op2.response(f2), op1.response(f1)) <= TOL


def test_one_row_projections_reproduce_the_1d_whitener(op1, op2, W1, W2):
    assert W2.n_clutter_modes == W1.n_clutter_modes == 21
    assert W2.null_cost_db == pytest.approx(W1.null_cost_db, rel=1e-9)
    rng = np.random.default_rng(0)
    Y = rng.normal(size=op1.shape) + 1j * rng.normal(size=op1.shape)
    assert rel(W2.apply(Y), W1.apply(Y)) <= TOL
    for x_um in (0.0, 1234.5, 21000.0):
        K1 = op1.K(Centroid(Q_(x_um, "um"), 1.0 + 0j, 0))
        K2 = op2.K(Centroid2D(Q_(x_um, "um"), Q_(0.0, "um"), 1.0 + 0j, 0))
        assert np.linalg.norm(W2.apply_model(K2) - W1.apply_model(K1)) <= TOL * np.linalg.norm(K1)


def test_one_row_evidence_and_fit_reproduce_the_1d_ones(op1, op2, W1, W2):
    theta = Centroid(Q_(1234.5, "um"), 12.0 * np.exp(0.7j), 0)
    Y, sigma, _, _ = assemble(op1, W1, [theta], 48.3, np.random.default_rng(1))
    r1, r2 = W1.apply(Y), W2.apply(Y)
    em1 = detect.evidence_map(r1, op1, W1, Q_(op1.grid, "um"), sigma, "centroid")
    em2 = detect2d.evidence_map(r2, op2, W2, Q_(op2.grid, "um"), sigma, "centroid")
    assert em2.exact and rel(em2.values, em1.values) <= TOL
    c1 = detect.strongest_isolated({"centroid": em1}, Q_(op1.grid, "um"), W_UM, ("centroid",))
    c2 = detect2d.strongest_isolated({"centroid": em2}, Q_(op2.grid, "um"), W_UM, ("centroid",))
    assert c2.node == c1.node and c2.isolated == c1.isolated
    assert c2.evidence == pytest.approx(c1.evidence, rel=TOL)
    f1 = fit.profile_likelihood(r1, c1, op1, W1, sigma)
    f2 = fit2d.profile_likelihood(r2, c2, op2, W2, sigma)
    assert np.isclose(f2.theta.x.magnitude, f1.theta.x.magnitude, rtol=TOL, atol=TOL)
    assert f2.theta.y.magnitude == 0.0 and np.isnan(f2.position_std.magnitude[1])
    assert f2.theta.amplitude == pytest.approx(f1.theta.amplitude, rel=1e-9)
    assert f2.position_std.magnitude[0] == pytest.approx(f1.position_std.magnitude, rel=1e-9)
    assert f2.converged and f2.score < 1e-6 and f2.n_evaluations == f1.n_evaluations


# -- (b) invariants on a patch ----------------------------------------------------------------

@pytest.fixture(scope="module")
def op():
    """32 elements, a 10 x 10 mm patch at 200 um: 50 x 50 nodes, 9 clutter modes."""
    return patch_operator(half_mm=5.0, spacing_um=200.0)


@pytest.fixture(scope="module")
def W(op):
    return whiten2d.build_whitener(op, KC, KMAX)


THETA = Centroid2D(Q_(1234.5, "um"), Q_(-777.0, "um"), 0.7 - 0.2j, 0)


def test_layouts_fill_a_disc_and_a_square_and_are_reproducible():
    disc = random_sparse_disc(500, D, np.random.default_rng(0)).positions.to("mm").magnitude
    assert np.all(disc[:, 2] == 0) and np.hypot(disc[:, 0], disc[:, 1]).max() <= D.to("mm").magnitude / 2
    assert 0.4 < np.mean(np.hypot(disc[:, 0], disc[:, 1]) < D.to("mm").magnitude / 2 / np.sqrt(2)) < 0.6   # uniform in area
    sq = random_sparse_square(500, D, np.random.default_rng(0)).positions.to("mm").magnitude
    assert np.abs(sq[:, :2]).max() <= D.to("mm").magnitude / 2 and np.hypot(sq[:, 0], sq[:, 1]).max() > D.to("mm").magnitude / 2
    again = random_sparse_disc(500, D, np.random.default_rng(0)).positions.to("mm").magnitude
    assert np.array_equal(disc, again)


def test_grid_is_row_major_and_a_delta_gives_the_node_response(op):
    assert op.grid_shape == (50, 50) and op.n_nodes == 2500 and op.free_axes == (0, 1) and op.cell == 200.0**2
    assert np.array_equal(op.grid[:50, 0], op.grid_x) and np.all(op.grid[:50, 1] == op.grid_y[0])
    j = 1234
    f = np.zeros(op.n_nodes)
    f[j] = 1.0
    assert np.allclose(op.response(f), op.cell * op.node_response(j))
    assert np.allclose(op.node_response(j), op.point_response(*op.grid[j]), rtol=1e-12, atol=0)
    assert op.node_norm2[j] == pytest.approx(np.linalg.norm(op.node_response(j)) ** 2, rel=1e-12)


def test_point_source_is_rank_one_through_the_screen(op):
    """E.7 does not care how many lateral dimensions there are."""
    s = np.linalg.svd(op.K(THETA), compute_uv=False)
    assert s[1] / s[0] < 1e-14


@pytest.mark.parametrize("attr", ["x", "y"])
def test_analytic_position_derivatives_match_finite_differences(op, attr):
    def shifted(h):
        return dataclasses.replace(THETA, **{attr: getattr(THETA, attr) + Q_(h, "um")})
    an = op.dK_dx(THETA) if attr == "x" else op.dK_dy(THETA)
    fd = (op.K(shifted(0.01)) - op.K(shifted(-0.01))) / 0.02
    assert rel(an, fd) < 1e-6


def test_mode_counts_on_the_d1_patch():
    """20 x 20 mm at 0.18 cycles/mm: 37 modes on the periodic grid, 40.7 by the appendix's count."""
    g = Q_(-10000.0 + (np.arange(200) + 0.5) * 100.0, "um")
    assert clutter2d.grid_mode_count(g, g, KC) == 37
    assert clutter2d.band_modes(g, g, KC).shape == (37, 40000)
    assert clutter2d.formula_mode_count(g, g, KC) == pytest.approx(40.7, abs=0.05)
    assert clutter2d.formula_mode_count(g, g, KMAX) == pytest.approx(763.0, abs=0.5)
    modes = clutter2d.band_modes(g, g, KC)
    gram = modes @ modes.T / modes.shape[1]                     # orthogonal, mean square 1 or 1/2
    assert np.allclose(gram, np.diag([1.0] + [0.5] * 36), atol=1e-12)


def test_clutter_field_is_band_limited_and_scatterers_are_not(op):
    gx, gy = Q_(op.grid_x, "um"), Q_(op.grid_y, "um")
    f = clutter2d.sample_field(gx, gy, KC, Q_(8.0, "nm"), np.random.default_rng(0))
    assert clutter2d.above_band_power_db(f, gx, gy, KC) < -40.0           # invariant 7
    assert clutter2d.above_band_power_db(np.random.default_rng(1).normal(size=op.n_nodes), gx, gy, KC) > -3.0
    ms = [np.mean(clutter2d.sample_field(gx, gy, KC, Q_(8.0, "nm"), np.random.default_rng(s)).magnitude ** 2)
          for s in range(200)]
    assert np.sqrt(np.mean(ms)) == pytest.approx(8.0, rel=0.1)


def test_whitener_nulls_band_limited_clutter_to_1e_12(op, W):
    """Acceptance (b): the 2-D clutter is in the null exactly, for every draw tried."""
    gx, gy = Q_(op.grid_x, "um"), Q_(op.grid_y, "um")
    assert W.n_clutter_modes == clutter2d.grid_mode_count(gx, gy, KC) == 9
    for s in range(5):
        Yc = op.response(clutter2d.sample_field(gx, gy, KC, Q_(8.0, "nm"), np.random.default_rng(s)).magnitude)
        assert np.linalg.norm(W.apply(Yc)) / np.linalg.norm(Yc) < 1e-12
    dc = op.response(np.ones(op.n_nodes))                       # a uniform sheet is the k = 0 mode
    assert np.linalg.norm(W.apply_model(dc)) / np.linalg.norm(dc) < 1e-12
    with pytest.raises(ValueError, match="quadrature grid"):
        whiten2d.clutter_basis(Q_(op.grid[:, 0], "um"), KC, op)


def test_null_on_the_d1_patch_has_37_modes_and_the_formula_cost():
    """The operating-point patch at a size a test can afford (32 elements, 400 um): the null
    is exact and the whitener carries the formula cost with the grid's count, 0.216 dB."""
    op = patch_operator()
    W = whiten2d.build_whitener(op, KC, KMAX)
    assert W.n_clutter_modes == 37
    assert W.null_cost_db == pytest.approx(0.216, abs=0.002)
    Yc = op.response(clutter2d.sample_field(Q_(op.grid_x, "um"), Q_(op.grid_y, "um"), KC, Q_(8.0, "nm"),
                                            np.random.default_rng(0)).magnitude)
    assert np.linalg.norm(W.apply(Yc)) / np.linalg.norm(Yc) < 1e-12


def test_fisher_matrix_keeps_the_other_coordinate_real(op, W):
    """The 2-D bound is at least the 1-D bound on each axis (not knowing y cannot help x) and
    reduces to it when the two derivatives are orthogonal in the real sense."""
    A = 12.0 * np.exp(0.7j)
    theta = dataclasses.replace(THETA, amplitude=A)
    t = W.apply_model(op.K(op.unit_amplitude(theta))).reshape(-1)
    dx, dy = W.apply_model(op.dK_dx(theta)), W.apply_model(op.dK_dy(theta))
    both = crb_position_std_2d(dx, dy, 1e-3, nuisance_basis=t[:, None]).magnitude
    alone = [crb_position_std(d, 1e-3, nuisance_basis=t[:, None]).magnitude for d in (dx, dy)]
    assert both[0] >= alone[0] * (1 - 1e-12) and both[1] >= alone[1] * (1 - 1e-12)
    F = fisher_position(np.stack([dx.reshape(-1), dy.reshape(-1)]), 1e-3, nuisance_basis=t[:, None])
    assert F.shape == (2, 2) and np.allclose(F, F.T) and np.all(np.linalg.eigvalsh(F) > 0)
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=64) + 0j, 1j * rng.normal(size=64)       # Re <u, v> = 0, Im <u, v> != 0
    assert np.allclose(crb_position_std_2d(u, v, 1.0).magnitude,
                       [crb_position_std(u, 1.0).magnitude, crb_position_std(v, 1.0).magnitude])


def test_local_width_is_the_widest_cut_and_grows_off_axis():
    ap = random_sparse_disc(128, D, np.random.default_rng(0))
    half = Q_(4000.0, "um")
    on = two_way_width(ap, ap, Q_([0.0, 0.0, 40000.0], "um"), LAM, half, n_points=801)
    assert on["w"].magnitude == max(on["w_by_direction_um"]) and len(on["w_by_direction_um"]) == 4
    # a filled disc of this diameter: 1.029 lam z / D = 1260 um; a sparse draw is within 10 %
    assert on["w"].magnitude == pytest.approx(1.029 * 770.0 * 40.0 / 25.16, rel=0.10)
    corner = two_way_width(ap, ap, Q_([10000.0, 10000.0, 40000.0], "um"), LAM, half, n_points=801)
    assert corner["w"].magnitude > on["w"].magnitude
    # the 32-element aperture of the 2-D tests: the constant helpers2d.W2D is its measured width
    small = patch_operator(gains=False)
    w32 = two_way_width(small.aperture_tx, small.aperture_rx, Q_([0.0, 0.0, 40000.0], "um"), LAM, half, n_points=801)
    assert w32["w"].magnitude == pytest.approx(W2D.magnitude, rel=0.005)


def test_separation_is_euclidean_against_the_larger_local_width():
    w = Q_(1000.0, "um")
    ok = Q_([[0.0, 0.0], [4300.0, 4300.0]], "um")               # 6081 um apart
    assert_separation(ok, w)
    with pytest.raises(SeparationViolation):
        assert_separation(Q_([[0.0, 0.0], [4200.0, 4200.0]], "um"), w)      # 5940 um
    prof = WProfile2D(Q_([-5000.0, 5000.0], "um"), Q_([-5000.0, 5000.0], "um"),
                      Q_([[1000.0, 1000.0], [1000.0, 1200.0]], "um"))
    assert prof.at(Q_([5000.0, 5000.0], "um")).magnitude == pytest.approx(1200.0)
    assert prof.at(Q_([0.0, 0.0], "um")).magnitude == pytest.approx(1050.0)          # bilinear
    with pytest.raises(SeparationViolation):
        assert_separation(Q_([[0.0, 0.0], [4500.0, 4500.0]], "um"), w, w_profile=prof)   # needs 6 * 1180
    with pytest.raises(SeparationViolation):
        Scene2D((Centroid2D(Q_(0.0, "um"), Q_(0.0, "um"), 1.0, 0), Centroid2D(Q_(100.0, "um"), Q_(0.0, "um"), 1.0, 1)), w, 0.5)


def test_generated_scene_keeps_the_separation_the_margin_and_the_ladder():
    cfg = {"scene": {"kinds": ["centroid"], "n_levels": 5, "roi_mm": 20, "margin_w": 2, "gamma": 0.5,
                     "amplitude_model": "ladder"}}
    w = Q_(1260.0, "um")
    for seed in range(20):
        sc = generate_scene(cfg, w, np.random.default_rng(seed))
        p = sc.positions().to("um").magnitude
        assert p.shape == (5, 2) and sc.min_gap_local_w() >= 6.0
        assert np.abs(p).max() <= 10000.0 - 2 * 1260.0
        assert sorted(sc.levels()) == [0, 1, 2, 3, 4]
        assert np.allclose(np.abs(sc.amplitudes()), 12.0 * 0.5 ** sc.levels())
        assert sc.implied_gamma == pytest.approx(0.5)
    again = generate_scene(cfg, w, np.random.default_rng(3))
    assert np.array_equal(again.positions().magnitude, generate_scene(cfg, w, np.random.default_rng(3)).positions().magnitude)
    with pytest.raises(ValueError, match="did not hold"):
        generate_scene({"scene": {**cfg["scene"], "n_levels": 9}}, w, np.random.default_rng(0))
    with pytest.raises(NotImplementedError):
        generate_scene({"scene": {**cfg["scene"], "kinds": ["centroid", "boundary"]}}, w, np.random.default_rng(0))


def test_depth_counts_consecutive_peels_within_a_tenth_of_w():
    w = Q_(1000.0, "um")
    truth = Q_([[0.0, 0.0], [8000.0, 0.0], [0.0, 8000.0]], "um")
    est = Q_([[60.0, 60.0], [8000.0, 99.0], [500.0, 8000.0]], "um")      # 85 um, 99 um, 500 um off
    assert ell_realised(est, truth, w) == 2
    assert ell_realised(Q_([[80.0, 80.0]], "um"), truth, w) == 0          # 113 um > w/10
    assert ell_realised(Q_(np.zeros((0, 2)), "um"), truth, w) == 0
