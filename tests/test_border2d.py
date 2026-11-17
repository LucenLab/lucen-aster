"""A border in two lateral dimensions: one side of a known rectangular region (forward/border2d.py),
its bound for real parameters (metrics/crb_real.py) and the fit of its offset (estimator/fit_border.py).

Tolerances were fixed before any of this was measured (the track's brief):

  (1) the row-space K equals a brute-force quadrature of the same rectangle to 1e-6;
  (2) the bound with an unknown REAL contrast reproduces the 1-D parity result in the limit of a
      border that spans the whole patch: on the one-row geometry the cost is the 1-D harness's
      number to 1e-6 dB, and on a patch (a half-plane step through a 2-D null) it stays under the
      0.1 dB the 1-D claim was judged by (experiments/library.PARITY_TOL_DB; measured there 0.012);
  (3) fits started within w of the truth attain the bound, rms / CRB in [0.9, 1.1], at one length.

Fixed here beside them: halving every quadrature step moves the bound by less than 1 %.
"""

import numpy as np
import pytest
from scipy.special import erf

from asterism.estimator import whiten2d
from asterism.estimator.fit_border import fit_offset, offset_bound
from asterism.forward import clutter2d
from asterism.forward.border2d import BorderOperator, cell_response
from asterism.forward.noise import sample
from asterism.forward.primitives import Boundary
from asterism.forward.steering import steering_vector
from asterism.metrics.crb_real import amplitude_directions, crb_real_std
from asterism.units import Q_, amplitude_ratio_from_db
from experiments.e9_isolated import crb_costs
from experiments.library import PARITY_TOL_DB
from helpers import KC, KMAX, LAM, Z, make_operator, make_whitener
from helpers2d import W2D, patch_operator

ROW_SPACE_TOL = 1e-6           # (1)
PARITY_1D_TOL_DB = 1e-6        # (2), one-row geometry: the 1-D number itself
ATTAIN = (0.9, 1.1)            # (3)
QUADRATURE_TOL = 0.01          # the bound under a halved quadrature step


def rel(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


def phi(u):
    return 0.5 * (1.0 + erf(np.asarray(u) / np.sqrt(2.0)))


@pytest.fixture(scope="module")
def op2():
    """32 elements on the disc behind a screen, the 20 x 20 mm patch at 400 um (37 clutter modes)."""
    return patch_operator()


@pytest.fixture(scope="module")
def W(op2):
    return whiten2d.build_whitener(op2, KC, KMAX)


def border(op2, length_mm=5.0, **kw) -> BorderOperator:
    """A region 4 mm wide and ``length_mm`` long whose near side is the border, on the axis."""
    args = dict(border_x=Q_(0.0, "um"), span=Q_([-length_mm / 2, length_mm / 2], "mm"), far_side=Q_(4.0, "mm"),
                strip=Q_([-1.8, 1.8], "mm"))
    args.update(kw)
    return BorderOperator(op2.aperture_tx, op2.aperture_rx, LAM, Z, **args).with_gains(op2.gain_tx, op2.gain_rx)


@pytest.fixture(scope="module")
def bop(op2):
    return border(op2)


# -- (1) the row space is the quadrature ---------------------------------------------------------

def brute_force(op2, e_um: float, length_um=5000.0, sigma_um=50.0, derivative=False) -> np.ndarray:
    """The rectangle written out again, node by node: strip [-1.8, 1.8] mm at 25 um across with the
    erf transition, body [1.8, 4] mm at 100 um with weight one, both at 100 um along."""
    ap, g_tx, g_rx = op2.aperture_tx, op2.gain_tx, op2.gain_rx
    ys = -length_um / 2 + (np.arange(int(round(length_um / 100.0))) + 0.5) * 100.0
    xs_strip = -1800.0 + (np.arange(144) + 0.5) * 25.0
    xs_body = 1800.0 + (np.arange(22) + 0.5) * 100.0
    out = np.zeros(op2.shape, dtype=complex)
    for xs, step, in_strip in ((xs_strip, 25.0, True), (xs_body, 100.0, False)):
        for x in xs:
            u = (x - e_um) / sigma_um
            if derivative:
                weight = -np.exp(-0.5 * u**2) / (np.sqrt(2 * np.pi) * sigma_um) if in_strip else 0.0
            else:
                weight = float(phi(u)) if in_strip else 1.0
            if weight == 0.0:
                continue
            for y in ys:
                a = steering_vector(ap, Q_([x, y, 40000.0], "um"), LAM)        # one aperture transmits and receives
                out += weight * step * 100.0 * np.outer(g_tx * a, g_rx * a)
    return out


@pytest.mark.parametrize("e_um", [0.0, 37.3, -412.0])
def test_row_space_K_equals_a_brute_force_quadrature_of_the_same_rectangle(op2, bop, e_um):
    assert bop.n_strip == 144 and bop.body_x.size == 22 and bop.along_y.size == 50
    assert bop.rows.shape == (32 * 32, 145)
    A = 0.7 - 0.2j
    assert rel(bop.K(Q_(e_um, "um"), A), A * brute_force(op2, e_um)) <= ROW_SPACE_TOL
    assert rel(bop.dK_de(Q_(e_um, "um"), A), A * brute_force(op2, e_um, derivative=True)) <= ROW_SPACE_TOL


def test_dK_de_is_the_derivative_of_K_and_gains_are_the_screen(op2, bop):
    e, h = Q_(37.3, "um"), Q_(0.01, "um")
    fd = (bop.K(e + h) - bop.K(e - h)) / 0.02
    assert rel(bop.dK_de(e), fd) < 1e-6
    bare = BorderOperator(op2.aperture_tx, op2.aperture_rx, LAM, Z, border_x=Q_(0.0, "um"), span=Q_([-2.5, 2.5], "mm"),
                          far_side=Q_(4.0, "mm"), strip=Q_([-1.8, 1.8], "mm"))
    assert rel(bop.K(e), op2.gain_tx[:, None] * bare.K(e) * op2.gain_rx[None, :]) < 1e-12
    assert rel(bop.with_gains(None).K(e), bare.K(e)) < 1e-12


def test_the_border_stays_five_transition_widths_inside_its_strip(bop):
    assert bop.e_range == pytest.approx((-1550.0, 1550.0))
    bop.K(Q_(1550.0, "um"))
    with pytest.raises(ValueError, match="strip"):
        bop.K(Q_(1551.0, "um"))
    with pytest.raises(ValueError, match="spacing"):
        BorderOperator(bop.aperture_tx, bop.aperture_rx, LAM, Z, border_x=Q_(0.0, "um"), span=Q_([-2.5, 2.5], "mm"),
                       far_side=Q_(4.0, "mm"), strip=Q_([-1.8, 1.8], "mm"), transition=Q_(20.0, "um"))


def test_the_row_space_carries_the_nulled_model_in_orthonormal_coordinates(op2, bop, W):
    space = bop.row_space(W)
    assert np.allclose(space.basis.conj().T @ space.basis, np.eye(space.basis.shape[1]), atol=1e-10)
    e = Q_(-120.0, "um")
    assert rel(space.lift(space.template(-120.0)), W.apply_model(bop.K(e))) < 1e-9
    assert rel(space.lift(space.dtemplate(-120.0)), W.apply_model(bop.dK_de(e))) < 1e-9
    fd = (space.dtemplate(-119.99) - space.dtemplate(-120.01)) / 0.02
    assert rel(space.d2template(-120.0), fd) < 1e-6
    rng = np.random.default_rng(0)
    Y = rng.normal(size=op2.shape) + 1j * rng.normal(size=op2.shape)
    assert rel(space.coordinates(Y), space.coordinates(W.apply(Y))) < 1e-10      # the basis lies in the nulled space
    bare = bop.row_space(None)
    assert rel(bare.lift(bare.template(-120.0)), bop.K(e)) < 1e-9


def test_the_resolution_cell_is_a_square_filled_at_unit_height(op2):
    ap = op2.aperture_tx
    C = cell_response(ap, ap, LAM, Z, Q_([300.0, -200.0], "um"), W2D, gain_tx=op2.gain_tx, gain_rx=op2.gain_rx)
    n = int(np.ceil(1309.0 / 25.0))                      # 53 nodes a side, 24.7 um apart
    off = (np.arange(n) + 0.5) * 1309.0 / n - 1309.0 / 2
    brute = np.zeros(op2.shape, dtype=complex)
    for x in 300.0 + off:
        for y in -200.0 + off:
            p = Q_([x, y, 40000.0], "um")
            brute += (1309.0 / n) ** 2 * np.outer(op2.gain_tx * steering_vector(ap, p, LAM),
                                                  op2.gain_rx * steering_vector(ap, p, LAM))
    assert rel(C, brute) < 1e-10
    # derived, not tuned: a mainlobe of FWHM w taken as a Gaussian gives ||C|| = 0.71 w**2 ||E||
    # (the cell is as wide as the lobe, so its far corners add out of step); within 15 % of that
    point = 1309.0**2 * op2.point_response(300.0, -200.0)
    assert 0.60 < np.linalg.norm(C) / np.linalg.norm(point) < 0.82


# -- (2) parity: the limit of a border that spans the whole patch --------------------------------

@pytest.fixture(scope="module")
def op1():
    return make_operator(n=64)                           # the 1-D harness: 64 elements on a line, 60 mm, gained


@pytest.fixture(scope="module")
def W1(op1):
    return make_whitener(op1)


@pytest.fixture(scope="module")
def row(op1):
    """The 1-D edge as a border: one row, the strip is the whole ROI on the 1-D nodes, no body."""
    return BorderOperator(op1.aperture_tx, op1.aperture_rx, LAM, Z, border_x=Q_(0.0, "um"), span=Q_([0.0, 0.0], "um"),
                          far_side=Q_(30.0, "mm"), strip=Q_([-30.0, 30.0], "mm"), strip_spacing=Q_(50.0, "um"),
                          transition=Q_(50.0, "um")).with_gains(op1.gain_tx, op1.gain_rx)


@pytest.mark.parametrize("x_um", [0.0, 1234.5, -5258.0, 21000.0])
def test_one_row_border_spanning_the_roi_is_the_1d_edge(op1, row, x_um):
    theta = Boundary(Q_(x_um, "um"), Q_(50.0, "um"), 1.0 + 0j, 1.0 + 0j, 0)     # erf + 1 = twice the 0-to-1 step
    c = op1.scale(theta)
    assert np.array_equal(row.strip_x, op1.grid) and row.body_x.size == 0 and row.along_y.size == 1
    assert rel(2 * c * row.K(Q_(x_um, "um")), op1.K(theta)) < 1e-10
    assert rel(2 * c * row.dK_de(Q_(x_um, "um")), op1.dK_dx(theta)) < 1e-10


@pytest.mark.parametrize("x_um", [0.0, 1234.5, -5258.0, 21000.0])
def test_bound_with_unknown_real_contrast_reproduces_the_1d_parity_result(op1, W1, row, x_um):
    """The same cost as experiments/e9_isolated.crb_costs gives for the 1-D edge behind the same
    screen and null: an unknown real contrast is free, an unknown phase is not."""
    unit = op1.unit_amplitude(Boundary(Q_(x_um, "um"), Q_(50.0, "um"), 1.0 + 0j, 0j, 0))
    t1 = W1.apply_model(op1.K(unit))
    e9 = crb_costs(W1.apply_model(op1.dK_dx(unit)), {"A_re": t1, "A_im": 1j * t1, "width": W1.apply_model(op1.dK_dwidth(unit))})
    space = row.row_space(W1)
    t, d = space.template(x_um), space.dtemplate(x_um)
    base = crb_real_std(d, 1.0).magnitude
    real = 20 * np.log10(crb_real_std(d, 1.0, amplitude_directions(t, "known")).magnitude / base)
    cplx = 20 * np.log10(crb_real_std(d, 1.0, amplitude_directions(t, "unknown")).magnitude / base)
    assert real == pytest.approx(e9["contrast"], abs=PARITY_1D_TOL_DB)
    assert cplx == pytest.approx(e9["complex_contrast"], abs=PARITY_1D_TOL_DB)
    assert 0.0 <= real <= PARITY_TOL_DB


def test_a_border_spanning_a_patch_keeps_the_parity_through_the_2d_null():
    """A half-plane step on a 10 x 10 mm patch (the border runs the whole patch, the region runs
    to the patch end), on the axis, behind a screen, through the 2-D null: an unknown real
    contrast costs the border's position less than the 0.1 dB the 1-D claim was judged by."""
    op2 = patch_operator(half_mm=5.0, spacing_um=200.0)
    W = whiten2d.build_whitener(op2, KC, KMAX)
    bop = BorderOperator(op2.aperture_tx, op2.aperture_rx, LAM, Z, border_x=Q_(0.0, "um"), span=Q_([-5.0, 5.0], "mm"),
                         far_side=Q_(5.0, "mm"), strip=Q_([-1.0, 1.0], "mm")).with_gains(op2.gain_tx, op2.gain_rx)
    space = bop.row_space(W)
    t, d = space.template(0.0), space.dtemplate(0.0)
    base = crb_real_std(d, 1.0).magnitude
    real = 20 * np.log10(crb_real_std(d, 1.0, amplitude_directions(t, "known")).magnitude / base)
    assert 0.0 <= real <= PARITY_TOL_DB, f"unknown real contrast costs {real:.4f} dB"


# -- (3) fits attain the bound -------------------------------------------------------------------

@pytest.mark.parametrize("phase", ["unknown", "known"])
def test_fits_started_within_w_of_the_truth_attain_the_bound_at_one_length(op2, bop, W, phase):
    """5 mm border, 48.3 dB per resolution cell, the 2-D null, 8 nm clutter in the data, 400 draws
    of truth (+-50 um), carrier phase, start (uniform within w of the truth) and matrix noise."""
    space = bop.row_space(W)
    ap = op2.aperture_tx
    cell = W.apply_model(cell_response(ap, ap, LAM, Z, Q_([0.0, 0.0], "um"), W2D, gain_tx=op2.gain_tx, gain_rx=op2.gain_rx))
    h, w_um = 12.0, float(W2D.to("um").magnitude)
    sigma = h * np.linalg.norm(cell) / float(amplitude_ratio_from_db(48.3))
    gx, gy = Q_(op2.grid_x, "um"), Q_(op2.grid_y, "um")
    rng = np.random.default_rng(26)
    err, crb = [], []
    for _ in range(400):
        e_true, carrier = float(rng.uniform(-50.0, 50.0)), float(rng.uniform(0.0, 2 * np.pi))
        A = h * np.exp(1j * carrier)
        Y = (bop.K(Q_(e_true, "um"), A) + op2.response(clutter2d.sample_field(gx, gy, KC, Q_(8.0, "nm"), rng).magnitude)
             + sample(op2.shape, sigma, rng))
        f = fit_offset(Y, space, sigma, Q_(e_true + float(rng.uniform(-w_um, w_um)), "um"), phase=phase, carrier=carrier)
        assert f.converged
        err.append(float(f.e.to("um").magnitude) - e_true)
        crb.append(float(offset_bound(space, Q_(e_true, "um"), A, sigma, phase).to("um").magnitude))
        assert f.position_std.to("um").magnitude == pytest.approx(crb[-1], rel=0.05)     # the bound at the fit
        assert abs(f.amplitude) == pytest.approx(h, rel=0.05)
    err = np.asarray(err)
    ratio = float(np.sqrt(np.mean(err**2)) / np.sqrt(np.mean(np.square(crb))))
    assert ATTAIN[0] <= ratio <= ATTAIN[1], f"rms / CRB = {ratio:.3f} ({phase} phase)"
    assert abs(err.mean()) < 3 * err.std() / np.sqrt(err.size)


def test_a_fit_reads_the_data_through_the_row_space_only(op2, bop, W):
    """The matrix and its row-space coordinates give the same fit, bit for bit; the null is in the basis."""
    space = bop.row_space(W)
    rng = np.random.default_rng(1)
    A = 12.0 * np.exp(0.4j)
    sigma = 1e-3 * float(np.linalg.norm(bop.K(Q_(0.0, "um"), A)))
    Y = bop.K(Q_(21.0, "um"), A) + sample(op2.shape, sigma, rng)
    a = fit_offset(Y, space, sigma, Q_(600.0, "um"))
    b = fit_offset(space.coordinates(Y), space, sigma, Q_(600.0, "um"))
    assert a.e.magnitude == b.e.magnitude and a.amplitude == b.amplitude and a.loglik == b.loglik
    assert abs(a.e.to("um").magnitude - 21.0) < 5 * a.position_std.to("um").magnitude
    with pytest.raises(ValueError, match="phase"):
        fit_offset(Y, space, sigma, Q_(600.0, "um"), phase="guessed")


def test_snr_readings_are_matched_filter_outputs_of_the_cell_and_of_the_whole_region(op2, bop, W):
    """Per cell: sigma = h ||Pi C|| / rho makes the nulled cell's matched filter read rho. In
    total: the same for the whole region. A longer border has more than one cell's SNR."""
    space = bop.row_space(W)
    ap = op2.aperture_tx
    cell = W.apply_model(cell_response(ap, ap, LAM, Z, Q_([0.0, 0.0], "um"), W2D, gain_tx=op2.gain_tx, gain_rx=op2.gain_rx))
    rho = float(amplitude_ratio_from_db(48.3))
    sigma = 12.0 * np.linalg.norm(cell) / rho
    u = cell.reshape(-1) / np.linalg.norm(cell)
    assert abs(np.vdot(u, 12.0 * cell.reshape(-1))) / sigma == pytest.approx(rho, rel=1e-12)
    total = 12.0 * np.linalg.norm(space.template(0.0)) / sigma
    assert total > rho


def test_halving_every_quadrature_step_moves_the_bound_by_less_than_one_percent(op2, bop, W):
    fine = border(op2, strip_spacing=Q_(12.5, "um"), body_spacing=Q_(50.0, "um"), along_spacing=Q_(50.0, "um"))
    out = []
    for b in (bop, fine):
        space = b.row_space(W)
        t, d = space.template(10.0), space.dtemplate(10.0)
        out.append([crb_real_std(d, 1.0, amplitude_directions(t, ph)).magnitude for ph in ("known", "unknown")])
    assert np.max(np.abs(np.array(out[1]) / np.array(out[0]) - 1.0)) < QUADRATURE_TOL
